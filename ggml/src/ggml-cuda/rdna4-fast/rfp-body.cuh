// rfp-body.cuh -- the "body" convention of the rfp persistent runner (see rfp-runner.cuh).
//
// Every op that can run as a phase of the persistent decode kernel is written as a BODY:
//
//     struct <op>_lds { ...the op's former __shared__ arrays... };          // LDS layout of one virtual block
//     __device__ __forceinline__ void <op>_body(const <args> & a, const rfp_vb & vb, <op>_lds & s);
//
//   - vb replaces blockIdx / gridDim (vb.x, vb.y, vb.z, vb.gx, vb.gy, vb.gz). threadIdx / blockDim are unchanged:
//     the runner block is 256 threads (RFP_NT); a body written for another block size must loop over its threads.
//   - s replaces the op's static __shared__ variables (the runner overlays every op's lds struct on one buffer of
//     RFP_LDS_MAX bytes; sizeof(<op>_lds) must fit). Bodies may __syncthreads(): all 256 threads of the physical block
//     execute the body together. A body must not return before a __syncthreads() that other threads still reach
//     (same rule as a kernel).
//   - Cross-block "last arriving block does X" counters are allowed (they never wait). Spin-waits on other blocks are
//     NOT allowed inside a body (the runner may process a phase's virtual blocks with fewer physical blocks):
//     split such an op into two bodies; the runner puts a barrier between the phases.
//   - __device__ scratch/counters used by a body live in the body's header inside an anonymous namespace (each
//     translation unit that includes the header gets its own copy; the old kernel path and the runner never share a
//     scratch buffer, so this is safe).
//
// The original __global__ kernel stays as a thin wrapper with its old launch configuration:
//
//     __global__ void __launch_bounds__(256) <op>_k(const <args> a) {
//         __shared__ <op>_lds s;
//         <op>_body(a, rfp_vb_hw(), s);
//     }
//
// so the existing (non-runner) path keeps its exact behaviour and numerics.

#pragma once

#include <hip/hip_runtime.h>

#define RFP_NT      256          // threads per runner block
#define RFP_LDS_MAX (60 * 1024)  // LDS bytes available to one body

struct rfp_vb {
    int x, y, z;       // virtual block index
    int gx, gy, gz;    // virtual grid
};

// the hardware block / grid as a virtual block (kernel wrappers)
__device__ __forceinline__ rfp_vb rfp_vb_hw() {
    rfp_vb v;
    v.x = blockIdx.x;  v.y = blockIdx.y;  v.z = blockIdx.z;
    v.gx = gridDim.x;  v.gy = gridDim.y;  v.gz = gridDim.z;
    return v;
}

// item i of a gx*gy*gz virtual grid (x fastest)
__device__ __forceinline__ rfp_vb rfp_vb_item(int i, int gx, int gy, int gz) {
    rfp_vb v;
    v.gx = gx; v.gy = gy; v.gz = gz;
    v.x = i % gx;
    v.y = (i / gx) % gy;
    v.z = i / (gx * gy);
    return v;
}
