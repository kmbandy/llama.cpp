// ml8-moe-route.cuh -- routing for the fused ml8-4 MoE op (GGML_OP_ML8_MOE_FFN).
//
// Two device ops, both launched on a caller stream and both capture-safe: the host reads only T,
// top_k and n_as, grid sizes come only from those, and nothing is allocated or synchronised.
//
//   ml8_moe_route_sort    stable counting sort of the routed slots by expert. Deterministic: the
//                         outputs do not depend on the order of any atomic.
//   ml8_moe_combine       weighted sum of each token's expert outputs (which sit in sorted order)
//                         back into token order, f32 accumulation, bf16 round-to-nearest-even.
//
// Byte layout: ids, sorted, off, inv, n_invalid are int32; y, dst are bf16 stored as uint16_t;
// route_w and add are f32. All pointers are device pointers.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ml8_moe {

constexpr int kRouteMaxExperts = 1024;    // n_as upper bound
constexpr int kRouteMaxTopK    = 16;      // top_k upper bound
constexpr int kRouteSmallSlots = 1024;    // S = T * top_k <= this: one workgroup, no scratch

// Scratch bytes ml8_moe_route_sort needs for (T, top_k, n_as). Zero when S <= kRouteSmallSlots or
// the arguments are out of range. Scratch must be device memory of at least this size; it is
// 256-byte aligned in size and must be at least 4-byte aligned.
size_t ml8_moe_route_scratch_bytes(int T, int top_k, int n_as);

// Stable counting sort of the routed slots. Slot s = t * top_k + k, ids[s] is its expert.
//
//   ids        int32 [T * top_k]
//   sorted     int32 [T * top_k]  slot ids grouped by expert, experts ascending, slots ascending
//                                 within an expert. Rows past off[n_as] are -1.
//   off        int32 [n_as + 1]   exclusive prefix of the per-expert counts.
//   inv        int32 [T * top_k]  inv[s] = position of slot s in sorted, or -1 if its id is invalid.
//   n_invalid  int32 [1]          number of slots whose id is < 0 or >= n_as. They are skipped.
//   scratch    device memory of at least ml8_moe_route_scratch_bytes(T, top_k, n_as) bytes (may be
//              null when that is zero).
//
// Returns hipErrorInvalidValue for out-of-range T, top_k, n_as or too little scratch; otherwise the
// result of the last launch (no synchronisation is performed).
hipError_t ml8_moe_route_sort(const int32_t* ids, int32_t* sorted, int32_t* off, int32_t* inv,
                              int32_t* n_invalid, void* scratch, size_t scratch_bytes, int T,
                              int top_k, int n_as, hipStream_t stream);

// Combine the expert outputs back to tokens:
//
//   dst[t][c] = bf16_rne( (sum over k = 0 .. top_k-1, ascending, skipping inv < 0 of
//                          route_w[t][k] * float(y[inv[t*top_k+k]][c]))  + (add ? add[t][c] : 0) )
//
// The f32 sum is formed in exactly that order, with the optional add applied before rounding.
//
//   y        bf16 [S][n_embd], expert outputs in sorted order (S = T * top_k)
//   inv      int32 [T * top_k], from ml8_moe_route_sort
//   route_w  f32 [T][top_k]
//   add      f32 [T][n_embd], nullable
//   dst      bf16 [T][n_embd]
//
// Requires n_embd a positive multiple of 128 and 1 <= top_k <= kRouteMaxTopK. T = 0 is a no-op.
hipError_t ml8_moe_combine(const uint16_t* y, const int32_t* inv, const float* route_w,
                           const float* add, uint16_t* dst, int T, int top_k, int n_embd,
                           hipStream_t stream);

}  // namespace ml8_moe
