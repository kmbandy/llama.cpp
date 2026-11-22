// ml8-moe-op.cu -- GGML_OP_ML8_MOE_FFN on HIP. Pipeline order matches
// ggml_compute_forward_ml8_moe_ffn (ggml-cpu/ops.cpp):
//   route sort -> rotate+quant x -> gate/up GEMM (+swiglu) -> rotate+quant h -> down GEMM
//   -> route-weighted combine.
// Activation path (op_params[12] act_mode): 0 auto = bf16 when S <= 10*n_as, else fp8 with
// per-128 scales; 1 forces fp8 (MT from select_mt); 2 forces bf16 (MT=1 kernels at any S).
// The rule is shared with the CPU reference through ggml/src/ml8-moe-rule.h.

#include "../wp-wts.cuh"
#include "ml8-moe-op.cuh"

#include "../../ml8-moe-rule.h"

#include "ml8-moe-gemm.cuh"
#include "ml8-moe-quant.cuh"
#include "ml8-moe-route.cuh"

#define GGML_CUDA_ML8_PF_INTERNAL
#include "ggml-cuda-ml8-pf.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

constexpr int32_t kLayoutVersion = 1;   // ML8_MOE_V1_LAYOUT_VERSION (ggml/src/ml8-moe-layout.h)
constexpr int kNEmbd = 2560;   // gate/up K, down N
constexpr int kNFF   = 640;    // gate/up N, down K
constexpr int kRotAX = 5;
constexpr int kRotBX = 512;    // rot b for x (K = 2560)
constexpr int kRotBH = 128;    // rot b for h (K = 640)
constexpr int kMaxAs = 1024;
constexpr int kMaxTopK = 16;

#define ML8_MOE_CHECK(call)                                                          \
    do {                                                                             \
        const hipError_t err_ = (call);                                              \
        if (err_ != hipSuccess) {                                                    \
            GGML_ABORT("ml8_moe_ffn: %s failed: %s", #call, hipGetErrorString(err_)); \
        }                                                                            \
    } while (0)

bool rot_kind_ok(int32_t kind, const ggml_tensor * h_a) {
    if (kind == ml8moe::ML8Q_ROT_NONE) {
        return true;
    }
    if (kind == ml8moe::ML8Q_ROT_KRON) {
        return h_a != nullptr && h_a->type == GGML_TYPE_F32 && h_a->ne[0] == kRotAX &&
               h_a->ne[1] == kRotAX && h_a->nb[0] == sizeof(float);
    }
    return false;
}

// Row-major [rows][width] tensor with contiguous rows of the given element size.
bool dense_2d(const ggml_tensor * t, int64_t width, int64_t rows, size_t elt) {
    return t->ne[0] == width && t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1 &&
           t->nb[0] == elt && t->nb[1] == (size_t) width * elt;
}

// x rotate + bf16 out (bf16 path) or rotate + fp8 quant (fp8 path), input F32 or BF16.
hipError_t rot_x_bf16(const ggml_tensor * x, const float * h_a, uint16_t * out, int T,
                      ml8moe::ml8q_rot_kind kind, hipStream_t stream) {
    if (x->type == GGML_TYPE_F32) {
        return ml8moe::rot_bf16_x((const float *) x->data, h_a, out, nullptr, T, kind, stream);
    }
    return ml8moe::rot_bf16_x((const uint16_t *) x->data, h_a, out, nullptr, T, kind, stream);
}

hipError_t rot_x_fp8(const ggml_tensor * x, const float * h_a, uint8_t * aq, float * scales, int T,
                     ml8moe::ml8q_rot_kind kind, hipStream_t stream) {
    if (x->type == GGML_TYPE_F32) {
        return ml8moe::rot_quant_x((const float *) x->data, h_a, aq, scales, nullptr, T, kind, stream);
    }
    return ml8moe::rot_quant_x((const uint16_t *) x->data, h_a, aq, scales, nullptr, T, kind, stream);
}

// Fused route sort + x rotation (one launch instead of two at decode). GGML_ML8_MOE_FUSE_LAUNCH=0
// selects the separate launches. Read once (static; host-side only). Default on.
bool fuse_launch_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_ML8_MOE_FUSE_LAUNCH");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

// ML8_MOE_DECODE_V2=1 enables the decode-path GEMM changes (deeper weight prefetch, gemm_args::deep).
// Default off: the previous kernels run unchanged. Read once (static; host-side only).
bool decode_v2_enabled() {
    static const bool on = [] {
        const char * v = getenv("ML8_MOE_DECODE_V2");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// ML8_MOE_DECODE_DIET=0 selects the previous small-path routing (separate mask launch, find_tile
// search in the GEMMs). Default on: the mask is applied inside the route count, and the route also
// writes the GEMM tile list. Read once (static; host-side only).
bool decode_diet_enabled() {
    static const bool on = [] {
        const char * v = getenv("ML8_MOE_DECODE_DIET");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

hipError_t rot_x_bf16_route(const ggml_tensor * x, const float * h_a, uint16_t * out, int T,
                            ml8moe::ml8q_rot_kind kind, const ml8_moe::route_small_args & r,
                            hipStream_t stream) {
    if (x->type == GGML_TYPE_F32) {
        return ml8moe::rot_bf16_x_route((const float *) x->data, h_a, out, T, kind, r, stream);
    }
    return ml8moe::rot_bf16_x_route((const uint16_t *) x->data, h_a, out, T, kind, r, stream);
}

hipError_t rot_x_fp8_route(const ggml_tensor * x, const float * h_a, uint8_t * aq, float * scales, int T,
                           ml8moe::ml8q_rot_kind kind, const ml8_moe::route_small_args & r,
                           hipStream_t stream) {
    if (x->type == GGML_TYPE_F32) {
        return ml8moe::rot_quant_x_route((const float *) x->data, h_a, aq, scales, T, kind, r, stream);
    }
    return ml8moe::rot_quant_x_route((const uint16_t *) x->data, h_a, aq, scales, T, kind, r, stream);
}

// ---- WP_LOCAL_DEVTABLE_WRITETHROUGH ---------------------------------------------------------------------------
// The spine's local provider binds, per layer, the device address of that layer's gate offset table (the key the node
// carries as src[4]) to its write-through state, all device memory fixed for the provider's lifetime (capture-safe):
//   fill[n_as]  I64: -1 host expert that may fill, -2 not, -3 being claimed, >= 0 arena-relative fill base
//   pool[q]     I64: slot bases this layer may fill this step; vict[q] I32: the layer expert now resident in that
//               slot (-1 = empty slot)
//   ctl         I32: [0] entries handed out, [1] entries taken, then per entry (claimed expert or -1 = skipped, victim)
//   home        I64 [3][n_as]: in-place host-blob entries of the layer; tg/tu/td: the layer's three offset tables
// A victim's slot is only overwritten when this node does not route the victim: the claim first points the victim's
// three table entries at its host blob (stream-ordered before every later node of the layer; no other layer reads
// these tables), so nothing ever reads a slot while it is rewritten.
struct wt_binding {
    int64_t *       fill = nullptr;
    const int64_t * pool = nullptr;
    const int32_t * vict = nullptr;
    int32_t *       ctl  = nullptr;
    const int64_t * home = nullptr;
    int64_t *       tg = nullptr;
    int64_t *       tu = nullptr;
    int64_t *       td = nullptr;
    int64_t         role_off[3] = { 0, 0, 0 };
};
std::mutex & wt_mu() { static std::mutex m; return m; }
std::unordered_map<const void *, wt_binding> & wt_map() {
    static auto * m = new std::unordered_map<const void *, wt_binding>();   // leaked: safe from any static dtor
    return *m;
}
std::atomic<int> g_wt_bound{ 0 };

// One thread per expert with rows in this node: claim it (-1 -> -3), take pool entries until one whose victim this node
// does not route, retire that victim to its host blob, log (expert, victim) and publish the fill base.
__global__ void wt_assign_kernel(const int32_t * __restrict__ off, const int n_as, wt_binding b,
                                 wp_wts_rec * wts_ring, uint32_t * wts_ctr, uint32_t wts_dev) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (wts_ring != nullptr && e == 0) {   // WP_WAIT_TS_FILE: expert work for this layer starts (this device's clock)
        const uint64_t t = wall_clock64();
        wp_wts_stamp(wts_ring, wts_ctr, wts_dev | (WP_WTS_ASSIGN << 8), t, t);
    }
    if (e >= n_as || off[e + 1] - off[e] <= 0) {
        return;
    }
    unsigned long long * p = (unsigned long long *) (b.fill + e);
    if (atomicCAS(p, (unsigned long long) -1ll, (unsigned long long) -3ll) != (unsigned long long) -1ll) {
        return;
    }
    for (;;) {
        const int idx = atomicAdd(&b.ctl[1], 1);
        if (idx >= b.ctl[0]) {
            b.fill[e] = -2;   // pool exhausted this step: read in place without a fill
            return;
        }
        const int v = b.vict[idx];
        if (v >= 0 && off[v + 1] - off[v] > 0) {
            b.ctl[2 + 2 * idx] = -1;   // this node reads the victim: keep it
            continue;
        }
        if (v >= 0) {
            b.tg[v] = b.home[v];
            b.tu[v] = b.home[n_as + v];
            b.td[v] = b.home[2 * n_as + v];
        }
        b.ctl[2 + 2 * idx]     = e;
        b.ctl[2 + 2 * idx + 1] = v;
        b.fill[e] = b.pool[idx];
        return;
    }
}

// Arms a.fill (and launches the claim) when this node's gate table is bound. Call after the route (a.off valid).
void wt_arm(ml8_moe::gemm_args & a, const void * off_gate_key, hipStream_t stream) {
    if (g_wt_bound.load(std::memory_order_acquire) == 0) {
        return;
    }
    wt_binding b;
    {
        std::lock_guard<std::mutex> lock(wt_mu());
        const auto it = wt_map().find(off_gate_key);
        if (it == wt_map().end()) {
            return;
        }
        b = it->second;
    }
    int wdev = 0; (void) hipGetDevice(&wdev);
    wp_wts_rec * wring = nullptr; uint32_t * wctr = nullptr; wp_wts_dev(wdev, &wring, &wctr);
    wt_assign_kernel<<<(a.n_as + 255) / 256, 256, 0, stream>>>(a.off, a.n_as, b, wring, wctr, (uint32_t) wdev);
    a.fill       = b.fill;
    a.fill_arena = const_cast<uint8_t *>(a.arena);
    a.fill_off0  = b.role_off[0];
    a.fill_off1  = b.role_off[1];
}

// WP_WAIT_TS_FILE: end-of-node stamp, launched after the node's last expert kernel (and its combine tail) on the same
// stream. Fixed pointer args, no allocation (HIP-graph-capture safe). wp_wts_rec has no layer field, so the record
// carries only dev | kind << 8; t_enter = t_ok = this device's wall clock.
static __global__ void wt_expert_done_kernel(wp_wts_rec * wts_ring, uint32_t * wts_ctr, uint32_t wts_dev) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const uint64_t t = wall_clock64();
    wp_wts_stamp(wts_ring, wts_ctr, wts_dev | (WP_WTS_EXPERT_DONE << 8), t, t);
}

// Null ring (WP_WAIT_TS_FILE unset) -> no launch at all.
static void wt_expert_done(hipStream_t stream) {
    int wdev = 0; (void) hipGetDevice(&wdev);
    wp_wts_rec * wring = nullptr; uint32_t * wctr = nullptr; wp_wts_dev(wdev, &wring, &wctr);
    if (wring == nullptr) {
        return;
    }
    wt_expert_done_kernel<<<1, 1, 0, stream>>>(wring, wctr, (uint32_t) wdev);
}

// ML8_MOE_HOST_STREAM=1 (default off, read once): MT=1 GEMM blocks of host-resident experts (offset outside the
// arena) load their LUT into LDS once, and the route's tile list is stably reordered host experts first, so their PCIe
// streaming starts with the launch and overlaps the resident tiles. Only block order and load source change.
bool host_stream_enabled() {
    static const bool on = [] {
        const char * v = getenv("ML8_MOE_HOST_STREAM");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Stable partition of the tile list, host-expert tiles first (gate blob offset outside the arena). One block of
// kHfThreads; chunks of the list are scanned in order, so the relative order inside each class is kept.
constexpr int kHfThreads = 256;
__global__ void host_first_kernel(const int32_t * __restrict__ te, const int32_t * __restrict__ tl,
                                  const int32_t * __restrict__ nt, const int64_t * __restrict__ off0,
                                  const uint64_t arena_bytes, int32_t * oe, int32_t * olt, int32_t * on) {
    __shared__ int s_scan[kHfThreads];
    __shared__ int s_base[2];
    const int n = *nt;
    const int t = (int) threadIdx.x;
    // Pass 0 counts host tiles (their total is the base of the resident class).
    int n_host = 0;
    for (int c0 = 0; c0 < n; c0 += kHfThreads) {
        const int i = c0 + t;
        const int f = (i < n && (uint64_t) off0[te[i]] >= arena_bytes) ? 1 : 0;
        s_scan[t] = f;
        __syncthreads();
        for (int d = 1; d < kHfThreads; d <<= 1) {
            const int v = t >= d ? s_scan[t - d] : 0;
            __syncthreads();
            s_scan[t] += v;
            __syncthreads();
        }
        n_host += s_scan[kHfThreads - 1];
        __syncthreads();
    }
    if (t == 0) {
        s_base[0] = 0;
        s_base[1] = n_host;
    }
    __syncthreads();
    for (int c0 = 0; c0 < n; c0 += kHfThreads) {
        const int i = c0 + t;
        const int f = (i < n && (uint64_t) off0[te[i]] >= arena_bytes) ? 1 : 0;
        s_scan[t] = f;
        __syncthreads();
        for (int d = 1; d < kHfThreads; d <<= 1) {
            const int v = t >= d ? s_scan[t - d] : 0;
            __syncthreads();
            s_scan[t] += v;
            __syncthreads();
        }
        const int incl_h = s_scan[t];
        const int tot_h  = s_scan[kHfThreads - 1];
        const int cnt    = (n - c0) < kHfThreads ? (n - c0) : kHfThreads;
        if (i < n) {
            const int pos = f ? s_base[0] + incl_h - 1 : s_base[1] + (t + 1 - incl_h) - 1;
            oe[pos]  = te[i];
            olt[pos] = tl[i];
        }
        __syncthreads();
        if (t == 0) {
            s_base[0] += tot_h;
            s_base[1] += cnt - tot_h;
        }
        __syncthreads();
    }
    if (t == 0) {
        *on = n;
    }
}

int64_t wt_down_off(const void * off_gate_key) {
    std::lock_guard<std::mutex> lock(wt_mu());
    const auto it = wt_map().find(off_gate_key);
    return it == wt_map().end() ? 0 : it->second.role_off[2];
}

}  // namespace

extern "C" GGML_BACKEND_API void ggml_backend_cuda_wp_wt_bind(const void * off_gate_key, int64_t * fill,
                                                               const int64_t * pool, const int32_t * vict, int32_t * ctl,
                                                               const int64_t * home, int64_t * tg, int64_t * tu,
                                                               int64_t * td, const int64_t * role_off) {
    std::lock_guard<std::mutex> lock(wt_mu());
    wt_binding & b = wt_map()[off_gate_key];
    b.fill = fill; b.pool = pool; b.vict = vict; b.ctl = ctl; b.home = home; b.tg = tg; b.tu = tu; b.td = td;
    b.role_off[0] = role_off[0]; b.role_off[1] = role_off[1]; b.role_off[2] = role_off[2];
    g_wt_bound.store(1, std::memory_order_release);
}

// Describes a tensor for the reject log. Returns "null" for a missing tensor.
static std::string tensor_desc(const ggml_tensor * t) {
    if (t == nullptr) {
        return "null";
    }
    char buf[320];
    std::snprintf(buf, sizeof(buf), "'%s' %s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu]", t->name,
                  ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
                  (long long) t->ne[3], t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
    return buf;
}

// Logs the first hit of each return site (one static flag per site), then rejects.
#define ML8_SUPPORT_REJECT(...)                                                    \
    do {                                                                           \
        static std::atomic<bool> logged_ { false };                                \
        if (!logged_.exchange(true)) {                                             \
            GGML_LOG_WARN("ml8_moe_ffn: GGML_OP_ML8_MOE_FFN rejected: " __VA_ARGS__); \
        }                                                                          \
        return false;                                                              \
    } while (0)

void ggml_cuda_ml8_wire_pack_fp8_async(const ggml_tensor * src, const float * h_a, void * dst, int kind, hipStream_t stream) {
    const int T = (int) src->ne[1];
    uint8_t * aq     = (uint8_t *) dst;
    float *   scales = (float *) ((uint8_t *) dst + (size_t) T * kNEmbd);
    const hipError_t err = ml8moe::rot_quant_x((const float *) src->data, h_a, aq, scales, nullptr, T,
                                               (ml8moe::ml8q_rot_kind) kind, stream);
    if (err != hipSuccess) {
        GGML_ABORT("ml8_wire_pack fp8: rot_quant_x failed: %s", hipGetErrorString(err));
    }
}

bool ggml_cuda_ml8_moe_ffn_supported(const ggml_tensor * op) {
    if (op->op != GGML_OP_ML8_MOE_FFN || op->type != GGML_TYPE_BF16) {
        ML8_SUPPORT_REJECT("op=%s out=%s", ggml_op_name(op->op), ggml_type_name(op->type));
    }
    const ggml_tensor * x     = op->src[0];
    const ggml_tensor * ids   = op->src[1];
    const ggml_tensor * rw    = op->src[2];
    const ggml_tensor * arena = op->src[3];
    const ggml_tensor * o_g   = op->src[4];
    const ggml_tensor * o_u   = op->src[5];
    const ggml_tensor * o_d   = op->src[6];
    const ggml_tensor * h_a_gu = op->src[7];
    const ggml_tensor * h_a_dn = op->src[8];
    if (!x || !ids || !rw || !arena || !o_g || !o_u || !o_d) {
        ML8_SUPPORT_REJECT("null src: x=%p ids=%p rw=%p arena=%p off_g=%p off_u=%p off_d=%p", (void *) x,
                           (void *) ids, (void *) rw, (void *) arena, (void *) o_g, (void *) o_u, (void *) o_d);
    }
    if (!ggml_is_contiguous(arena)) {
        ML8_SUPPORT_REJECT("arena not contiguous: %s", tensor_desc(arena).c_str());
    }
    // I8 x = pre-rotated, pre-quantised fp8 carrier from GGML_OP_ML8_WIRE_PACK (fp8 mode), checked below.
    const bool x_packed = x->type == GGML_TYPE_I8;
    if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16 && !x_packed) {
        ML8_SUPPORT_REJECT("x type: %s", tensor_desc(x).c_str());
    }
    if (ids->type != GGML_TYPE_I32 || rw->type != GGML_TYPE_F32) {
        ML8_SUPPORT_REJECT("ids/rw type: ids=%s rw=%s", tensor_desc(ids).c_str(), tensor_desc(rw).c_str());
    }
    if (o_g->type != GGML_TYPE_I64 || o_u->type != GGML_TYPE_I64 || o_d->type != GGML_TYPE_I64) {
        ML8_SUPPORT_REJECT("offset table type: g=%s u=%s d=%s", tensor_desc(o_g).c_str(),
                           tensor_desc(o_u).c_str(), tensor_desc(o_d).c_str());
    }

    const int32_t * pp = op->op_params;
    if (pp[0] != kLayoutVersion) {
        ML8_SUPPORT_REJECT("layout version pp[0]=%d want %d", (int) pp[0], (int) kLayoutVersion);
    }
    const int64_t n_embd = pp[1];
    const int64_t n_ff   = pp[2];
    const int64_t n_as   = pp[3];
    const int64_t top_k  = pp[4];
    if (n_embd != kNEmbd || n_ff != kNFF) {
        ML8_SUPPORT_REJECT("n_embd=%d n_ff=%d want %d/%d", (int) pp[1], (int) pp[2], kNEmbd, kNFF);
    }
    if (n_as < 1 || n_as > kMaxAs || top_k < 1 || top_k > kMaxTopK) {
        ML8_SUPPORT_REJECT("n_as=%d top_k=%d (limits %d/%d)", (int) pp[3], (int) pp[4], kMaxAs, kMaxTopK);
    }
    if (pp[5] != kRotAX || pp[6] != kRotBX || pp[7] != kRotAX || pp[8] != kRotBH) {
        ML8_SUPPORT_REJECT("rot a/b gu=%d/%d dn=%d/%d want %d/%d %d/%d", (int) pp[5], (int) pp[6], (int) pp[7],
                           (int) pp[8], kRotAX, kRotBX, kRotAX, kRotBH);
    }
    if (pp[13] != 0 && pp[13] != 1) {   // 1 = WP_WORKER_FUSED_DECODE (consumes the context's fused sink)
        ML8_SUPPORT_REJECT("fused-decode flag pp[13]=%d", (int) pp[13]);
    }
    if (pp[12] < 0 || pp[12] > 2) {   // act_mode: 0 auto, 1 fp8, 2 bf16
        ML8_SUPPORT_REJECT("act_mode pp[12]=%d", (int) pp[12]);
    }
    if (!rot_kind_ok(pp[10], h_a_gu) || !rot_kind_ok(pp[11], h_a_dn)) {
        ML8_SUPPORT_REJECT("rot kind gu=%d dn=%d h_a_gu=%s h_a_dn=%s", (int) pp[10], (int) pp[11],
                           tensor_desc(h_a_gu).c_str(), tensor_desc(h_a_dn).c_str());
    }
    const ggml_tensor * mask = op->src[9];   // optional expert mask, I32 [n_as]
    if (mask && (mask->type != GGML_TYPE_I32 || !ggml_is_contiguous(mask) || mask->ne[0] != n_as ||
                 mask->ne[1] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1)) {
        ML8_SUPPORT_REJECT("mask n_as=%lld: %s", (long long) n_as, tensor_desc(mask).c_str());
    }

    const int64_t T = op->ne[1];
    if (T < 1 || op->ne[0] != n_embd || op->ne[2] != 1 || op->ne[3] != 1) {
        ML8_SUPPORT_REJECT("out shape: %s n_embd=%lld", tensor_desc(op).c_str(), (long long) n_embd);
    }
    if (!dense_2d(op, n_embd, T, sizeof(uint16_t))) {
        ML8_SUPPORT_REJECT("out not dense_2d: %s", tensor_desc(op).c_str());
    }
    if (x_packed) {
        // Carrier [n + 4*(n/128), T] bytes: aq then scales. Only the fp8 activation path consumes it (no fused decode).
        const bool bf16_act = ml8_moe_pick_bf16_act(pp[12], T * top_k, n_as);
        if (bf16_act || pp[13] != 0) {
            ML8_SUPPORT_REJECT("packed x needs the fp8 path: act_mode=%d fused=%d", (int) pp[12], (int) pp[13]);
        }
        if (!dense_2d(x, n_embd + 4 * (n_embd / ml8moe::ML8Q_GROUP), T, 1)) {
            ML8_SUPPORT_REJECT("packed x not dense_2d [%lld,%lld]: %s", (long long) n_embd, (long long) T,
                               tensor_desc(x).c_str());
        }
    } else if (!dense_2d(x, n_embd, T, ggml_type_size(x->type))) {
        ML8_SUPPORT_REJECT("x not dense_2d [%lld,%lld]: %s", (long long) n_embd, (long long) T,
                           tensor_desc(x).c_str());
    }
    if (!dense_2d(ids, top_k, T, sizeof(int32_t))) {
        ML8_SUPPORT_REJECT("ids not dense_2d [%lld,%lld]: %s", (long long) top_k, (long long) T,
                           tensor_desc(ids).c_str());
    }
    if (!dense_2d(rw, top_k, T, sizeof(float))) {
        ML8_SUPPORT_REJECT("rw not dense_2d [%lld,%lld]: %s", (long long) top_k, (long long) T,
                           tensor_desc(rw).c_str());
    }
    for (const ggml_tensor * p : { o_g, o_u, o_d }) {
        if (p->ne[0] != n_as || p->ne[1] != 1 || p->ne[2] != 1 || p->ne[3] != 1 || p->nb[0] != sizeof(int64_t)) {
            ML8_SUPPORT_REJECT("offset table shape/stride (n_as=%lld): %s", (long long) n_as, tensor_desc(p).c_str());
        }
    }
    return true;
}

bool ggml_cuda_ml8_moe_fused_decode_ok(int T, int top_k, int n_as) {
    if (T < 1 || top_k < 1 || top_k > kMaxTopK || n_as < 1 || n_as > kMaxAs) {
        return false;
    }
    return (long long) T * top_k <= ml8_moe::kRouteSmallSlots && fuse_launch_enabled();
}

void ggml_cuda_ml8_moe_ffn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_ml8_moe_ffn_supported(dst) && "ml8_moe_ffn: unsupported op reached compute");

    const ggml_tensor * x      = dst->src[0];
    const ggml_tensor * ids    = dst->src[1];
    const ggml_tensor * rw     = dst->src[2];
    const ggml_tensor * arena  = dst->src[3];   // expert role-blob arena; blob(e) = arena + off[e]
    const ggml_tensor * o_g    = dst->src[4];
    const ggml_tensor * o_u    = dst->src[5];
    const ggml_tensor * o_d    = dst->src[6];
    const ggml_tensor * h_a_gu = dst->src[7];
    const ggml_tensor * h_a_dn = dst->src[8];
    const ggml_tensor * mask   = dst->src[9];   // optional I32 [n_as] expert mask (nullptr: all experts)

    const int32_t * pp = dst->op_params;
    const int     top_k  = pp[4];
    const int     n_as   = pp[3];
    const auto    kind_gu = (ml8moe::ml8q_rot_kind) pp[10];
    const auto    kind_dn = (ml8moe::ml8q_rot_kind) pp[11];
    const float   clamp   = ggml_get_op_params_f32(dst, 9);
    const int     T       = (int) dst->ne[1];
    const int     S       = T * top_k;
    const bool    bf16_act = ml8_moe_pick_bf16_act(pp[12], S, n_as);

    // WP_WORKER_FUSED_DECODE: packed x in, packed result out. One-shot sink armed on the context.
    const bool fused_decode = pp[13] == 1;
    ggml_backend_cuda_moe_fused_sink sink = {};
    if (fused_decode) {
        if (!ctx.moe_fused_armed) {
            GGML_ABORT("ml8_moe_ffn: fused-decode node without an armed sink");
        }
        sink = ctx.moe_fused_sink;
        ctx.moe_fused_armed = false;
    }

    const float * ha_gu = kind_gu == ml8moe::ML8Q_ROT_KRON ? (const float *) h_a_gu->data : nullptr;
    const float * ha_dn = kind_dn == ml8moe::ML8Q_ROT_KRON ? (const float *) h_a_dn->data : nullptr;

    hipStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    // Lookahead expert prefetch (no-op unless the key is bound). Every bound layer must run both hooks every step:
    // an ineligible node signals skip and still restores staged table entries.
    const bool pf_elig = !fused_decode && T <= 16 && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
                         x->nb[1] == kNEmbd * sizeof(float);
    ml8_pf_node_begin(o_g->data, pf_elig ? x->data : nullptr, T, pf_elig ? 1 : 0, stream);

    // Routing scratch. Sizes depend on shapes only.
    ggml_cuda_pool_alloc<int32_t> sorted(pool, (size_t) S);
    ggml_cuda_pool_alloc<int32_t> off(pool, (size_t) n_as + 1);
    ggml_cuda_pool_alloc<int32_t> inv(pool, (size_t) S);
    ggml_cuda_pool_alloc<int32_t> n_invalid(pool, 1);
    const size_t route_bytes = ml8_moe::ml8_moe_route_scratch_bytes(T, top_k, n_as);
    ggml_cuda_pool_alloc<uint8_t> route_scratch(pool, std::max<size_t>(route_bytes, 4));
    ggml_cuda_pool_alloc<uint16_t> y(pool, (size_t) S * kNEmbd);

    // Decode diet (small path only): the expert mask goes into the route count (same rule as
    // ml8_moe_mask_ids: masked slots get id -1, so inv = -1 and they are not in sorted/off), and the
    // route also writes the MT=1 GEMM tile list. Layout of tiles: [0, ub) tile_e, [ub, 2ub) tile_lt,
    // [2ub] n_tiles, with ub = ceil(S/16) + min(n_as, S), the same bound as the GEMM grid.
    const bool small = S <= ml8_moe::kRouteSmallSlots;
    const bool diet  = small && decode_diet_enabled();
    const int  ub    = diet ? (S + ml8_moe::kRouteTileRows - 1) / ml8_moe::kRouteTileRows + std::min(n_as, S) : 0;
    ggml_cuda_pool_alloc<int32_t> tiles(pool, diet ? (size_t) (2 * ub + 1) : 1);

    // Optional expert mask. Diet: passed to the route kernel. Otherwise masked-out slots get id -1
    // before routing (device-side only, ml8_moe_mask_ids). Without a mask ids_eff is the input ids.
    const int32_t * ids_eff  = (const int32_t *) ids->data;
    const int32_t * mask_eff = nullptr;
    ggml_cuda_pool_alloc<int32_t> ids_masked(pool, (mask && !diet) ? (size_t) S : 1);
    if (mask && diet) {
        mask_eff = (const int32_t *) mask->data;
    } else if (mask) {
        ML8_MOE_CHECK(ml8_moe::ml8_moe_mask_ids((const int32_t *) ids->data, (const int32_t *) mask->data,
                                                ids_masked.get(), S, n_as, stream));
        ids_eff = ids_masked.get();
    }

    int32_t * tile_e  = diet ? tiles.get() : nullptr;
    int32_t * tile_lt = diet ? tiles.get() + ub : nullptr;
    int32_t * n_tiles = diet ? tiles.get() + 2 * ub : nullptr;

    // Small path (S <= 1024): the sort runs in the x-rotation launch (block T). Otherwise, or with the
    // env switch off, it is its own launch first.
    const bool fuse = fuse_launch_enabled() && small;
    // Packed x (fp8 link codec) is already rotated and quantised: only the plain fp8 path may consume it.
    const bool x_packed = x->type == GGML_TYPE_I8;
    if (x_packed && (bf16_act || fuse || fused_decode)) {
        GGML_ABORT("ml8_moe_ffn: packed x reached a bf16, fused or small-route path");
    }
    if (fused_decode && (!fuse || !sink.packed_x || !sink.result_f32 || !sink.packed_out)) {
        GGML_ABORT("ml8_moe_ffn: fused-decode needs the small fused-route path and a complete sink");
    }
    const ml8_moe::route_small_args ra{ ids_eff, sorted.get(), off.get(), inv.get(),
                                        n_invalid.get(), S, n_as, mask_eff, tile_e, tile_lt, n_tiles };
    if (!fuse) {
        ML8_MOE_CHECK(ml8_moe::ml8_moe_route_sort(ids_eff, sorted.get(), off.get(), inv.get(),
                                                  n_invalid.get(), route_scratch.get(), route_bytes, T, top_k,
                                                  n_as, stream, mask_eff, tile_e, tile_lt, n_tiles));
    }

    ml8_moe::gemm_args a{};
    a.sorted  = sorted.get();
    a.off     = off.get();
    a.arena   = (const uint8_t *) arena->data;
    a.off0    = (const int64_t *) o_g->data;
    a.off1    = (const int64_t *) o_u->data;
    a.n_as    = n_as;
    a.top_k   = top_k;
    a.S       = S;
    a.clamp   = clamp;
    a.tile_e  = tile_e;    // null unless diet: GEMMs then search off[] (find_tile)
    a.tile_lt = tile_lt;
    a.n_tiles = n_tiles;

    // ML8_MOE_HOST_STREAM: host-first tile order (diet tile list only) and the host-block LUT path of the MT=1 kernels.
    ggml_cuda_pool_alloc<int32_t> tiles_hf(pool, (diet && host_stream_enabled()) ? (size_t) (2 * ub + 1) : 1);
    if (host_stream_enabled()) {
        a.host_arena_bytes = (uint64_t) ggml_nbytes(arena);
    }
    // Runs after the route has written the tile list (called right before gate_up in both activation paths).
    auto host_first = [&]() {
        if (!diet || !host_stream_enabled()) {
            return;
        }
        host_first_kernel<<<1, kHfThreads, 0, stream>>>(tile_e, tile_lt, n_tiles, (const int64_t *) o_g->data,
                                                         a.host_arena_bytes, tiles_hf.get(), tiles_hf.get() + ub,
                                                         tiles_hf.get() + 2 * ub);
        ML8_MOE_CHECK(hipGetLastError());
        a.tile_e  = tiles_hf.get();
        a.tile_lt = tiles_hf.get() + ub;
        a.n_tiles = tiles_hf.get() + 2 * ub;
    };

    ggml_cuda_pool_alloc<uint16_t> h(pool, (size_t) S * kNFF);
    a.out = h.get();
    a.deep = small && decode_v2_enabled();   // only the MT=1 kernels read this (decode band)

    if (bf16_act) {
        ggml_cuda_pool_alloc<uint16_t> xq(pool, (size_t) T * kNEmbd);
        ggml_cuda_pool_alloc<uint16_t> hq(pool, (size_t) S * kNFF);

        if (fused_decode) {
            ML8_MOE_CHECK(ml8moe::rot_bf16_x_route_w4((const ml8moe::wire4_x *) sink.packed_x, ha_gu, xq.get(), T,
                                                      kind_gu, ra, stream));
        } else if (fuse) {
            ML8_MOE_CHECK(rot_x_bf16_route(x, ha_gu, xq.get(), T, kind_gu, ra, stream));
        } else {
            ML8_MOE_CHECK(rot_x_bf16(x, ha_gu, xq.get(), T, kind_gu, stream));
        }
        a.aq = reinterpret_cast<const uint8_t *>(xq.get());
        a.as = nullptr;
        host_first();
        wt_arm(a, o_g->data, stream);   // WP_LOCAL_DEVTABLE_WRITETHROUGH (no-op unless bound); bf16 is MT=1
        ml8_moe::gate_up<kNEmbd, kNFF, true>(a, stream);
        ML8_MOE_CHECK(hipGetLastError());

        ML8_MOE_CHECK(ml8moe::rot_bf16_h(h.get(), ha_dn, hq.get(), nullptr, S, kind_dn, stream));
        a.aq     = reinterpret_cast<const uint8_t *>(hq.get());
        a.as     = nullptr;
        a.off0   = (const int64_t *) o_d->data;
        a.off1   = nullptr;
        a.out    = y.get();
        a.clamp  = 0.0f;
        if (a.fill != nullptr) {
            a.fill_off0 = wt_down_off(o_g->data);
        }
        ml8_moe::down<kNFF, kNEmbd, true>(a, stream);
        ML8_MOE_CHECK(hipGetLastError());
        ml8_pf_node_end(o_g->data, off.get(), stream);
    } else {
        ggml_cuda_pool_alloc<uint8_t> xq(pool, x_packed ? 1 : (size_t) T * kNEmbd);
        ggml_cuda_pool_alloc<float>   xs(pool, x_packed ? 1 : (size_t) T * (kNEmbd / ml8moe::ML8Q_GROUP));
        ggml_cuda_pool_alloc<uint8_t> hq(pool, (size_t) S * kNFF);
        ggml_cuda_pool_alloc<float>   hs(pool, (size_t) S * (kNFF / ml8moe::ML8Q_GROUP));

        if (x_packed) {
            // Already rotated and quantised on the producer GPU: no rotation here.
        } else if (fused_decode) {
            ML8_MOE_CHECK(ml8moe::rot_quant_x_route_w4((const ml8moe::wire4_x *) sink.packed_x, ha_gu, xq.get(),
                                                       xs.get(), T, kind_gu, ra, stream));
        } else if (fuse) {
            ML8_MOE_CHECK(rot_x_fp8_route(x, ha_gu, xq.get(), xs.get(), T, kind_gu, ra, stream));
        } else {
            ML8_MOE_CHECK(rot_x_fp8(x, ha_gu, xq.get(), xs.get(), T, kind_gu, stream));
        }
        // Packed carrier: aq [T][2560] bytes, then scales [T][20] f32 (ggml_cuda_ml8_wire_pack_fp8_async).
        a.aq = x_packed ? (const uint8_t *) x->data : xq.get();
        a.as = x_packed ? (const float *) ((const uint8_t *) x->data + (size_t) T * kNEmbd) : xs.get();
        if (ml8_moe::select_mt(S, n_as) == 1) {
            host_first();
            wt_arm(a, o_g->data, stream);   // WP_LOCAL_DEVTABLE_WRITETHROUGH: MT=1 kernels only
        }
        ml8_moe::gate_up_fp8_auto<kNEmbd, kNFF>(a, stream);
        ML8_MOE_CHECK(hipGetLastError());

        ML8_MOE_CHECK(ml8moe::rot_quant_h(h.get(), ha_dn, hq.get(), hs.get(), nullptr, S, kind_dn, stream));
        a.aq     = hq.get();
        a.as     = hs.get();
        a.off0   = (const int64_t *) o_d->data;
        a.off1   = nullptr;
        a.out    = y.get();
        a.clamp  = 0.0f;
        if (a.fill != nullptr) {
            a.fill_off0 = wt_down_off(o_g->data);
        }
        ml8_moe::down_fp8_auto<kNFF, kNEmbd>(a, stream);
        ML8_MOE_CHECK(hipGetLastError());
        ml8_pf_node_end(o_g->data, off.get(), stream);
    }

    if (fused_decode) {
        ML8_MOE_CHECK(ml8_moe::ml8_moe_combine_pack(y.get(), inv.get(), (const float *) rw->data, sink.result_f32,
                                                    sink.packed_out, sink.flag, sink.counter, sink.seq, T, top_k,
                                                    kNEmbd, stream));
        wt_expert_done(stream);   // WP_WAIT_TS_FILE: end of this node's expert work (fused decode tail)
        return;
    }
    ML8_MOE_CHECK(ml8_moe::ml8_moe_combine(y.get(), inv.get(), (const float *) rw->data, nullptr,
                                           (uint16_t *) dst->data, T, top_k, kNEmbd, stream));
    wt_expert_done(stream);   // WP_WAIT_TS_FILE: end of this node's expert work (standard tail)
}

#undef ML8_MOE_CHECK
