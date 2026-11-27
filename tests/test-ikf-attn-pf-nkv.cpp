// test-ikf-attn-pf-nkv.cpp -- IKF_TP=2 prefill attention check: the 4-kv-head shard path of ikf_attn equals the 8-head path
// on the same heads. Not a ctest test (needs the GPU); one device.
//
// Reference: ikf_attn prefill (T > 16) over n_head 24 / n_head_kv 8, ML8_4 kv_sc 2 cache (656 B rows = 4 blocks of 2 heads).
// Shards: device-0 shard = q heads 0..11 with kv heads 0..3 (blocks 0, 1 of every row: 328 B rows), device-1 shard = q heads
// 12..23 with kv heads 4..7 (blocks 2, 3). q / r / sink / gate are sliced per token to the shard's heads; rel_bias and pos are
// shared. Each shard's output must equal the reference's heads bit for bit (prints the mismatch count and max |diff|).
// Usage: test-ikf-attn-pf-nkv [--T list] [--nkv list] [--swa]   (defaults --T 512,2048 --nkv 4096,32768)

#include "../ggml/src/ggml-cuda/inkling/inkling-fast.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kHead = 24, kKvHead = 8, kHd = 128, kNRel = 16, kWindow = 1024, kExtent = 1024, kSc = 2;
using L = ikf_ml8_layout<kSc>;
static_assert(L::ROW == 4 * L::BLK, "8 kv heads = 4 blocks of 2 heads");

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

const uint8_t kLut[16] = { 0x00, 0x18, 0x20, 0x24, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D };

std::vector<uint8_t> make_cache(size_t n_rows, std::mt19937 & rng) {
    std::vector<uint8_t> c(n_rows * L::ROW);
    uint32_t * w = reinterpret_cast<uint32_t *>(c.data());
    for (size_t i = 0; i < c.size() / 4; i++) w[i] = (uint32_t) rng();
    for (size_t row = 0; row < n_rows; row++) {
        for (int b = 0; b < 4; b++) {
            uint8_t * blk = c.data() + row * L::ROW + (size_t) b * L::BLK;
            for (int s = 0; s < kSc; s++) {
                const uint16_t bits = (uint16_t) (((14u + (rng() & 1u)) << 10) | (rng() & 0x3FFu));
                memcpy(blk + 2 * s, &bits, sizeof(bits));
            }
        }
    }
    return c;
}

std::vector<int> parse_list(const char * s) {
    std::vector<int> v;
    while (*s) {
        char * end = nullptr;
        const long x = strtol(s, &end, 10);
        if (end == s || x < 1) { fprintf(stderr, "bad list '%s'\n", s); exit(1); }
        v.push_back((int) x);
        s = end;
        if (*s == ',') s++;
    }
    return v;
}

// one ikf_attn call; returns the output on the host
std::vector<float> run(int T, int nkv, int cap, bool swa, int n_head, int n_head_kv, const std::vector<float> & q,
                       const std::vector<float> & r, const std::vector<float> & sink, const std::vector<float> & gate,
                       const std::vector<float> & rel, const std::vector<uint8_t> & kc, const std::vector<uint8_t> & vc,
                       const std::vector<int32_t> & pos, hipStream_t st, bool & ok) {
    float * d_q, * d_r, * d_sink, * d_gate, * d_rel, * d_out, * d_ws;
    uint8_t * d_k, * d_v, * d_lk, * d_lv;
    int32_t * d_pos;
    const size_t out_n = (size_t) T * n_head * kHd, ws = ikf_attn_ws_bytes(T, n_head, kHd, nkv);
    CHECK(hipMalloc(&d_q, q.size() * 4)); CHECK(hipMalloc(&d_r, r.size() * 4)); CHECK(hipMalloc(&d_sink, sink.size() * 4));
    CHECK(hipMalloc(&d_gate, gate.size() * 4)); CHECK(hipMalloc(&d_rel, rel.size() * 4)); CHECK(hipMalloc(&d_out, out_n * 4));
    CHECK(hipMalloc(&d_ws, ws)); CHECK(hipMalloc(&d_k, kc.size())); CHECK(hipMalloc(&d_v, vc.size()));
    CHECK(hipMalloc(&d_lk, 16)); CHECK(hipMalloc(&d_lv, 16)); CHECK(hipMalloc(&d_pos, pos.size() * 4));
    CHECK(hipMemcpy(d_q, q.data(), q.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_r, r.data(), r.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_sink, sink.data(), sink.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_gate, gate.data(), gate.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_rel, rel.data(), rel.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_k, kc.data(), kc.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_v, vc.data(), vc.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_lk, kLut, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_lv, kLut, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_pos, pos.data(), pos.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemset(d_out, 0, out_n * 4));
    ikf_attn_args a{};
    a.q = d_q; a.r = d_r; a.sink = d_sink; a.gate = d_gate; a.rel_bias = d_rel; a.k_cache = d_k; a.v_cache = d_v;
    a.cap = cap; a.is_swa = swa ? 1 : 0; a.window = kWindow; a.extent = kExtent; a.kv_fmt = IKF_KV_ML8_4;
    a.k_lut = d_lk; a.v_lut = d_lv; a.pos = d_pos; a.out = d_out; a.n_head = n_head; a.n_head_kv = n_head_kv; a.hd = kHd;
    a.n_rel = kNRel; a.scale = 1.0f / sqrtf((float) kHd); a.ws = d_ws; a.ws_bytes = ws; a.kv_sc = kSc;
    a.ms = nullptr; a.multi = 0; a.seg_all = 0; a.prep = nullptr;
    ok = ikf_attn(&a, T, nkv, st);
    CHECK(hipStreamSynchronize(st));
    std::vector<float> out(out_n);
    CHECK(hipMemcpy(out.data(), d_out, out_n * 4, hipMemcpyDeviceToHost));
    for (void * p : { (void *) d_q, (void *) d_r, (void *) d_sink, (void *) d_gate, (void *) d_rel, (void *) d_out, (void *) d_ws,
                      (void *) d_k, (void *) d_v, (void *) d_lk, (void *) d_lv, (void *) d_pos }) CHECK(hipFree(p));
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    std::vector<int> Ts = { 512, 2048 }, nkvs = { 4096, 32768 };
    bool swa = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--T") && i + 1 < argc) Ts = parse_list(argv[++i]);
        else if (!strcmp(argv[i], "--nkv") && i + 1 < argc) nkvs = parse_list(argv[++i]);
        else if (!strcmp(argv[i], "--swa")) swa = true;
        else { fprintf(stderr, "usage: %s [--T list] [--nkv list] [--swa]\n", argv[0]); return 1; }
    }
    hipStream_t st;
    CHECK(hipStreamCreate(&st));
    int fails = 0;
    for (int T : Ts) {
        for (int nkv : nkvs) {
            if (T > nkv) continue;
            const int cap = swa ? std::min(nkv, kWindow + 2048) : nkv;
            std::mt19937 rng(777 + T + nkv);
            std::uniform_real_distribution<float> u(-1.f, 1.f), ub(-0.1f, 0.1f);
            std::vector<float> q((size_t) T * kHead * kHd), r((size_t) T * kHead * kNRel), sink((size_t) T * kHead),
                gate((size_t) T * kHead * kHd), rel((size_t) kExtent * kNRel);
            for (auto & x : q) x = u(rng);
            for (auto & x : r) x = u(rng);
            for (auto & x : sink) x = u(rng);
            for (auto & x : gate) x = u(rng);
            for (auto & x : rel) x = ub(rng);
            const std::vector<uint8_t> kc = make_cache((size_t) cap, rng), vc = make_cache((size_t) cap, rng);
            std::vector<int32_t> pos(T);
            for (int t = 0; t < T; t++) pos[t] = nkv - T + t;
            bool ok_ref = false;
            const std::vector<float> ref = run(T, nkv, cap, swa, kHead, kKvHead, q, r, sink, gate, rel, kc, vc, pos, st, ok_ref);
            for (int sh = 0; sh < 2; sh++) {   // shard sh: q heads [12 sh, 12 sh + 12), kv heads [4 sh, 4 sh + 4)
                const int nh = kHead / 2, nkh = kKvHead / 2, h0 = sh * nh;
                std::vector<float> qs((size_t) T * nh * kHd), rs((size_t) T * nh * kNRel), ss((size_t) T * nh), gs((size_t) T * nh * kHd);
                for (int t = 0; t < T; t++) {
                    memcpy(&qs[(size_t) t * nh * kHd], &q[((size_t) t * kHead + h0) * kHd], (size_t) nh * kHd * 4);
                    memcpy(&rs[(size_t) t * nh * kNRel], &r[((size_t) t * kHead + h0) * kNRel], (size_t) nh * kNRel * 4);
                    memcpy(&ss[(size_t) t * nh], &sink[(size_t) t * kHead + h0], (size_t) nh * 4);
                    memcpy(&gs[(size_t) t * nh * kHd], &gate[((size_t) t * kHead + h0) * kHd], (size_t) nh * kHd * 4);
                }
                const size_t srow = 2 * (size_t) L::BLK;
                std::vector<uint8_t> ks((size_t) cap * srow), vs((size_t) cap * srow);
                for (int p = 0; p < cap; p++) {
                    memcpy(&ks[(size_t) p * srow], &kc[(size_t) p * L::ROW + (size_t) sh * srow], srow);
                    memcpy(&vs[(size_t) p * srow], &vc[(size_t) p * L::ROW + (size_t) sh * srow], srow);
                }
                bool ok_sh = false;
                const std::vector<float> out = run(T, nkv, cap, swa, nh, nkh, qs, rs, ss, gs, rel, ks, vs, pos, st, ok_sh);
                size_t mism = 0;
                double maxd = 0.0;
                for (int t = 0; t < T; t++) {
                    for (int i = 0; i < nh * kHd; i++) {
                        const float a = out[(size_t) t * nh * kHd + i], b = ref[((size_t) t * kHead + h0) * kHd + i];
                        uint32_t ia, ib;
                        memcpy(&ia, &a, 4); memcpy(&ib, &b, 4);
                        if (ia != ib) { mism++; maxd = std::max(maxd, (double) fabsf(a - b)); }
                    }
                }
                printf("T=%d nkv=%d cap=%d swa=%d shard %d: ref %s, shard %s, mismatches %zu / %zu, max |diff| %.3g -> %s\n", T, nkv,
                       cap, swa ? 1 : 0, sh, ok_ref ? "ok" : "FAILED", ok_sh ? "ok" : "FAILED", mism, (size_t) T * nh * kHd, maxd,
                       (ok_ref && ok_sh && mism == 0) ? "PASS" : "FAIL");
                if (!(ok_ref && ok_sh && mism == 0)) fails++;
            }
        }
    }
    printf(fails ? "RESULT FAIL (%d)\n" : "RESULT PASS\n", fails);
    return fails ? 1 : 0;
}
