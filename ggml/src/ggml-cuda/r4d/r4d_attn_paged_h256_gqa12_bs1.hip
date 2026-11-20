// R4D attention at twelve queries per KV head, head_dim 256, turbo4_fp8_bs256 (ml8_4_kv) cache:
// Qwen3.8-Flash-Next's QSA layers (24 query heads over 2 KV heads). Geometry only -- the body is
// the vendored decode kernel template (r4d_attn_decode_h256_gqa6.hip), unchanged, as radiance's
// r4d_attn_paged_h256_gqa12.hip builds it at gqa 12.
//
// Sparse attention the radiance way (docs/QSA.md, "Per-query selection"): every query is issued as
// one row of q_len 1 with its own block table and length, so the selection IS the block table. The
// page size here is 1 cell (radiance pages at 4 = one QSA pool): the table lists cells directly, so
// no alignment of pools to pages is assumed. The cost is NB = TILE / BS = 16 table entries per tile.
//
// Not upstream R4D: ggml glue for llama.cpp's FLASH_ATTN_EXT selection mode (fattn-r4d-sel.cu).
#include "r4d.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define G12_HEAD_DIM 256
#define G12_GQA      12
#define G12_BS       1
#define G12_D_TILE   16
#define G12_D_OPT    3430971   // the gqa6 decode option set (r4d_attn_paged_h256_gqa6.hip D_OPT)

#define CHK12() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

static int g12_splits(const R4DArgs* a) {
    return a->splits > 0 ? a->splits : 1;
}

extern "C" long r4d_attn_decode_h256_gqa12_bs1_scratch_bytes(const R4DArgs* a) {
    const long rows = (long)a->num_seqs * a->q_len * a->q_heads;
    return rows * g12_splits(a) * (long)(a->head_dim * 2 + 8);   // f16 O/l + m + l (opt bit 32)
}

extern "C" int r4d_attn_decode_h256_gqa12_bs1_turbo4kv(const R4DArgs* a, hipStream_t s) {
    if (!a->v_cache || !a->k_lut || !a->v_lut || a->kv_slot_stride <= 0) return -5;
    if (a->head_dim != G12_HEAD_DIM || a->block_size != G12_BS) return -1;
    if (a->q_heads / a->kv_heads != G12_GQA) return -2;
    if (a->q_len != 1) return -4;               // one row per query: 12 rows, one wave
    const int splits = g12_splits(a);
    hipLaunchKernelGGL((r4d_attn_decode_kernel<1, G12_D_TILE, G12_HEAD_DIM, G12_GQA, G12_BS, 2, G12_D_OPT>),
                       dim3(splits, a->kv_heads, a->num_seqs), dim3(32), 0, s, *a, splits);
    CHK12();
    const int jobs = a->num_seqs * a->q_len * a->q_heads;
    hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<G12_HEAD_DIM, 4, 1>), dim3(jobs),
                       dim3(256), splits * sizeof(float), s, *a, splits, G12_D_TILE);
    CHK12();
    return 0;
}
