/*
 * r4d_moe_ml8.h: C ABI for the ml8_4 ("form 5") routed-MoE GEMM, ported from radiance's libr4d.
 *
 * Provenance
 *   Source repo:  https://codeberg.org/StillDeadcode/radiance
 *   Commit:       b4c04b6
 *   License:      Apache-2.0 (LICENSE and NOTICE in this directory)
 *   Copied, unmodified except as noted below, from libr4d/ (and abi/ for the rad_* headers):
 *     r4d_moe.hip  (modified: form 5 added, see below)
 *     r4d.h, r4d_common.h, r4d_fp8_wmma.h, r4d_fp8_frag.h, r4d_plugin.h, r4d_emit.h,
 *     r4d_chain.h, r4d_gemm_args.h, r4d_moe_sort.h, r4d_moe_gather.h, r4d_args.h
 *     rad_abi.h, rad_plugin.h, rad_types.h, rad_encoding.h
 *   Local changes: r4d_moe.hip only. Form 5 (W4 == 5, dtype string "ml8_4") is form 2 (w4nl64a8h)
 *   with two changes: a code table per (expert, 64 of K) read from the class's `t` plane, and a
 *   bf16 scale plane per (row, 64 of K) with no kW4G64Scale. Every other form is unchanged.
 *   ml8_4_w4_repack.h is local to this directory and is not from radiance.
 *
 * Entry point
 *   r4d_rad_moe_gemm_w4a8 (and r4d_rad_moe_gemm_w4a8_mod4 for four classes) with
 *   a->dtype == "ml8_4" launches form 5. The other dtype strings are unchanged.
 *
 * Operands (RadArgs index; "class" operands are the even and odd expert classes, two-class form)
 *   0  Aq        E4M3 activations
 *   1  As        f32 activation scales
 *   2  W even    codes, [N][K/2] nibbles per expert (stacked plane or pointer table)
 *   3  Ws even   bf16 scales, [N][K/64] per expert
 *   4  sorted    i32 sorted token map
 *   5  off       i32 expert offsets
 *   6  W odd     as operand 2, odd experts
 *   7  Ws odd    as operand 3, odd experts
 *   8  Y         bf16 output
 *   9  T even    ml8 E4M3 tables, [K/64][16] bytes per expert (even experts). Required for ml8_4.
 *   10 T odd     as operand 9, odd experts. Required for ml8_4.
 *   Four-class form (r4d_rad_moe_gemm_w4a8_mod4): W/Ws at 2/3, 6/7, 8/9, 10/11; Y at 12;
 *   tables T0..T3 at 13..16.
 *
 * The table operands are plain E4M3 tensors of shape [experts][K/64][16] with stride[2] == 1,
 * resolved the same way as the weight operands (a zero stride[0] marks a pointer table, otherwise
 * a stacked plane). The launch reads them only for dtype "ml8_4"; the shared code table `tab` is
 * unused by form 5.
 *
 * Constraints (checked at launch): K % 128 == 0, scale and table pitches follow K/64, table
 * entries 16-byte aligned.
 */
#ifndef R4D_MOE_ML8_H
#define R4D_MOE_ML8_H

#include "r4d_args.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Two-class ml8_4 (and the other four-bit dtypes): see the operand list above. Returns RAD_OK or
 * the R4D_NO code. */
int r4d_rad_moe_gemm_w4a8(const RadArgs* a, RadStream stream);

/* Four-class variant of the same dispatch. */
int r4d_rad_moe_gemm_w4a8_mod4(const RadArgs* a, RadStream stream);

#ifdef __cplusplus
}
#endif

#endif  /* R4D_MOE_ML8_H */
