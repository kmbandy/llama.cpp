// ik-runner.cu -- the Inkling-2 persistent decode runner: dispatch of the Inkling bodies (ik-*-body.cuh) and the rfp
// library bodies (rdna4-fast/rfp-*-body.cuh) by op id, the runner kernel instantiation and ikf_prog_launch.
// Programs are recorded by the engine (llama-inkling-fast.cpp, IKF_RUNNER=1) through the RFP_LAUNCH-style recording
// branches of the launch sites (rdna4-fast/rfp-prog.h). Every body's __device__ scratch is this TU's copy, so all
// phases of a program run here.

#include "ik-small-body.cuh"
#include "ik-attn-body.cuh"
#include "ik-gemv-body.cuh"
#include "ik-moe-body.cuh"
#include "ik-misc-body.cuh"
#include "../rdna4-fast/rfp-gemv-body.cuh"
#include "../rdna4-fast/rfp-moe-body.cuh"
#include "../rdna4-fast/rfp-runner.cuh"
#include "../rdna4-fast/rfp-prog.h"
#include "../rdna4-fast/rfp-ops.h"
#include "ik-ops.h"

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <map>
#include <thread>
#include <vector>

namespace {

template <typename L> __device__ __forceinline__ L & lds_as(char * p) { return *reinterpret_cast<L *>(p); }
template <typename A> __device__ __forceinline__ const A & arg_as(const void * p) { return *static_cast<const A *>(p); }

template <int TT>
__device__ __forceinline__ void gemv1(const void * args, const rfp_vb & vb, char * lds) {
    ikf_gemv_multi_body<TT>(arg_as<IkfGemvArgs>(args), vb, lds_as<ikf_gemv_multi_lds>(lds));
}

// One function per op. Default (IKF_RUNNER_INLINE=0): noinline, so each body keeps its own register allocation and
// barrier structure (an inlined all-ops switch compiled to 256 VGPRs + spills and deadlocked at its barriers).
// IKF_RUNNER_INLINE=1: always_inline (the body's registers count in the dispatch's kernel; used with per-class
// dispatches that hold only their own ops). The virtual block is passed by value (a const reference forced it to
// scratch at every call).
#ifndef IKF_RUNNER_INLINE
#define IKF_RUNNER_INLINE 0
#endif
#if IKF_RUNNER_INLINE
#define IKF_THK __device__ __attribute__((always_inline))
#else
#define IKF_THK __device__ __attribute__((noinline))
#endif
IKF_THK void thk_0(const void * args, rfp_vb vb, char * lds) {
    rw_prep_body(arg_as<rw_prep_args>(args), vb, lds_as<rw_prep_lds>(lds));
}
IKF_THK void thk_1(const void * args, rfp_vb vb, char * lds) {
    rw_gu_body<RFP_E_NVFP4R>(arg_as<rfp_moe_desc>(args), vb, lds_as<rw_gu_lds>(lds));
}
IKF_THK void thk_2(const void * args, rfp_vb vb, char * lds) {
    rw_gu_body<RFP_E_ML8FP8>(arg_as<rfp_moe_desc>(args), vb, lds_as<rw_gu_lds>(lds));
}
IKF_THK void thk_3(const void * args, rfp_vb vb, char * lds) {
    rw_dn_body<RFP_E_NVFP4R>(arg_as<rfp_moe_desc>(args), vb, lds_as<rw_dn_lds>(lds));
}
IKF_THK void thk_4(const void * args, rfp_vb vb, char * lds) {
    rw_dn_body<RFP_E_ML8FP8>(arg_as<rfp_moe_desc>(args), vb, lds_as<rw_dn_lds>(lds));
}
IKF_THK void thk_5(const void * args, rfp_vb vb, char * lds) {
    rw_combine_body(arg_as<rw_combine_args>(args), vb, lds_as<rw_combine_lds>(lds));
}
IKF_THK void thk_6(const void * args, rfp_vb vb, char * lds) {
    ikf_mix_body(arg_as<ikf_mix_in>(args), vb, lds_as<ikf_mix_lds>(lds));
}
IKF_THK void thk_7(const void * args, rfp_vb vb, char * lds) {
    ikf_mixp_body(arg_as<ikf_mix_in>(args), vb, lds_as<ikf_mixp_lds>(lds));
}
IKF_THK void thk_8(const void * args, rfp_vb vb, char * lds) {
    ikf_mixo_body(arg_as<ikf_mix_in>(args), vb, lds_as<ikf_mixo_lds>(lds));
}
IKF_THK void thk_9(const void * args, rfp_vb vb, char * lds) {
    ikf_post_mix_a_body(arg_as<ikf_pm_p>(args), vb, lds_as<ikf_post_mix_a_lds>(lds));
}
IKF_THK void thk_10(const void * args, rfp_vb vb, char * lds) {
    ikf_post_mix_b_body(arg_as<ikf_pm_p>(args), vb, lds_as<ikf_post_mix_b_lds>(lds));
}
IKF_THK void thk_11(const void * args, rfp_vb vb, char * lds) {
    ikf_loop_msg_body(arg_as<ikf_msg_p>(args), vb, lds_as<ikf_loop_msg_lds>(lds));
}
IKF_THK void thk_12(const void * args, rfp_vb vb, char * lds) {
    ikf_ctrl_pair_body(arg_as<ikf_ctrl_pair_args>(args), vb, lds_as<ikf_ctrl_pair_lds>(lds));
}
IKF_THK void thk_13(const void * args, rfp_vb vb, char * lds) {
    ikf_ctrl_blend_body(arg_as<ikf_ctrl_blend_args>(args), vb, lds_as<ikf_ctrl_blend_lds>(lds));
}
IKF_THK void thk_14(const void * args, rfp_vb vb, char * lds) {
    ikf_ctrl_blend3_body(arg_as<ikf_ctrl_blend3_args>(args), vb, lds_as<ikf_ctrl_blend3_lds>(lds));
}
IKF_THK void thk_15(const void * args, rfp_vb vb, char * lds) {
    ikf_ctrl_blend_pf_body<1>(arg_as<ikf_ctrl_blend_pf_args>(args), vb, lds_as<ikf_ctrl_blend_pf_lds>(lds));
}
IKF_THK void thk_16(const void * args, rfp_vb vb, char * lds) {
    ikf_ctrl_blend_pf_body<2>(arg_as<ikf_ctrl_blend_pf_args>(args), vb, lds_as<ikf_ctrl_blend_pf_lds>(lds));
}
IKF_THK void thk_17(const void * args, rfp_vb vb, char * lds) {
    ikf_ctrl_blend_pf_body<3>(arg_as<ikf_ctrl_blend_pf_args>(args), vb, lds_as<ikf_ctrl_blend_pf_lds>(lds));
}
IKF_THK void thk_18(const void * args, rfp_vb vb, char * lds) {
    ikf_ctrl_blend_pf_body<4>(arg_as<ikf_ctrl_blend_pf_args>(args), vb, lds_as<ikf_ctrl_blend_pf_lds>(lds));
}
IKF_THK void thk_19(const void * args, rfp_vb vb, char * lds) {
    ikf_attn_prep_body(arg_as<ikf_attn_prep_args>(args), vb, lds_as<ikf_attn_prep_lds>(lds));
}
IKF_THK void thk_20(const void * args, rfp_vb vb, char * lds) {
    ikf_kv_quant_body<1>(arg_as<ikf_kv_quant_args>(args), vb, lds_as<ikf_kv_quant_lds<1>>(lds));
}
IKF_THK void thk_21(const void * args, rfp_vb vb, char * lds) {
    ikf_kv_quant_body<2>(arg_as<ikf_kv_quant_args>(args), vb, lds_as<ikf_kv_quant_lds<2>>(lds));
}
IKF_THK void thk_22(const void * args, rfp_vb vb, char * lds) {
    ikf_post_conv_body(arg_as<ikf_pc_p>(args), vb, lds_as<ikf_post_conv_lds>(lds));
}
IKF_THK void thk_23(const void * args, rfp_vb vb, char * lds) {
    ikf_router_body(arg_as<ikf_router_args>(args), vb, lds_as<ikf_router_lds>(lds));
}
IKF_THK void thk_24(const void * args, rfp_vb vb, char * lds) {
    ikf_route_body(arg_as<ikf_route_args>(args), vb, lds_as<ikf_route_lds>(lds));
}
IKF_THK void thk_25(const void * args, rfp_vb vb, char * lds) {
    ikf_softcap_body(arg_as<ikf_softcap_args>(args), vb, lds_as<ikf_softcap_lds>(lds));
}
IKF_THK void thk_26(const void * args, rfp_vb vb, char * lds) {
    ikf_embed_norm_body(arg_as<ikf_embed_norm_args>(args), vb, lds_as<ikf_embed_norm_lds>(lds));
}
IKF_THK void thk_27(const void * args, rfp_vb vb, char * lds) {
    ikf_rmsnorm_body(arg_as<ikf_rmsnorm_args>(args), vb, lds_as<ikf_rmsnorm_lds>(lds));
}
IKF_THK void thk_28(const void * args, rfp_vb vb, char * lds) {
    ikf_gather_rows_body(arg_as<ikf_gather_rows_args>(args), vb, lds_as<ikf_gather_rows_lds>(lds));
}
IKF_THK void thk_29(const void * args, rfp_vb vb, char * lds) {
    ikf_moe_gu_body<IKF_E_NVFP4R, IK_D, IK_F>(arg_as<ikf_moe_gu_args>(args), vb, lds_as<ikf_moe_gu_lds>(lds));
}
IKF_THK void thk_30(const void * args, rfp_vb vb, char * lds) {
    ikf_moe_gu_body<IKF_E_ML8FP8, IK_D, IK_F>(arg_as<ikf_moe_gu_args>(args), vb, lds_as<ikf_moe_gu_lds>(lds));
}
IKF_THK void thk_31(const void * args, rfp_vb vb, char * lds) {
    ikf_moe_dn_body<IKF_E_NVFP4R, IK_D, IK_F>(arg_as<ikf_moe_dn_args>(args), vb, lds_as<ikf_moe_dn_lds<IK_F>>(lds));
}
IKF_THK void thk_32(const void * args, rfp_vb vb, char * lds) {
    ikf_moe_dn_body<IKF_E_ML8FP8, IK_D, IK_F>(arg_as<ikf_moe_dn_args>(args), vb, lds_as<ikf_moe_dn_lds<IK_F>>(lds));
}
IKF_THK void thk_33(const void * args, rfp_vb vb, char * lds) {
    ikf_attn_dec_ml8_body<1, 1>(arg_as<ikf_attn_dec_ml8_args>(args), vb, lds_as<ikf_attn_dec_ml8_lds<1, 1>>(lds));
}
IKF_THK void thk_34(const void * args, rfp_vb vb, char * lds) {
    ikf_attn_dec_ml8_body<1, 2>(arg_as<ikf_attn_dec_ml8_args>(args), vb, lds_as<ikf_attn_dec_ml8_lds<1, 2>>(lds));
}
IKF_THK void thk_35(const void * args, rfp_vb vb, char * lds) {
    ikf_attn_dec_wmma_body<1, 1>(arg_as<ikf_attn_dec_wmma_args>(args), vb, lds_as<ikf_attn_dec_wmma_lds<1>>(lds));
}
IKF_THK void thk_36(const void * args, rfp_vb vb, char * lds) {
    ikf_attn_dec_wmma_body<1, 2>(arg_as<ikf_attn_dec_wmma_args>(args), vb, lds_as<ikf_attn_dec_wmma_lds<2>>(lds));
}
IKF_THK void thk_37(const void * args, rfp_vb vb, char * lds) {
    ikf_attn_combine_body256(arg_as<ikf_attn_combine_args>(args), vb, lds_as<ikf_attn_combine_lds>(lds));
}
IKF_THK void thk_38(const void * args, rfp_vb vb, char * lds) {
    gemv1<1>(args, vb, lds);
}
IKF_THK void thk_39(const void * args, rfp_vb vb, char * lds) {
    gemv1<2>(args, vb, lds);
}
IKF_THK void thk_40(const void * args, rfp_vb vb, char * lds) {
    gemv1<3>(args, vb, lds);
}
IKF_THK void thk_41(const void * args, rfp_vb vb, char * lds) {
    gemv1<4>(args, vb, lds);
}
IKF_THK void thk_42(const void * args, rfp_vb vb, char * lds) {
    gemv1<5>(args, vb, lds);
}
IKF_THK void thk_43(const void * args, rfp_vb vb, char * lds) {
    gemv1<6>(args, vb, lds);
}
IKF_THK void thk_44(const void * args, rfp_vb vb, char * lds) {
    gemv1<7>(args, vb, lds);
}
IKF_THK void thk_45(const void * args, rfp_vb vb, char * lds) {
    gemv1<8>(args, vb, lds);
}
IKF_THK void thk_46(const void * args, rfp_vb vb, char * lds) {
    gemv1<9>(args, vb, lds);
}
IKF_THK void thk_47(const void * args, rfp_vb vb, char * lds) {
    gemv1<10>(args, vb, lds);
}
IKF_THK void thk_48(const void * args, rfp_vb vb, char * lds) {
    gemv1<11>(args, vb, lds);
}
IKF_THK void thk_49(const void * args, rfp_vb vb, char * lds) {
    gemv1<12>(args, vb, lds);
}
IKF_THK void thk_50(const void * args, rfp_vb vb, char * lds) {
    gemv1<13>(args, vb, lds);
}
IKF_THK void thk_51(const void * args, rfp_vb vb, char * lds) {
    gemv1<14>(args, vb, lds);
}
IKF_THK void thk_52(const void * args, rfp_vb vb, char * lds) {
    gemv1<15>(args, vb, lds);
}
IKF_THK void thk_53(const void * args, rfp_vb vb, char * lds) {
    gemv1<16>(args, vb, lds);
}

IKF_THK void thk_gemv_wmma(const void * args, rfp_vb vb, char * lds) {
    const rfp_gemv_wmma_args & a = arg_as<rfp_gemv_wmma_args>(args);
    rfp_gemv_wmma_body(a.a, a.T, vb, lds_as<rfp_gemv_wmma_lds>(lds));
}

struct InklingDispatch {
    __device__ void operator()(int op, const void * args, const rfp_vb & vb, char * lds) const {
        switch (op) {
            case RFP_OP_GEMV_WMMA: thk_gemv_wmma(args, vb, lds); break;
            case RFP_OP_MOE_PREP: thk_0(args, vb, lds); break;
            case RFP_OP_MOE_GU_NV: thk_1(args, vb, lds); break;
            case RFP_OP_MOE_GU_ML8: thk_2(args, vb, lds); break;
            case RFP_OP_MOE_DN_NV: thk_3(args, vb, lds); break;
            case RFP_OP_MOE_DN_ML8: thk_4(args, vb, lds); break;
            case RFP_OP_MOE_COMBINE: thk_5(args, vb, lds); break;
            case IK_OP_MIX: thk_6(args, vb, lds); break;
            case IK_OP_MIXP: thk_7(args, vb, lds); break;
            case IK_OP_MIXO: thk_8(args, vb, lds); break;
            case IK_OP_POST_MIX_A: thk_9(args, vb, lds); break;
            case IK_OP_POST_MIX_B: thk_10(args, vb, lds); break;
            case IK_OP_LOOP_MSG: thk_11(args, vb, lds); break;
            case IK_OP_CTRL_PAIR: thk_12(args, vb, lds); break;
            case IK_OP_CTRL_BLEND: thk_13(args, vb, lds); break;
            case IK_OP_CTRL_BLEND3: thk_14(args, vb, lds); break;
            case IK_OP_CTRL_BLEND_PF1: thk_15(args, vb, lds); break;
            case IK_OP_CTRL_BLEND_PF2: thk_16(args, vb, lds); break;
            case IK_OP_CTRL_BLEND_PF3: thk_17(args, vb, lds); break;
            case IK_OP_CTRL_BLEND_PF4: thk_18(args, vb, lds); break;
            case IK_OP_ATTN_PREP: thk_19(args, vb, lds); break;
            case IK_OP_KV_QUANT1: thk_20(args, vb, lds); break;
            case IK_OP_KV_QUANT2: thk_21(args, vb, lds); break;
            case IK_OP_POST_CONV: thk_22(args, vb, lds); break;
            case IK_OP_ROUTER: thk_23(args, vb, lds); break;
            case IK_OP_ROUTE: thk_24(args, vb, lds); break;
            case IK_OP_SOFTCAP: thk_25(args, vb, lds); break;
            case IK_OP_EMBED_NORM: thk_26(args, vb, lds); break;
            case IK_OP_RMSNORM: thk_27(args, vb, lds); break;
            case IK_OP_GATHER: thk_28(args, vb, lds); break;
            case IK_OP_MOE_GU_NV: thk_29(args, vb, lds); break;
            case IK_OP_MOE_GU_ML8: thk_30(args, vb, lds); break;
            case IK_OP_MOE_DN_NV: thk_31(args, vb, lds); break;
            case IK_OP_MOE_DN_ML8: thk_32(args, vb, lds); break;
            case IK_OP_ATTN_ML8_SC1: thk_33(args, vb, lds); break;
            case IK_OP_ATTN_ML8_SC2: thk_34(args, vb, lds); break;
            case IK_OP_ATTN_WMMA1_SC1: thk_35(args, vb, lds); break;
            case IK_OP_ATTN_WMMA1_SC2: thk_36(args, vb, lds); break;
            case IK_OP_ATTN_COMBINE: thk_37(args, vb, lds); break;
            case IK_OP_GEMV1 + 0: thk_38(args, vb, lds); break;
            case IK_OP_GEMV1 + 1: thk_39(args, vb, lds); break;
            case IK_OP_GEMV1 + 2: thk_40(args, vb, lds); break;
            case IK_OP_GEMV1 + 3: thk_41(args, vb, lds); break;
            case IK_OP_GEMV1 + 4: thk_42(args, vb, lds); break;
            case IK_OP_GEMV1 + 5: thk_43(args, vb, lds); break;
            case IK_OP_GEMV1 + 6: thk_44(args, vb, lds); break;
            case IK_OP_GEMV1 + 7: thk_45(args, vb, lds); break;
            case IK_OP_GEMV1 + 8: thk_46(args, vb, lds); break;
            case IK_OP_GEMV1 + 9: thk_47(args, vb, lds); break;
            case IK_OP_GEMV1 + 10: thk_48(args, vb, lds); break;
            case IK_OP_GEMV1 + 11: thk_49(args, vb, lds); break;
            case IK_OP_GEMV1 + 12: thk_50(args, vb, lds); break;
            case IK_OP_GEMV1 + 13: thk_51(args, vb, lds); break;
            case IK_OP_GEMV1 + 14: thk_52(args, vb, lds); break;
            case IK_OP_GEMV1 + 15: thk_53(args, vb, lds); break;
            default: break;
        }
    }
};


// ---- light dispatch (IKF_RUNNER=2): the light ops only, bodies always inlined ------------------------------------------
// The segmented runner (ikf_light_launch) runs the consecutive light phases between two heavy ops (GEMV, MoE, attention)
// in one kernel. Its registers are the maximum over these bodies only, so the grid can hold many more waves per SIMD
// than the all-ops runner (256 VGPR). Each thunk is the body of the matching thk_N above, always_inline.
#define IKF_LT(NAME, CALL) \
    __device__ __attribute__((always_inline)) void lt_##NAME(const void * args, rfp_vb vb, char * lds) { CALL; }
IKF_LT(mix,       ikf_mix_body(arg_as<ikf_mix_in>(args), vb, lds_as<ikf_mix_lds>(lds)))
IKF_LT(mixp,      ikf_mixp_body(arg_as<ikf_mix_in>(args), vb, lds_as<ikf_mixp_lds>(lds)))
IKF_LT(mixo,      ikf_mixo_body(arg_as<ikf_mix_in>(args), vb, lds_as<ikf_mixo_lds>(lds)))
IKF_LT(pma,       ikf_post_mix_a_body(arg_as<ikf_pm_p>(args), vb, lds_as<ikf_post_mix_a_lds>(lds)))
IKF_LT(pmb,       ikf_post_mix_b_body(arg_as<ikf_pm_p>(args), vb, lds_as<ikf_post_mix_b_lds>(lds)))
IKF_LT(loop_msg,  ikf_loop_msg_body(arg_as<ikf_msg_p>(args), vb, lds_as<ikf_loop_msg_lds>(lds)))
IKF_LT(ctrl_pair, ikf_ctrl_pair_body(arg_as<ikf_ctrl_pair_args>(args), vb, lds_as<ikf_ctrl_pair_lds>(lds)))
IKF_LT(ctrl_bl,   ikf_ctrl_blend_body(arg_as<ikf_ctrl_blend_args>(args), vb, lds_as<ikf_ctrl_blend_lds>(lds)))
IKF_LT(ctrl_bl3,  ikf_ctrl_blend3_body(arg_as<ikf_ctrl_blend3_args>(args), vb, lds_as<ikf_ctrl_blend3_lds>(lds)))
IKF_LT(ctrl_pf1,  ikf_ctrl_blend_pf_body<1>(arg_as<ikf_ctrl_blend_pf_args>(args), vb, lds_as<ikf_ctrl_blend_pf_lds>(lds)))
IKF_LT(ctrl_pf2,  ikf_ctrl_blend_pf_body<2>(arg_as<ikf_ctrl_blend_pf_args>(args), vb, lds_as<ikf_ctrl_blend_pf_lds>(lds)))
IKF_LT(ctrl_pf3,  ikf_ctrl_blend_pf_body<3>(arg_as<ikf_ctrl_blend_pf_args>(args), vb, lds_as<ikf_ctrl_blend_pf_lds>(lds)))
IKF_LT(ctrl_pf4,  ikf_ctrl_blend_pf_body<4>(arg_as<ikf_ctrl_blend_pf_args>(args), vb, lds_as<ikf_ctrl_blend_pf_lds>(lds)))
IKF_LT(attn_prep, ikf_attn_prep_body(arg_as<ikf_attn_prep_args>(args), vb, lds_as<ikf_attn_prep_lds>(lds)))
IKF_LT(kv_q1,     ikf_kv_quant_body<1>(arg_as<ikf_kv_quant_args>(args), vb, lds_as<ikf_kv_quant_lds<1>>(lds)))
IKF_LT(kv_q2,     ikf_kv_quant_body<2>(arg_as<ikf_kv_quant_args>(args), vb, lds_as<ikf_kv_quant_lds<2>>(lds)))
IKF_LT(post_conv, ikf_post_conv_body(arg_as<ikf_pc_p>(args), vb, lds_as<ikf_post_conv_lds>(lds)))
IKF_LT(router,    ikf_router_body(arg_as<ikf_router_args>(args), vb, lds_as<ikf_router_lds>(lds)))
IKF_LT(route,     ikf_route_body(arg_as<ikf_route_args>(args), vb, lds_as<ikf_route_lds>(lds)))
IKF_LT(softcap,   ikf_softcap_body(arg_as<ikf_softcap_args>(args), vb, lds_as<ikf_softcap_lds>(lds)))
IKF_LT(embed,     ikf_embed_norm_body(arg_as<ikf_embed_norm_args>(args), vb, lds_as<ikf_embed_norm_lds>(lds)))
IKF_LT(rmsnorm,   ikf_rmsnorm_body(arg_as<ikf_rmsnorm_args>(args), vb, lds_as<ikf_rmsnorm_lds>(lds)))
IKF_LT(gather,    ikf_gather_rows_body(arg_as<ikf_gather_rows_args>(args), vb, lds_as<ikf_gather_rows_lds>(lds)))
#undef IKF_LT

struct LightDispatch {
    __device__ void operator()(int op, const void * args, const rfp_vb & vb, char * lds) const {
        switch (op) {
            case IK_OP_MIX: lt_mix(args, vb, lds); break;
            case IK_OP_MIXP: lt_mixp(args, vb, lds); break;
            case IK_OP_MIXO: lt_mixo(args, vb, lds); break;
            case IK_OP_POST_MIX_A: lt_pma(args, vb, lds); break;
            case IK_OP_POST_MIX_B: lt_pmb(args, vb, lds); break;
            case IK_OP_LOOP_MSG: lt_loop_msg(args, vb, lds); break;
            case IK_OP_CTRL_PAIR: lt_ctrl_pair(args, vb, lds); break;
            case IK_OP_CTRL_BLEND: lt_ctrl_bl(args, vb, lds); break;
            case IK_OP_CTRL_BLEND3: lt_ctrl_bl3(args, vb, lds); break;
            case IK_OP_CTRL_BLEND_PF1: lt_ctrl_pf1(args, vb, lds); break;
            case IK_OP_CTRL_BLEND_PF2: lt_ctrl_pf2(args, vb, lds); break;
            case IK_OP_CTRL_BLEND_PF3: lt_ctrl_pf3(args, vb, lds); break;
            case IK_OP_CTRL_BLEND_PF4: lt_ctrl_pf4(args, vb, lds); break;
            case IK_OP_ATTN_PREP: lt_attn_prep(args, vb, lds); break;
            case IK_OP_KV_QUANT1: lt_kv_q1(args, vb, lds); break;
            case IK_OP_KV_QUANT2: lt_kv_q2(args, vb, lds); break;
            case IK_OP_POST_CONV: lt_post_conv(args, vb, lds); break;
            case IK_OP_ROUTER: lt_router(args, vb, lds); break;
            case IK_OP_ROUTE: lt_route(args, vb, lds); break;
            case IK_OP_SOFTCAP: lt_softcap(args, vb, lds); break;
            case IK_OP_EMBED_NORM: lt_embed(args, vb, lds); break;
            case IK_OP_RMSNORM: lt_rmsnorm(args, vb, lds); break;
            case IK_OP_GATHER: lt_gather(args, vb, lds); break;
            default: break;
        }
    }
};

} // namespace

template __global__ void rfp_runner_k<InklingDispatch>(const rfp_phase *, int, unsigned int);

// Abort watch of the production path (non-blocking, see rfp_abort_watch).
// one abort watch per device: its pinned word and the pending copy belong to the stream of a launch on that device
static rfp_abort_watch g_ik_abort_tab[RFP_DEV_SLOTS];
static rfp_abort_watch * ik_abort_watch() {
    const int dv = rfp_dev_slot();
    return dv < 0 ? nullptr : &g_ik_abort_tab[dv];
}

// One runner launch with nb blocks: cooperative (the runtime guarantees co-residency or returns
// hipErrorCooperativeLaunchTooLarge without running anything) or the plain launch when cooperative launch is unsupported.
static hipError_t ik_launch_runner(const rfp_phase * phases, int nph, int nb, size_t lds, hipStream_t st, bool coop) {
    if (coop) return rfp_runner_launch_coop<InklingDispatch>(phases, nph, (unsigned int) nb, lds, st);
    hipLaunchKernelGGL(rfp_runner_k<InklingDispatch>, dim3(nb), dim3(RFP_NT), lds, st, phases, nph, (unsigned int) nb);
    return hipGetLastError();
}

// ---- per-phase profiler (IKF_RUNNER_PROF=1; device side: rfp_g_prof in rfp-runner.cuh) -------------------------------
// Each profiled launch syncs the stream and reads the per-phase records back. Per op id: work = max-over-blocks work end
// minus min-over-blocks start; barrier = block 0 after the barrier minus the max work end (phases with barrier_after).
// Totals are printed at process exit. Debug only: the profiled path is synchronous.
namespace {
struct ik_prof_op { long long n = 0; double work = 0, bar = 0; };   // wall_clock64 ticks
struct ik_prof_state {
    bool on = getenv("IKF_RUNNER_PROF") != nullptr;
    bool registered = false;
    double ticks_per_us = 100.0;
    std::map<int, ik_prof_op> ops;
    long long launches = 0;
    double launch_ticks = 0;
};
ik_prof_state g_prof;
// per device: the record buffer, bound to the rfp_g_prof symbol of the device it was allocated on
struct ik_prof_dev {
    unsigned long long * dbuf = nullptr;
    size_t cap = 0;                       // phases the buffer holds
};
ik_prof_dev g_prof_dev[RFP_DEV_SLOTS];

void ik_prof_report() {
    if (g_prof.launches == 0) return;
    double tot = 0;
    for (const auto & kv : g_prof.ops) tot += kv.second.work + kv.second.bar;
    const double tpu = g_prof.ticks_per_us;
    fprintf(stderr, "IKF_RUNNER_PROF: %lld profiled launches, mean launch %.1f us (wall clock %.1f MHz)\n",
            g_prof.launches, g_prof.launch_ticks / g_prof.launches / tpu, tpu);
    fprintf(stderr, "  %5s %8s %12s %12s %10s %10s %7s\n", "op", "count", "work_us", "barrier_us", "work/call", "bar/call", "%");
    for (const auto & kv : g_prof.ops) {
        const ik_prof_op & o = kv.second;
        const double w = o.work / tpu, b = o.bar / tpu;
        fprintf(stderr, "  %5d %8lld %12.1f %12.1f %10.2f %10.2f %6.1f%%\n", kv.first, o.n, w, b,
                w / (double) o.n, b / (double) o.n, tot > 0 ? 100.0 * (o.work + o.bar) / tot : 0.0);
    }
    fprintf(stderr, "  all ops: %.1f us per launch (sum of op time; launch wall time is above)\n",
            tot / tpu / (double) g_prof.launches);
}

// before a profiled launch: size the device buffer and reset the records (min start = ~0, max end = 0)
bool ik_prof_begin(int nph) {
    if (!g_prof.on || nph <= 0) return false;
    const int dv = rfp_dev_slot();
    if (dv < 0) return false;
    ik_prof_dev & pd = g_prof_dev[dv];
    if (!g_prof.registered) {
        g_prof.registered = true;
        int dev = 0, khz = 0;
        if (hipGetDevice(&dev) == hipSuccess && hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) == hipSuccess && khz > 0)
            g_prof.ticks_per_us = khz / 1000.0;
        std::atexit(ik_prof_report);
    }
    if ((size_t) nph > pd.cap) {
        if (pd.dbuf) (void) hipFree(pd.dbuf);
        pd.dbuf = nullptr;
        pd.cap = 0;
        const size_t cap = (size_t) nph < 64 ? 64 : 2 * (size_t) nph;
        if (hipMalloc((void **) &pd.dbuf, cap * 3 * sizeof(unsigned long long)) != hipSuccess) return false;
        pd.cap = cap;
        unsigned long long * dp = pd.dbuf;
        (void) hipMemcpyToSymbol(HIP_SYMBOL(rfp_g_prof), &dp, sizeof(dp));
    }
    std::vector<unsigned long long> h(3 * (size_t) nph);
    for (int p = 0; p < nph; ++p) { h[3 * p] = ~0ull; h[3 * p + 1] = 0; h[3 * p + 2] = 0; }
    return hipMemcpy(pd.dbuf, h.data(), h.size() * sizeof(unsigned long long), hipMemcpyHostToDevice) == hipSuccess;
}

// after a profiled launch: wait for it, read the records back and accumulate per op id
void ik_prof_end(const rfp_phase * dph, int nph, hipStream_t st) {
    if (hipStreamSynchronize(st) != hipSuccess) return;
    const int dv = rfp_dev_slot();
    if (dv < 0) return;
    ik_prof_dev & pd = g_prof_dev[dv];
    std::vector<unsigned long long> h(3 * (size_t) nph);
    std::vector<rfp_phase> hp((size_t) nph);
    if (hipMemcpy(h.data(), pd.dbuf, h.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost) != hipSuccess) return;
    if (hipMemcpy(hp.data(), dph, hp.size() * sizeof(rfp_phase), hipMemcpyDeviceToHost) != hipSuccess) return;
    const unsigned long long none = ~0ull;
    unsigned long long first = none, last = 0;
    for (int p = 0; p < nph; ++p) {
        if (hp[p].op == RFP_OP_NOP) continue;
        const unsigned long long t0 = h[3 * p], tw = h[3 * p + 1], ta = h[3 * p + 2];
        if (t0 == none || tw < t0 || ta == 0) continue;          // phase not executed (abort)
        ik_prof_op & o = g_prof.ops[hp[p].op];
        o.n++;
        o.work += (double) (tw - t0);
        if (hp[p].barrier_after && ta > tw) o.bar += (double) (ta - tw);
        if (t0 < first) first = t0;
        if (ta > last) last = ta;
    }
    if (first != none && last >= first) {
        g_prof.launches++;
        g_prof.launch_ticks += (double) (last - first);
    }
}
} // namespace

// Launch a recorded program with the Inkling dispatch. Grid: IKF_RUNNER_BLOCKS (default 128), capped at the
// occupancy-API limit (CUs x blocks per CU) and then at the largest size the cooperative launch accepts.
extern "C" bool ikf_prog_launch(void * prog_v, void * stream) {
    const rfp_prog * prog = static_cast<const rfp_prog *>(prog_v);
    if (!prog) return false;
    hipStream_t st = (hipStream_t) stream;
    // per device: the program's device pointers and its abort watch are those of the device it was recorded on
    const int dv = rfp_dev_slot();
    if (dv < 0 || rfp_prog_device(prog) != dv) return false;
    rfp_abort_watch & aw = g_ik_abort_tab[dv];
    // IKF_RUNNER_CHECK=1 forces the synchronous per-launch abort check (debug); default is the non-blocking watch.
    static const bool check_env = [] { const char * e = getenv("IKF_RUNNER_CHECK"); return e && atoi(e) != 0; }();
    const bool check = check_env || !aw.init();
    // A launch before this one may have timed out on the device: fail this step (barrier words are reset).
    if (aw.poll_and_reset(st)) {
        fprintf(stderr, "ikf_prog_launch: runner grid barrier timed out on the previous launch: aborted (barrier reset)\n");
        return false;
    }
    static const int want = [] { const char * e = getenv("IKF_RUNNER_BLOCKS"); return e ? atoi(e) : 128; }();
    const size_t lds = rfp_prog_lds(prog);
    if (lds > RFP_LDS_MAX) return false;
    if (lds > 48 * 1024) {
        static size_t attr_lds_tab[RFP_DEV_SLOTS] = {};   // per device: the attribute is set on the launching device
        size_t & attr_lds = attr_lds_tab[dv];
        if (attr_lds != lds) {
            if (hipFuncSetAttribute((const void *) rfp_runner_k<InklingDispatch>, hipFuncAttributeMaxDynamicSharedMemorySize,
                                    (int) RFP_LDS_MAX) != hipSuccess) {
                return false;
            }
            attr_lds = lds;
        }
    }
    // per device: cooperative launch support, and the grid accepted for an lds (the caches are this device's)
    static signed char coop_tab[RFP_DEV_SLOTS] = {};   // 0 unknown, 1 supported, 2 not
    static size_t nb_lds_tab[RFP_DEV_SLOTS] = {};
    static int nb_good_tab[RFP_DEV_SLOTS] = {};
    if (!coop_tab[dv]) {
        int a = 0;
        const bool sup = hipDeviceGetAttribute(&a, hipDeviceAttributeCooperativeLaunch, dv) == hipSuccess && a != 0;
        coop_tab[dv] = sup ? 1 : 2;
    }
    const bool coop_ok = coop_tab[dv] == 1;
    size_t & nb_lds = nb_lds_tab[dv];   // lds for which nb_good was accepted
    int & nb_good = nb_good_tab[dv];    // grid size accepted by the cooperative launch (cached)
    // residency from the compiled kernel (wave32 VGPR granule on gfx11/12), capped by HIP's occupancy API
    rfp_resident_info res;
    if (!rfp_runner_resident<InklingDispatch>(lds, res)) return false;
    const int cus = res.mps, per = res.blocks_mp;
    const int api_cap = res.total;
    {
        static size_t logged_lds = (size_t) -1;
        if (logged_lds != lds) {
            logged_lds = lds;
            fprintf(stderr, "ikf_prog_launch: runner numRegs %d, lds %zu: resident %d blocks/mp (waves/SIMD %d x %d SIMDs / 8 waves, "
                    "%s) x %d mps = %d; HIP occupancy API %d/mp = %d\n", res.num_regs, lds, res.blocks_mp, res.waves_simd,
                    res.simds_mp, res.gfx1x ? "gfx1x formula" : "HIP value", res.mps, res.total, res.hip_per_mp, res.hip_total);
        }
    }
    const int nb_want = want < api_cap ? want : api_cap;
    if (nb_want < 1) return false;
    static const int maxph = [] { const char * e = getenv("IKF_RUNNER_MAXPH"); return e ? atoi(e) : 0; }();   // debug bisection
    int nph = rfp_prog_n_phases(prog);
    if (maxph > 0 && maxph < nph) nph = maxph;
    if (maxph < 0) nph = 0;
    static const bool dump = getenv("IKF_RUNNER_DUMP") != nullptr;
    if (dump) {
        static bool done = false;
        if (!done) {
            done = true;
            std::vector<rfp_phase> h(rfp_prog_n_phases(prog));
            (void) hipMemcpy(h.data(), rfp_prog_phases(prog), h.size() * sizeof(rfp_phase), hipMemcpyDeviceToHost);
            for (size_t i = 0; i < h.size(); ++i)
                fprintf(stderr, "phase %4zu op %3d grid %d x %d x %d bar %d\n", i, h[i].op, h[i].gx, h[i].gy, h[i].gz, h[i].barrier_after);
            fprintf(stderr, "lds %zu nph %d\n", lds, nph);
        }
    }
    // debug: IKF_RUNNER_ONLY=<i> runs only phase i (all others NOP) on a private copy of the program
    static const int only = [] { const char * e = getenv("IKF_RUNNER_ONLY"); return e ? atoi(e) : -1; }();
    const rfp_phase * phases = static_cast<const rfp_phase *>(rfp_prog_phases(prog));
    if (only >= 0) {
        static rfp_phase * dcopy_tab[RFP_DEV_SLOTS] = {};   // per device (debug copy of the program)
        rfp_phase *& dcopy = dcopy_tab[dv];
        std::vector<rfp_phase> h(rfp_prog_n_phases(prog));
        (void) hipMemcpy(h.data(), phases, h.size() * sizeof(rfp_phase), hipMemcpyDeviceToHost);
        for (size_t i = 0; i < h.size(); ++i) if ((int) i != only) h[i].op = RFP_OP_NOP;
        if (!dcopy) (void) hipMalloc(&dcopy, h.size() * sizeof(rfp_phase) * 2);
        (void) hipMemcpy(dcopy, h.data(), h.size() * sizeof(rfp_phase), hipMemcpyHostToDevice);
        phases = dcopy;
        fprintf(stderr, "only phase %d op %d\n", only, only < (int) h.size() ? 0 : -1);
    }
    static int * beacon_tab[RFP_DEV_SLOTS] = {};   // per device: host-mapped words, the device pointer is that device's
    int *& beacon = beacon_tab[dv];
    if (dump && !beacon) {
        (void) hipHostMalloc((void **) &beacon, 1024 * sizeof(int), hipHostMallocMapped);
        for (int i = 0; i < 1024; ++i) beacon[i] = -1;
        int * dptr = nullptr;
        (void) hipHostGetDevicePointer((void **) &dptr, beacon, 0);
        (void) hipMemcpyToSymbol(HIP_SYMBOL(rfp_g_beacon), &dptr, sizeof(dptr));
        std::thread([nb_max = nb_want, bc = beacon]() {
            for (int k = 0; k < 20; ++k) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                fprintf(stderr, "beacon:");
                for (int b = 0; b < nb_max; ++b) fprintf(stderr, " %d", bc[b]);
                fprintf(stderr, "\n");
            }
        }).detach();
    }
    const bool prof = ik_prof_begin(nph);
    // Grid size: the cached cooperative size if it still launches, else the largest size the cooperative launch accepts
    // (per-CU block count stepped down from the occupancy-API value). Without cooperative launch: the plain launch.
    int nb = 0;
    if (!coop_ok) {
        nb = nb_want;
        if (ik_launch_runner(phases, nph, nb, lds, st, false) != hipSuccess) {
            fprintf(stderr, "ikf_prog_launch: runner launch failed (%d blocks, lds %zu)\n", nb, lds);
            return false;
        }
    } else {
        if (nb_good > 0 && nb_lds == lds) {
            const hipError_t e = ik_launch_runner(phases, nph, nb_good, lds, st, true);
            if (e == hipSuccess) nb = nb_good;
            else if (e != hipErrorCooperativeLaunchTooLarge) {
                fprintf(stderr, "ikf_prog_launch: cooperative launch failed (%d blocks, lds %zu): %d\n", nb_good, lds, (int) e);
                return false;
            }
        }
        if (nb == 0) {
            int prev = -1;
            for (int pc = per; pc >= 1 && nb == 0; --pc) {
                const int cand = want < cus * pc ? want : cus * pc;
                if (cand == prev) continue;
                prev = cand;
                const hipError_t e = ik_launch_runner(phases, nph, cand, lds, st, true);
                if (e == hipSuccess) {
                    nb = nb_good = cand;
                    nb_lds = lds;
                    fprintf(stderr, "ikf_prog_launch: cooperative launch accepted %d blocks (%d CUs x %d per CU; resident claimed %d; lds %zu)\n",
                            cand, cus, pc, api_cap, lds);
                } else if (e != hipErrorCooperativeLaunchTooLarge) {
                    fprintf(stderr, "ikf_prog_launch: cooperative launch failed (%d blocks, lds %zu): %d\n", cand, lds, (int) e);
                    return false;
                }
            }
            if (nb == 0) {
                fprintf(stderr, "ikf_prog_launch: no cooperative grid size accepted (resident %d, lds %zu)\n", api_cap, lds);
                return false;
            }
        }
    }
    if (prof) ik_prof_end(phases, nph, st);
    // A grid barrier that times out (blocks not co-resident, a body that never returns) aborts the launch on the
    // device. The production path only enqueues a copy of the abort flag; the next call reports it.
    if (check) {
        if (rfp_runner_check_abort(st)) {
            fprintf(stderr, "ikf_prog_launch: runner grid barrier timed out (%d blocks, %d phases, lds %zu): launch aborted\n",
                    nb, nph, lds);
            return false;
        }
    } else {
        aw.after_launch(st);
    }
    return true;
}


// ---- segmented runner (IKF_RUNNER=2) ----------------------------------------------------------------------------------
template __global__ void rfp_runner_k<LightDispatch>(const rfp_phase *, int, unsigned int);

// Launch one light segment (rfp-prog.h). Plain launch: the cooperative launch is not used because it is not a capturable
// stream op. The grid is the resident count of this kernel (rfp_runner_resident, from its registers and LDS). The
// segment starts after the previous heavy kernel on the stream, so the blocks find the GPU free. A barrier that times out
// sets rfp_g_abort and the step fails (ikf_seg_pre / ikf_seg_post).
extern "C" bool ikf_light_launch(const rfp_prog * prog, void * stream) {
    if (!prog) return false;
    hipStream_t st = (hipStream_t) stream;
    const size_t lds = rfp_prog_lds(prog);
    if (lds > RFP_LDS_MAX) return false;
    // residency per LDS size, queried on the recording call only (the replay runs under capture)
    // per device: the residency per lds of this device's launches (and its program is this device's)
    const int dv = rfp_dev_slot();
    if (dv < 0 || rfp_prog_device(prog) != dv) return false;
    static std::map<size_t, int> nb_of_tab[RFP_DEV_SLOTS];
    std::map<size_t, int> & nb_of = nb_of_tab[dv];
    auto it = nb_of.find(lds);
    if (it == nb_of.end()) {
        if (lds > 48 * 1024 && hipFuncSetAttribute((const void *) rfp_runner_k<LightDispatch>,
                                                   hipFuncAttributeMaxDynamicSharedMemorySize, (int) RFP_LDS_MAX) != hipSuccess) {
            return false;
        }
        rfp_resident_info res;
        if (!rfp_runner_resident<LightDispatch>(lds, res)) return false;
        static const int want = [] { const char * e = getenv("IKF_RUNNER_LIGHT_BLOCKS"); return e ? atoi(e) : 0; }();
        const int nb = want > 0 && want < res.total ? want : res.total;
        if (nb < 1) return false;
        fprintf(stderr, "ikf_light_launch: light runner numRegs %d, lds %zu: %d blocks (%d/mp x %d mps)\n", res.num_regs,
                lds, nb, res.blocks_mp, res.mps);
        it = nb_of.emplace(lds, nb).first;
    }
    const rfp_phase * phases = static_cast<const rfp_phase *>(rfp_prog_phases(prog));
    const int nph = rfp_prog_n_phases(prog);
    hipLaunchKernelGGL(rfp_runner_k<LightDispatch>, dim3((unsigned int) it->second), dim3(RFP_NT), lds, st, phases, nph,
                       (unsigned int) it->second);
    return hipGetLastError() == hipSuccess;
}

// Abort watch around the segmented step (called by the engine before the first light launch and after the step).
extern "C" bool ikf_seg_pre(void * stream) {
    rfp_abort_watch * aw = ik_abort_watch();
    if (!aw) return false;
    aw->init();
    if (aw->poll_and_reset((hipStream_t) stream)) {
        fprintf(stderr, "ikf_seg_pre: runner grid barrier timed out on the previous step: aborted (barrier reset)\n");
        return false;
    }
    return true;
}

extern "C" void ikf_seg_post(void * stream) {
    if (rfp_abort_watch * aw = ik_abort_watch()) aw->after_launch((hipStream_t) stream);
}
