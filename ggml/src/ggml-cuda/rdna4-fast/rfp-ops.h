// rfp-ops.h -- op ids of the rfp library bodies (runner phases). Ids 1..63 (rfp-runner.cuh RFP_OP_MODEL0 = 64).
#pragma once
enum rfp_lib_op {
    RFP_OP_GEMV_WMMA     = 8,    // rfp_gemv_wmma_args
    RFP_OP_MOE_PREP      = 9,    // rw_prep_args
    RFP_OP_MOE_GU_NV     = 10,   // rfp_moe_desc
    RFP_OP_MOE_GU_ML8    = 11,
    RFP_OP_MOE_DN_NV     = 12,
    RFP_OP_MOE_DN_ML8    = 13,
    RFP_OP_MOE_COMBINE   = 14,   // rw_combine_args
};
