// rfp-proc.cu -- name -> entry point table of the rfp library (ggml-cuda.cu proc-address hook, GGML_HIP_RFP).
#include "rfp.h"
#include "rfp-prog.h"

#include <cstring>

#define RFP_PROC(sym) if (strcmp(name, #sym) == 0) { return (void *) &sym; }

extern "C" void * rfp_proc_address(const char * name) {
    if (!name || strncmp(name, "rfp_", 4) != 0) return nullptr;
    RFP_PROC(rfp_gemv_wmma)
    RFP_PROC(rfp_ml8_repack)
    RFP_PROC(rfp_ml8_to_bf16)
    RFP_PROC(rfp_moe_wmma)
    RFP_PROC(rfp_moe_defer_next)
    RFP_PROC(rfp_moe_flush_combine)
    RFP_PROC(rfp_rec_begin)
    RFP_PROC(rfp_rec_end)
    RFP_PROC(rfp_rec_active)
    RFP_PROC(rfp_prog_free)
    RFP_PROC(rfp_rec_begin_seg)
    RFP_PROC(rfp_rec_begin_replay)
    RFP_PROC(rfp_rec_seg_flush)
    RFP_PROC(rfp_rec_end_seg)
    RFP_PROC(rfp_rec_end_replay)
    RFP_PROC(rfp_seglist_free)
    return nullptr;
}
