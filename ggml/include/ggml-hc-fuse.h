// ggml-hc-fuse.h -- constants shared by the HC read fusion (src/models/qwen4exp.cpp and the CUDA adapter).
#pragma once

// Radiance's bf16 PF2 HC read (WP_HC_FUSE_IMPL=radiance) serves prefill-sized chunks only (kPf2MinRows in
// hc-fuse/radiance/r4d_hc_bf16.hip). Smaller chunks keep the unfused chain.
#define GGML_HC_FUSE_RADIANCE_MIN_ROWS 512
