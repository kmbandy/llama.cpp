// llama-ml8-radiance-convert: one-time offline conversion of GGML_TYPE_ML8_FP8 dense weights to
// radiance's fp8a8 layout, so the model loads already converted (MT_ML8_FP8_RADIANCE_PRECONVERTED
// is automatic: the GGUF key "ml8_fp8_radiance.tensors" marks them).
//
// For every 2-D ML8_FP8 tensor the runtime converts in place (ggml-cuda ml8.cu, the same decision
// code: ggml_cuda_ml8_fp8_radiance_eligible + MT_ML8_FP8_RADIANCE_SKIP + pad rules + in-place fit),
// the conversion runs on the chosen HIP device through the runtime's own upload and converter body.
// In-place weights (radiance wq+ws fits the trfeed storage): the output keeps the tensor's size and
// type, the payload is wq (N*K e4m3 bytes, fragment order) then ws (bf16 128x128 block scales),
// zero-filled to the original size.
// Padded weights (K or N not a multiple of 128): the original payload is kept, and the radiance
// bytes ship as an auxiliary GGUF tensor "<name>.ml8_radiance" (I8, wq+ws bytes); the GGUF key
// "ml8_fp8_radiance.aux" lists those weights. The loader hands the aux bytes to ggml-cuda.
// Everything else is copied unchanged.
//
// Not pre-converted (stay on the runtime path, reported): token_embd and output_hc_* (their consumers
// are not FP8_QUANT_ROT matmuls, so the runtime never converts them), weights rejected by the skip list
// or the shape rules.
//
// Usage:
//   MT_ML8_FP8_RADIANCE=1 [MT_ML8_FP8_RADIANCE_SKIP=...] llama-ml8-radiance-convert \
//       --device 0 in.gguf out.gguf [--dry-run]
// Run it with the same MT_ML8_FP8_RADIANCE_SKIP, WP_HC_FUSE_IMPL, WP_HC_DOWN_RADIANCE and ML8 layout
// env as the production run that loads the output. The skip list used is recorded in the output.

#include "ggml.h"
#include "ggml-cuda.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void usage(const char * prog) {
    fprintf(stderr, "usage: %s [--device N] [--dry-run] in.gguf out.gguf\n", prog);
}

int main(int argc, char ** argv) {
    int         device  = 0;
    bool        dry_run = false;
    const char * in_path  = nullptr;
    const char * out_path = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--device") && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--dry-run")) {
            dry_run = true;
        } else if (!in_path) {
            in_path = argv[i];
        } else if (!out_path) {
            out_path = argv[i];
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (!in_path || !out_path) {
        usage(argv[0]);
        return 2;
    }
    const char * mode = std::getenv("MT_ML8_FP8_RADIANCE");
    if (mode == nullptr || std::atoi(mode) == 0) {
        fprintf(stderr, "ml8-radiance-convert: set MT_ML8_FP8_RADIANCE=1 (the conversion rules are the runtime's)\n");
        return 2;
    }

    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*no_alloc=*/ false, /*ctx=*/ &meta };
    gguf_context * gin = gguf_init_from_file(in_path, gp);
    if (gin == nullptr || meta == nullptr) {
        fprintf(stderr, "ml8-radiance-convert: cannot read %s\n", in_path);
        return 1;
    }
    if (gguf_find_key(gin, "ml8_fp8_radiance.tensors") >= 0) {
        fprintf(stderr, "ml8-radiance-convert: %s is already converted\n", in_path);
        return 1;
    }

    std::vector<std::string> names;
    std::vector<uint64_t>    dims;   // per converted tensor: N, K, wq bytes, ws bytes
    size_t n_total_ml8 = 0;
    size_t n_planned   = 0;
    std::vector<std::vector<uint8_t>> aux_bufs;   // radiance bytes of padded weights, in aux_names order
    std::vector<std::string>          aux_names;  // "<weight>.ml8_radiance"
    std::vector<std::string>          aux_weights;
    const int64_t n_tensors = gguf_get_n_tensors(gin);

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gin, i);
        ggml_tensor * t = ggml_get_tensor(meta, name);
        if (t == nullptr || t->type != GGML_TYPE_ML8_FP8) {
            continue;
        }
        n_total_ml8++;
        if (std::strncmp(name, "token_embd", 10) == 0) {
            printf("keep  %-32s token_embd is not an FP8 mul_mat weight\n", name);
            continue;
        }
        // The output-head HC projections are consumed by a plain matmul on a non-FP8_QUANT_ROT
        // activation (build_hc_mix with il < 0). The runtime never converts them and they keep
        // their trfeed-packed bytes; pre-converting them changes that state.
        if (std::strncmp(name, "output_hc_", 10) == 0) {
            printf("keep  %-32s output head HC: consumer is not an FP8_QUANT_ROT matmul\n", name);
            continue;
        }
        size_t wq = 0, ws = 0;
        bool   in_place = false;
        if (!ggml_cuda_ml8_fp8_radiance_offline_plan(t, &wq, &ws, &in_place)) {
            printf("keep  %-32s N=%lld K=%lld not pre-convertible (skip list, padded, or ineligible shape)\n",
                   name, (long long) t->ne[1], (long long) t->ne[0]);
            continue;
        }
        printf("conv  %-32s N=%lld K=%lld wq=%zu ws=%zu %s\n",
               name, (long long) t->ne[1], (long long) t->ne[0], wq, ws, in_place ? "in-place" : "aux");
        if (dry_run) {
            n_planned++;
            continue;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (in_place) {
            // Raw bytes are uploaded before the converted bytes are written back over them.
            if (!ggml_cuda_ml8_fp8_radiance_offline_convert(device, t, t->data, t->data)) {
                fprintf(stderr, "ml8-radiance-convert: conversion failed for %s\n", name);
                return 1;
            }
            std::memset((uint8_t *) t->data + wq + ws, 0, nbytes - wq - ws);
        } else {
            aux_bufs.emplace_back(wq + ws);
            if (!ggml_cuda_ml8_fp8_radiance_offline_convert(device, t, t->data, aux_bufs.back().data())) {
                fprintf(stderr, "ml8-radiance-convert: conversion failed for %s\n", name);
                return 1;
            }
            aux_names.push_back(std::string(name) + ".ml8_radiance");
            aux_weights.push_back(name);
        }
        names.push_back(name);
        dims.push_back((uint64_t) t->ne[1]);
        dims.push_back((uint64_t) t->ne[0]);
        dims.push_back((uint64_t) wq);
        dims.push_back((uint64_t) ws);
    }

    printf("ml8-radiance-convert: %zu ML8_FP8 tensors, %zu %s\n",
           n_total_ml8, dry_run ? n_planned : names.size(), dry_run ? "would be converted (dry run)" : "converted");
    if (dry_run) {
        return 0;
    }

    gguf_context * gout = gguf_init_empty();
    gguf_set_kv(gout, gin);
    if (!names.empty()) {
        std::vector<const char *> cnames;
        for (const std::string & s : names) {
            cnames.push_back(s.c_str());
        }
        const char * skip = std::getenv("MT_ML8_FP8_RADIANCE_SKIP");
        gguf_set_val_u32(gout, "ml8_fp8_radiance.version", 1);
        gguf_set_arr_str(gout, "ml8_fp8_radiance.tensors", cnames.data(), cnames.size());
        gguf_set_arr_data(gout, "ml8_fp8_radiance.dims", GGUF_TYPE_UINT64, dims.data(), dims.size());
        gguf_set_val_str(gout, "ml8_fp8_radiance.skip", skip ? skip : "");
    }
    if (!aux_weights.empty()) {
        std::vector<const char *> cw;
        for (const std::string & s : aux_weights) {
            cw.push_back(s.c_str());
        }
        gguf_set_arr_str(gout, "ml8_fp8_radiance.aux", cw.data(), cw.size());
    }
    for (int64_t i = 0; i < n_tensors; ++i) {
        gguf_add_tensor(gout, ggml_get_tensor(meta, gguf_get_tensor_name(gin, i)));
    }
    // Aux tensors: data is the host buffer from conversion; no_alloc context holds only metadata.
    ggml_context * actx = nullptr;
    if (!aux_names.empty()) {
        ggml_init_params ip = { ggml_tensor_overhead() * aux_names.size() + 1024, nullptr, /*no_alloc=*/ true };
        actx = ggml_init(ip);
        for (size_t i = 0; i < aux_names.size(); ++i) {
            ggml_tensor * at = ggml_new_tensor_1d(actx, GGML_TYPE_I8, (int64_t) aux_bufs[i].size());
            ggml_set_name(at, aux_names[i].c_str());
            at->data = aux_bufs[i].data();
            gguf_add_tensor(gout, at);
        }
    }
    if (!gguf_write_to_file(gout, out_path, /*only_meta=*/ false)) {
        fprintf(stderr, "ml8-radiance-convert: cannot write %s\n", out_path);
        return 1;
    }
    printf("wrote %s\n", out_path);
    gguf_free(gout);
    gguf_free(gin);
    if (actx) ggml_free(actx);
    ggml_free(meta);
    return 0;
}
