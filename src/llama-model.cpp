#include "llama-model.h"
#include "llama-tp-split.h"

#include "llama-arch.h"
#include "llama-context.h"
#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-cparams.h"
#include "llama-model-loader.h"
#include "llama-nvfp4-radiance.h"
#include "llama-pipeline.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-paged.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "weight-pager/wp-pager-set.h"  // complete type for unique_ptr dtor
#include "weight-pager/wp-router.h"

#include "memory-tier/mt-tiered.h"  // mt::llama_memory_tiered wrapper (Phase 2)

#include "llama.h"

#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#define LLAMA_EXPS_ALIAS 1
#endif

// IKF_TP=2 expert buffer type: the "<device>_EXPS" alias of a GPU's default buffer type (ROCm0_EXPS). It is a real CUDA
// buffer type on the same device (same iface, same device), so the device accepts its buffers; its buffers report the alias.
ggml_backend_buffer_type_t llama_exps_buft_wrap(ggml_backend_buffer_type_t inner) {
#ifdef LLAMA_EXPS_ALIAS
    if (inner == nullptr) {
        return nullptr;
    }
    for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
        if (inner == ggml_backend_cuda_buffer_type(i)) {
            return ggml_backend_cuda_buffer_type_exps_alias(i);
        }
    }
#endif
    return inner;   // not a CUDA/HIP default buffer type: no alias
}

// true when the name of buft ends with suffix
static bool llama_buft_name_has_suffix(ggml_backend_buffer_type_t buft, const char * suffix) {
    const std::string name = ggml_backend_buft_name(buft);
    const std::string sfx  = suffix;
    return name.size() >= sfx.size() && name.compare(name.size() - sfx.size(), sfx.size(), sfx) == 0;
}

// the device's default buffer type for an "_EXPS" or "_DENSE" wrapper (both are the default buffer type's device), buft otherwise
ggml_backend_buffer_type_t llama_exps_buft_inner(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr) {
        return nullptr;
    }
    if (!llama_buft_name_has_suffix(buft, "_EXPS") && !llama_buft_name_has_suffix(buft, "_DENSE")) {
        return buft;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return dev != nullptr ? ggml_backend_dev_buffer_type(dev) : buft;
}

bool llama_exps_tensor_name(const char * name) {
    static const std::regex re(R"(^blk\.[0-9]+\.ffn_(gate_up|down)_exps\.weight$)");
    return name != nullptr && std::regex_match(name, re);
}

// IKF_VR_DENSEBUF: the "<device>_DENSE" alias of a GPU's default buffer type (ROCm0_DENSE), same construction as _EXPS
ggml_backend_buffer_type_t llama_dense_buft_wrap(ggml_backend_buffer_type_t inner) {
#ifdef LLAMA_EXPS_ALIAS
    if (inner == nullptr) {
        return nullptr;
    }
    for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
        if (inner == ggml_backend_cuda_buffer_type(i)) {
            return ggml_backend_cuda_buffer_type_dense_alias(i);
        }
    }
#endif
    return inner;
}

bool llama_dense_buft(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && llama_buft_name_has_suffix(buft, "_DENSE");
}

// the dense attention tensors of an inkling2 layer that the TP2 cut splits (llama-inkling-fast.cpp tp2_cut / tp2_cols):
// wq, wk, wv, wo, wqkv_gate, attn_rel, attn_sink_proj, attn_{k,v}_conv_proj, attn_{q,rel}_clip, attn_{k,v}_conv.
// attn_rel_bias and attn_post_conv are not split and stay in the default buffer.
bool llama_dense_tensor_name(const char * name) {
    static const std::regex re(
        R"(^blk\.[0-9]+\.attn_(q|k|v|output|gate|rel|sink_proj|k_conv_proj|v_conv_proj|q_clip|rel_clip|k_conv|v_conv)\.weight$)");
    return name != nullptr && std::regex_match(name, re);
}

// Weight paging: minimum tensor size to bother paging. Tiny per-layer weights
// (norm/RMS scales, hyper-connection scale/base vectors, attention sinks,
// expert-prob biases) stay resident — paging a few-byte tensor is pointless and
// a paged non-matmul leaf left with buffer==NULL never gets a backend assigned,
// tripping the gallocr buffer_id>=0 assert (hit on DeepSeek V4 hc_attn_scale
// {3}). Standard {n_embd} norms are well above this and remain paged.
static constexpr size_t WP_MIN_PAGED_BYTES = 4096;

struct llama_wp_draft_prefetch_config {
    bool enabled;
    const char * raw;
};

static const llama_wp_draft_prefetch_config & llama_wp_draft_prefetch_config_get() {
    static const llama_wp_draft_prefetch_config config = []() {
        const char * raw = std::getenv("WP_DRAFT_PREFETCH");
        return llama_wp_draft_prefetch_config{
            raw != nullptr && raw[0] == '1',
            raw,
        };
    }();
    return config;
}

static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_CLIP:
            return new llama_model_clip(params);
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_LLAMA4:
            return new llama_model_llama4(params);
        case LLM_ARCH_LLAMA_EMBED:
            return new llama_model_llama_embed(params);
        case LLM_ARCH_MAINCODER:
            return new llama_model_maincoder(params);
        case LLM_ARCH_MAION_CODER:
            return new llama_model_maion_coder(params);
        case LLM_ARCH_TALKIE:
            return new llama_model_talkie(params);
        case LLM_ARCH_DECI:
            return new llama_model_deci(params);
        case LLM_ARCH_BAICHUAN:
            return new llama_model_baichuan(params);
        case LLM_ARCH_FALCON:
            return new llama_model_falcon(params);
        case LLM_ARCH_GROK:
            return new llama_model_grok(params);
        case LLM_ARCH_STARCODER:
            return new llama_model_starcoder(params);
        case LLM_ARCH_REFACT:
            return new llama_model_refact(params);
        case LLM_ARCH_BERT:
            return new llama_model_bert(params);
        case LLM_ARCH_JINA_BERT_V2:
            return new llama_model_jina_bert_v2(params);
        case LLM_ARCH_JINA_BERT_V3:
            return new llama_model_jina_bert_v3(params);
        case LLM_ARCH_NOMIC_BERT:
            return new llama_model_nomic_bert(params);
        case LLM_ARCH_NOMIC_BERT_MOE:
            return new llama_model_nomic_bert_moe(params);
        case LLM_ARCH_MODERN_BERT:
            return new llama_model_modern_bert(params);
        case LLM_ARCH_NEO_BERT:
            return new llama_model_neo_bert(params);
        case LLM_ARCH_EUROBERT:
            return new llama_model_eurobert(params);
        case LLM_ARCH_BLOOM:
            return new llama_model_bloom(params);
        case LLM_ARCH_MPT:
            return new llama_model_mpt(params);
        case LLM_ARCH_STABLELM:
            return new llama_model_stablelm(params);
        case LLM_ARCH_MELLUM:
            return new llama_model_mellum(params);
        case LLM_ARCH_NANBEIGE:
            return new llama_model_nanbeige(params);
        case LLM_ARCH_QWEN:
            return new llama_model_qwen(params);
        case LLM_ARCH_QWEN2:
            return new llama_model_qwen2(params);
        case LLM_ARCH_DREAM:
            return new llama_model_dream(params);
        case LLM_ARCH_LLADA:
            return new llama_model_llada(params);
        case LLM_ARCH_LLADA_MOE:
            return new llama_model_llada_moe(params);
        case LLM_ARCH_RND1:
            return new llama_model_rnd1(params);
        case LLM_ARCH_QWEN2VL:
            return new llama_model_qwen2vl(params);
        case LLM_ARCH_QWEN2MOE:
            return new llama_model_qwen2moe(params);
        case LLM_ARCH_SENSENOVA_U1:
            return new llama_model_sensenova_u1(params);
        case LLM_ARCH_QWEN3:
            return new llama_model_qwen3(params);
        case LLM_ARCH_FLINT:
            return new llama_model_flint(params);
        case LLM_ARCH_QWEN3MOE:
            return new llama_model_qwen3moe(params);
        case LLM_ARCH_QWEN3VL:
            return new llama_model_qwen3vl(params);
        case LLM_ARCH_QWEN3VLMOE:
            return new llama_model_qwen3vlmoe(params);
        case LLM_ARCH_QWEN3TTS:
            return new llama_model_qwen3tts(params);
        case LLM_ARCH_POCKETTTS:
            return new llama_model_pockettts(params);
        case LLM_ARCH_MOSHI:
            return new llama_model_moshi(params);
        case LLM_ARCH_ZONOS3:
            return new llama_model_zonos3(params);
        case LLM_ARCH_KOKORO:
            return new llama_model_kokoro(params);
        case LLM_ARCH_TINY_VOCA:
            return new llama_model_tiny_voca(params);
        case LLM_ARCH_PHI2:
            return new llama_model_phi2(params);
        case LLM_ARCH_PHI3:
            return new llama_model_phi3(params);
        case LLM_ARCH_PHIMOE:
            return new llama_model_phimoe(params);
        case LLM_ARCH_PLAMO:
            return new llama_model_plamo(params);
        case LLM_ARCH_PLAMO2:
            return new llama_model_plamo2(params);
        case LLM_ARCH_PLAMO3:
            return new llama_model_plamo3(params);
        case LLM_ARCH_GPT2:
            return new llama_model_gpt2(params);
        case LLM_ARCH_CODESHELL:
            return new llama_model_codeshell(params);
        case LLM_ARCH_ORION:
            return new llama_model_orion(params);
        case LLM_ARCH_INTERNLM2:
            return new llama_model_internlm2(params);
        case LLM_ARCH_MINICPM3:
            return new llama_model_minicpm3(params);
        case LLM_ARCH_GEMMA:
            return new llama_model_gemma(params);
        case LLM_ARCH_GEMMA2:
            return new llama_model_gemma2(params);
        case LLM_ARCH_GEMMA3:
            return new llama_model_gemma3(params);
        case LLM_ARCH_GEMMA3N:
            return new llama_model_gemma3n(params);
        case LLM_ARCH_GEMMA4:
            return new llama_model_gemma4(params);
        case LLM_ARCH_GEMMA4_ASSISTANT:
            return new llama_model_gemma4_assistant(params);
        case LLM_ARCH_GEMMA_EMBEDDING:
            return new llama_model_gemma_embedding(params);
        case LLM_ARCH_GEMMA_EMBEDDING2:
            return new llama_model_gemma_embedding2(params);
        case LLM_ARCH_STARCODER2:
            return new llama_model_starcoder2(params);
        case LLM_ARCH_MAMBA:
            return new llama_model_mamba(params);
        case LLM_ARCH_MAMBA2:
            return new llama_model_mamba2(params);
        case LLM_ARCH_MAPLE:
            return new llama_model_maple(params);
        case LLM_ARCH_JAMBA:
            return new llama_model_jamba(params);
        case LLM_ARCH_XVERSE:
            return new llama_model_xverse(params);
        case LLM_ARCH_COMMAND_R:
            return new llama_model_command_r(params);
        case LLM_ARCH_COHERE2:
            return new llama_model_cohere2(params);
        case LLM_ARCH_COHERE2MOE:
            return new llama_model_cohere2moe(params);
        case LLM_ARCH_DBRX:
            return new llama_model_dbrx(params);
        case LLM_ARCH_OLMO:
            return new llama_model_olmo(params);
        case LLM_ARCH_OLMO2:
            return new llama_model_olmo2(params);
        case LLM_ARCH_OLMOE:
            return new llama_model_olmoe(params);
        case LLM_ARCH_MUSE_GLIMMER:
            return new llama_model_muse_glimmer(params);
        case LLM_ARCH_MUSE_SPARK:
            return new llama_model_muse_spark(params);
        case LLM_ARCH_OPENELM:
            return new llama_model_openelm(params);
        case LLM_ARCH_GPTNEOX:
            return new llama_model_gptneox(params);
        case LLM_ARCH_ARCTIC:
            return new llama_model_arctic(params);
        case LLM_ARCH_DEEPSEEK:
            return new llama_model_deepseek(params);
        case LLM_ARCH_DEEPSEEK2:
            return new llama_model_deepseek2(params);
        case LLM_ARCH_DEEPSEEK2OCR:
            return new llama_model_deepseek2ocr(params);
        case LLM_ARCH_DEEPSEEK32:
            return new llama_model_deepseek32(params);
        case LLM_ARCH_DOTS3NOTE:
            return new llama_model_dots3note(params);
        case LLM_ARCH_DEEPSEEK4:
            return new llama_model_deepseek4(params);
        case LLM_ARCH_DEEPSEEK41:
            return new llama_model_deepseek41(params);
        case LLM_ARCH_XING4_0:
            return new llama_model_xing4_0(params);
        case LLM_ARCH_GLM_DSA:
            return new llama_model_glm_dsa(params);
        case LLM_ARCH_MISTRAL4:
            return new llama_model_mistral4(params);
        case LLM_ARCH_MISTRAL_LARGE4:
            return new llama_model_mistral_large4(params);
        case LLM_ARCH_CHATGLM:
            return new llama_model_chatglm(params);
        case LLM_ARCH_GLM4:
            return new llama_model_glm4(params);
        case LLM_ARCH_GLM4_MOE:
            return new llama_model_glm4_moe(params);
        case LLM_ARCH_BITNET:
            return new llama_model_bitnet(params);
        case LLM_ARCH_T5:
            return new llama_model_t5(params);
        case LLM_ARCH_T5ENCODER:
            return new llama_model_t5encoder(params);
        case LLM_ARCH_JAIS:
            return new llama_model_jais(params);
        case LLM_ARCH_JAIS2:
            return new llama_model_jais2(params);
        case LLM_ARCH_NEMOTRON:
            return new llama_model_nemotron(params);
        case LLM_ARCH_NEMOTRON_H:
            return new llama_model_nemotron_h(params);
        case LLM_ARCH_NEMOTRON_H_MOE:
            return new llama_model_nemotron_h_moe(params);
        case LLM_ARCH_METIS16:
            return new llama_model_metis16(params);
        case LLM_ARCH_EXAONE:
            return new llama_model_exaone(params);
        case LLM_ARCH_EXAONE4:
            return new llama_model_exaone4(params);
        case LLM_ARCH_EXAONE_MOE:
            return new llama_model_exaone_moe(params);
        case LLM_ARCH_RWKV6:
            return new llama_model_rwkv6(params);
        case LLM_ARCH_RWKV6QWEN2:
            return new llama_model_rwkv6qwen2(params);
        case LLM_ARCH_RWKV7:
            return new llama_model_rwkv7(params);
        case LLM_ARCH_ARWKV7:
            return new llama_model_arwkv7(params);
        case LLM_ARCH_GRANITE:
            return new llama_model_granite(params);
        case LLM_ARCH_GRANITE_MOE:
            return new llama_model_granite_moe(params);
        case LLM_ARCH_GRANITE_SWITCH:
            return new llama_model_granite_switch(params);
        case LLM_ARCH_MINICPM:
            return new llama_model_minicpm(params);
        case LLM_ARCH_GRANITE_HYBRID:
            return new llama_model_granite_hybrid(params);
        case LLM_ARCH_GRANITE_SWA:
            return new llama_model_granite_swa(params);
        case LLM_ARCH_CHAMELEON:
            return new llama_model_chameleon(params);
        case LLM_ARCH_WAVTOKENIZER_DEC:
            return new llama_model_wavtokenizer_dec(params);
        case LLM_ARCH_PLM:
            return new llama_model_plm(params);
        case LLM_ARCH_BAILINGMOE:
            return new llama_model_bailingmoe(params);
        case LLM_ARCH_BAILINGMOE2:
            return new llama_model_bailingmoe2(params);
        case LLM_ARCH_BAILINGMOE3:
            return new llama_model_bailingmoe3(params);
        case LLM_ARCH_SEED_OSS:
            return new llama_model_seed_oss(params);
        case LLM_ARCH_DOTS1:
            return new llama_model_dots1(params);
        case LLM_ARCH_ARCEE:
            return new llama_model_arcee(params);
        case LLM_ARCH_AFMOE:
            return new llama_model_afmoe(params);
        case LLM_ARCH_MINICPM5_MOE:
            return new llama_model_minicpm5_moe(params);
        case LLM_ARCH_LAGUNA:
            return new llama_model_laguna(params);
        case LLM_ARCH_RICURSIVE:
            return new llama_model_ricursive(params);
        case LLM_ARCH_ERNIE4_5:
            return new llama_model_ernie4_5(params);
        case LLM_ARCH_ERNIE4_5_MOE:
            return new llama_model_ernie4_5_moe(params);
        case LLM_ARCH_PADDLEOCR:
            return new llama_model_paddleocr(params);
        case LLM_ARCH_HUNYUAN_MOE:
            return new llama_model_hunyuan_moe(params);
        case LLM_ARCH_HUNYUAN_VL:
            return new llama_model_hunyuan_vl(params);
        case LLM_ARCH_HUNYUAN_DENSE:
            return new llama_model_hunyuan_dense(params);
        case LLM_ARCH_HY_V3:
            return new llama_model_hy_v3(params);
        case LLM_ARCH_HY_V4:
            return new llama_model_hy_v4(params);
        case LLM_ARCH_HY_V4_FLASH:
            return new llama_model_hy_v4_flash(params);
        case LLM_ARCH_SMOLLM3:
            return new llama_model_smollm3(params);
        case LLM_ARCH_OPENAI_MOE:
            return new llama_model_openai_moe(params);
        case LLM_ARCH_FALCON_H1:
            return new llama_model_falcon_h1(params);
        case LLM_ARCH_INKLING2:
            return new llama_model_inkling2(params);
        case LLM_ARCH_INKLING2_LOOP:
            return new llama_model_inkling2_loop(params);
        case LLM_ARCH_LFM2:
            return new llama_model_lfm2(params);
        case LLM_ARCH_LFM2MOE:
            return new llama_model_lfm2moe(params);
        case LLM_ARCH_LFM3:
            return new llama_model_lfm3(params);
        case LLM_ARCH_ZAYA1:
            return new llama_model_zaya1(params);
        case LLM_ARCH_SMALLTHINKER:
            return new llama_model_smallthinker(params);
        case LLM_ARCH_GROVEMOE:
            return new llama_model_grovemoe(params);
        case LLM_ARCH_APERTUS:
            return new llama_model_apertus(params);
        case LLM_ARCH_MINIMAX_01:
            return new llama_model_minimax_01(params);
        case LLM_ARCH_MINIMAX_M2:
            return new llama_model_minimax_m2(params);
        case LLM_ARCH_MINIMAX_M3:
            return new llama_model_minimax_m3(params);
        case LLM_ARCH_HRM_TEXT:
            return new llama_model_hrm_text(params);
        case LLM_ARCH_BEAM:
            return new llama_model_beam(params);
        case LLM_ARCH_LIMITE:
            return new llama_model_limite(params);
        case LLM_ARCH_COGVLM:
            return new llama_model_cogvlm(params);
        case LLM_ARCH_PANGU_EMBED:
            return new llama_model_pangu_embed(params);
        case LLM_ARCH_QWEN3NEXT:
            return new llama_model_qwen3next(params);
        case LLM_ARCH_QWEN35:
            return new llama_model_qwen35(params);
        case LLM_ARCH_QWEN35MOE:
            return new llama_model_qwen35moe(params);
        case LLM_ARCH_QWEN35_MTP:
            return new llama_model_qwen35_mtp(params);
        case LLM_ARCH_QWEN35MOE_MTP:
            return new llama_model_qwen35moe_mtp(params);
        case LLM_ARCH_CLEF:
            return new llama_model_clef(params);
        case LLM_ARCH_VLLM_DECISION2:
            return new llama_model_vllm_decision2(params);
        case LLM_ARCH_CLOVER_MOE:
            return new llama_model_clover_moe(params);
        case LLM_ARCH_QWEN4EXP:
            return new llama_model_qwen4exp(params);
        case LLM_ARCH_MISTRAL3:
            return new llama_model_mistral3(params);
        case LLM_ARCH_EAGLE3:
            return new llama_model_eagle3(params);
        case LLM_ARCH_DFLASH:
            return new llama_model_dflash(params);
        case LLM_ARCH_MIMO2:
            return new llama_model_mimo2(params);
        case LLM_ARCH_KIMI_LINEAR:
            return new llama_model_kimi_linear(params);
        case LLM_ARCH_KIMI_K3:
            return new llama_model_kimi_k3(params);
        case LLM_ARCH_KIMI_K31:
            return new llama_model_kimi_k31(params);
        case LLM_ARCH_RAON1_MINI:
            return new llama_model_raon1_mini(params);
        case LLM_ARCH_GLM5_NEXT:
            return new llama_model_glm5_next(params);
        case LLM_ARCH_STEP35:
            return new llama_model_step35(params);
        case LLM_ARCH_SPARK2_5:
            return new llama_model_spark2_5(params);
        case LLM_ARCH_K2_HORIZON:
            return new llama_model_k2_horizon(params);
        case LLM_ARCH_KOLIBRI1:
            return new llama_model_kolibri1(params);
        case LLM_ARCH_DOMYN_EDGE:
            return new llama_model_domyn_edge(params);
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

}

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    llama_model * model = llama_model_mapping(arch, params);

    if (model != nullptr) {
        model->arch = arch;
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && !llm_arch_supports_sm_tensor(arch)) {
            throw std::runtime_error(std::string("LLAMA_SPLIT_MODE_TENSOR not implemented for architecture '") + llm_arch_name(arch) + "'");
        }
    }

    return model;
}

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params) {
    llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }
    if (params.override_arch != nullptr && params.override_arch[0] != '\0') {
        const llm_arch override = llm_arch_from_string(params.override_arch);
        if (override == LLM_ARCH_UNKNOWN) {
            throw std::runtime_error(std::string("unknown override architecture: '") + params.override_arch + "'");
        }
        LLAMA_LOG_INFO("%s: overriding architecture %s -> %s\n",
                __func__, llm_arch_name(arch), llm_arch_name(override));
        arch = override;
    }

    return llama_model_create(arch, params);
}

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const llama_meta_device_get_split_state_userdata * ud = (const llama_meta_device_get_split_state_userdata *) userdata;
    const llama_hparams & hparams = ud->model->hparams;
    const std::string tensor_name = tensor->name;
    const bool is_dsv4 = ud->model->arch == LLM_ARCH_DEEPSEEK4 || ud->model->arch == LLM_ARCH_DEEPSEEK41 ||
        (ud->model->arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0);
    const bool is_glm5_next = ud->model->arch == LLM_ARCH_GLM5_NEXT;

    // a per-output-channel scale indexes the weight's ne[1], so it splits on ne[0] to match
    if (tensor_name.size() >= 6 && tensor_name.compare(tensor_name.size() - 6, 6, ".scale") == 0) {
        const std::string weight_name = tensor_name.substr(0, tensor_name.size() - 6) + ".weight";
        const ggml_tensor * w = ud->model->get_tensor(weight_name.c_str());
        if (w != nullptr) {
            ggml_backend_meta_split_state ws = llama_meta_device_get_split_state(w, userdata);
            if (ws.axis == GGML_BACKEND_SPLIT_AXIS_1 && tensor->ne[0] == w->ne[1]) {
                ws.axis = GGML_BACKEND_SPLIT_AXIS_0;
                return ws;
            }
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    }

    static const std::regex pattern_q_weight        ("blk\\.\\d*\\.attn_q.weight");
    static const std::regex pattern_kv_weight       ("blk\\.\\d*\\.attn_(k|v).weight");
    static const std::regex pattern_v_exps_weight   ("blk\\.\\d*\\.attn_v_exps.weight"); // K2 Horizon MoVA
    static const std::regex pattern_qkv_weight      ("blk\\.\\d*\\.attn_qkv.weight");
    static const std::regex pattern_qkv_gate_weight ("blk\\.\\d*\\.attn_qkv_gate.weight");
    static const std::regex pattern_q_bias          ("blk\\.\\d*\\.attn_q\\.bias");
    static const std::regex pattern_kv_bias         ("blk\\.\\d*\\.attn_(k|v)\\.bias");
    static const std::regex pattern_qkv_bias        ("blk\\.\\d*\\.attn_qkv.bias");
    static const std::regex pattern_qk_norm         ("blk\\.\\d*\\.attn_(q|k)_norm\\.weight");
    static const std::regex pattern_kv_cache        ("cache_(k|v)_l\\d*");
    static const std::regex pattern_paged_cache     ("paged_(k|v)_l\\d*");
    static const std::regex pattern_idx_cache       ("cache_idx_(k|v)_l\\d*");
    static const std::regex pattern_dsv4_state      ("dsv4_(csa|hca|lid)_state_(kv|score)_l\\d*");
    static const std::regex pattern_attn_sinks      ("blk\\.\\d*\\.attn_sinks.weight");
    static const std::regex pattern_attn_gate_bias  ("blk\\.\\d*\\.attn_gate\\.bias");
    static const std::regex pattern_attn_out_weight ("blk\\.\\d*\\.attn_output.weight");
    static const std::regex pattern_attn_out_bias   ("blk\\.\\d*\\.attn_output.bias");
    static const std::regex pattern_attn_out_a_weight("blk\\.\\d*\\.attn_output_a\\.weight");
    static const std::regex pattern_attn_out_b_weight("blk\\.\\d*\\.attn_output_b\\.weight");
    static const std::regex pattern_attn_q_b_weight ("blk\\.\\d*\\.attn_q_b\\.weight");
    static const std::regex pattern_attn_kv_b_weight("blk\\.\\d*\\.attn_(k|v)_b\\.weight");
    static const std::regex pattern_attn_gate_weight("blk\\.\\d*\\.attn_gate.weight");

    static const std::regex pattern_ssm_dt          ("blk\\.\\d*\\.ssm_dt.bias");
    // ssm_a_log (R4D conv_prep sidecar, llama_model_build_ssm_a_log_sidecars) is ssm_a's shape and split: same head axis
    static const std::regex pattern_ssm_a           ("blk\\.\\d*\\.ssm_a(_log)?");
    static const std::regex pattern_ssm_alpha       ("blk\\.\\d*\\.ssm_alpha.weight");
    static const std::regex pattern_ssm_beta        ("blk\\.\\d*\\.ssm_beta.weight");
    static const std::regex pattern_ssm_beta_alpha  ("blk\\.\\d*\\.ssm_ba.weight");
    // merged [beta | alpha] projection (llama_model_build_ssm_ba_merged, WP_TP_BA_MERGE): two segments, each split like ssm_beta / ssm_alpha
    static const std::regex pattern_ssm_ba_merged   ("blk\\.\\d*\\.ssm_ba_merged(\\.weight)?");
    static const std::regex pattern_ssm_beta_alpha_cat("blk\\.\\d*\\.ssm_beta_alpha.weight");
    static const std::regex pattern_r_cache         ("cache_r_l\\d*");
    static const std::regex pattern_ple_r_cache     ("cache_ple_r_l\\d*");
    static const std::regex pattern_s_cache         ("cache_s_l\\d*");
    // GDN replay log (llama_memory_recurrent, LLAMA_GDN_REPLAY): [k | v | g | b] per row, split head-wise (WP_TP_GDN_REPLAY)
    static const std::regex pattern_gdnlog_cache    ("cache_gdnlog_l\\d*");
    static const std::regex pattern_spk_cache       ("cache_spk_l\\d*");
    static const std::regex pattern_spv_cache       ("cache_spv_l\\d*");
    static const std::regex pattern_spgb_cache      ("cache_spgb_l\\d*");
    static const std::regex pattern_ssm_conv1d      ("blk\\.\\d*\\.ssm_conv1d.weight");
    static const std::regex pattern_ssm_out_weight  ("blk\\.\\d*\\.ssm_out.weight");
    static const std::regex pattern_kda_conv1d      ("blk\\.\\d*\\.ssm_conv1d_(q|k|v)\\.weight");
    static const std::regex pattern_kda_gate_b      ("blk\\.\\d*\\.ssm_(f|g)_b\\.weight");

    static const std::regex pattern_ffn_up_weight     ("blk\\.\\d*\\.ffn_up(_exps)?.weight");
    static const std::regex pattern_ffn_up_bias       ("blk\\.\\d*\\.ffn_up(_exps)?.bias");
    static const std::regex pattern_ffn_gate_weight   ("blk\\.\\d*\\.ffn_gate(_exps)?.weight");
    static const std::regex pattern_ffn_gate_bias     ("blk\\.\\d*\\.ffn_gate(_exps)?.bias");
    static const std::regex pattern_ffn_gate_up_weight("blk\\.\\d*\\.ffn_gate_up(_exps)?.weight");
    static const std::regex pattern_ffn_down_weight   ("blk\\.\\d*\\.ffn_down(_exps)?.weight");
    static const std::regex pattern_ffn_down_bias         ("blk\\.\\d*\\.ffn_down.bias");
    static const std::regex pattern_ffn_down_exps_bias    ("blk\\.\\d*\\.ffn_down_exps.bias");
    static const std::regex pattern_ffn_up_shexp_weight   ("blk\\.\\d*\\.ffn_up_shexp.weight");
    static const std::regex pattern_ffn_gate_shexp_weight ("blk\\.\\d*\\.ffn_gate_shexp.weight");
    static const std::regex pattern_ffn_down_shexp_weight ("blk\\.\\d*\\.ffn_down_shexp.weight");

    static const std::regex pattern_output_weight("output\\.weight");
    static const std::regex pattern_output_bias  ("output\\.bias");

    // NextN / MTP block (draft-mtp speculative decoding, MAD-388 family)
    static const std::regex pattern_nextn_head    ("blk\\.\\d+\\.nextn\\.shared_head_head\\.weight");
    static const std::regex pattern_nextn_mirrored("blk\\.\\d+\\.nextn\\.(eh_proj|embed_tokens|enorm|hnorm|shared_head_norm)\\.weight");

    // ml8 calibration sidecars: `<weight name>.centroids` / `.awq_scale` (MAD-223
    // ml8-4) and `<weight name>.rotation_h_a` / `.rotation_meta` (2026-09-17
    // ML8_FP8 rotation design). All four are tiny per-weight tensors named by
    // appending ".<suffix>" to the parent weight's own name (LLM_TN_IMPL::str),
    // so their tensor_name always has an extra ".<suffix>" trailing the base
    // weight's ".weight" and never matches the base weight's own pattern above
    // (regex_match requires a full match).
    static const std::regex pattern_ml8_sidecar(".*\\.(centroids|awq_scale|rotation_h_a|rotation_meta)");

    struct tensor_config {
        ggml_backend_meta_split_axis axis;

        const ggml_tensor * tensor_axis_0;

        uint32_t il;
        size_t   rotation; // when assigning tensor slices, rotate how the rounding is done for more even allocation

        // Number of leading world devices that may receive rows. Devices at or beyond it get a
        // zero-sized slice. Only the LM head uses this (see n_head_devices); everything else
        // spreads over the whole world.
        size_t   n_devices_eff;
    };

    // Devices allowed to hold the LM head. Under cross-host tensor parallelism this is rank 0's
    // device count, which keeps output.weight off the remote rank entirely: its logits gather
    // (ggml_backend_meta_buffer_get_tensor, AXIS_1) would otherwise have to pull the remote rank's
    // vocab slice across the wire once per token.
    const size_t n_head_devices = ud->n_head_devices == 0 ?
        ud->n_devices : std::min<size_t>(ud->n_head_devices, ud->n_devices);

    auto get_tensor_config_impl = [&](
                const ggml_backend_meta_split_axis axis, const std::string & suffix = "", const std::string & suffix_fallback = "",
                const size_t n_devices_eff_in = 0) -> tensor_config {
        const size_t n_devices_eff = n_devices_eff_in == 0 ? ud->n_devices : n_devices_eff_in;
        // the layers in a tensor can be inhomogeneous, if the pattern is cleanly divided by the number of GPUs there can be aliasing effects,
        //     count only the same type of previous layers to avoid this
        auto get_il_eff = [&](const size_t il){
            size_t ret = 0;
            const bool il_is_recr = hparams.is_recr(il);
            const bool il_is_swa  = hparams.is_swa(il);
            for (size_t il_prev = 0; il_prev < il; il_prev++) {
                ret += hparams.is_recr(il_prev) == il_is_recr && hparams.is_swa(il_prev) == il_is_swa;
            }
            return ret;
        };

        uint32_t il;
        std::string prefix;
        size_t rotation;
        if (tensor_name.substr(0, 4) == "blk.") {
            const size_t length_prefix = tensor_name.find('.', 4);
            GGML_ASSERT(length_prefix != std::string::npos);
            prefix = tensor_name.substr(0, length_prefix + 1);
            il = std::stoull(tensor_name.substr(4, length_prefix));
            const bool is_attn = tensor_name.compare(prefix.size(), 5, "attn_") == 0;
            // attention heads must be on the same device as the KV of the source layer
            rotation = get_il_eff(is_attn ? hparams.kv_source(il) : il) % n_devices_eff;
        } else if (tensor_name.substr(0, 6) == "cache_") {
            const size_t layer_index_start = tensor_name.find("_l", 6);
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff(il) % n_devices_eff;
        } else if (std::regex_match(tensor_name, pattern_paged_cache)) {
            // Paged KV arenas (llama_kv_cache_paged) are named paged_k_l<N> /
            // paged_v_l<N>. Same layer-index extraction as the contiguous
            // cache_*_l<N> tensors above; without this branch they fall to the
            // il == 0 catch-all and every layer is assigned layer 0's config.
            //
            // Match the full regex, NOT a "paged_" prefix: the paged path also
            // creates paged_block_table / paged_context_lens / paged_q_lens /
            // paged_slot_mapping, which carry no layer index. A prefix test sends
            // those here too and the _l search either finds nothing (assert) or
            // finds the "_l" inside "context_lens" and throws in stoull. They are
            // per-sequence metadata and belong in the MIRRORED catch-all.
            const size_t layer_index_start = tensor_name.find("_l", 6);
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff(il) % n_devices_eff;
        } else {
            il = 0;
            rotation = hparams.n_layer() % n_devices_eff;
        }
        const ggml_tensor * tensor_axis_0 = suffix.empty() ? tensor : ud->model->get_tensor((prefix + suffix).c_str());
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = ud->model->get_tensor((prefix + suffix_fallback).c_str());
        }
        GGML_ASSERT(tensor_axis_0 != nullptr);
        return {axis, tensor_axis_0, il, rotation, n_devices_eff};
    };

    auto get_tensor_config = [&]() -> tensor_config {
        if (ud->model->arch == LLM_ARCH_HRM_TEXT || ud->model->arch == LLM_ARCH_METIS16) {
            // aliased cache slots cannot satisfy the meta-split invariants, so replicate all tensors
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, tensor, 0, 0};
        }
        // NextN / MTP block.
        //
        // The MTP block's transformer tensors are named exactly like a trunk dense
        // block (blk.<N>.attn_*, blk.<N>.ffn_*) and its KV cache like any other
        // (cache_{k,v}_l<N>), so they fall through to the patterns below and are
        // split identically: column-parallel Q/K/V + ffn_gate/up, row-parallel
        // attn_output/ffn_down with the usual AllReduce, KV split by head. That is
        // deliberate and is the right layout for drafting: a draft step runs at
        // n_tokens == 1 and is purely weight-bandwidth bound, so MIRRORING the
        // block would double the bytes each GPU reads per step in order to avoid
        // two AllReduces of a single n_embd-wide row (a few KiB). hparams accessors
        // (is_recr / n_ff / n_gqa / n_embd_head_k) are all valid up to n_layer_all-1,
        // so il == n_layer() resolves correctly here.
        //
        // ml8 sidecars (centroids/awq_scale/rotation_h_a/rotation_meta) are all
        // tiny per-weight calibration tensors that every device needs in full
        // regardless of how the parent weight itself is split:
        //   - centroids is the [16, K/64] LUT ml8_mul_mat needs to decode ITS
        //     device-local slice of the ML8_4 weight -- every device that owns
        //     any rows/cols of the weight decodes them with this same LUT.
        //   - awq_scale and rotation_h_a are applied to the ACTIVATION (not
        //     the weight) before the matmul; ggml_backend_meta_get_split_state
        //     handles the actual split-state propagation for the ops that
        //     consume them (GGML_OP_MUL / GGML_OP_ML8_APPLY_ROTATION in
        //     ggml-backend-meta.cpp) and requires them to be MIRRORED there.
        //   - rotation_meta is the [4] i32 sidecar carrying (a_dim, b_dim, ...)
        //     for the block_hadamard rotation kind; read at graph-build time,
        //     never split.
        // Before this rule these all fell through every pattern below (their
        // name is `<weight name>.<suffix>`, never an exact match for the
        // parent weight's own pattern) to the MIRRORED catch-all at the end of
        // this function. Stated explicitly so that isn't an accident of
        // pattern ordering.
        if (std::regex_match(tensor_name, pattern_ml8_sidecar)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // Only the nextn-specific tensors need explicit rules:
        if (std::regex_match(tensor_name, pattern_nextn_head)) {
            // The MTP LM head. Same layout as output.weight -- column-parallel over
            // the vocab, logits gathered once per draft step. It is by far the
            // largest tensor touched by a draft step, so mirroring it would be the
            // single worst placement choice available. Models that omit this tensor
            // fall back to model.output in the graph, which is already AXIS_1, so
            // this keeps both cases on the same layout.
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "", "", n_head_devices);
        }
        if (std::regex_match(tensor_name, pattern_nextn_mirrored)) {
            // Must stay replicated (this is also what the catch-all below would do;
            // stated explicitly so a later pattern cannot capture them by accident):
            //   - eh_proj writes the MTP block's residual stream, which every
            //     downstream norm requires MIRRORED (a per-row op aborts on AXIS_0),
            //   - embed_tokens is a get_rows source and get_rows only supports a
            //     MIRRORED or AXIS_0 table,
            //   - enorm / hnorm / shared_head_norm are norm weights.
            // Together they are a small fraction of the block, so replicating them
            // costs little.
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        if (is_dsv4) {
            if (std::regex_match(tensor_name, pattern_kv_cache) ||
                    std::regex_match(tensor_name, pattern_dsv4_state)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2);
            }
            if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
            }
        }
        if (is_glm5_next) {
            // split the KDA and MLA heads, the MLA latent cache and the indexer stay mirrored
            if (std::regex_match(tensor_name, pattern_kv_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_beta)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight) || std::regex_match(tensor_name, pattern_kda_conv1d)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                    std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
            }
        }
        if (is_dsv4 || is_glm5_next) {
            if (std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                    std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down_shexp.weight");
            }
            if (std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down_shexp.weight");
            }
        }

        // the qsa indexer has one key head and its projections are mirrored, so its cache cannot be split
        if (std::regex_match(tensor_name, pattern_idx_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // the PLE table is model-level and its conv is mirrored, so every device runs the whole conv and needs the whole history
        if (std::regex_match(tensor_name, pattern_ple_r_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // standard attention
        if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        // routed value experts {n_embd, n_embd_v_gqa, n_expert} produce V, so they split like attn_v
        if (std::regex_match(tensor_name, pattern_v_exps_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_q_bias) || std::regex_match(tensor_name, pattern_kv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if ( std::regex_match(tensor_name, pattern_qkv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qk_norm)) {
            return get_tensor_config_impl(tensor->ne[1] == 1 ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_kv_cache) || std::regex_match(tensor_name, pattern_attn_sinks) ||
                std::regex_match(tensor_name, pattern_attn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
        }
        // Paged KV arena. This is a FLAT 1-D allocation, and the paged layout
        // (mt_pagedattn_ops.cuh) interleaves kv_head INSIDE every block, so a
        // contiguous byte range of the arena is NOT "the data for some heads" --
        // it is "all heads for some blocks". Splitting it here therefore does NOT
        // mean what AXIS_0 means for a weight.
        //
        // What it means instead: give each device an arena sized for exactly the
        // KV heads it owns. Each device then treats its own chunk as a COMPLETE
        // arena addressed with its LOCAL n_kv_heads, holding all n_blocks_total
        // blocks for its own heads. The byte sizes are identical either way
        // (n_blocks x heads_local x rest), and nothing ever copies, broadcasts or
        // reduces this tensor across devices -- the meta backend only allocates it
        // and hands out base pointers -- so sizing is the whole contract.
        //
        // get_split_granularity pins the boundary to a whole-head multiple, and
        // ggml_cuda_op_paged_attn_mt asserts k_cur->ne[1] == n_kv_heads, so a
        // mismatch between the arena split and the projection split aborts rather
        // than silently attending to the wrong heads.
        if (std::regex_match(tensor_name, pattern_paged_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }
        if (std::regex_match(tensor_name, pattern_attn_out_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                std::regex_match(tensor_name, pattern_ssm_beta_alpha) || std::regex_match(tensor_name, pattern_ssm_ba_merged) ||
                std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_gdnlog_cache)) {
            // same head split as cache_s_l* (the k/v/g/b rows it logs are split the same way)
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache) ||
                std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache)) {
            if (ud->model->arch == LLM_ARCH_LFM2 || ud->model->arch == LLM_ARCH_LFM2MOE || ud->model->arch == LLM_ARCH_LFM3) {
                // the LFM2 shortconv block runs fully mirrored, so its conv state must be mirrored too
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED, "");
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_bias) || std::regex_match(tensor_name, pattern_ffn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_exps_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_PARTIAL, "ffn_down_exps.weight");
        }

        // output
        if (std::regex_match(tensor_name, pattern_output_weight)) {
            if (is_dsv4) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "", "", n_head_devices);
        }
        if (std::regex_match(tensor_name, pattern_output_bias)) {
            const ggml_tensor * output_weight = ud->model->get_tensor("output.weight");
            GGML_ASSERT(output_weight != nullptr);
            // must follow output.weight's column split exactly, restriction included
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "", "", n_head_devices);
        }

        // everything else
        return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    };

    // if a model has fused tensors they need to be separated into "segments", see the comments on ggml_backend_meta_split_state struct
    auto get_split_segments = [&](int axis, uint32_t il) -> std::vector<std::pair<int64_t, uint32_t>> {
        if (std::regex_match(tensor_name, pattern_gdnlog_cache)) {
            // [k | v | g | b] per replay-log row, in the same head split as the activations it logs and as
            // cache_s_l*: the n_k k-heads split contiguously; the n_v = n_k * ratio v-heads are TILED over
            // them (v head = r*n_k + kh, read by the delta-net kernel as kh = h % n_k), so v, g and b each
            // repeat `ratio` times over the k-head split. Only that tiling is supported (not Qwen3-Next).
            GGML_ASSERT(ud->model->arch != LLM_ARCH_QWEN3NEXT &&
                    "LLAMA_GDN_REPLAY under WP_TP_GDN_REPLAY: the replay log is tiled-v-head only (no qwen3next)");
            const int64_t S     = hparams.ssm_d_state;
            const int64_t n_k   = hparams.ssm_n_group;
            const int64_t n_v   = hparams.ssm_dt_rank;
            GGML_ASSERT(n_k > 0 && n_v % n_k == 0 && tensor->ne[axis] == S*n_k + S*n_v + 2*n_v);
            const uint32_t ratio = (uint32_t) (n_v / n_k);
            return {{S*n_k, 1}, {S*n_k, ratio}, {n_k, ratio}, {n_k, ratio}};
        }
        if (is_glm5_next && std::regex_match(tensor_name, pattern_r_cache)) {
            // the conv state holds the q, k and v windows one after the other
            const int64_t d_inner         = hparams.n_head(il) * hparams.n_embd_head_kda;
            const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * d_inner;
            if (tensor->ne[axis] != 3*conv_state_size) {
                // replay: q, k and v histories [d_inner, window + pending], every column is a block of heads
                GGML_ASSERT(tensor->ne[axis] % (3*d_inner) == 0);
                return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
            }
            return {{conv_state_size, 3}};
        }
        if (is_glm5_next && (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                std::regex_match(tensor_name, pattern_spgb_cache))) {
            // replay pending inputs, per token: k [S_k, H], v [S_v, H], then the gates [S_v, H] and the betas (in element 0)
            const int64_t d_inner = hparams.n_head(il) * hparams.n_embd_head_kda;
            GGML_ASSERT(tensor->ne[axis] % d_inner == 0);
            return {{d_inner, uint32_t(tensor->ne[axis] / d_inner)}};
        }
        // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
        // zonos3 has the qwen35 GDN layout, its attention layers have no fused qkv
        if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                ud->model->arch == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_ZONOS3) {

            // fused full attention layers with Q gate tensors that need n_embd doubled:
            if (!hparams.is_recr(il) && (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias))) {
                const int64_t n_embd      = hparams.n_head(il) * hparams.n_embd_head_k(il) * 2;
                const int64_t n_embd_gqa  = hparams.n_embd_v_gqa(il);
                GGML_ASSERT(hparams.n_embd_k_gqa(il) == n_embd_gqa);
                GGML_ASSERT(tensor->ne[axis] == n_embd + 2*n_embd_gqa);
                return {{n_embd, 1}, {n_embd_gqa, 2}};
            }

            const int64_t head_k_dim = hparams.ssm_d_state;
            const int64_t head_v_dim = hparams.ssm_d_state;
            const int64_t n_k_heads  = hparams.ssm_n_group;
            const int64_t n_v_heads  = hparams.ssm_dt_rank;
            const int64_t key_dim    = head_k_dim * n_k_heads;
            const int64_t value_dim  = head_v_dim * n_v_heads;

            // both Qwen 3 Next and Qwen 3.5 support n_v_heads > n_k_heads but the broadcasting pattern is different:
            //   - Qwen 3 Next: [k0_v0, k0_v1, k1_v2, k1_v3] (this is the default split pattern)
            //   - Qwen 3.5:    [k0_v0, k1_v1, k0_v2, k1_v3] (needs segmenting of V on the scale of K to get the correct pattern)
            if (ud->model->arch == LLM_ARCH_QWEN3NEXT) {
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2}, {value_dim, 1}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    // the replay layouts need the Qwen 3.5 pattern, llama_context keeps Qwen 3 Next on snapshots
                    GGML_ASSERT(tensor->ne[axis] == (2*key_dim + value_dim) * (hparams.ssm_d_conv - 1));
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2}, {value_dim * (hparams.ssm_d_conv - 1), 1}};
                }
            } else {
                const int64_t head_ratio = n_v_heads / n_k_heads;
                if (std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + 2*value_dim);
                    return {{key_dim, 2 + 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*n_v_heads);
                    return {{n_k_heads, 2*head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    GGML_ASSERT(tensor->ne[axis] == 2*key_dim + value_dim);
                    return {{key_dim, 2 + head_ratio}};
                }
                if ((hparams.is_recr(il) && std::regex_match(tensor_name, pattern_attn_gate_weight)) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                    return {{key_dim, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_ba_merged)) {
                    // [beta | alpha] (n_v each): two segments, each split exactly like ssm_beta / ssm_alpha
                    GGML_ASSERT(tensor->ne[axis] == 2 * n_v_heads);
                    return {{n_k_heads, head_ratio}, {n_k_heads, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                        std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                    return {{n_k_heads, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    const int64_t n_conv_ch = 2*key_dim + value_dim;
                    if (tensor->ne[axis] != n_conv_ch * (hparams.ssm_d_conv - 1)) {
                        // replay: [channels, window + pending] per cell, every column is a q, k, v block
                        GGML_ASSERT(tensor->ne[axis] % n_conv_ch == 0);
                        return {{key_dim, uint32_t((2 + head_ratio) * (tensor->ne[axis] / n_conv_ch))}};
                    }
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_s_cache)) {
                    return {{n_k_heads * head_v_dim * head_v_dim, head_ratio}};
                }
                // replay pending inputs, per token: k [S_k, H_k], v [S_v, H_v], then the gates and betas [H_v]
                if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % key_dim == 0);
                    return {{key_dim, uint32_t(tensor->ne[axis] / key_dim)}};
                }
                if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                    GGML_ASSERT(tensor->ne[axis] % n_k_heads == 0);
                    return {{n_k_heads, uint32_t(tensor->ne[axis] / n_k_heads)}};
                }
            }

            // the FFN is the same for Qwen 3 Next and Qwen 3.5:
            if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
                const int64_t n_ff_exp = hparams.n_ff_exp(il);
                GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
                return {{n_ff_exp, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }

        if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
            const int64_t n_embd_q = hparams.n_head(il) * hparams.n_embd_head_k(il);
            const int64_t n_embd_k = hparams.n_embd_k_gqa(il);
            const int64_t n_embd_v = hparams.n_embd_v_gqa(il);
            GGML_ASSERT(tensor->ne[axis] == n_embd_q + n_embd_k + n_embd_v);
            if (n_embd_k == n_embd_v) {
                return {{n_embd_q, 1}, {n_embd_k, 2}};
            }
            // uneven K/V head sizes (e.g. MiMo d_k=192 d_v=128): split K and V as separate
            // segments so each device gets whole heads of both
            return {{n_embd_q, 1}, {n_embd_k, 1}, {n_embd_v, 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias)) {
            const int64_t n_ff = hparams.n_ff(il);
            // some models such as Phi 3 have fused up + gate tensors named "up" tensors, which need to be segmented
            if (tensor->ne[axis] == 2*n_ff) {
                return {{n_ff, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            const int64_t n_ff_exp = hparams.n_ff_exp(il);
            GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
            return {{n_ff_exp, 2}};
        }
        return {{tensor->ne[axis], 1}};
    };

    auto get_split_granularity = [&](int64_t blck_size, uint32_t il, const std::vector<std::pair<int64_t, uint32_t>> & segments) -> std::vector<int64_t> {
        if (std::regex_match(tensor_name, pattern_gdnlog_cache)) {
            // whole heads: k in S-wide k-heads, v in S-wide v-heads, g and b one value per v-head
            const int64_t S = hparams.ssm_d_state;
            return {S, S, 1, 1};
        }
        // for better performance it may make sense to round up blck_size to a higher power of 2 so that more efficient kernels can be used
        if (is_glm5_next && hparams.is_recr(il)) {
            // KDA, each device holds whole heads
            const int64_t head_dim        = hparams.n_embd_head_kda;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight) ||
                    std::regex_match(tensor_name, pattern_kda_conv1d) || std::regex_match(tensor_name, pattern_kda_gate_b) ||
                    std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_qkv};
            }
            if (std::regex_match(tensor_name, pattern_ssm_a) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                return {granularity_qkv / head_dim};
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: channels first, each segment is a single conv column
                const int64_t conv_state_size = (hparams.ssm_d_conv - 1) * hparams.n_head(il) * head_dim;
                const bool    replay          = tensor->ne[0] != 3*conv_state_size;
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache) ||
                    std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return {granularity_qkv * head_dim};
            }
        } else if (is_glm5_next) {
            // MLA, each device holds whole heads
            // an even number of heads per device, the HIP tile FA kernel for D=512 needs an even GQA ratio
            const int64_t granularity_head = std::lcm(std::lcm(hparams.n_embd_head_v_mla(), blck_size) / hparams.n_embd_head_v_mla(), int64_t(2));
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return {granularity_head * hparams.n_embd_head_k_mla()};
            }
            if (std::regex_match(tensor_name, pattern_attn_kv_b_weight)) {
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                return {granularity_head * hparams.n_embd_head_v_mla()};
            }
        } else if (hparams.is_recr(il)) {
            // linear attention
            const int64_t head_dim        = hparams.ssm_d_state;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_attn_gate_weight) ||
                    std::regex_match(tensor_name, pattern_ssm_conv1d) || std::regex_match(tensor_name, pattern_ssm_out_weight) ||
                    std::regex_match(tensor_name, pattern_qkv_gate_weight)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                    std::regex_match(tensor_name, pattern_ssm_ba_merged) ||
                    std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
                return std::vector<int64_t>(segments.size(), 2 * (granularity_qkv / head_dim));
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                // replay: [channels, window + pending], each segment is a single conv column
                const int64_t n_conv_ch = 2*hparams.ssm_n_group*hparams.ssm_d_state + hparams.ssm_d_inner;
                const bool    replay    = tensor->ne[0] != n_conv_ch * (hparams.ssm_d_conv - 1);
                return std::vector<int64_t>(segments.size(), granularity_qkv * (replay ? 1 : hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * head_dim);
            }
            if (std::regex_match(tensor_name, pattern_spk_cache) || std::regex_match(tensor_name, pattern_spv_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_spgb_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
        } else {
            // regular attention
            const uint32_t n_gqa    = hparams.n_gqa(il);
            const uint32_t n_embd_q = n_gqa * hparams.n_embd_head_k(il);

            // to handle head sizes like 80, only increase granularity while it doesn't cause underutilization
            int64_t blck_size_perf = blck_size;
            while (blck_size_perf < 128 && blck_size_perf*ud->n_devices < n_embd_q) {
                blck_size_perf *= 2;
            }

            const int64_t granularity_q    = std::lcm(n_embd_q, blck_size_perf);
            const int64_t granularity_head = granularity_q / hparams.n_embd_head_k(il); // for tensors with one value per head
            if (std::regex_match(tensor_name, pattern_attn_gate_bias)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head};
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                GGML_ASSERT(segments.size() == 1);
                if (is_dsv4) {
                    return {hparams.n_head(il) / hparams.dsv4_o_group_count};
                }
                return {granularity_head};
            }

            if (is_dsv4) {
                if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the grouped output projection requires each device to hold whole groups of heads
                    const int64_t n_head_group = hparams.n_head(il) / hparams.dsv4_o_group_count;
                    return {n_head_group * hparams.n_embd_head_k(il)};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    return {1};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the boundaries must align with wo_a's per-group split, so quant blocks must not straddle groups
                    GGML_ASSERT(hparams.dsv4_o_lora_rank % blck_size == 0);
                    return {hparams.dsv4_o_lora_rank};
                }
            }
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_q_bias)) {
                GGML_ASSERT(segments.size() == 1);
                // some models have Q gate tensors, for those cases the granularity needs to be doubled:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->arch == LLM_ARCH_QWEN4EXP) {
                    return {std::lcm(2*n_embd_q, blck_size_perf)};
                }
                return {granularity_q};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head * hparams.n_embd_head_v(il)};
            }
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                GGML_ASSERT(segments.size() == 1);
                if (tensor->ne[1] == hparams.n_head(il)) {
                    return {granularity_head};
                }
                return {granularity_q};
            }

            const int64_t granularity_kv = granularity_q / n_gqa;
            // the V head size can differ from the K head size (e.g. MiMo d_k=192 d_v=128):
            // align V tensors to whole V heads at the same head-index scale as Q and K so all
            // three stay in lockstep per device
            const int64_t granularity_v  = (granularity_kv / hparams.n_embd_head_k(il)) * hparams.n_embd_head_v(il);
            if (std::regex_match(tensor_name, pattern_kv_weight) ||
                std::regex_match(tensor_name, pattern_v_exps_weight) ||
                std::regex_match(tensor_name, pattern_kv_bias) ||
                std::regex_match(tensor_name, pattern_kv_cache)) {
                GGML_ASSERT(segments.size() == 1);
                const bool is_v = tensor_name.find("attn_v") != std::string::npos || tensor_name.find("cache_v") != std::string::npos;
                return {is_v ? granularity_v : granularity_kv};
            }
            if (std::regex_match(tensor_name, pattern_paged_cache)) {
                GGML_ASSERT(segments.size() == 1);
                // One whole KV head's slice of the flat arena. The paged cache
                // sizes the arena as n_kv_heads x (per-head slice rounded to the
                // quant block), so this division is exact -- see the
                // TENSOR-PARALLEL INVARIANT in llama_kv_cache_paged's ctor.
                const uint32_t n_head_kv = hparams.n_head_kv(il);
                GGML_ASSERT(n_head_kv > 0);
                GGML_ASSERT(tensor->ne[0] % n_head_kv == 0 &&
                        "paged KV arena must be a whole multiple of n_head_kv");
                return {tensor->ne[0] / (int64_t) n_head_kv};
            }
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_bias)) {
                // fused full attention layers need Q gate tensors handled like above:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF || ud->model->arch == LLM_ARCH_CLOVER_MOE ||
                        ud->model->arch == LLM_ARCH_QWEN4EXP) {
                    return {std::lcm(2*n_embd_q, blck_size_perf), granularity_kv};
                }
                if (segments.size() == 3) {
                    // uneven K/V head sizes: per-segment granularity, V aligned to whole V heads
                    return {granularity_q, granularity_kv, granularity_v};
                }
                GGML_ASSERT(segments.size() == 2);
                return {granularity_q, granularity_kv};
            }
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_weight) || std::regex_match(tensor_name, pattern_ffn_gate_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_up_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_weight) ||
                std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
            const int64_t blck_size_perf = std::lcm(blck_size, 128);
            GGML_ASSERT(segments.size() == 1);
            return {blck_size_perf};
        }

        // output (vocab rows): the FP8-WMMA GEMM tiles N by 16 and MMQ prefers
        // 128-row slices, so cut the vocab at a 128 boundary instead of at
        // whatever row the split ratio lands on (72/28 of 248320 = 178790.4).
        if (std::regex_match(tensor_name, pattern_output_weight)) {
            GGML_ASSERT(segments.size() == 1);
            return {std::lcm(blck_size, (int64_t) 128)};
        }

        if (ud->model->arch == LLM_ARCH_STEP35 || ud->model->arch == LLM_ARCH_LAGUNA) {
            GGML_ASSERT(segments.size() == 1);
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                return {hparams.n_head(il) / hparams.n_head_kv(il)};
            }
        }

        // everything else
        GGML_ASSERT(segments.size() == 1);
        return {1};
    };

    ggml_backend_meta_split_state split_state;
    memset(&split_state, 0, sizeof(split_state));
    tensor_config tc = get_tensor_config();
    split_state.axis = tc.axis;
    if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
        const int64_t blck_size = ggml_blck_size(tc.tensor_axis_0->type);

        // The attention group (attn_q/k/v/output and the K/V cache) may be split on its own
        // ratio -- see llama_model_params::tensor_split_attn. These tensors must all use the
        // SAME ratio as each other: attn_q/attn_output determine which heads a device owns and
        // the cache is split at KV-head granularity to match, so a disagreement would leave a
        // device computing heads whose K/V lives on the other card.
        //
        // Everything else (FFN, recurrent/SSM, embeddings, output head) keeps tensor_split.
        // tensor_split_attn() falls back to tensor_split when unset, so the default behaviour
        // is bit-identical to the single-ratio path.
        // GATED BY LAYER TYPE, not by name alone. In hybrid architectures (Qwen3.5/3.8
        // gated-delta-net) the RECURRENT layers carry their own fused attn_qkv
        // projection, which feeds the conv-state path rather than any attention.
        // Matching on the name alone moved that projection onto the attention ratio
        // while its cache_r_l* stayed on tensor_split, and the CONCAT building
        // conv_input then saw two different ratios (measured: node_share 7680 vs
        // src_share 5120 on a 10240 axis) and tripped the meta backend's
        // split-consistency assert at load.
        //
        // Only true attention layers belong to the attention group -- rebalancing the
        // K/V cache and the attention that reads it is the entire point, and a
        // recurrent layer has neither.
        //
        // Use is_recr(), NOT has_kv(): has_kv() returns true for every layer unless
        // n_layer_kv_from_start >= 0, which is a PREFIX mechanism (the first N layers
        // have KV) and is unset for an interleaved hybrid like this one. Gating on it
        // is a silent no-op. is_recr() reads the per-layer bool array and is the idiom
        // already used by get_il_eff() above.
        const bool il_is_attn = tc.il < hparams.n_layer_all && !hparams.is_recr(tc.il);

        const bool is_attn_group = il_is_attn && (
            std::regex_match(tensor_name, pattern_q_weight)         ||
            std::regex_match(tensor_name, pattern_kv_weight)        ||
            std::regex_match(tensor_name, pattern_qkv_weight)       ||
            std::regex_match(tensor_name, pattern_q_bias)           ||
            std::regex_match(tensor_name, pattern_kv_bias)          ||
            std::regex_match(tensor_name, pattern_qkv_bias)         ||
            std::regex_match(tensor_name, pattern_qk_norm)          ||
            std::regex_match(tensor_name, pattern_kv_cache)         ||
            std::regex_match(tensor_name, pattern_paged_cache)      ||
            std::regex_match(tensor_name, pattern_idx_cache)        ||
            std::regex_match(tensor_name, pattern_attn_sinks)       ||
            std::regex_match(tensor_name, pattern_attn_out_weight)  ||
            std::regex_match(tensor_name, pattern_attn_out_bias)    ||
            std::regex_match(tensor_name, pattern_attn_gate_weight));

        const float * tensor_split = is_attn_group ? ud->model->tensor_split_attn()
                                                   : ud->model->tensor_split();
        std::vector<float> tensor_split_scan;
        tensor_split_scan.reserve(ud->n_devices);
        for (size_t j = 0; j < ud->n_devices; j++) {
            tensor_split_scan.push_back(tensor_split == nullptr ? 0.0f : tensor_split[(j + tc.rotation) % ud->n_devices]);
            if (j > 0) {
                tensor_split_scan[j] += tensor_split_scan[j - 1];
            }
        }

        // Rows are distributed over the first tc.n_devices_eff world devices; the ne array is
        // always indexed with the full world stride so the remaining devices keep a zero slice.
        const size_t n_dev_eff = tc.n_devices_eff;
        GGML_ASSERT(n_dev_eff >= 1 && n_dev_eff <= ud->n_devices);
        const std::vector<std::pair<int64_t, uint32_t>> segments = get_split_segments(split_state.axis, tc.il);
        const std::vector<int64_t> granularity = get_split_granularity(blck_size, tc.il, segments);
        for (size_t is = 0; is < segments.size(); is++) {
            llama_tp_split_segment(segments[is].first, granularity[is], tensor_split,
                    ud->n_devices, n_dev_eff, tc.rotation, &split_state.ne[is*ud->n_devices]);
            split_state.nr[is] = segments[is].second;

            // FP8_B128 phase 2: block_fp8_b128 covers 128 CONTIGUOUS elements
            // sharing one scale (ggml_blck_size(FP8_B128) == 128, hence
            // blck_size == 128 above), on whichever axis this tensor is
            // split. A slice boundary that isn't 128-aligned would cut a
            // scale tile in half -- the in-place packer (reads d from row/col
            // 128*(n/128)) and the preshuffle GEMM would silently read the
            // wrong scale for the tail of that tile. Every branch of
            // get_split_granularity above lcm's (implicitly, via blck_size)
            // or explicitly with 128 once blck_size itself is 128, so this
            // should always hold -- assert it rather than let it corrupt
            // results under tensor parallelism.
            // (tensor, not tc.tensor_axis_0: e.g. ssm_dt/ssm_a follow ssm_out.weight's split
            // in head units and are not themselves FP8_B128)
            if (tensor->type == GGML_TYPE_FP8_B128) {
                // segments are expressed in per-arch units (e.g. GDN head slots x repeats);
                // one unit = ne[axis] / sum(segment * repeats) elements
                int64_t units_total = 0;
                for (const auto & seg : segments) {
                    units_total += seg.first * (int64_t) seg.second;
                }
                const int64_t unit_elems = tensor->ne[split_state.axis] / units_total;
                for (size_t j = 0; j < ud->n_devices; j++) {
                    const int64_t ne_j = split_state.ne[is*ud->n_devices + j] * (int64_t) segments[is].second * unit_elems;
                    if (ne_j % 128 != 0) {
                        LLAMA_LOG_ERROR("%s: FP8_B128 tensor %s: segment %zu device %zu slice ne=%" PRId64
                                " (segment %" PRId64 ", granularity %" PRId64 ") is not 128-aligned\n",
                                __func__, ggml_get_name(tensor), is, j, ne_j, segments[is].first, granularity[is]);
                        GGML_ABORT("FP8_B128 tensor split slice is not 128-aligned; "
                                "get_split_granularity must lcm this tensor's granularity with 128");
                    }
                }
            } else if (llama_ml8_is_idx_type(tensor->type)) {
                // ML8_4 / ML8_3 (blck_size QK_ML8=64) pack 64 CONTIGUOUS elements sharing
                // one 4-bit-index block, on whichever axis this tensor is split -- a K-split
                // (AXIS_0) boundary not aligned to 64 would cut a block in half. An N-split
                // (AXIS_1) instead feeds the HIP fp8-WMMA GEMM (mt_ml8_gemm), whose N tile is 16
                // rows wide, so an N-split not aligned to 16 would hand a device a partial tile.
                // get_split_granularity above already lcm's (via blck_size, for K-splits) or is
                // expected to align to 16 (for N-splits), so this should always hold -- assert it
                // rather than let it silently corrupt results under tensor parallelism, exactly
                // like the FP8_B128 check above.
                const int64_t align = (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) ? 64 : 16;
                int64_t units_total = 0;
                for (const auto & seg : segments) {
                    units_total += seg.first * (int64_t) seg.second;
                }
                const int64_t unit_elems = tensor->ne[split_state.axis] / units_total;
                for (size_t j = 0; j < ud->n_devices; j++) {
                    const int64_t ne_j = split_state.ne[is*ud->n_devices + j] * (int64_t) segments[is].second * unit_elems;
                    if (ne_j % align != 0) {
                        LLAMA_LOG_ERROR("%s: ML8_4 tensor %s: segment %zu device %zu slice ne=%" PRId64
                                " (segment %" PRId64 ", granularity %" PRId64 ") is not %" PRId64 "-aligned\n",
                                __func__, ggml_get_name(tensor), is, j, ne_j, segments[is].first, granularity[is], align);
                        GGML_ABORT("ML8_4 tensor split slice is not aligned to the required boundary "
                                "(64 for a K-split, 16 for an N-split); get_split_granularity must "
                                "produce a properly aligned slice for this tensor");
                    }
                }
            }
        }
        split_state.n_segments = segments.size();
    } else {
        memset(split_state.ne, 0, sizeof(split_state.ne));
        split_state.nr[0] = 1;
        split_state.n_segments = 1;
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            GGML_ASSERT(tc.tensor_axis_0 != tensor);
            const ggml_backend_meta_split_state source_split_state = llama_meta_device_get_split_state(tc.tensor_axis_0, userdata);
            GGML_ASSERT(source_split_state.axis >= 0 && source_split_state.axis < GGML_MAX_DIMS);
            for (size_t j = 0; j < ud->n_devices; j++) {
                for (size_t is = 0; is < source_split_state.n_segments; is++) {
                    split_state.ne[j] += source_split_state.ne[is*ud->n_devices + j] * source_split_state.nr[is];
                }
            }
        }
    }
    return split_state;
    GGML_UNUSED(userdata);
}

const char * llm_type_name(llm_type type) {
    switch (type) {
        case LLM_TYPE_14M:           return "14M";
        case LLM_TYPE_17M:           return "17M";
        case LLM_TYPE_22M:           return "22M";
        case LLM_TYPE_33M:           return "33M";
        case LLM_TYPE_47M:           return "47M";
        case LLM_TYPE_60M:           return "60M";
        case LLM_TYPE_70M:           return "70M";
        case LLM_TYPE_80M:           return "80M";
        case LLM_TYPE_109M:          return "109M";
        case LLM_TYPE_137M:          return "137M";
        case LLM_TYPE_140M:          return "140M";
        case LLM_TYPE_149M:          return "149M";
        case LLM_TYPE_160M:          return "160M";
        case LLM_TYPE_190M:          return "190M";
        case LLM_TYPE_220M:          return "220M";
        case LLM_TYPE_230M:          return "230M";
        case LLM_TYPE_250M:          return "250M";
        case LLM_TYPE_256M:          return "256M";
        case LLM_TYPE_270M:          return "270M";
        case LLM_TYPE_335M:          return "335M";
        case LLM_TYPE_350M:          return "350M";
        case LLM_TYPE_360M:          return "360M";
        case LLM_TYPE_395M:          return "395M";
        case LLM_TYPE_410M:          return "410M";
        case LLM_TYPE_450M:          return "450M";
        case LLM_TYPE_475M:          return "475M";
        case LLM_TYPE_558M:          return "558M";
        case LLM_TYPE_700M:          return "700M";
        case LLM_TYPE_770M:          return "770M";
        case LLM_TYPE_780M:          return "780M";
        case LLM_TYPE_950M:          return "950M";
        case LLM_TYPE_0_3B:          return "0.3B";
        case LLM_TYPE_0_5B:          return "0.5B";
        case LLM_TYPE_0_6B:          return "0.6B";
        case LLM_TYPE_0_8B:          return "0.8B";
        case LLM_TYPE_1B:            return "1B";
        case LLM_TYPE_1_2B:          return "1.2B";
        case LLM_TYPE_1_3B:          return "1.3B";
        case LLM_TYPE_1_4B:          return "1.4B";
        case LLM_TYPE_1_5B:          return "1.5B";
        case LLM_TYPE_1_6B:          return "1.6B";
        case LLM_TYPE_1_7B:          return "1.7B";
        case LLM_TYPE_1_8B:          return "1.8B";
        case LLM_TYPE_2B:            return "2B";
        case LLM_TYPE_2_6B:          return "2.6B";
        case LLM_TYPE_2_8B:          return "2.8B";
        case LLM_TYPE_2_9B:          return "2.9B";
        case LLM_TYPE_3B:            return "3B";
        case LLM_TYPE_4B:            return "4B";
        case LLM_TYPE_6B:            return "6B";
        case LLM_TYPE_6_9B:          return "6.9B";
        case LLM_TYPE_7B:            return "7B";
        case LLM_TYPE_8B:            return "8B";
        case LLM_TYPE_9B:            return "9B";
        case LLM_TYPE_10B:           return "10B";
        case LLM_TYPE_11B:           return "11B";
        case LLM_TYPE_12B:           return "12B";
        case LLM_TYPE_13B:           return "13B";
        case LLM_TYPE_14B:           return "14B";
        case LLM_TYPE_15B:           return "15B";
        case LLM_TYPE_16B:           return "16B";
        case LLM_TYPE_20B:           return "20B";
        case LLM_TYPE_26B:           return "26B";
        case LLM_TYPE_27B:           return "27B";
        case LLM_TYPE_30B:           return "30B";
        case LLM_TYPE_31B:           return "31B";
        case LLM_TYPE_32B:           return "32B";
        case LLM_TYPE_34B:           return "34B";
        case LLM_TYPE_35B:           return "35B";
        case LLM_TYPE_36B:           return "36B";
        case LLM_TYPE_40B:           return "40B";
        case LLM_TYPE_65B:           return "65B";
        case LLM_TYPE_70B:           return "70B";
        case LLM_TYPE_120B:          return "120B";
        case LLM_TYPE_142B:          return "142B";
        case LLM_TYPE_236B:          return "236B";
        case LLM_TYPE_290B:          return "290B";
        case LLM_TYPE_314B:          return "314B";
        case LLM_TYPE_405B:          return "405B";
        case LLM_TYPE_456B:          return "456B";
        case LLM_TYPE_671B:          return "671B";
        case LLM_TYPE_SMALL:         return "0.1B";
        case LLM_TYPE_MEDIUM:        return "0.4B";
        case LLM_TYPE_LARGE:         return "0.8B";
        case LLM_TYPE_XL:            return "1.5B";
        case LLM_TYPE_A1_7B:         return "A1.7B";
        case LLM_TYPE_A2_7B:         return "A2.7B";
        case LLM_TYPE_8x7B:          return "8x7B";
        case LLM_TYPE_8x22B:         return "8x22B";
        case LLM_TYPE_16x12B:        return "16x12B";
        case LLM_TYPE_16x3_8B:       return "16x3.8B";
        case LLM_TYPE_10B_128x3_66B: return "10B+128x3.66B";
        case LLM_TYPE_57B_A14B:      return "57B.A14B";
        case LLM_TYPE_816B_A42B:     return "816B.A42B";
        case LLM_TYPE_78B_A3_5B:     return "78B.A3.5B";
        case LLM_TYPE_17B_16E:       return "17Bx16E (Scout)";
        case LLM_TYPE_17B_128E:      return "17Bx128E (Maverick)";
        case LLM_TYPE_A13B:          return "A13B";
        case LLM_TYPE_1B_A400M:      return "1B.A400M";
        case LLM_TYPE_3B_A800M:      return "3B.A800M";
        case LLM_TYPE_7B_A1B:        return "7B.A1B";
        case LLM_TYPE_8B_A1B:        return "8B.A1B";
        case LLM_TYPE_7_9B_A1_3B:    return "7.9B.A1.3B";
        case LLM_TYPE_12B_A2_5B:     return "12B.A2.5B";
        case LLM_TYPE_16B_A1B:       return "16B.A1B";
        case LLM_TYPE_21B_A3B:       return "21B.A3B";
        case LLM_TYPE_24B_A2B:       return "24B.A2B";
        case LLM_TYPE_26B_A4B:       return "26B.A4B";
        case LLM_TYPE_29B_A4B:       return "29B.A4B";
        case LLM_TYPE_30B_A3B:       return "30B.A3B";
        case LLM_TYPE_31B_A3_5B:     return "31B.A3.5B";
        case LLM_TYPE_32B_A9B:       return "32B.A9B";
        case LLM_TYPE_35B_A3B:       return "35B.A3B";
        case LLM_TYPE_48B_A3B:       return "48B.A3B";
        case LLM_TYPE_75B_A9B:       return "75B.A9B";
        case LLM_TYPE_80B_A3B:       return "80B.A3B";
        case LLM_TYPE_A3B:           return "A3B";
        case LLM_TYPE_100B_A6B:      return "100B.A6B";
        case LLM_TYPE_102B_A12B:     return "102B.A12B";
        case LLM_TYPE_106B_A12B:     return "106B.A12B";
        case LLM_TYPE_118B_A8B:      return "118B.A8B";
        case LLM_TYPE_120B_A12B:     return "120B.A12B";
        case LLM_TYPE_122B_A10B:     return "122B.A10B";
        case LLM_TYPE_124B_A5_1B:    return "124B.A5.1B";
        case LLM_TYPE_196B_A11B:     return "196B.A11B";
        case LLM_TYPE_230B_A10B:     return "230B.A10B";
        case LLM_TYPE_428B_A23B:     return "428B.A23B";
        case LLM_TYPE_235B_A22B:     return "235B.A22B";
        case LLM_TYPE_288B_A19B:     return "288B.A19B";
        case LLM_TYPE_300B_A47B:     return "300B.A47B";
        case LLM_TYPE_310B_A15B:     return "310B.A15B";
        case LLM_TYPE_355B_A32B:     return "355B.A32B";
        case LLM_TYPE_397B_A17B:     return "397B.A17B";
        case LLM_TYPE_685B_A37B:     return "685B.A37B";
        case LLM_TYPE_744B_A40B:     return "744B.A40B";
        case LLM_TYPE_2_8T_A50B:     return "2.8T.A50B";
        case LLM_TYPE_320B_A18B:     return "320B.A18B";
        case LLM_TYPE_E2B:           return "E2B";
        case LLM_TYPE_E4B:           return "E4B";
        default:                     return "?B";
    }
}

static const char * llama_expert_gating_func_name(llama_expert_gating_func_type type) {
    switch (type) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX: return "softmax";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID: return "sigmoid";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default:                                    return "unknown";
    }
}

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,       "none"       },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR,     "linear"     },
    { LLAMA_ROPE_SCALING_TYPE_YARN,       "yarn"       },
    { LLAMA_ROPE_SCALING_TYPE_LONGROPE,   "longrope"   },
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type) {
    return LLAMA_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

static llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (llama_rope_scaling_type) kv.first;
        }
    }

    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

static const std::map<llama_rope_section_order, const char *> LLAMA_ROPE_SECTION_ORDERS = {
    { LLAMA_ROPE_SECTION_ORDER_TYXZ, "tyxz" },
    { LLAMA_ROPE_SECTION_ORDER_ZYXT, "zyxt" },
};

std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order) {
    return LLAMA_ROPE_SECTION_ORDERS.at(rope_section_order);
}

static llama_rope_section_order llama_rope_section_order_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SECTION_ORDERS) {
        if (kv.second == name) {
            return kv.first;
        }
    }

    return LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED;
}

// Maps GGUF activation names to the FFN op type used by the graph builders.
static const std::map<std::string, llm_ffn_op_type> LLM_FFN_OP_TYPES_FROM_STRING = {
    { "gelu",              LLM_FFN_GEGLU_ERF },
    { "gelu_python",       LLM_FFN_GEGLU_ERF },
    { "gelu_pytorch_tanh", LLM_FFN_GEGLU     },
    { "gelu_new",          LLM_FFN_GEGLU     },
    { "gelu_fast",         LLM_FFN_GEGLU     },
    { "gelu_accurate",     LLM_FFN_GEGLU     },
    { "gelu_python_tanh",  LLM_FFN_GEGLU     },
    { "geglu",             LLM_FFN_GEGLU     },
    { "silu",              LLM_FFN_SWIGLU    },
    { "swish",             LLM_FFN_SWIGLU    },
    { "swiglu",            LLM_FFN_SWIGLU    },
    { "relu",              LLM_FFN_RELU      },
    { "reglu",             LLM_FFN_REGLU     },
};

// transformers names, "gelu" is the exact (erf) variant
static const std::map<std::string, ggml_unary_op> LLM_CLS_ACT_TYPES_FROM_STRING = {
    { "gelu", GGML_UNARY_OP_GELU_ERF },
    { "silu", GGML_UNARY_OP_SILU     },
    { "tanh", GGML_UNARY_OP_TANH     },
};

llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback) {
    const auto it = LLM_FFN_OP_TYPES_FROM_STRING.find(name);
    if (it != LLM_FFN_OP_TYPES_FROM_STRING.end()) {
        return it->second;
    }
    return fallback;
}

// CPU: ACCEL -> GPU host -> CPU extra -> CPU
static buft_list_t make_cpu_buft_list(const std::vector<llama_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    // add ACCEL buffer types
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            auto * buft = ggml_backend_dev_buffer_type(dev);
            // skip
            if (buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add a host buffer type
    // storing the tensors in a host buffer is useful when the processing of large batches
    // is offloaded to a GPU device, since it reduces the time spent on data transfers
    // generally, this will be done using the first device in the list
    // a better approach would be to handle this on a weight-by-weight basis using the offload_op
    // function of the device to determine if it would benefit from being stored in a host buffer
    if (!no_host) {
        for (const auto & dev : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev);
            if (buft) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    // add extra buffer types
    if (use_extra_bufts) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }

        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(cpu_dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the CPU buffer type
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));
        }
    }

    return buft_list;
}

// GPU: split if LLAMA_SPLIT_MODE_ROW -> GPU
static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
    buft_list_t buft_list;

    // add the device split buffer type if requested and available
    if (split_mode == LLAMA_SPLIT_MODE_ROW) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_split_buffer_type_fn = (ggml_backend_split_buffer_type_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
        if (ggml_backend_split_buffer_type_fn) {
            size_t dev_index = [&]() {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
                    if (ggml_backend_reg_dev_get(reg, i) == dev) {
                        return i;
                    }
                }
                throw std::runtime_error(format("device %s not found in its backend reg", ggml_backend_dev_name(dev)));
            }();
            auto * buft = ggml_backend_split_buffer_type_fn(dev_index, tensor_split);
            if (buft != nullptr) {
                buft_list.emplace_back(dev, buft);
            }
        } else {
            throw std::runtime_error(format("device %s does not support split buffers", ggml_backend_dev_name(dev)));
        }
    }

    // add the device default buffer type
    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    // add the device extra buffer type (if any)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg) {
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    return buft_list;
}

struct llama_model::impl {
    impl() = default;
    ~impl() = default;

    uint64_t n_elements = 0;

    size_t n_bytes = 0;

    std::string desc_str;

    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    // model memory mapped files
    llama_mmaps mappings;

    // objects representing data potentially being locked in memory
    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    // contexts where the model tensors metadata is stored as well as the corresponding buffers:
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;
    std::vector<float> tensor_split_attn_owned;
};

bool llama_prec_policy::apply(ggml_tensor * res, const ggml_tensor * w) const {
    if (!res) {
        return false;
    }

    const ggml_tensor * key = w ? w : res->src[0];
    if (!key) {
        return false;
    }

    bool applied = false;

    const auto it_acc = prec_acc.find(key);
    if (it_acc != prec_acc.end()) {
        applied |= ggml_prec_set_acc(res, it_acc->second);
    }

    const auto it_src1 = prec_src1.find(key);
    if (it_src1 != prec_src1.end()) {
        applied |= ggml_prec_set_src(res, it_src1->second, 1);
    }

    return applied;
}

void llama_prec_policy::load(llama_model_loader & ml, const llama_model & model) {
    std::vector<std::string> tensor_names;
    if (!ml.get_arr(LLM_KV_GENERAL_TENSOR_EXTRA_NAME, tensor_names, false)) {
        return;
    }

    const gguf_context * ctx = ml.metadata;
    const std::string key = ml.llm_kv(LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4);
    const int kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, kid) != GGUF_TYPE_BOOL) {
        throw std::runtime_error(format("%s must be a bool array", key.c_str()));
    }

    const size_t n_values = gguf_get_arr_n(ctx, kid);
    if (n_values != tensor_names.size()) {
        throw std::runtime_error(format(
            "%s tensor/value length mismatch (%zu vs %zu)",
            key.c_str(), tensor_names.size(), n_values));
    }

    // tensors that can not use 4-bit activations, keep src1 at higher precision
    const int8_t * values = (const int8_t *) gguf_get_arr_data(ctx, kid);
    std::unordered_set<std::string> want;
    for (size_t i = 0; i < n_values; ++i) {
        if (values[i] == 0) {
            want.insert(tensor_names[i]);
        }
    }

    // resolve names to tensor pointers
    for (const auto & [name, w] : model.tensors_by_name) {
        if (want.count(name)) {
            prec_src1.emplace(w, GGML_PREC_Q8);
        }
    }
}

llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_unique<impl>()) {
    if (params.tensor_split != nullptr) {
        // llama_model_params stores tensor_split as a borrowed pointer, but the model
        // may need it later for tensor-parallel KV-cache split metadata.
        pimpl->tensor_split_owned.assign(params.tensor_split, params.tensor_split + llama_max_devices());
        this->params.tensor_split = pimpl->tensor_split_owned.data();
    }
    if (params.tensor_split_attn != nullptr) {
        pimpl->tensor_split_attn_owned.assign(params.tensor_split_attn, params.tensor_split_attn + llama_max_devices());
        this->params.tensor_split_attn = pimpl->tensor_split_attn_owned.data();
    }
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
}

llama_model::~llama_model() {
    for (auto * lora : loras) {
        delete lora;
    }
    // MAD-406: the ssm_a_log sidecar buffer/context are this model's own
    // allocation (not owned by ml/pimpl's weight contexts) -- see
    // llama_model_build_ssm_a_log_sidecars.
    if (ssm_a_log_buf) {
        ggml_backend_buffer_free(ssm_a_log_buf);
    }
    if (ssm_a_log_ctx) {
        ggml_free(ssm_a_log_ctx);
    }
    // moe_v1 expert arenas (llama_model_build_ml8_moe_arenas): one ctx + buffer per fused layer.
    for (ggml_backend_buffer_t b : ml8_moe_bufs) {
        ggml_backend_buffer_free(b);
    }
    for (ggml_context * c : ml8_moe_ctxs) {
        ggml_free(c);
    }
    // same reasoning, for the merged ssm_beta/alpha weights -- see llama_model_build_ssm_ba_merged
    if (ssm_ba_buf) {
        ggml_backend_buffer_free(ssm_ba_buf);
    }
    if (ssm_ba_ctx) {
        ggml_free(ssm_ba_ctx);
    }
    // MAD-LAB: borrowed-head copy (llama_model_localize_borrowed_head)
    if (borrowed_head_buf) {
        ggml_backend_buffer_free(borrowed_head_buf);
    }
    if (borrowed_head_ctx) {
        ggml_free(borrowed_head_ctx);
    }
}

void llama_model_base::load_stats(llama_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes = ml.n_bytes;
}

void llama_model_base::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            // only the string arrays listed here are kept, see llama_model_meta_arr_str()
            static const char * const kept_prefixes[] = { "tokenizer.tts_dict" };
            const std::string arr_name = gguf_get_key(ctx, i);
            const bool is_kept = std::any_of(std::begin(kept_prefixes), std::end(kept_prefixes), [&](const char * prefix) {
                return arr_name.rfind(prefix, 0) == 0;
            });
            if (is_kept && gguf_get_arr_type(ctx, i) == GGUF_TYPE_STRING) {
                auto & arr = gguf_kv_arr[arr_name];
                const size_t n = gguf_get_arr_n(ctx, i);
                arr.reserve(n);
                for (size_t j = 0; j < n; j++) {
                    arr.emplace_back(gguf_get_arr_str(ctx, i, j));
                }
            }
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    load_hparams_hadamard(ml);

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);
    ml.get_key("weight_pager.routed_experts_external", routed_experts_external, false);

    // tensor-parallel shard metadata (absent in ordinary models: tp_world stays 1)
    ml.get_key("tp.world", hparams.tp_world, false);
    ml.get_key("tp.rank",  hparams.tp_rank,  false);
    if (hparams.tp_world > 1) {
        if (hparams.tp_rank >= hparams.tp_world) {
            throw std::runtime_error(format("tensor-parallel shard: tp.rank=%u must be < tp.world=%u",
                        hparams.tp_rank, hparams.tp_world));
        }
        const char * env_rank = std::getenv("GGML_TP_RANK");
        if (env_rank == nullptr || *env_rank == '\0' ||
                (uint32_t) std::strtoul(env_rank, nullptr, 10) != hparams.tp_rank) {
            throw std::runtime_error(format(
                        "tensor-parallel shard has tp.rank=%u but GGML_TP_RANK=%s; "
                        "set GGML_TP_RANK=%u for this process",
                        hparams.tp_rank, env_rank != nullptr ? env_rank : "(unset)", hparams.tp_rank));
        }
    }

    // everything past this point is not vocab-related
    // for CLIP models, we only need to load tensors, no hparams
    if (hparams.vocab_only || ml.get_arch() == LLM_ARCH_CLIP) {
        return;
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,          hparams.n_ctx_train);
    ml.get_key(LLM_KV_VOCAB_SIZE_OUT,          hparams.n_vocab_out_impl, false);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,        hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,    hparams.n_embd_out_impl, false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn,     false);
    ml.get_key(LLM_KV_POOLING_TYPE,            hparams.pooling_type,    false);
    ml.get_key(LLM_KV_CLASSIFIER_POOLING_TYPE, hparams.pooling_type_cls, false);
    ml.get_key(LLM_KV_CLASSIFIER_FREE_GUIDANCE, hparams.classifier_free_guidance, false);
    std::string act_cls;
    if (ml.get_key(LLM_KV_CLASSIFIER_ACTIVATION, act_cls, false)) {
        const auto it = LLM_CLS_ACT_TYPES_FROM_STRING.find(act_cls);
        GGML_ASSERT(it != LLM_CLS_ACT_TYPES_FROM_STRING.end() && "unsupported classifier activation");
        hparams.act_cls = it->second;
    }
    ml.get_key(LLM_KV_BLOCK_COUNT,             hparams.n_layer_all);
    GGML_ASSERT(hparams.n_layer_all > 0 && hparams.n_layer_all <= LLAMA_MAX_LAYERS);
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,    hparams.n_layer_nextn,   false);
    GGML_ASSERT(hparams.n_layer_nextn <= hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_COUNT,            hparams.n_expert,        false);
    std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    if (arch == LLM_ARCH_HUNYUAN_VL || arch == LLM_ARCH_HUNYUAN_DENSE) {
        if (hparams.n_expert <= 1) {
            hparams.n_expert = 0;
            std::fill(hparams.n_expert_used_arr.begin(), hparams.n_expert_used_arr.end(), 0);
        }
    }

    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        ml.get_key(LLM_KV_FEATURES_LENGTH,  hparams.n_embd);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd_out_impl);

        ml.get_key(LLM_KV_POSNET_EMBEDDING_LENGTH, hparams.posnet.n_embd);
        ml.get_key(LLM_KV_POSNET_BLOCK_COUNT,      hparams.posnet.n_layer);

        ml.get_key(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, hparams.convnext.n_embd);
        ml.get_key(LLM_KV_CONVNEXT_BLOCK_COUNT,      hparams.convnext.n_layer);

        GGML_ASSERT(hparams.posnet.n_layer   <= hparams.n_layer_all);
        GGML_ASSERT(hparams.convnext.n_layer <= hparams.n_layer_all);
    }

    // models may route a different number of experts per layer, so validate the maximum
    uint32_t n_expert_used_max = hparams.n_expert_used_max();

    GGML_ASSERT(hparams.n_expert <= LLAMA_MAX_EXPERTS);
    GGML_ASSERT(n_expert_used_max <= hparams.n_expert);
    if (hparams.n_expert > 0) {
        GGML_ASSERT(n_expert_used_max > 0);
        GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
        if (hparams.n_expert_groups > 1) {
            GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
            GGML_ASSERT(hparams.n_group_used > 0);
            GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
        }
    } else {
        GGML_ASSERT(n_expert_used_max == 0);
        GGML_ASSERT(hparams.n_expert_groups == 0);
    }

    std::fill(hparams.n_head_arr.begin(),       hparams.n_head_arr.end(),       0);
    std::fill(hparams.n_head_kv_arr.begin(),    hparams.n_head_kv_arr.end(),    0);
    std::fill(hparams.n_ff_arr.begin(),         hparams.n_ff_arr.end(),         0);
    std::fill(hparams.n_ff_exp_arr.begin(),     hparams.n_ff_exp_arr.end(),     0);

    std::fill(hparams.rope_sections.begin(), hparams.rope_sections.end(), 0);
    std::fill(hparams.rope_pattern.begin(),  hparams.rope_pattern.end(), 1);
    std::fill(hparams.is_swa_impl.begin(),   hparams.is_swa_impl.end(), 0);
    std::fill(hparams.is_recr_impl.begin(),  hparams.is_recr_impl.end(),  llm_arch_is_recurrent(ml.get_arch()) ? 1 : 0);
    std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 0);
    std::iota(hparams.kv_source_impl.begin(), hparams.kv_source_impl.end(), 0);

    std::fill(hparams.xielu_alpha_n.begin(), hparams.xielu_alpha_n.end(), 0.0f);
    std::fill(hparams.xielu_alpha_p.begin(), hparams.xielu_alpha_p.end(), 0.0f);
    std::fill(hparams.xielu_beta.begin(),    hparams.xielu_beta.end(), 0.0f);
    std::fill(hparams.xielu_eps.begin(),     hparams.xielu_eps.end(), 0.0f);

    std::fill(hparams.swiglu_clamp_exp.begin(),   hparams.swiglu_clamp_exp.end(),   0.0f);
    std::fill(hparams.swiglu_clamp_shexp.begin(), hparams.swiglu_clamp_shexp.end(), 0.0f);
    std::fill(hparams.swiglu_clamp.begin(),       hparams.swiglu_clamp.end(),       0.0f);

    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer_all, false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer_all, false);

    // Populate deepstack_mapping_arr - initialized to -1 (no deepstack)
    std::fill(hparams.deepstack_mapping_arr.begin(), hparams.deepstack_mapping_arr.end(), -1);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer_all, false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    std::string rope_section_order("tyxz");
    ml.get_key(LLM_KV_ROPE_SECTION_ORDER, rope_section_order, false);
    hparams.rope_section_order = llama_rope_section_order_from_string(rope_section_order);
    if (hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED) {
        throw std::runtime_error("unknown rope section order: " + rope_section_order);
    }

    // TODO: Handle SWA metadata similarly when models start implementing it
    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR,      hparams.rope_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,            hparams.rope_scaling_alpha, false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_EXT_FACTOR,  hparams.yarn_ext_factor,    false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_ATTN_FACTOR, hparams.yarn_attn_factor,   false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_FAST,   hparams.yarn_beta_fast,     false);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   hparams.yarn_beta_slow,     false);

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot_full = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

        if (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_DECI || arch == LLM_ARCH_FALCON || arch == LLM_ARCH_LLAMA_EMBED) {
            if (hparams.n_rot_full != hparams.n_embd_head_k_full) {
                throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot_full, hparams.n_embd_head_k_full));
            }
        }
    } else {
        hparams.n_rot_full = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    // head size and n_rot for SWA layers
    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // for classifier models
    ml.get_arr(LLM_KV_CLASSIFIER_OUTPUT_LABELS, classifier_labels, false);
    if (!classifier_labels.empty()) {
        hparams.n_cls_out = classifier_labels.size();
    }

    // for decision models
    ml.get_arr(LLM_KV_DECISION_LABELS, decision_labels, false);

    // per-arch hparams
    load_arch_hparams(ml);

    // Stage GGUFs written by wp-stage-split carry their pipeline band as
    // metadata. Adopt it when the caller did not pass one explicitly. Files
    // without these keys take the legacy path byte-identically.
    if (params.pipeline_layer_first == -1 && params.pipeline_layer_last == -1) {
        int32_t kv_first = -1;
        int32_t kv_last  = -1;
        const bool has_first = ml.get_key("pipeline.layer_first", kv_first, false);
        const bool has_last  = ml.get_key("pipeline.layer_last",  kv_last,  false);
        if (has_first != has_last) {
            throw std::runtime_error(format(
                "pipeline: stage GGUF has only one of pipeline.layer_first/pipeline.layer_last; refusing to load"));
        }
        if (has_first) {
            params.pipeline_layer_first = kv_first;
            params.pipeline_layer_last  = kv_last;
            LLAMA_LOG_WARN("%s: pipeline band adopted from GGUF metadata: layers [%d, %d]\n",
                           __func__, kv_first, kv_last);
        }
    }

    pimpl->n_bytes = ml.n_bytes;

    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();

    pimpl->ftype = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = llama_model_rope_type(this);

    if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ && hparams.n_pos_per_embd() != 4) {
        throw std::runtime_error("rope section order " + llama_rope_section_order_name(hparams.rope_section_order) + " requires M-RoPE");
    }
}

void llama_model_base::load_vocab(llama_model_loader & ml) {
    const auto kv = LLM_KV(arch);

    vocab.load(ml, kv);
}

// WP_RESIDENT_DENSE: when "1", the weight pager keeps DENSE weights VRAM-
// resident and pages ONLY routed-expert tensors. Default off. Both the
// buffer-allocation filter (is_paged_weight) and the pager-catalog population
// MUST use the same routed-expert predicate below, or a tensor left out of
// one but not the other ends up never-allocated-never-loaded (garbage).
static bool wp_resident_dense_enabled() {
    const char * v = std::getenv("WP_RESIDENT_DENSE");
    return v != nullptr && v[0] == '1';
}

// True iff `name` is a consolidated routed-expert tensor
// (ffn_{up,gate,down}_exps). Same detection that sets
// llama_weight_page_info::is_expert at load.
static bool wp_is_routed_expert(const char * name) {
    // Single definition, shared with the router's placement patterns, so the
    // two can never drift apart.
    return wp::is_routed_expert_name(name);
}

static int wp_find_device_index_by_name(const std::vector<llama_device> & devices, const char * name) {
    if (name == nullptr || name[0] == '\0') {
        return -1;
    }
    for (size_t i = 0; i < devices.size(); ++i) {
        if (std::strcmp(ggml_backend_dev_name(devices[i].dev), name) == 0) {
            return (int) i;
        }
    }
    return -1;
}

// Index of the device with the most free VRAM, skipping `exclude` (-1 = none). Ties keep list order.
// Returns `exclude` when no other device exists.
static int wp_most_free_device(const std::vector<llama_device> & devices, int exclude) {
    int best = exclude;
    size_t best_free = 0;
    for (size_t i = 0; i < devices.size(); ++i) {
        if ((int) i == exclude) {
            continue;
        }
        size_t free = 0;
        size_t total = 0;
        ggml_backend_dev_memory(devices[i].dev, &free, &total);
        if (best < 0 || best == exclude || free > best_free) {
            best = (int) i;
            best_free = free;
        }
    }
    return best;
}

// Paging device: main_gpu when it names a device, else the device with the most free VRAM.
static int wp_select_paging_device_index(const llama_model_params & params, const std::vector<llama_device> & devices) {
    if (devices.empty()) {
        return -1;
    }
    if (params.main_gpu >= 0 && params.main_gpu < (int) devices.size()) {
        return params.main_gpu;
    }
    return wp_most_free_device(devices, -1);
}

static std::vector<int> wp_select_resident_device_indices(const llama_model_params & params,
                                                          const std::vector<llama_device> & devices,
                                                          int paging_idx) {
    if (devices.empty()) {
        return {};
    }
    const char * requested = params.weight_paging_resident_device
        ? params.weight_paging_resident_device
        : "auto";
    if (std::strcmp(requested, "auto") != 0) {
        const char * comma = std::strchr(requested, ',');
        if (comma == nullptr) {
            int idx = wp_find_device_index_by_name(devices, requested);
            if (idx >= 0) {
                return { idx };
            }
            LLAMA_LOG_WARN("%s: resident device '%s' not found; falling back to paging device\n",
                           __func__, requested);
            return { paging_idx };
        }

        std::vector<int> result;
        std::stringstream names(requested);
        std::string name;
        while (std::getline(names, name, ',')) {
            int idx = wp_find_device_index_by_name(devices, name.c_str());
            if (idx < 0) {
                LLAMA_LOG_WARN("%s: resident device '%s' not found; ignoring it\n",
                               __func__, name.c_str());
            } else if (idx == paging_idx) {
                LLAMA_LOG_WARN("%s: resident device '%s' is the paging device; ignoring it\n",
                               __func__, name.c_str());
            } else if (std::find(result.begin(), result.end(), idx) == result.end()) {
                result.push_back(idx);
            }
        }
        return result;
    }
    // auto: the non-paging device with the most free VRAM (list order breaks ties).
    return { wp_most_free_device(devices, paging_idx) };
}

// Default VRAM headroom kept free on the FFN-island device before the
// preflight vetoes the placement. Overridable via WP_FFN_ISLAND_RESERVE_MB.
static const size_t WP_FFN_ISLAND_RESERVE_MB_DEFAULT = 1024;

static size_t wp_ffn_island_reserve_bytes() {
    size_t reserve_mb = WP_FFN_ISLAND_RESERVE_MB_DEFAULT;
    if (const char * e = std::getenv("WP_FFN_ISLAND_RESERVE_MB")) {
        long v = std::strtol(e, nullptr, 10);
        if (v > 0) {
            reserve_mb = (size_t) v;
        }
    }
    return reserve_mb * 1024ull * 1024ull;
}

// Headroom kept free on the island device when FILLING it with resident expert
// blocks. Deliberately much larger than the island-role reserve above: that one
// only guards a few hundred MB of norms and shared experts, whereas the fill
// will happily consume every free byte on a device that must still host the
// attention island, lm_head, the KV cache, compute buffers and any draft model
// -- none of which are allocated until after load_tensors returns, and the KV
// cache in particular depends on a context length that is not known here.
//
// So "auto" cannot be provably safe; it is a starting point. Tune with
// WP_RESIDENT_EXPERTS_RESERVE_MB, or pin an explicit size/block list once the
// real footprint is known.
static const size_t WP_RESIDENT_EXPERTS_RESERVE_MB_DEFAULT = 4096;

static size_t wp_resident_experts_reserve_bytes() {
    size_t reserve_mb = WP_RESIDENT_EXPERTS_RESERVE_MB_DEFAULT;
    if (const char * e = std::getenv("WP_RESIDENT_EXPERTS_RESERVE_MB")) {
        long v = std::strtol(e, nullptr, 10);
        if (v >= 0) {
            reserve_mb = (size_t) v;
        }
    }
    return reserve_mb * 1024ull * 1024ull;
}

// Sentinel meaning "no FFN-island device"; a valid device index is always >= 0.
static const int WP_NO_FFN_ISLAND = -1;

// Resolve the FFN-island device role: a second GPU that hosts the shared
// expert + FFN-island dense tensors, separate from the paging device.
// See wp::build_router_overrides island_buft parameter.
static int wp_select_ffn_island_device_index(const llama_model_params & params,
                                              const std::vector<llama_device> & devices,
                                              int paging_idx,
                                              const std::vector<int> & resident_indices) {
    if (devices.empty()) {
        return WP_NO_FFN_ISLAND;
    }
    const char * requested = params.weight_paging_ffn_island_device;
    if (requested == nullptr || requested[0] == '\0') {
        requested = std::getenv("WP_FFN_ISLAND_DEVICE");
    }
    if (requested == nullptr || requested[0] == '\0' ||
        std::strcmp(requested, "off") == 0 || std::strcmp(requested, "none") == 0) {
        return WP_NO_FFN_ISLAND;
    }

    int idx = WP_NO_FFN_ISLAND;
    if (std::strcmp(requested, "auto") == 0) {
        if (resident_indices.empty()) {
            return WP_NO_FFN_ISLAND;
        }
        // auto: the resident device with the most free VRAM (list order breaks ties).
        idx = resident_indices[0];
        size_t best_free = 0;
        for (int r : resident_indices) {
            size_t free = 0;
            size_t total = 0;
            ggml_backend_dev_memory(devices[r].dev, &free, &total);
            if (r == resident_indices[0] || free > best_free) {
                idx = r;
                best_free = free;
            }
        }
    } else {
        idx = wp_find_device_index_by_name(devices, requested);
        if (idx < 0) {
            LLAMA_LOG_WARN("%s: FFN-island device '%s' not found; disabling FFN-island role\n",
                           __func__, requested);
            return WP_NO_FFN_ISLAND;
        }
    }

    if (idx == paging_idx) {
        LLAMA_LOG_WARN("%s: FFN-island device resolves to the paging device; role would be a no-op, disabling\n",
                       __func__);
        return WP_NO_FFN_ISLAND;
    }
    return idx;
}

// FP8_B128 phase 2 (design 2026-09-17, §5 point 3): every weight that
// consumes the SAME activation (an "input group": {attn_qkv, attn_gate},
// {ffn_gate, ffn_up}, {attn_q, attn_k, attn_v}) is rotated by the converter
// with the SAME factor. build_lora_mm's per-graph-build memo (see
// fp8_qrot_memo / build_ml8_or_mul_mat in llama-ml8-registry.h) depends on
// this: it builds ONE GGML_OP_FP8_QUANT_ROT node keyed off the shared input
// tensor and feeds it to every group member's GEMM, so a group whose
// members disagree on rotation would silently compute wrong results for
// every member but whichever happens to reach build_lora_mm first. Catch
// that here, once, at load time.
//
// Originally FP8_B128-only; generalized to also cover GGML_TYPE_ML8_FP8
// weights once build_ml8_or_mul_mat's default (non-WP_ML8_FP8_LEGACY) path
// started routing ML8_FP8 through the same memoized quant_rot node (G=32),
// and again to cover GGML_TYPE_ML8_4 weights for tensor-parallel support
// (MAD-223 G.4.b): the registry shares one rotation node per input group
// regardless of which quantized weight format reads it, so the "every group
// member must share one rotation" invariant applies identically regardless
// of which weight format is in play, so a single pair of weights is only
// ever checked against ITS OWN type (mixed-type pairs within one group are
// not a case this converter produces).
//
// This must run AFTER load_all_data(): load_ml8_sidecars/register_ml8_weight
// (qwen35.cpp) run during load_arch_tensors, before ANY tensor data --
// including the sidecar tensors' own bytes -- has been read from disk, so
// rotation_h_a's data isn't valid yet at that point. By the time
// llama_model_base::load_tensors calls this (right before it returns), every
// resident tensor's backing buffer has been populated, so
// ggml_backend_tensor_get is safe to use even under the meta backend, where
// sidecars are MIRRORED (see llama_meta_device_get_split_state's
// pattern_ml8_sidecar handling above) and therefore this rank's copy is a
// complete, valid comparison for every device.
static void llama_model_validate_fp8_rotation_groups(llama_model & model) {
    // Returns `name` iff it names an FP8_B128, ML8_FP8, or ML8_4 tensor, else
    // nullptr -- every other case (missing, or present but some other type
    // such as Q8_0, which is how the converter stores tensors that fail the
    // N%128/K%128 alignment check) is "nothing to validate here". ML8_4 was
    // added alongside FP8_B128 tensor-parallel support: the registry shares
    // one rotation node per input group (e.g. {attn_qkv, attn_gate},
    // {ffn_gate, ffn_up}) regardless of which quantized weight format reads
    // it, so the "every group member must share one rotation" invariant
    // below applies to ML8_4 groups identically.
    const auto fp8_or_ml8_rotated_weight = [&](const std::string & name) -> const ggml_tensor * {
        const ggml_tensor * t = model.get_tensor(name.c_str());
        return (t && (t->type == GGML_TYPE_FP8_B128 || t->type == GGML_TYPE_ML8_FP8 ||
                      llama_ml8_is_idx_type(t->type))) ? t : nullptr;
    };

    // Bytewise-compare two tensors' resident data. Reads through
    // ggml_backend_tensor_get so this is correct whether the tensor lives in
    // host or device memory.
    const auto bytewise_equal = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
        if (a == nullptr || b == nullptr) {
            return a == b;
        }
        const size_t na = ggml_nbytes(a);
        const size_t nb = ggml_nbytes(b);
        if (na != nb) {
            return false;
        }
        std::vector<uint8_t> ba(na), bb(nb);
        ggml_backend_tensor_get(a, ba.data(), 0, na);
        ggml_backend_tensor_get(b, bb.data(), 0, nb);
        return ba == bb;
    };

    const auto check_pair = [&](const std::string & name_a, const std::string & name_b) {
        const ggml_tensor * wa = fp8_or_ml8_rotated_weight(name_a);
        const ggml_tensor * wb = fp8_or_ml8_rotated_weight(name_b);
        if (wa == nullptr || wb == nullptr) {
            return; // one/both absent or not FP8_B128/ML8_FP8/ML8_4 -- nothing to enforce for this pair
        }
        if (wa->type != wb->type) {
            return; // not a same-format group -- the converter never mixes formats within a group
        }
        if (wa->buffer == nullptr || wb->buffer == nullptr) {
            // Not resident yet (e.g. weight paging left it for the pager, or
            // this is a no_alloc estimation pass with no backing data at
            // all) -- nothing readable to compare. The caller only invokes
            // this after load_all_data() for the normal resident-weights
            // path this design targets (see llama_model_base::load_tensors).
            return;
        }

        const ml8_sidecars * sa = model.ml8_reg.find(wa);
        const ml8_sidecars * sb = model.ml8_reg.find(wb);

        const bool kron_a = sa && sa->rotation_h_a != nullptr;
        const bool kron_b = sb && sb->rotation_h_a != nullptr;
        const bool bh_a   = sa && sa->rotation_block_hadamard;
        const bool bh_b   = sb && sb->rotation_block_hadamard;
        const int64_t bdim_a = sa ? sa->rotation_b_dim : 0;
        const int64_t bdim_b = sb ? sb->rotation_b_dim : 0;

        if (kron_a != kron_b || bh_a != bh_b || bdim_a != bdim_b) {
            GGML_ABORT("FP8 rotation mismatch: '%s' and '%s' consume the same activation "
                       "(input group) but were converted with different rotation_meta "
                       "(kronecker=%d/%d, block_hadamard=%d/%d, b_dim=%" PRId64 "/%" PRId64 "). "
                       "Every weight in an input group must share one rotation -- re-run the "
                       "fp8_b128 converter.",
                       name_a.c_str(), name_b.c_str(), (int) kron_a, (int) kron_b,
                       (int) bh_a, (int) bh_b, bdim_a, bdim_b);
        }
        if (kron_a && !bytewise_equal(sa->rotation_h_a, sb->rotation_h_a)) {
            GGML_ABORT("FP8 rotation mismatch: '%s.rotation_h_a' and '%s.rotation_h_a' differ "
                       "byte-for-byte -- every weight in an input group must share one rotation "
                       "factor -- re-run the fp8_b128 converter.",
                       name_a.c_str(), name_b.c_str());
        }
        // Proven identical: make b's sidecar point at a's h_a tensor so the
        // graph-build quant_rot memo (keyed on the h_a pointer, see
        // fp8_qrot_key) shares ONE FP8_QUANT_ROT node across the group.
        // Measured 2026-09-18 (rocprofv3, ml84-single, 8k prefill): 272
        // ml8_fused_rot_quant launches per ubatch instead of 128 before this.
        if (kron_a && sa->rotation_h_a != sb->rotation_h_a) {
            ml8_sidecars * sb_mut = model.ml8_reg.find_mut(wb);
            sb_mut->rotation_h_a = sa->rotation_h_a;
        }
    };

    for (uint32_t il = 0; il < model.hparams.n_layer_all; il++) {
        const std::string prefix = "blk." + std::to_string(il) + ".";
        check_pair(prefix + "attn_qkv.weight", prefix + "attn_gate.weight");
        check_pair(prefix + "ffn_gate.weight",  prefix + "ffn_up.weight");
        check_pair(prefix + "attn_q.weight",    prefix + "attn_k.weight");
        check_pair(prefix + "attn_q.weight",    prefix + "attn_v.weight");
    }
}

// MAD-406 (R4D GDN conv_prep, task 1). Every GDN (recurrent) layer's ssm_a
// leaf already holds -exp(A_log) folded in at conversion time (see
// LLM_TENSOR_SSM_A_NOSCAN's arch comment and qwen35.cpp build_layer_attn_
// linear's "gate = -A_log.exp() * softplus" comment) -- that is what ggml's
// own (non-R4D) GDN path wants, computed as a plain MUL against a leaf.
// libr4d's r4d_gdn_conv_prep_w4_h128_bf16 (r4d_gdn_conv_w4_h128_bf16.hip)
// wants the OTHER thing: the raw A_log, and computes exp(A_log) itself
// on-device. Since A_log = log(-ssm_a) and ssm_a is, by construction,
// strictly negative (it is -exp(x) for real x), this recovers A_log once,
// on the host, right after ssm_a's own bytes are resident -- same timing
// as llama_model_validate_fp8_rotation_groups above (after load_all_data,
// before load_tensors returns), for the same reason: reading ssm_a's data
// via ggml_backend_tensor_get is only valid once its buffer is populated.
//
// One shared ggml_context/buffer holds every layer's sidecar (mirrors the
// ml8 registry's sidecar tensors and the rope-factor pattern elsewhere in
// this file: a small derived tensor lives beside the weight it derives
// from, on the same buffer type/device, rather than growing a whole new
// per-tensor context). Skipped entirely (ctx/buf stay null) when the model
// has no GDN layers or no arch this sidecar is wired for -- ssm_a_log stays
// nullptr on every layer, and every consumer (the conv_prep fusion
// detector) already treats a null sidecar as "not available" and declines.
static void llama_model_build_ssm_a_log_sidecars(llama_model & model) {
    const llm_arch arch = model.arch;
    if (arch != LLM_ARCH_QWEN35 && arch != LLM_ARCH_QWEN35MOE && arch != LLM_ARCH_QWEN3NEXT) {
        return; // the only arches this sidecar is verified against today
    }
    // split-mode tensor: the sidecar is allocated from ssm_a's meta buffer type, so blk.N.ssm_a_log is split like
    // ssm_a (pattern_ssm_a); the gather (get_tensor) of ssm_a and the scatter (set_tensor) of the sidecar are per-device

    // Pass 1: which layers actually have a resident ssm_a leaf (recurrent/
    // GDN layers only -- attention layers in these hybrid arches have none).
    std::vector<uint32_t> gdn_layers;
    gdn_layers.reserve(model.hparams.n_layer_all);
    for (uint32_t il = 0; il < model.layers.size(); il++) {
        const ggml_tensor * a = model.layers[il].ssm_a;
        if (a != nullptr && a->buffer != nullptr) {
            gdn_layers.push_back(il);
        }
    }
    if (gdn_layers.empty()) {
        return;
    }

    // One context (metadata only, no_alloc) sized for exactly these tensors,
    // one real buffer sized+allocated from ssm_a's own buffer type so the
    // sidecar lands on the same device as the weight it derives from.
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(model.layers[gdn_layers[0]].ssm_a->buffer);

    ggml_init_params ip = {
        /*.mem_size   =*/ gdn_layers.size() * ggml_tensor_overhead() + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate ssm_a_log sidecar context, R4D GDN conv_prep stays "
                        "unavailable for this model\n", __func__);
        return;
    }

    std::vector<ggml_tensor *> sidecars;
    sidecars.reserve(gdn_layers.size());
    for (uint32_t il : gdn_layers) {
        ggml_tensor * a = model.layers[il].ssm_a;
        ggml_tensor * a_log = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, a->ne);
        const std::string name = "blk." + std::to_string(il) + ".ssm_a_log";
        ggml_set_name(a_log, name.c_str());
        sidecars.push_back(a_log);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate ssm_a_log sidecar buffer, R4D GDN conv_prep stays "
                        "unavailable for this model\n", __func__);
        ggml_free(ctx);
        return;
    }

    // Compute log(-ssm_a) on the host, one layer at a time, and verify the
    // round trip -exp(log(-x)) == x survives fp32 rounding before trusting
    // the sidecar -- a cheap, one-time check per layer (task 1's "verify ...
    // add an assert/one-time check").
    std::vector<float> buf_f32;
    for (size_t i = 0; i < gdn_layers.size(); i++) {
        const uint32_t il = gdn_layers[i];
        ggml_tensor * a     = model.layers[il].ssm_a;
        ggml_tensor * a_log = sidecars[i];
        const int64_t n = ggml_nelements(a);
        GGML_ASSERT(ggml_nelements(a_log) == n);
        GGML_ASSERT(a->type == GGML_TYPE_F32 && "ssm_a sidecar derivation assumes fp32 leaves");

        buf_f32.resize((size_t) n);
        ggml_backend_tensor_get(a, buf_f32.data(), 0, n * sizeof(float));

        std::vector<float> log_a(n);
        for (int64_t j = 0; j < n; j++) {
            const float x = buf_f32[j];
            GGML_ASSERT(x < 0.0f && "ssm_a leaf is not strictly negative -- it should hold "
                                     "-exp(A_log) folded in at conversion time");
            const float lx = logf(-x);
            log_a[j] = lx;
            // Round-trip check, fp32 rounding only: -exp(log(-x)) must land
            // back on x (or within a couple ULP of it -- log/exp are not
            // exact inverses in floating point, but the error here is
            // orders of magnitude below the tolerances the GDN math itself
            // already runs at).
            const float back = -expf(lx);
            const float tol  = std::max(1e-5f, std::fabs(x) * 1e-4f);
            if (std::fabs(back - x) > tol) {
                GGML_ABORT("%s: ssm_a_log round-trip failed for blk.%u.ssm_a[%" PRId64 "]: "
                           "x=%.9g -> log(-x)=%.9g -> -exp(...)=%.9g (|diff|=%.3g > tol=%.3g)",
                           __func__, il, j, (double) x, (double) lx, (double) back,
                           (double) std::fabs(back - x), (double) tol);
            }
        }
        ggml_backend_tensor_set(a_log, log_a.data(), 0, n * sizeof(float));
        model.layers[il].ssm_a_log = a_log;
    }

    model.ssm_a_log_ctx = ctx;
    model.ssm_a_log_buf = buf;
    LLAMA_LOG_INFO("%s: derived ssm_a_log for %zu GDN layer(s) (R4D conv_prep sidecar)\n",
                   __func__, gdn_layers.size());
}

// GDN beta/alpha projections: each is a tiny [n_embd, n_v_heads] Q8_0 matmul, and run separately
// they cost two quantize_mmq_q8_1 passes over the full activation plus two N=48 mul_mat_q launches
// per layer (~116 ms per 16k prefill on one 32 GB GPU, Qwen3.8-27B; radiance merges them into its
// in-proj GEMM). Dequantize both once at load into ONE F16 [n_embd, 2*n_v_heads] tensor (beta rows,
// then alpha rows; f16 rounding of the int8*scale products is ~5e-4 relative, far under Q8_0's own
// step) so the graph runs a single matrix-core GEMM with no Q8 quantize pass (an F32 weight took
// hipBLAS's SIMD sgemm at ~9 TF for this N=96 shape). Same sidecar mechanism as
// llama_model_build_ssm_a_log_sidecars: one shared context/buffer on the original weights' buffer
// type; the originals stay resident. MAD_GDN_AB_MERGE=0 keeps the separate Q8_0 projections.
static void llama_model_build_ssm_ba_merged(llama_model & model) {
    const char * env = std::getenv("MAD_GDN_AB_MERGE");
    if (env != nullptr && env[0] == '0') {
        return;
    }
    if (model.arch != LLM_ARCH_QWEN35) {
        return;
    }

    std::vector<uint32_t> layers;
    ggml_backend_buffer_type_t buft = nullptr;
    for (uint32_t il = 0; il < model.layers.size(); il++) {
        const auto & l = model.layers[il];
        if (l.ssm_alpha == nullptr || l.ssm_beta == nullptr || l.ssm_alpha->buffer == nullptr ||
                l.ssm_beta->buffer == nullptr || l.ssm_alpha_s != nullptr || l.ssm_beta_s != nullptr ||
                l.ssm_alpha->ne[0] != l.ssm_beta->ne[0] || l.ssm_alpha->ne[1] != l.ssm_beta->ne[1] ||
                ggml_n_dims(l.ssm_alpha) > 2) {
            continue;
        }
        // tensor parallelism (split-mode tensor): the meta buffer splits ssm_alpha/ssm_beta by head per device
        // via the tensor-name patterns; a merged [beta | alpha] weight matches none of them, would be mirrored on
        // every device and leave alpha mirrored next to the split ssm_dt bias (meta split-state assert at the ADD)
        // WP_TP_BA_MERGE=1: the merged weight gets its own two-segment split pattern (ssm_ba_merged, see
        // llama_meta_device_get_split_state), so it is split per device like ssm_beta/ssm_alpha and kept.
        if ((ggml_backend_buffer_is_meta(l.ssm_alpha->buffer) || ggml_backend_buffer_is_meta(l.ssm_beta->buffer)) &&
                !llama_tp_ba_merge_enabled()) {
            continue;
        }
        ggml_backend_buffer_type_t lb = ggml_backend_buffer_get_type(l.ssm_alpha->buffer);
        if (lb != ggml_backend_buffer_get_type(l.ssm_beta->buffer)) {
            continue;
        }
        if (ggml_backend_buffer_is_meta(l.ssm_alpha->buffer)) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                LLAMA_LOG_INFO("%s: WP_TP_BA_MERGE=1: merged ssm_beta/ssm_alpha kept under --split-mode tensor (per-device [beta | alpha] split)\n", __func__);
            }
        }
        if (buft == nullptr) {
            buft = lb;
        }
        if (lb == buft) {
            layers.push_back(il); // one shared buffer: layers on another buffer type keep the Q8_0 path
        }
    }
    if (layers.empty()) {
        return;
    }

    ggml_init_params ip = {
        /*.mem_size   =*/ layers.size() * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate the merged ssm_beta/alpha context; keeping the Q8_0 projections\n", __func__);
        return;
    }
    // LLAMA_RESID_BF16=1 (bf16 residual stream): BF16, so the projection reads the bf16 normed row
    // as-is (cuBLAS compute type == src1 type: no activation cast or convert); F16 otherwise.
    const char *    resid_env = std::getenv("LLAMA_RESID_BF16");
    const ggml_type ba_type   = resid_env != nullptr && resid_env[0] == '1' ? GGML_TYPE_BF16 : GGML_TYPE_F16;
    std::vector<ggml_tensor *> merged;
    for (uint32_t il : layers) {
        const ggml_tensor * a = model.layers[il].ssm_alpha;
        ggml_tensor * t = ggml_new_tensor_2d(ctx, ba_type, a->ne[0], 2 * a->ne[1]);
        const std::string name = "blk." + std::to_string(il) + ".ssm_ba_merged";
        ggml_set_name(t, name.c_str());
        merged.push_back(t);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate the merged ssm_beta/alpha buffer; keeping the Q8_0 projections\n", __func__);
        ggml_free(ctx);
        return;
    }

    std::vector<uint8_t>     raw;
    std::vector<float>       rows;
    std::vector<ggml_fp16_t> rows16;
    auto to_f32 = [&](const ggml_tensor * src, float * dst) {
        const int64_t n = ggml_nelements(src);
        if (src->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(src, dst, 0, (size_t) n * sizeof(float));
            return;
        }
        const ggml_type_traits * tt = ggml_get_type_traits(src->type);
        GGML_ASSERT(tt != nullptr && tt->to_float != nullptr && "ssm_alpha/beta type has no CPU dequantization");
        raw.resize(ggml_nbytes(src));
        ggml_backend_tensor_get(src, raw.data(), 0, raw.size());
        tt->to_float(raw.data(), dst, n);
    };
    for (size_t i = 0; i < layers.size(); i++) {
        auto & l = model.layers[layers[i]];
        const int64_t n = ggml_nelements(l.ssm_beta);
        rows.resize((size_t) 2 * n);
        to_f32(l.ssm_beta,  rows.data());
        to_f32(l.ssm_alpha, rows.data() + n);
        rows16.resize(rows.size());
        if (ba_type == GGML_TYPE_BF16) {
            ggml_fp32_to_bf16_row(rows.data(), (ggml_bf16_t *) rows16.data(), (int64_t) rows.size());
        } else {
            ggml_fp32_to_fp16_row(rows.data(), rows16.data(), (int64_t) rows.size());
        }
        ggml_backend_tensor_set(merged[i], rows16.data(), 0, rows16.size() * sizeof(ggml_fp16_t));
        l.ssm_ba_merged = merged[i];
    }
    model.ssm_ba_ctx = ctx;
    model.ssm_ba_buf = buf;
    LLAMA_LOG_INFO("%s: merged ssm_beta/ssm_alpha into one %s projection for %zu GDN layer(s)\n", __func__,
                   ggml_type_name(ba_type), layers.size());
}

void llama_model_base::load_prec_policy(llama_model_loader & ml) {
    // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L565
    // D6: not applied to DeepSeek-V4.1 (the fork keeps its router precision; F32 router is a follow-up)
    if (arch != LLM_ARCH_DEEPSEEK41 &&
        (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS || hparams.expert_router_f32)) {
        for (const auto & layer : layers) {
            prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        }
    }

    if (getenv("LLAMA_MOE_AMAX_SKIP") != nullptr) {
        LLAMA_LOG_WARN("LLAMA_MOE_AMAX_SKIP is set - the MoE amax rescaling is disabled\n");

        if (llm_arch_mmid_down_bf16(arch)) {
            for (const auto & layer : layers) {
                if (layer.ffn_down_exps) {
                    prec_policy.set_src1(layer.ffn_down_exps, GGML_PREC_BF16);
                }
            }
        }
    }

    // per-tensor activation precision policy
    prec_policy.load(ml, *this);
}

bool llama_model_base::load_tensors(llama_model_loader & ml) {
    const auto & split_mode   = params.split_mode;
    const bool use_mlock      = params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
    const auto & tensor_split = params.tensor_split;

    const int n_layer_all = hparams.n_layer_all;
    const int n_gpu_layers = this->n_gpu_layers();

    const bool use_mmap_buffer = true;

    // Cross-machine pipeline band: refuse to start on any band that would
    // produce a model which runs and emits garbage (empty band, out-of-range
    // bounds, one-sided bounds). hparams.n_layer stays GLOBAL -- the band
    // only filters which tensors/KV this process owns, never renumbers.
    if (pipeline_band_enabled()) {
        const llama_pipeline_stage band = llama_pipeline_resolve_band(
                params.pipeline_layer_first, params.pipeline_layer_last,
                (int32_t) hparams.n_layer());
        params.pipeline_layer_first = band.first;
        params.pipeline_layer_last  = band.last;

        // Only archs whose graph builder iterates the owned band may load a
        // partial band. Other archs would build a graph over null weights.
        switch (arch) {
            case LLM_ARCH_DEEPSEEK2:
            case LLM_ARCH_DEEPSEEK2OCR:
            case LLM_ARCH_GLM_DSA:
            case LLM_ARCH_MISTRAL4:
            case LLM_ARCH_QWEN3NEXT:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
                break;
            default:
                throw std::runtime_error(format(
                    "pipeline: arch '%s' does not support layer bands yet "
                    "(its graph builder does not skip unowned layers)",
                    llm_arch_name(arch)));
        }

        LLAMA_LOG_WARN("%s: pipeline band: owning layers [%d, %d] of %d (%s%s)\n",
                __func__, band.first, band.last, (int) hparams.n_layer(),
                band.first == 0 ? "head: token_embd " : "",
                band.last == (int32_t) hparams.n_layer() - 1 ? "tail: output_norm+output" : "");
    }

    // Weight paging and mmap are two different ways to avoid loading the
    // entire model into VRAM/RAM upfront. They step on each other (mmap
    // pre-resolves tensor data pointers; the pager rewrites them per-op,
    // and the mmap-path bounds checks fire on duplicated tensors in
    // separate ctxs). Force-disable mmap whenever weight paging is on so
    // there's one canonical residency manager.
    if (params.weight_paging_enabled && ml.use_mmap) {
        LLAMA_LOG_INFO("%s: weight paging is enabled — disabling mmap (they manage the same memory differently)\n", __func__);
        ml.use_mmap = false;
    }

    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    if (ml.use_mmap && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.use_mmap = false;
                break;
            }
        }
    }

    // resolve AUTO on systems without mmap support (e.g. iGPUs): fall back to OFF unless mmap is in use; see #28160, #31943
    if (ml.lazy.mode == LLAMA_LAZY_MODE_AUTO && !ml.use_mmap) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.lazy.mode = LLAMA_LAZY_MODE_OFF;
                break;
            }
        }
    }

    const char * load_mode_name = params.load_mode == LLAMA_LOAD_MODE_AUTO
        ? llama_load_mode_name(ml.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE)
        : llama_load_mode_name(params.load_mode);

    LLAMA_LOG_INFO("%s: loading model tensors, this can take a while... (load_mode = %s)\n",
        __func__, load_mode_name);

    if (params.weight_paging_enabled) {
        const auto & cfg = llama_wp_draft_prefetch_config_get();
        LLAMA_LOG_INFO("%s: wp DFlash draft-prefetch = %s (WP_DRAFT_PREFETCH=%s)\n",
            __func__, cfg.enabled ? "ON" : "OFF", cfg.raw != nullptr ? cfg.raw : "unset");
    }

    // build a list of buffer types for the CPU and GPU devices
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev, split_mode, tensor_split);
        // add CPU buffer types as a fallback
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));
    }

    std::vector<llama_model_tensor_buft_override> wp_tensor_buft_overrides;
    ggml_backend_buffer_type_t wp_paging_buft = nullptr;
    ggml_backend_buffer_type_t wp_resident_buft = nullptr;
    std::vector<ggml_backend_dev_t> wp_resident_devs;
    std::vector<float> wp_resident_splits;
    bool wp_device_router_enabled = false;

    int wp_ffn_island_idx = WP_NO_FFN_ISLAND;
    ggml_backend_buffer_type_t wp_island_buft = nullptr;
    size_t wp_island_bytes = 0;
    // Blocks whose routed experts are resident on the island device rather than
    // paged. Declared at load_tensors scope because THREE places must agree on
    // it: the buft override, is_paged_weight(), and the pager-catalog filter.
    wp::ResidentExpertPlan wp_resident_experts;
    // Explicit paged routed-expert bands. This affects placement only; unlike
    // resident_experts, every covered tensor remains in the pager catalog.
    wp::DeviceLayerPlan wp_device_layers;
    if (params.weight_paging_enabled && !devices.empty()) {
        const char * requested = params.weight_paging_device_layers;
        if (requested == nullptr || requested[0] == '\0') {
            requested = std::getenv("WP_DEVICE_LAYERS");
        }
        try {
            for (wp::DeviceLayerRequest req :
                    wp::parse_device_layer_request(requested)) {
                const int idx =
                    wp_find_device_index_by_name(devices, req.device.c_str());
                if (idx < 0) {
                    throw std::invalid_argument(
                        "device-layers: device '" + req.device + "' not found");
                }
                for (int block : req.blocks) {
                    bool found = false;
                    for (const auto & weight : ml.weights_map) {
                        int weight_block = -1;
                        if (wp::is_routed_expert_name(weight.first.c_str()) &&
                            wp::parse_block_index(
                                weight.first.c_str(), weight_block) &&
                            weight_block == block) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        throw std::invalid_argument(
                            "device-layers: block " + std::to_string(block) +
                            " has no routed experts");
                    }
                }
                wp_device_layers.add(
                    std::move(req.device), std::move(req.blocks),
                    ggml_backend_dev_buffer_type(devices[idx].dev));
            }
        } catch (const std::exception & e) {
            throw std::runtime_error(format(
                "weight paging: --weight-paging-device-layers: %s", e.what()));
        }
        for (const wp::DeviceLayerPlan::Entry & entry :
                wp_device_layers.entries()) {
            LLAMA_LOG_WARN(
                "%s: paged expert band device=%s blocks=%zu pattern=%s\n",
                __func__, entry.device.c_str(), entry.blocks.size(),
                entry.pattern.c_str());
        }
    }
    if (params.weight_paging_enabled && wp_resident_dense_enabled() && !devices.empty()) {
        const int paging_idx = wp_select_paging_device_index(params, devices);
        const std::vector<int> resident_indices =
                wp_select_resident_device_indices(params, devices, paging_idx);
        wp_ffn_island_idx = wp_select_ffn_island_device_index(params, devices, paging_idx, resident_indices);
        if (wp_ffn_island_idx != WP_NO_FFN_ISLAND) {
            // VRAM preflight: sum the bytes of tensors that would move onto
            // the island device (shexp + FFN-island patterns) and veto the
            // placement if they would not fit within free VRAM minus reserve.
            static const std::regex shexp_pattern(wp::ROUTER_SHEXP_PATTERN);
            static const std::regex ffn_island_pattern(wp::ROUTER_FFN_ISLAND_PATTERN);
            for (const auto & kv : ml.weights_map) {
                const std::string & tensor_name = kv.first;
                if (std::regex_search(tensor_name, shexp_pattern) ||
                    std::regex_search(tensor_name, ffn_island_pattern)) {
                    wp_island_bytes += ggml_nbytes(kv.second.tensor);
                }
            }
            size_t island_free;
            size_t island_total;
            ggml_backend_dev_memory(devices[wp_ffn_island_idx].dev, &island_free, &island_total);
            const size_t reserve_bytes = wp_ffn_island_reserve_bytes();
            const size_t budget_bytes = island_free > reserve_bytes ? island_free - reserve_bytes : 0;
            if (wp_island_bytes > budget_bytes) {
                LLAMA_LOG_WARN("%s: FFN-island device '%s' has insufficient VRAM for shexp+ffn_island "
                               "(%zu bytes needed vs %zu bytes free - %zu reserve); disabling FFN-island role\n",
                               __func__, ggml_backend_dev_name(devices[wp_ffn_island_idx].dev),
                               wp_island_bytes, island_free, reserve_bytes);
                wp_ffn_island_idx = WP_NO_FFN_ISLAND;
                wp_island_bytes = 0;
            } else {
                wp_island_buft = ggml_backend_dev_buffer_type(devices[wp_ffn_island_idx].dev);
            }
        }
        // Resident routed-expert blocks on the island device. Model-agnostic:
        // per-block expert bytes are measured from whatever model is loading,
        // and the budget comes from the device's actual free VRAM.
        {
            const char * requested = params.weight_paging_resident_experts;
            if (requested == nullptr || requested[0] == '\0') {
                requested = std::getenv("WP_RESIDENT_EXPERTS");
            }
            // Requested but unusable is a silent no-op that looks configured --
            // exactly the kind of thing that wastes a benchmark run. Say so.
            if (wp_island_buft == nullptr && requested != nullptr && requested[0] != '\0' &&
                std::strcmp(requested, "off") != 0 && std::strcmp(requested, "none") != 0) {
                LLAMA_LOG_WARN("%s: resident-experts='%s' ignored: it needs an FFN-island device "
                               "(pass --weight-paging-ffn-island-device)\n", __func__, requested);
            }
        }
        if (wp_island_buft != nullptr) {
            const char * requested = params.weight_paging_resident_experts;
            if (requested == nullptr || requested[0] == '\0') {
                requested = std::getenv("WP_RESIDENT_EXPERTS");
            }
            wp::ResidentExpertRequest req;
            try {
                req = wp::parse_resident_expert_request(requested);
            } catch (const std::exception & e) {
                throw std::runtime_error(format("weight paging: --weight-paging-resident-experts: %s", e.what()));
            }

            if (req.enabled) {
                // Measure the per-block routed-expert footprint: total bytes
                // (what a resident block costs) and the largest single PAGE it
                // contributes (what sets the paged pool's uniform slot stride).
                // The catalog splits each consolidated role tensor into one
                // sub-page per expert, so one expert is three pages.
                std::map<int, wp::LayerExpertBytes> per_block;
                for (const auto & kv : ml.weights_map) {
                    const char * tname = kv.first.c_str();
                    int block_idx = -1;
                    if (!wp::is_routed_expert_name(tname) || !wp::parse_block_index(tname, block_idx)) {
                        continue;
                    }
                    ggml_tensor * t = kv.second.tensor;
                    const uint64_t nbytes = (uint64_t) ggml_nbytes(t);

                    // Expert axis: ne[2] in the Qwen3-MoE convention, ne[3] in
                    // some MiniMax-class layouts. Same detection as the catalog
                    // population below; keep the two in step.
                    uint64_t n_exp = 0;
                    if (t->ne[2] > 1) {
                        n_exp = (uint64_t) t->ne[2];
                    } else if (t->ne[3] > 1) {
                        n_exp = (uint64_t) t->ne[3];
                    }
                    // No expert axis means the tensor is not split, so it is
                    // one page in its entirety.
                    const uint64_t page_bytes = n_exp > 1 ? nbytes / n_exp : nbytes;

                    wp::LayerExpertBytes & e = per_block[block_idx];
                    e.block_idx = block_idx;
                    e.bytes    += nbytes;
                    e.max_page_bytes = std::max(e.max_page_bytes, page_bytes);
                }
                std::vector<wp::LayerExpertBytes> per_layer;
                per_layer.reserve(per_block.size());
                for (const auto & kv : per_block) {
                    per_layer.push_back(kv.second);
                }

                if (per_layer.empty()) {
                    LLAMA_LOG_WARN("%s: resident-experts requested but the model has no routed-expert "
                                   "tensors; ignoring\n", __func__);
                } else {
                    wp_resident_experts = wp::ResidentExpertPlan::from_blocks(per_layer, req.blocks);
                    // An explicit list that names blocks the model does not have is
                    // a typo, not a preference -- and it would silently under-fill.
                    if (wp_resident_experts.layers().size() != req.blocks.size()) {
                        throw std::runtime_error(format(
                            "weight paging: resident-experts named %zu blocks but only %zu have routed "
                            "experts in this model (requested blocks outside the MoE range?)",
                            req.blocks.size(), wp_resident_experts.layers().size()));
                    }
                    size_t island_free  = 0;
                    size_t island_total = 0;
                    ggml_backend_dev_memory(devices[wp_ffn_island_idx].dev, &island_free, &island_total);
                    const size_t need = wp_island_bytes + wp_resident_experts_reserve_bytes() + wp_resident_experts.bytes();
                    if (need > island_free) {
                        throw std::runtime_error(format(
                            "weight paging: resident-experts blocks %s need %llu bytes on top of the island "
                            "role, exceeding free VRAM (%zu needed vs %zu free)",
                            wp_resident_experts.describe().c_str(),
                            (unsigned long long) wp_resident_experts.bytes(), need, island_free));
                    }
                    LLAMA_LOG_WARN("%s: resident-experts: explicit blocks %s -> %llu bytes\n", __func__,
                                   wp_resident_experts.describe().c_str(),
                                   (unsigned long long) wp_resident_experts.bytes());
                }
            }
        }
        if (paging_idx >= 0 && !resident_indices.empty()) {
            wp_paging_buft = ggml_backend_dev_buffer_type(devices[paging_idx].dev);
            wp_resident_buft = ggml_backend_dev_buffer_type(devices[resident_indices[0]].dev);
            float resident_split_sum = 0.0f;
            for (int idx : resident_indices) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(devices[idx].dev, &free, &total);
                resident_split_sum += free;
                wp_resident_splits.push_back(resident_split_sum);
                wp_resident_devs.push_back(devices[idx].dev);
            }
            if (resident_split_sum == 0.0f) {
                for (size_t i = 0; i < wp_resident_splits.size(); ++i) {
                    wp_resident_splits[i] = i + 1;
                }
                resident_split_sum = wp_resident_splits.size();
            }
            for (float & split : wp_resident_splits) {
                split /= resident_split_sum;
            }
        }
        if (wp_paging_buft != nullptr && wp_resident_buft != nullptr) {
            for (const wp::DeviceLayerPlan::Entry & entry :
                    wp_device_layers.entries()) {
                for (int block : entry.blocks) {
                    if (wp_resident_experts.covers_block(block)) {
                        throw std::runtime_error(format(
                            "weight paging: block %d cannot be both resident "
                            "and assigned to paged device %s",
                            block, entry.device.c_str()));
                    }
                }
            }
            // Hetero layout (see docs/dev/2026-07-08-wp-hetero-dflash-oracle-plan.md):
            //   experts + shexp -> paging GPU; token_embd -> CPU;
            //   attention/lm_head/... -> resident GPU; layer-home = resident (FA).
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
            wp_tensor_buft_overrides = wp::build_router_overrides(
                    wp_paging_buft, wp_resident_buft, cpu_buft, params.tensor_buft_overrides,
                    wp_resident_devs.size() == 1, wp_island_buft,
                    &wp_resident_experts, &wp_device_layers);
            ml.tensor_buft_overrides = wp_tensor_buft_overrides.data();
            // Without this, llama_context enables pipeline parallelism on
            // multi-device (has_tensor_overrides() was still false) and
            // graph_reserve tries a ~90+ GiB compute buffer on one device.
            pimpl->has_tensor_overrides = true;
            wp_device_router_enabled = true;
            std::string resident_names;
            for (ggml_backend_dev_t dev : wp_resident_devs) {
                resident_names += resident_names.empty() ? "" : ",";
                resident_names += ggml_backend_dev_name(dev);
            }
            LLAMA_LOG_WARN("%s: WP_RESIDENT_DENSE router: paging=%s (%s), residents=%s, "
                           "token_embd=CPU, shexp+ffn_island=paging-resident\n",
                           __func__,
                           ggml_backend_dev_name(devices[paging_idx].dev), ggml_backend_buft_name(wp_paging_buft),
                           resident_names.c_str());
            LLAMA_LOG_WARN("%s: WP_RESIDENT_DENSE router: ffn_island=%s (%zu bytes)\n",
                           __func__,
                           wp_ffn_island_idx != WP_NO_FFN_ISLAND ? ggml_backend_dev_name(devices[wp_ffn_island_idx].dev) : "none",
                           wp_island_bytes);
        } else {
            LLAMA_LOG_WARN("%s: WP_RESIDENT_DENSE router disabled: could not resolve paging/resident bufts\n",
                           __func__);
        }
    }
    if (params.weight_paging_enabled && !wp_device_router_enabled &&
        !wp_device_layers.empty()) {
        for (const wp::DeviceLayerPlan::Entry & entry :
                wp_device_layers.entries()) {
            wp_tensor_buft_overrides.push_back({
                entry.pattern.c_str(), entry.buft});
        }
        if (params.tensor_buft_overrides != nullptr) {
            for (const auto * override = params.tensor_buft_overrides;
                 override->pattern != nullptr; ++override) {
                wp_tensor_buft_overrides.push_back(*override);
            }
        }
        wp_tensor_buft_overrides.push_back({nullptr, nullptr});
        ml.tensor_buft_overrides = wp_tensor_buft_overrides.data();
        pimpl->has_tensor_overrides = true;
        wp_device_router_enabled = true;
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // Cross-host tensor parallelism: token_embd.weight must not live on the GPUs.
    //
    // The split policy MIRRORS it (get_rows needs a MIRRORED or AXIS_0 table), so every device in
    // the world holds a full copy - 2.37 GiB per GPU for Qwen3.8-27B, 9.5 GiB across a four-GPU
    // world - to serve exactly one get_rows of n_embd values per token. Forcing it to the CPU
    // buffer trades that for a host-side gather and is the difference between the model fitting in
    // VRAM and not.
    //
    // This reuses the ordinary -ot mechanism (llama-model-loader.cpp checks tensor_buft_overrides
    // before consulting the per-device buft list, and routes a CPU override through the CPU buft
    // list), so it behaves exactly like passing -ot 'token_embd\.weight=CPU' by hand. A user
    // override wins: entries the caller supplied are searched first.
    std::vector<llama_model_tensor_buft_override> tp_tensor_buft_overrides;
    // Gated on the meta split only: a -sm none shard (tp.world in the GGUF) is an ordinary model.
    if (params.tp_world > 1 && split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        for (const auto * override = ml.tensor_buft_overrides;
             override != nullptr && override->pattern != nullptr; ++override) {
            tp_tensor_buft_overrides.push_back(*override);
        }
        tp_tensor_buft_overrides.push_back({"token_embd\\.weight", ggml_backend_cpu_buffer_type()});
        tp_tensor_buft_overrides.push_back({nullptr, nullptr});
        ml.tensor_buft_overrides = tp_tensor_buft_overrides.data();
        pimpl->has_tensor_overrides = true;
        LLAMA_LOG_INFO("%s: cross-host TP: forcing token_embd.weight to the CPU buffer\n", __func__);
    }

    // calculate the split points
    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices(), [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_devices());
    if (all_zero) {
        // default split, by free memory
        for (size_t i = 0; i < n_devices(); ++i) {
            ggml_backend_dev_t dev = devices[i].dev;
            size_t total;
            size_t free;
            ggml_backend_dev_memory(dev, &free, &total);

            // devices can return 0 bytes for free and total memory if they do not
            // have any to report. in this case, we will use the host memory as a fallback
            // fixes: https://github.com/ggml-org/llama.cpp/issues/18577
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            splits[i] = free;
        }
    } else {
        std::copy(tensor_split, tensor_split + n_devices(), splits.begin());
    }

    // sum and normalize the splits to get the split points
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_devices(); ++i) {
        split_sum += splits[i];
        splits[i] = split_sum;
    }
    for (size_t i = 0; i < n_devices(); ++i) {
        splits[i] = split_sum != 0.0f ? splits[i] / split_sum : float(i + 1) / n_devices();
    }

    const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);
    auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
        const bool is_swa = il < n_layer_all && hparams.is_swa(il);
        if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
            LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(cpu_dev), is_swa);
            return {cpu_dev, &pimpl->cpu_buft_list};
        }
        const int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
        auto * dev = devices.at(layer_gpu).dev;
        if (wp_device_router_enabled && !wp_resident_devs.empty()) {
            const float fraction = float(il - i_gpu_start)/act_gpu_layers;
            const size_t resident = std::upper_bound(
                    wp_resident_splits.begin(), wp_resident_splits.end(), fraction) -
                    wp_resident_splits.begin();
            dev = wp_resident_devs.at(resident);
        }
        LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(dev), is_swa);
        return {dev, &pimpl->gpu_buft_list.at(dev)};
    };

    // assign the input layer
    // there is very little benefit to offloading the input layer, so always keep it on the CPU
    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };

    // assign the repeating layers to the devices according to the splits
    pimpl->dev_layer.resize(n_layer_all);
    for (int il = 0; il < n_layer_all; ++il) {
        pimpl->dev_layer[il] = get_layer_buft_list(il);
    }

    // assign the output layer
    pimpl->dev_output = get_layer_buft_list(n_layer_all);

    if (wp_device_router_enabled && !wp_resident_devs.empty()) {
        for (ggml_backend_dev_t dev : wp_resident_devs) {
            int first = -1;
            int last = -1;
            for (int il = i_gpu_start; il < n_layer_all; ++il) {
                if (pimpl->dev_layer[il].dev == dev) {
                    first = first < 0 ? il : first;
                    last = il;
                }
            }
            LLAMA_LOG_INFO("%s: WP router: resident device %s layer-home range %d..%d "
                           "(experts overridden to paging device)\n",
                           __func__, ggml_backend_dev_name(dev), first, last);
        }
    }

    const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;

    // create tensors for the weights
    {
        // TODO: move to a separate function
        const auto tn = LLM_TN(arch);

        const int64_t n_expert = hparams.n_expert;

        if (n_expert > 0 && hparams.n_expert_used_max() == 0) {
            throw std::runtime_error("model has expert layers but no expert layers are used");
        }

        layers.resize(n_layer_all);

        // ML8_3 is dense-only (ML8_MUL_MAT / ML8_GET_ROWS). The MoE architectures
        // have no ML8_3 expert path, and their dense graph does not register ML8_3
        // sidecars, so reject the file here with a clear error instead of letting
        // a plain mul_mat abort later in graph compute.
        if (arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN35MOE_MTP || arch == LLM_ARCH_DEEPSEEK41) {
            for (const auto & kv : ml.weights_map) {
                if (kv.second.tensor && kv.second.tensor->type == GGML_TYPE_ML8_3) {
                    throw std::runtime_error(format(
                        "ML8_3 tensor '%s' is not supported by architecture '%s' (ML8_3 is dense-only; "
                        "MoE / deepseek41 ml8 paths are ML8_4)", kv.first.c_str(), llm_arch_name(arch)));
                }
            }
        }

        // call the per-model loading function
        load_arch_tensors(ml);

        for (int i = 0; i < n_layer_all; ++i) {
            auto & layer = layers[i];

            if (hparams.has_kv(i)) {
                layer.k_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_K, "k_scale", i), {1}, TENSOR_NOT_REQUIRED);
                layer.v_cache_s = create_tensor(tn(LLM_TENSOR_ATTN_V, "v_scale", i), {1}, TENSOR_NOT_REQUIRED);

                if ((layer.k_cache_s && layer.k_cache_s->type != GGML_TYPE_F32) ||
                    (layer.v_cache_s && layer.v_cache_s->type != GGML_TYPE_F32)) {
                    throw std::runtime_error(format("KV cache scales for layer %d must be F32", i));
                }
            }
        }
        post_arch_tensors(ml);
    }

    // a pipeline band deliberately leaves the other stages' tensors unread
    const bool partial_load = (arch == LLM_ARCH_QWEN35_MTP || arch == LLM_ARCH_QWEN35MOE_MTP) ||
                              pipeline_band_enabled();
    ml.done_getting_tensors(partial_load, pipeline_band_enabled());

    if (per_layer_tok_embd && ml.lazy.has(per_layer_tok_embd)) {
        LLAMA_LOG_INFO("%s: enabling prefetch for '%s'\n", __func__, per_layer_tok_embd->name);

        can_prefetch.insert(per_layer_tok_embd);
    }

    // populate tensors_by_name
    for (auto & [_, ctx_ptr] : ml.ctx_map) {
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            tensors_by_name.emplace_back(ggml_get_name(cur), cur);
        }
    }

    load_prec_policy(ml);

    ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);
    pimpl->mappings.reserve(ml.mappings.size());

    // create the backend buffers
    // note: the buffers are owned by pimpl->ctxs_bufs, this is a raw-pointer view used to load the data
    std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer_t>>> ctx_bufs;
    ctx_bufs.reserve(ml.ctx_map.size());

    // reserve hint: each context creates one buffer per file, or more when its tensors are spread
    //     across disjoint ranges of a file (see get_mapping_ranges)
    pimpl->ctxs_bufs.reserve(ml.ctx_map.size() * ml.files.size());

    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        ggml_backend_buffer_type_t buft = ctx_key.buft;
        ggml_context * ctx = ctx_ptr.get();

        // skip contexts without tensors
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        // check if it is possible to use buffer_from_host_ptr with this buffer type
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            // FIXME: workaround for CPU backend buft having a NULL device
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!dev) {
                throw std::runtime_error(format("%s: no CPU backend found", __func__));
            }
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        bool buffer_from_host_ptr_supported = props.caps.buffer_from_host_ptr;
        bool is_default_buft = buft == ggml_backend_dev_buffer_type(dev);

        std::vector<ggml_backend_buffer_ptr> bufs;

        // a lazy context is mapped whatever the load mode, but the memory-fit pass maps nothing
        const bool is_lazy_mapped = ctx_key.lazy && !ml.no_alloc;

        if ((ml.use_mmap || is_lazy_mapped) && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {
            GGML_ASSERT(!ml.no_alloc);
            const size_t max_size = ggml_get_max_tensor_size(ctx);

            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // MAD-LAB: sidecar-mmap-only mode -- this file has no mapping
                // (ml.mappings.at(idx) is null, see init_mappings()), so it
                // can't supply a host_ptr view here. Its tensors are picked
                // up by the direct-io fallback allocation below instead.
                if (!ml.mmap_enabled_for_file(idx)) {
                    continue;
                }
                // map the mmap regions that contain the tensors of this context
                // this is important for metal with apple silicon: a backend buffer pins everything it
                //     wraps, so the regions owned by the other contexts (lazy tensors read on demand
                //     from disk, MoE tensors kept on the CPU, etc) are left out and stay out of RAM
                // this also allows using partial offloading when the model size exceeds the metal buffer
                //     size, but not the RAM size
                void * addr = ml.mappings.at(idx)->addr();

                for (const auto & range : ml.get_mapping_ranges(idx, ctx)) {
                    ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + range.first, range.last - range.first, max_size);
                    if (buf == nullptr) {
                        throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                    }
                    bufs.emplace_back(buf);
                }
            }

            // MAD-LAB: direct-io fallback. Any tensor in this ctx that belongs
            // to a file sidecar_mmap_only decided NOT to mmap (skipped just
            // above) is still unallocated at this point -- the host_ptr views
            // above only cover mmap-enabled files. Give those tensors a real
            // buffer here, sized to just themselves, so load_all_data() (which
            // will read them via plain file I/O, since mmap_enabled_for_file()
            // is false for their file) has somewhere to write. Tensors already
            // covered above keep data == nullptr here -- load_all_data() binds
            // them lazily via ggml_backend_tensor_alloc(), which this must not
            // race ahead of.
            {
                const size_t alignment = ggml_backend_buft_get_alignment(buft);
                auto align_up = [&](size_t s) { return (s + alignment - 1) & ~(alignment - 1); };
                size_t total = 0;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (t->data != nullptr) {
                        continue;
                    }
                    const auto * w = ml.get_weight(ggml_get_name(t));
                    if (w == nullptr || ml.mmap_enabled_for_file(w->idx)) {
                        continue;
                    }
                    total += align_up(ggml_backend_buft_get_alloc_size(buft, t));
                }
                if (total > 0) {
                    ggml_backend_buffer_t direct_buf = ggml_backend_buft_alloc_buffer(buft, total);
                    if (direct_buf == nullptr) {
                        throw std::runtime_error(format("unable to allocate %s buffer for non-mmapped tensors", ggml_backend_buft_name(buft)));
                    }
                    char * base = (char *) ggml_backend_buffer_get_base(direct_buf);
                    size_t offset = 0;
                    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                        if (t->data != nullptr) {
                            continue;
                        }
                        const auto * w = ml.get_weight(ggml_get_name(t));
                        if (w == nullptr || ml.mmap_enabled_for_file(w->idx)) {
                            continue;
                        }
                        if (ggml_backend_tensor_alloc(direct_buf, t, base + offset) != GGML_STATUS_SUCCESS) {
                            throw std::runtime_error(format("unable to allocate tensor '%s' in non-mmapped buffer", ggml_get_name(t)));
                        }
                        offset += align_up(ggml_backend_buft_get_alloc_size(buft, t));
                    }
                    if (use_mlock && ggml_backend_buffer_is_host(direct_buf)) {
                        pimpl->mlock_bufs.emplace_back(new llama_mlock);
                        auto & mlock_buf = pimpl->mlock_bufs.back();
                        mlock_buf->init   (ggml_backend_buffer_get_base(direct_buf));
                        mlock_buf->grow_to(ggml_backend_buffer_get_size(direct_buf));
                    }
                    bufs.emplace_back(direct_buf);
                }
            }
        } else {
            ggml_backend_buffer_t buf;
            // Lambda: is this tensor PAGED (handled by the pager pool)?
            // Per-layer FFN/attn weights are paged. Resident weights
            // (token_embd, output_norm, output.weight) and non-weight tensors
            // (RoPE freqs, positional embeddings, etc.) are NOT paged — they
            // get real allocation + load_all_data via the normal path.
            // Don't page tiny per-layer weights (RMS/norm scales, hyper-connection
            // scale/base vectors, attention sinks, expert-prob biases). Paging a
            // few-byte tensor is pointless (overhead >> payload) and a paged
            // non-matmul leaf left with buffer==NULL never gets a backend
            // assigned, tripping the gallocr buffer_id>=0 assert (hit on
            // DeepSeek V4's hc_attn_scale {3}). Standard {n_embd} norms are well
            // above this and stay paged, preserving existing behavior.
            constexpr size_t WP_MIN_PAGED_BYTES = 4096;
            auto is_paged_weight = [&](ggml_tensor * t) -> bool {
                const char * n = ggml_get_name(t);
                if (ml.get_weight(n) == nullptr) return false;  // not a weight at all
                if (std::strncmp(n, "token_embd", 10) == 0) return false;
                if (std::strncmp(n, "output_norm", 11) == 0) return false;
                if (std::strcmp (n, "output.weight") == 0)  return false;
                if (ggml_nbytes(t) < WP_MIN_PAGED_BYTES)    return false;  // tiny -> resident
                // WP_RESIDENT_DENSE: page ONLY routed experts; every dense
                // weight becomes resident (allocated by the manual loop below,
                // loaded by load_all_data). Must match the catalog filter.
                if (wp_resident_dense_enabled() && !wp_is_routed_expert(n)) return false;
                // Routed experts of resident blocks live on the island device as
                // ordinary tensors: allocated here, loaded by load_all_data, never
                // paged. MUST match the catalog filter below.
                if (wp_resident_experts.covers_tensor(n)) return false;
                return true;  // it's a paged per-layer weight
            };
            const bool paging_on_device_buft =
                params.weight_paging_enabled && !ggml_backend_buft_is_host(buft);
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf;
                }
            } else if (paging_on_device_buft) {
                // Manual per-tensor allocation: allocate a real buffer sized
                // ONLY for the non-paged (resident) tensors in this ctx. Paged
                // tensors are left with buffer == NULL / data == NULL so
                // gallocr skips them and the pager's eval_cb patches src->data
                // per op with the slot pointer.
                //
                // Doing alloc-the-whole-ctx-then-orphan would waste VRAM
                // proportional to the full paged-weight size — fine for small
                // models, fatal at 35B+ (22+GB orphaned, doesn't fit alongside
                // the pager pool on a 32 GB GPU).
                const size_t alignment = ggml_backend_buft_get_alignment(buft);
                auto align_up = [&](size_t s) { return (s + alignment - 1) & ~(alignment - 1); };
                size_t total = 0;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (is_paged_weight(t)) continue;
                    total += align_up(ggml_backend_buft_get_alloc_size(buft, t));
                }
                if (total == 0) {
                    // Pure-paged ctx (no resident tensors). Dummy size-0 buf.
                    buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0);
                } else {
                    buf = ggml_backend_buft_alloc_buffer(buft, total);
                    if (buf == nullptr) {
                        throw std::runtime_error(format(
                            "weight-paging: unable to allocate %zu B resident buffer on %s",
                            total, ggml_backend_buft_name(buft)));
                    }
                    char * base = (char *) ggml_backend_buffer_get_base(buf);
                    size_t offset = 0;
                    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                        if (is_paged_weight(t)) continue;
                        if (ggml_backend_tensor_alloc(buf, t, base + offset) != GGML_STATUS_SUCCESS) {
                            throw std::runtime_error(format(
                                "weight-paging: ggml_backend_tensor_alloc failed for %s",
                                ggml_get_name(t)));
                        }
                        offset += align_up(ggml_backend_buft_get_alloc_size(buft, t));
                    }
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer, normal path
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            // lock the buffers that hold the tensors: a multi_buffer has no base, and its parts are pageable memory when pinning fails
            if (use_mlock && !ml.no_alloc && ggml_backend_buffer_is_host(buf)) {
                std::vector<ggml_backend_buffer_t> lock_bufs;
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    if (t->buffer != nullptr && std::find(lock_bufs.begin(), lock_bufs.end(), t->buffer) == lock_bufs.end()) {
                        lock_bufs.push_back(t->buffer);
                    }
                }
                for (ggml_backend_buffer_t lock_buf : lock_bufs) {
                    pimpl->mlock_bufs.emplace_back(new llama_mlock);
                    auto & mlock_buf = pimpl->mlock_bufs.back();
                    mlock_buf->init   (ggml_backend_buffer_get_base(lock_buf));
                    mlock_buf->grow_to(ggml_backend_buffer_get_size(lock_buf));
                }
            }
            bufs.emplace_back(buf);
        }

        std::vector<ggml_backend_buffer_t> buf_ptrs;
        buf_ptrs.reserve(bufs.size());

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling: ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            buf_ptrs.emplace_back(buf.get());
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));

        ctx_bufs.emplace_back(ctx, std::move(buf_ptrs));
    }

    if (llama_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, n_layer_all);

        int n_repeating = n_gpu;
        if (n_repeating > 0) {
            LLAMA_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
            n_repeating--;
        }
        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_repeating);

        const int max_backend_supported_layers = n_layer_all + 1;
        const int max_offloadable_layers       = n_layer_all + 1;

        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements per buffer type
    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf: bufs) {
            LLAMA_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    if (ml.no_alloc && !params.weight_paging_enabled) {
        return true;
    }

    // Populate weight page info for the pager before load_all_data is conditionally skipped
    if (params.weight_paging_enabled) {
        for (auto & [ctx, bufs] : ctx_bufs) {
            // Determine the buft this ctx is bound to. Weight tensors have
            // buffer == NULL when paging is enabled (the allocator skips
            // them — see lines ~7995). The dummy buffer assigned to
            // non-weight tensors in the same ctx carries the buft, so
            // that's our handle on which device this ctx targets.
            ggml_backend_buffer_type_t ctx_buft = nullptr;
            for (const auto & buf : bufs) {
                if (buf != nullptr) {
                    ctx_buft = ggml_backend_buffer_get_type(buf);
                    break;
                }
            }

            bool ctx_has_paged_weights = false;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                const auto * weight = ml.get_weight(ggml_get_name(t));
                if (!weight) { continue; }
                if (wp_device_router_enabled && ctx_buft != nullptr) {
                    const char * n = ggml_get_name(t);
                    // Routed experts MUST land on their selected paging device.
                    // Non-expert (dense) tensors may be resident on EITHER GPU - the .* override
                    // defaults them to the resident device, but large non-attention tensors
                    // (token_embd/output) are intentionally placed on the paging device to free
                    // resident VRAM. Only fail loudly if an expert escaped the paging device.
                    const ggml_backend_buffer_type_t expected_paging_buft =
                        wp_device_layers.buft_for_tensor(n, wp_paging_buft);
                    if (wp_is_routed_expert(n) && expected_paging_buft != nullptr &&
                        !wp_resident_experts.covers_tensor(n) &&
                        ctx_buft != expected_paging_buft) {
                        throw std::runtime_error(format(
                            "weight-paging: routed expert %s landed on %s, expected paging device %s",
                            n, ggml_backend_buft_name(ctx_buft),
                            ggml_backend_buft_name(expected_paging_buft)));
                    }
                }
                // MAD-88: skip huge non-block tensors from paging. token_embd
                // and output are needed every forward pass (vocab embed +
                // logits), so paging them just adds SSD churn for no win.
                // Keeping them resident also lets the pool's slot stride
                // shrink to per-block-weight size, fitting many more slots.
                // These tensors are allocated and loaded via the normal-resident
                // path in the alloc loop below (see "resident weight" handling).
                {
                    const char * n = ggml_get_name(t);
                    if (std::strncmp(n, "token_embd", 10) == 0 ||
                        std::strncmp(n, "output_norm", 11) == 0 ||
                        std::strcmp (n, "output.weight") == 0) {
                        continue;
                    }
                    // Tiny per-layer weights stay resident — see WP_MIN_PAGED_BYTES
                    // rationale above (paged non-matmul leaf gets no backend ->
                    // gallocr buffer_id assert; hit on DeepSeek V4 hc_attn_scale).
                    if (ggml_nbytes(t) < WP_MIN_PAGED_BYTES) {
                        continue;
                    }
                }
                llama_weight_page_info info;
                info.name     = ggml_get_name(t);
                info.file_idx = weight->idx;
                info.offset   = weight->offs;
                info.size     = ggml_nbytes(t);
                // Detect consolidated MoE expert tensors. Pattern:
                // "ffn_<role>_exps.weight" with a dim > 1 holding the
                // expert axis. Different ggml model loaders place the
                // expert axis in different ne[] slots — Qwen3-MoE puts
                // it at ne[2], some MiniMax-class models at ne[3] or
                // even in stride-only form. Pick the largest "extra"
                // dim beyond the standard input/output axes.
                {
                    const char * tname  = info.name.c_str();
                    const char * exps_p = std::strstr(tname, "ffn_");
                    bool is_consolidated = false;
                    if (exps_p != nullptr) {
                        is_consolidated =
                            std::strstr(exps_p, "ffn_up_exps.")   != nullptr ||
                            std::strstr(exps_p, "ffn_gate_exps.") != nullptr ||
                            std::strstr(exps_p, "ffn_down_exps.") != nullptr;
                    }
                    if (is_consolidated) {
                        // Expert axis: ne[2] in Qwen3-MoE convention,
                        // ne[3] in some MiniMax-class layouts. Pick the
                        // largest dim beyond input/output (ne[0]/ne[1]).
                        int n_exp = 0;
                        if (t->ne[2] > 1) {
                            n_exp = (int) t->ne[2];
                        } else if (t->ne[3] > 1) {
                            n_exp = (int) t->ne[3];
                        }
                        if (n_exp > 1) {
                            info.n_experts = n_exp;
                        }
                    }
                    info.is_expert = is_consolidated;
                }
                // WP_RESIDENT_DENSE: register ONLY routed-expert tensors with
                // the pager; dense tensors are resident (allocated above by the
                // manual loop) and must NOT get a pool placeholder. This filter
                // MUST agree with is_paged_weight() — both use the routed-expert
                // predicate — or a tensor is never-allocated-never-loaded.
                // MUST match is_paged_weight() above, including the resident-expert
                // exclusion: a tensor in one filter but not the other is either
                // never-allocated-never-loaded or paged-but-unallocated.
                const bool page_this = (!wp_resident_dense_enabled() || info.is_expert) &&
                                       !wp_resident_experts.covers_tensor(ggml_get_name(t));
                if (page_this) {
                    ml.weight_page_infos.push_back(info);
                    // Collect the actual model tensor pointer for the weight pager
                    if (weight_pager) {
                        weight_pager->weight_tensor_ptrs.push_back(t);
                        weight_pager->weight_tensor_bufts.push_back(ctx_buft);
                    }
                    ctx_has_paged_weights = true;
                }
            }

            // Record the buft once per ctx that owns paged weight tensors.
            // De-dupe so the multi-device guard reads a clean set.
            if (ctx_has_paged_weights && ctx_buft != nullptr && weight_pager) {
                bool seen = false;
                for (auto * existing : weight_pager->weight_bufts) {
                    if (existing == ctx_buft) { seen = true; break; }
                }
                if (!seen) {
                    weight_pager->weight_bufts.push_back(ctx_buft);
                }
            }
        }
    }

    // Pipeline band: the pager catalog must contain ONLY owned layers. This
    // follows from create_tensor skipping out-of-band tensors (the catalog is
    // keyed on the tensors actually loaded), but a disagreement here produces
    // never-allocated-never-loaded garbage rather than a crash -- so assert
    // it explicitly instead of assuming it.
    if (params.weight_paging_enabled && pipeline_band_enabled()) {
        for (const auto & info : ml.weight_page_infos) {
            const int32_t blk = llama_pipeline_tensor_block_index(info.name.c_str());
            if (blk >= 0 && (blk < params.pipeline_layer_first || blk > params.pipeline_layer_last)) {
                throw std::runtime_error(format(
                    "pipeline: pager catalog contains out-of-band tensor '%s' (band is [%d, %d])",
                    info.name.c_str(), params.pipeline_layer_first, params.pipeline_layer_last));
            }
        }
    }

    // without mmap, load non-host buffers first: their tensors go through a staging buffer,
    // which is cheapest while the fewest weights are resident (upstream #27483)
    if (!ml.use_mmap) {
        std::stable_partition(ctx_bufs.begin(), ctx_bufs.end(), [](const auto & x) {
            const auto & bufs = x.second;
            return !bufs.empty() && !ggml_backend_buffer_is_host(bufs[0]);
        });
    }

    // load tensor data. With WP_RESIDENT_DENSE enabled, only routed experts
    // are cataloged/paged; dense and attention tensors use the normal resident
    // allocator. Other weight-paging modes still leave paged tensors with
    // buffer == NULL for the pager to handle. Iterate every ctx:
    // load_all_data internally skips tensors with buffer == NULL and loads the
    // resident tensors allocated above.
    {
        int ctx_i = 0;
        for (auto & [ctx, bufs] : ctx_bufs) {
            ggml_backend_buffer_t any_buf = bufs.empty() ? nullptr : bufs[0];
            int n_t = 0;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) ++n_t;
            LLAMA_LOG_WARN("[load_loop] ctx[%d] tensors=%d any_buf=%p host=%d buft=%s\n",
                           ctx_i, n_t,
                           (void*)any_buf,
                           any_buf ? (int)ggml_backend_buffer_is_host(any_buf) : -1,
                           any_buf ? ggml_backend_buffer_name(any_buf) : "(none)");
            // list tensors in this ctx (limit to first 10 for sanity + any matching token_embd/output)
            int shown = 0;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                const char * nm = ggml_get_name(t);
                bool is_interesting = nm && (std::strstr(nm, "token_embd") != nullptr || std::strncmp(nm, "output", 6) == 0);
                if (shown < 5 || is_interesting) {
                    LLAMA_LOG_WARN("[load_loop]   ctx[%d] tensor=%p name=%s data=%p buf=%p\n",
                                   ctx_i, (void*)t, nm, t->data, (void*)t->buffer);
                    ++shown;
                }
            }
            ++ctx_i;
            if (ml.no_alloc && !params.weight_paging_enabled) continue;
            if (!ml.load_all_data(ctx, bufs, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
                return false;
            }
        }
    }

    if (use_mmap_buffer) {
        for (auto & mapping : ml.mappings) {
            pimpl->mappings.emplace_back(std::move(mapping));
        }
    }

    // FP8_B128 phase 2: every resident weight is now loaded (see the
    // load_all_data loop above) -- safe to compare sidecar bytes. Skipped
    // entirely for the (overwhelmingly common) case of no FP8_B128 tensors:
    // fp8b128() misses on every lookup and check_pair returns immediately.
    if (!ml.no_alloc) {
        llama_model_validate_fp8_rotation_groups(*this);
        llama_model_build_ssm_a_log_sidecars(*this);
        llama_model_build_ssm_ba_merged(*this);
        // moe_v1 arenas for the fused ML8_MOE_FFN op (env LLAMA_ML8_MOE_FUSED; no-op unless the
        // device supports the op, see llama-ml8-moe-arena.cpp)
        llama_model_build_ml8_moe_arenas(*this);
    }

    // per-layer token embedding scale (device read, so only after the weights are loaded)
    if (!ml.no_alloc && per_layer_tok_embd_s) {
        ggml_backend_tensor_get(per_layer_tok_embd_s, &per_layer_tok_embd_scale, 0, sizeof(per_layer_tok_embd_scale));
    }

    load_tensors_hadamard();

    return true;
}

// read and check the prism.hadamard metadata, and record the folded weights (load_tensors_hadamard makes the tensors)
void llama_model_base::load_hparams_hadamard(llama_model_loader & ml) {
    uint32_t hadamard_version = 0;
    ml.get_key(LLM_KV_PRISM_HADAMARD_TIED_OUTPUT, hdmd.tied_output, false);
    if (ml.get_key(LLM_KV_PRISM_HADAMARD_VERSION, hadamard_version, false)) {
        if (hadamard_version != 1 && hadamard_version != 2) {
            throw std::runtime_error(format("unsupported prism.hadamard.version: %u", hadamard_version));
        }

        // the rotation blocks of the inputs of ffn_down, attn_output and ssm_out would straddle the device slices,
        // and the sign vectors and the grouped GDN head order of ssm_out have no tensor split state
        if (split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("LLAMA_SPLIT_MODE_TENSOR is not supported for models with Hadamard-folded weights (prism.hadamard), use -sm layer");
        }

        if ((hadamard_version == 2) != hdmd.tied_output) {
            throw std::runtime_error("prism.hadamard version 2 requires tied_output=true; version 1 forbids it");
        }
        if (hdmd.tied_output && ml.get_weight("output.weight")) {
            throw std::runtime_error("prism.hadamard.tied_output requires output.weight to be absent");
        }

        uint32_t block_size = 0;
        std::string transform;
        std::string axis;
        std::string sign_mode;
        std::vector<std::string> weight_names;

        ml.get_key(LLM_KV_PRISM_HADAMARD_BLOCK_SIZE, block_size);
        ml.get_key(LLM_KV_PRISM_HADAMARD_TRANSFORM, transform);
        ml.get_key(LLM_KV_PRISM_HADAMARD_AXIS, axis);
        ml.get_key(LLM_KV_PRISM_HADAMARD_SIGN_MODE, sign_mode);
        ml.get_arr(LLM_KV_PRISM_HADAMARD_WEIGHT_NAMES, weight_names);

        if (block_size == 0 || (block_size & (block_size - 1)) != 0) {
            throw std::runtime_error(format("invalid prism.hadamard.block_size: %u", block_size));
        }
        if (transform != "normalized-sylvester-walsh-hadamard") {
            throw std::runtime_error(format("unsupported prism.hadamard.transform: %s", transform.c_str()));
        }
        if (axis != "input-last-dimension") {
            throw std::runtime_error(format("unsupported prism.hadamard.axis: %s", axis.c_str()));
        }
        if (sign_mode != "identity" && sign_mode != "explicit") {
            throw std::runtime_error(format("unsupported prism.hadamard.sign_mode: %s", sign_mode.c_str()));
        }
        if (weight_names.empty()) {
            throw std::runtime_error("prism.hadamard.weight_names is empty");
        }

        if (sign_mode == "explicit") {
            std::vector<int32_t> sign_widths;
            std::vector<int32_t> sign_values;
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_WIDTHS, sign_widths);
            ml.get_arr(LLM_KV_PRISM_HADAMARD_SIGN_VALUES, sign_values);
            // explicit mode with no widths gives an empty sign table, which acts as identity and changes the model
            if (sign_widths.empty()) {
                throw std::runtime_error("prism.hadamard.sign_mode is explicit but sign_widths is empty");
            }
            size_t off = 0;
            for (const int32_t width : sign_widths) {
                if (width <= 0 || (uint32_t) width % block_size != 0 || off + width > sign_values.size()) {
                    throw std::runtime_error(format("invalid prism.hadamard sign width: %d", width));
                }
                if (hdmd.sign_data.count(width)) {
                    throw std::runtime_error(format("duplicate prism.hadamard sign width: %d", width));
                }
                auto & vec = hdmd.sign_data[width];
                vec.assign(sign_values.begin() + off, sign_values.begin() + off + width);
                for (const int32_t v : vec) {
                    if (v != 1 && v != -1) {
                        throw std::runtime_error("prism.hadamard sign values must be +/-1");
                    }
                }
                off += width;
            }
            if (off != sign_values.size()) {
                throw std::runtime_error("prism.hadamard.sign_values length mismatch");
            }
        }

        ml.get_key(LLM_KV_PRISM_HADAMARD_GDN_V_GROUPED, hdmd.gdn_v_grouped, false);

        // only build_lora_mm/build_lora_mm_id apply the transform: refuse archs and tensor kinds that can skip them
        switch (arch) {
            case LLM_ARCH_LFM3:
            case LLM_ARCH_LLAMA:
            case LLM_ARCH_QWEN3:
            case LLM_ARCH_QWEN3MOE:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
            case LLM_ARCH_QWEN3NEXT:
                break;
            default:
                throw std::runtime_error(format(
                    "prism.hadamard: arch '%s' is not verified to apply the activation transform to all folded weights",
                    llm_arch_name(arch)));
        }

        // a folded weight W_f = W*D*H is the weight W with the +1/-1 signs D and the normalized block Hadamard H folded in
        // H*H = I and D*D = I, so W*x = W_f*(H*(D*x)): the graph applies D, then H, to the matmul input
        const auto is_foldable_weight = [](const std::string & name) {
            static const char * kinds[] = {
                "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output",
                "ffn_gate", "ffn_up", "ffn_down",
                "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps",
                "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                "ssm_out",
                "shortconv.in_proj", "shortconv.out_proj",
            };
            if (name == "output.weight") {
                return true; // the output head is built through build_lora_mm in every arch
            }
            if (name.compare(0, 4, "blk.") != 0) {
                return false;
            }
            size_t pos = 4;
            while (pos < name.size() && isdigit((unsigned char) name[pos])) {
                pos++;
            }
            if (pos == 4 || pos >= name.size() || name[pos] != '.') {
                return false;
            }
            pos++;
            for (const char * kind : kinds) {
                const std::string suffix = std::string(kind) + ".weight";
                if (name.compare(pos, std::string::npos, suffix) == 0) {
                    return true;
                }
            }
            return false;
        };

        for (const auto & weight_name : weight_names) {
            if (!is_foldable_weight(weight_name)) {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not on a verified Hadamard-aware matmul path", weight_name.c_str()));
            }
            if (!hdmd.weight_blocks.emplace(weight_name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard weight: %s", weight_name.c_str()));
            }
        }

        // tables read by row lookup store latent rows: the inverse transform goes on the lookup result
        std::vector<std::string> inverse_names;
        ml.get_arr(LLM_KV_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, inverse_names, false);
        for (const auto & name : inverse_names) {
            // the graph applies the inverse only after the token-embedding lookup, other latent tables stay rotated
            if (name != "token_embd.weight") {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not a verified inverse-after-lookup table", name.c_str()));
            }
            if (hdmd.weight_blocks.count(name) || !hdmd.inverse_blocks.emplace(name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard inverse weight: %s", name.c_str()));
            }
        }
    }

    if (hdmd.tied_output) {
        if (hadamard_version != 2) {
            throw std::runtime_error("prism.hadamard.tied_output requires version 2");
        }
        const auto it = hdmd.inverse_blocks.find("token_embd.weight");
        if (it == hdmd.inverse_blocks.end()) {
            throw std::runtime_error("prism.hadamard.tied_output requires a latent token embedding");
        }
        hdmd.weight_blocks.emplace("token_embd.weight", it->second);
    } else if (hdmd.inverse_blocks.count("token_embd.weight") && !ml.get_weight("output.weight")) {
        throw std::runtime_error("a tied Hadamard output requires version 2 and tied_output=true");
    }
}

// make one Hadamard matrix per block size and one sign vector per width (the GGUF does not contain them)
// each tensor goes on the buffer type of its weights (never a CPU extra type), and each transform goes in hdmd.rot or hdmd.inv
void llama_model_base::load_tensors_hadamard() {
    if (hdmd.weight_blocks.empty() && hdmd.inverse_blocks.empty()) {
        return;
    }

    struct hadamard_rotation {
        uint32_t block_size;
        ggml_backend_buffer_type_t buft;
        ggml_tensor * tensor;
    };

    std::vector<hadamard_rotation> rotations;
    std::map<std::pair<uint32_t, ggml_backend_buffer_type_t>, ggml_tensor *> sign_tensors;

    const std::pair<const std::unordered_map<std::string, uint32_t> *, llama_hadamard_rotations *> groups[] = {
        { &hdmd.weight_blocks,  &hdmd.rot },
        { &hdmd.inverse_blocks, &hdmd.inv  },
    };
    // inverse transforms use the buffer type of the forward rotations, not the host type of a CPU-mapped table (no PCIe round trip per token)
    ggml_backend_buffer_type_t preferred_buft = nullptr;

    for (const auto & [blocks, target] : groups) {
        for (const auto & entry : *blocks) {
            const std::string & weight_name = entry.first;
            const uint32_t block_size = entry.second;
            const ggml_tensor * weight = get_tensor(weight_name.c_str());
            if (hdmd.tied_output && weight_name == "token_embd.weight") {
                weight = target == &hdmd.rot ? output : tok_embd;
                if (!weight || strcmp(weight->name, "token_embd.weight") != 0) {
                    throw std::runtime_error("prism.hadamard.tied_output is not bound to the token embedding");
                }
            }
            if (weight == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight not found: %s", weight_name.c_str()));
            }
            if (weight->ne[0] % block_size != 0) {
                throw std::runtime_error(format(
                    "prism.hadamard block size %u does not divide input dimension %lld for %s",
                    block_size, (long long) weight->ne[0], weight_name.c_str()));
            }
            if (weight->buffer == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight has no buffer: %s", weight_name.c_str()));
            }

            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(weight->buffer);
            // CPU extra buffer types (e.g. CPU_REPACK) only accept tensors they can repack
            if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
                if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    buft = ggml_backend_dev_buffer_type(dev);
                }
            }
            if (target == &hdmd.rot) {
                preferred_buft = buft;
            } else if (preferred_buft) {
                buft = preferred_buft;
            }
            auto it = std::find_if(rotations.begin(), rotations.end(),
                    [block_size, buft](const hadamard_rotation & rotation) {
                        return rotation.block_size == block_size && rotation.buft == buft;
                    });

            if (it == rotations.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ ggml_tensor_overhead(),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ggml_context_ptr ctx { ggml_init(params) };
                if (!ctx) {
                    throw std::runtime_error("failed to create Hadamard rotation context");
                }

                ggml_tensor * rotation = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, block_size, block_size);
                char rotation_name[GGML_MAX_NAME];
                snprintf(rotation_name, sizeof(rotation_name), "prism.hadamard.%u", block_size);
                ggml_set_name(rotation, rotation_name);

                ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                if (!buffer) {
                    throw std::runtime_error(format("unable to allocate %s Hadamard rotation buffer", ggml_backend_buft_name(buft)));
                }
                ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                std::vector<float> data((size_t) block_size * block_size);
                const float scale = 1.0f / sqrtf((float) block_size);
                for (uint32_t row = 0; row < block_size; ++row) {
                    for (uint32_t col = 0; col < block_size; ++col) {
                        uint32_t parity = row & col;
                        parity ^= parity >> 16;
                        parity ^= parity >> 8;
                        parity ^= parity >> 4;
                        parity ^= parity >> 2;
                        parity ^= parity >> 1;
                        data[(size_t) row * block_size + col] = (parity & 1) ? -scale : scale;
                    }
                }
                ggml_backend_tensor_set(rotation, data.data(), 0, data.size() * sizeof(float));

                std::vector<ggml_backend_buffer_ptr> buffers;
                buffers.emplace_back(std::move(buffer));
                pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                rotations.push_back({ block_size, buft, rotation });
                it = std::prev(rotations.end());
            }

            ggml_tensor * sign_tensor = nullptr;
            if (!hdmd.sign_data.empty()) {
                const uint32_t width = (uint32_t) weight->ne[0];
                const auto sd = hdmd.sign_data.find(width);
                if (sd == hdmd.sign_data.end()) {
                    throw std::runtime_error(format(
                        "prism.hadamard has no sign vector for width %u (%s)", width, weight_name.c_str()));
                }
                const auto key = std::make_pair(width, buft);
                auto st = sign_tensors.find(key);
                if (st == sign_tensors.end()) {
                    ggml_init_params params = {
                        /*.mem_size   =*/ ggml_tensor_overhead(),
                        /*.mem_buffer =*/ NULL,
                        /*.no_alloc   =*/ true,
                    };
                    ggml_context_ptr ctx { ggml_init(params) };
                    if (!ctx) {
                        throw std::runtime_error("failed to create Hadamard sign context");
                    }

                    ggml_tensor * signs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
                    char sign_name[GGML_MAX_NAME];
                    snprintf(sign_name, sizeof(sign_name), "prism.hadamard.signs.%u", width);
                    ggml_set_name(signs, sign_name);

                    ggml_backend_buffer_ptr buffer { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
                    if (!buffer) {
                        throw std::runtime_error(format("unable to allocate %s Hadamard sign buffer", ggml_backend_buft_name(buft)));
                    }
                    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                    std::vector<float> data(width);
                    for (uint32_t i = 0; i < width; ++i) {
                        data[i] = (float) sd->second[i];
                    }
                    ggml_backend_tensor_set(signs, data.data(), 0, data.size() * sizeof(float));

                    std::vector<ggml_backend_buffer_ptr> buffers;
                    buffers.emplace_back(std::move(buffer));
                    pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
                    st = sign_tensors.emplace(key, signs).first;
                }
                sign_tensor = st->second;
            }

            llama_hadamard_transform transform { it->tensor, sign_tensor };
            // the GDN output projection reads its value heads in tiled order, see set_gdn_v_perm
            if (hdmd.gdn_v_grouped && weight_name.find(".ssm_out.") != std::string::npos &&
                !transform.set_gdn_v_perm(weight->ne[0], hparams.ssm_dt_rank, hparams.ssm_n_group)) {
                throw std::runtime_error(format("prism.hadamard: bad GDN head geometry for %s", weight_name.c_str()));
            }
            target->emplace(weight, transform);
        }
    }

    LLAMA_LOG_INFO("%s: loaded %zu Hadamard-folded weight(s) (%zu inverse-lookup) using %zu rotation(s) and %zu sign vector(s)\n",
            __func__, hdmd.rot.size() + hdmd.inv.size(), hdmd.inv.size(), rotations.size(), sign_tensors.size());
}

ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags,
                                              const std::vector<std::string> * concat_parts) {
    // Pipeline band: tensors outside the owned band are simply not created.
    // The arch loaders store the nullptr and the band-aware graph builders
    // never touch unowned layers, so this is the single funnel through which
    // every arch skips out-of-band weights. The predicate is shared with
    // wp-stage-split (llama_pipeline_owns_tensor) so the tensors a stage
    // file contains and the tensors the loader creates cannot disagree.
    if (pipeline_band_enabled()) {
        const bool duplicated_embd =
            tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED);
        if (!llama_pipeline_owns_tensor(
                params.pipeline_layer_first, params.pipeline_layer_last,
                (int32_t) hparams.n_layer(), (int32_t) hparams.n_layer_nextn,
                tn.str().c_str(), duplicated_embd)) {
            return nullptr;
        }
    }
    // fork loaders may still request "<w>.scale" / "<w>.input_scale" explicitly; when the automatic path below already
    // created that tensor, hand back the same tensor instead of creating a second one of the same name
    if (tn.suffix != nullptr && (strcmp(tn.suffix, "scale") == 0 || strcmp(tn.suffix, "input_scale") == 0)) {
        const std::string sname = tn.str();
        for (auto & [_, ctx_ptr] : ml.ctx_map) {
            if (ggml_tensor * existing = ggml_get_tensor(ctx_ptr.get(), sname.c_str())) {
                return existing;
            }
        }
    }
    const buft_list_t * buft_list_layer = nullptr;
    if (tn.bid != -1) {
        // blocks that are not model layers (e.g. the blocks of a head) go with the output
        buft_list_layer = (size_t) tn.bid < pimpl->dev_layer.size() ? pimpl->dev_layer.at(tn.bid).buft_list : pimpl->dev_output.buft_list;
    }
    ggml_tensor * t = ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
        tn, ne, flags, concat_parts);

    if (tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 || (flags & llama_model_loader::TENSOR_NO_SCALE)) {
        return t;
    }
    const ggml_op op = llm_tensor_info_for(tn.tensor).op;
    if (op != GGML_OP_MUL_MAT && op != GGML_OP_MUL_MAT_ID) {
        return t;
    }
    if (t == nullptr && !(flags & llama_model_loader::TENSOR_SKIP)) {
        return t;
    }

    const int scale_flags = TENSOR_NOT_REQUIRED | (flags & (TENSOR_SKIP | TENSOR_DUPLICATED));
    const std::pair<const char *, std::unordered_map<const ggml_tensor *, ggml_tensor *> *> scale_suffixes[] = {
        { "scale",       &w_scales.scale       },
        { "input_scale", &w_scales.input_scale },
    };
    for (const auto & [suffix, map] : scale_suffixes) {
        const LLM_TN_IMPL tn_s(tn.arch, tn.tensor, suffix, tn.bid, tn.xid);
        const std::string name = tn_s.str();
        const ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
        const int64_t * ne = nullptr;
        if (meta != nullptr) {
            ne = meta->ne;
        } else {
            const int64_t tid = gguf_find_tensor(ml.metadata, name.c_str());
            if (tid == -1) {
                continue;
            }
            ne = gguf_get_tensor_ne(ml.metadata, tid);
        }
        ggml_tensor * s = ml.create_tensor(
            hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
            tn_s, {ne[0], ne[1], ne[2], ne[3]}, scale_flags);
        if (t != nullptr && s != nullptr) {
            if (s->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("scale tensor %s must be F32", s->name));
            }
            if (strcmp(suffix, "input_scale") == 0 && !ggml_is_scalar(s) &&
                    !(op == GGML_OP_MUL_MAT_ID && ggml_is_vector(s) && s->ne[0] == t->ne[2])) {
                throw std::runtime_error(format("input scale tensor %s must be scalar or have one value per expert", s->name));
            }
            // NVFP4 radiance: scale2 is folded into the packed radiance multiplier at load; the graph must not scale
            // again. The ".scale" tensor itself is still created and loaded (it is read by the loader hook).
            if (strcmp(suffix, "scale") == 0 && llama_nvfp4_radiance_claimed(t)) {
                continue;
            }
            (*map)[t] = s;
        }
    }

    return t;
}

std::string llama_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string llama_model::type_name() const {
    return llm_type_name(type);
}

std::string llama_model::desc() const {
    return pimpl->desc_str;
}

llama_ftype llama_model::ftype() const {
    return pimpl->ftype;
}

size_t llama_model::size() const {
    return pimpl->n_bytes;
}

size_t llama_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t llama_model::n_devices() const {
    return devices.size();
}

const float * llama_model::tensor_split() const {
    return params.tensor_split;
}

// Falls back to tensor_split when unset, so an unspecified --tensor-split-attn is
// exactly the previous single-ratio behaviour.
const float * llama_model::tensor_split_attn() const {
    return params.tensor_split_attn != nullptr ? params.tensor_split_attn : params.tensor_split;
}

uint32_t llama_model::n_gpu_layers() const {
    // note: plus 1 for the "output" layer
    return params.n_gpu_layers >= 0 ? params.n_gpu_layers : hparams.n_layer_all + 1;
}

llama_split_mode llama_model::split_mode() const {
    return params.split_mode;
}

bool llama_model::pipeline_band_enabled() const {
    return llama_pipeline_band_enabled(params.pipeline_layer_first, params.pipeline_layer_last);
}

int32_t llama_model::pipeline_layer_first() const {
    return pipeline_band_enabled() ? params.pipeline_layer_first : 0;
}

int32_t llama_model::pipeline_layer_last() const {
    // note: n_layer() excludes the NextN layers -- bands never own those
    return pipeline_band_enabled() ? params.pipeline_layer_last : (int32_t) hparams.n_layer() - 1;
}

int32_t llama_model::pipeline_n_owned_layer() const {
    return pipeline_layer_last() - pipeline_layer_first() + 1;
}

bool llama_model::no_alloc() const {
    return params.no_alloc;
}

bool llama_model_release_tensor_buffer(const llama_model & model, const ggml_tensor * any_tensor_in_it) {
    if (!any_tensor_in_it || !any_tensor_in_it->buffer) {
        return false;
    }
    // pimpl is a unique_ptr: operator-> gives the mutable impl through a const model (only this release path writes it)
    const ggml_backend_buffer_t target = any_tensor_in_it->buffer;
    for (auto & [ctx_ptr, bufs] : model.pimpl->ctxs_bufs) {
        bool hit = false;
        for (const auto & buf : bufs) {
            hit = hit || buf.get() == target;
        }
        if (!hit) {
            continue;
        }
        const ggml_backend_buffer_type_t target_buft = ggml_backend_buffer_get_type(target);
        if (llama_exps_buft_inner(target_buft) == target_buft) {
            LLAMA_LOG_WARN("%s: refusing to release %s: not an expert buffer\n", __func__, ggml_backend_buffer_name(target));
            return false;
        }
        // IKF_VR_DENSEBUF: a "_DENSE" buffer holds the dense attention tensors (llama_dense_tensor_name), an "_EXPS" one the experts
        const bool dense = llama_dense_buft(target_buft);
        const char * what = dense ? "dense" : "expert";
        ggml_context * ctx = ctx_ptr.get();
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            // the per-tensor scales of the expert weights (upstream ".scale"/".input_scale", created next to their weight
            // in the same buffer) go with them: once the engine owns the experts, neither is read by the graph
            static const std::regex re_exps_scale(R"(^blk\.[0-9]+\.ffn_(gate_up|down)_exps\.(scale|input_scale)$)");
            const bool name_ok = dense ? llama_dense_tensor_name(ggml_get_name(t)) :
                (llama_exps_tensor_name(ggml_get_name(t)) || std::regex_match(ggml_get_name(t), re_exps_scale));
            if (!name_ok) {
                LLAMA_LOG_WARN("%s: refusing to release %s: tensor %s is not %s %s tensor\n", __func__,
                        ggml_backend_buffer_name(target), ggml_get_name(t), dense ? "a" : "an", what);
                return false;
            }
        }
        size_t freed = 0;
        for (const auto & buf : bufs) {
            freed += ggml_backend_buffer_get_size(buf.get());
        }
        const std::string name = ggml_backend_buft_name(ggml_backend_buffer_get_type(target));

        // sentinel: graph reserve (llama_context::sched_reserve) runs after the engine's create(). The expert tensors must keep
        // a non-null data pointer on a device buffer, or ggml-alloc would reserve them again (13.6 GB) or re-home them. Nothing
        // reads the sentinel: once the engine owns the experts, these tensors are not read.
        llama_model & mmodel = const_cast<llama_model &>(model);   // the sentinel is model state, mutated only here
        ggml_backend_buffer_ptr placeholder(ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(target), 256));
        if (!placeholder || ggml_backend_buffer_get_base(placeholder.get()) == nullptr) {
            LLAMA_LOG_WARN("%s: refusing to release %s: no sentinel buffer\n", __func__, name.c_str());
            return false;
        }
        void * const sentinel = ggml_backend_buffer_get_base(placeholder.get());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = placeholder.get();
            t->data   = sentinel;
        }
        mmodel.exps_placeholder_bufs.push_back(std::move(placeholder));

        bufs.clear();   // ggml_backend_buffer_ptr frees the expert buffer here; the entry is empty, so the iterators skip it
        LLAMA_LOG_WARN("%s: released %s %s buffer: %.0f MiB freed\n", __func__, name.c_str(), what, freed / 1048576.0);
        return true;
    }
    return false;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        if (bufs.empty()) {
            continue;   // released by llama_model_release_tensor_buffer
        }
        if (no_alloc()) {
            GGML_ASSERT(bufs.size() == 1);
            ggml_backend_buffer_t buf = bufs[0].get();
            GGML_ASSERT(ggml_backend_buffer_get_base(buf) == nullptr);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            for (const auto & buf : bufs) {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
            }
        }
    }
    return ret;
}

uint64_t llama_model::n_elements() const {
    return pimpl->n_elements;
}

void llama_model::print_info() const {
    const std::string rope_scaling_type = llama_rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<int32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<int32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    LLAMA_LOG_INFO("%s: arch                  = %s\n",     __func__, arch_name().c_str());
    LLAMA_LOG_INFO("%s: vocab_only            = %d\n",     __func__, hparams.vocab_only);
    LLAMA_LOG_INFO("%s: no_alloc              = %d\n",     __func__, no_alloc());

    if (!hparams.vocab_only) {
        LLAMA_LOG_INFO("%s: n_ctx_train           = %u\n",     __func__, hparams.n_ctx_train);
        LLAMA_LOG_INFO("%s: n_embd_inp            = %u\n",     __func__, hparams.n_embd_inp());
        LLAMA_LOG_INFO("%s: n_embd                = %u\n",     __func__, hparams.n_embd);
        LLAMA_LOG_INFO("%s: n_embd_out            = %u\n",     __func__, hparams.n_embd_out());
        LLAMA_LOG_INFO("%s: n_layer               = %u\n",     __func__, hparams.n_layer());
        LLAMA_LOG_INFO("%s: n_layer_all           = %u\n",     __func__, hparams.n_layer_all);
        LLAMA_LOG_INFO("%s: n_head                = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_head_kv             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_rot                 = %u\n",     __func__, hparams.n_rot_full);
        LLAMA_LOG_INFO("%s: n_swa                 = %u\n",     __func__, hparams.n_swa);
        LLAMA_LOG_INFO("%s: is_swa_any            = %u\n",     __func__, hparams.is_swa_any());
        LLAMA_LOG_INFO("%s: non_causal_type       = %d\n",     __func__, hparams.non_causal_type);
        LLAMA_LOG_INFO("%s: n_embd_head_k         = %u\n",     __func__, hparams.n_embd_head_k_full);
        LLAMA_LOG_INFO("%s: n_embd_head_v         = %u\n",     __func__, hparams.n_embd_head_v_full);
        LLAMA_LOG_INFO("%s: n_gqa                 = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_k_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_v_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: f_norm_eps            = %.1e\n",   __func__, hparams.f_norm_eps);
        LLAMA_LOG_INFO("%s: f_norm_rms_eps        = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        LLAMA_LOG_INFO("%s: f_clamp_kqv           = %.1e\n",   __func__, hparams.f_clamp_kqv);
        LLAMA_LOG_INFO("%s: f_max_alibi_bias      = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        LLAMA_LOG_INFO("%s: f_logit_scale         = %.1e\n",   __func__, hparams.f_logit_scale);
        LLAMA_LOG_INFO("%s: f_attn_scale          = %.1e\n",   __func__, hparams.f_attention_scale);
        LLAMA_LOG_INFO("%s: f_attn_value_scale    = %.4f\n",   __func__, hparams.f_attn_value_scale);
        LLAMA_LOG_INFO("%s: n_ff                  = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert              = %u\n",     __func__, hparams.n_expert);
        LLAMA_LOG_INFO("%s: n_expert_used         = %u\n",     __func__, hparams.n_expert_used());
        LLAMA_LOG_INFO("%s: n_expert_groups       = %d\n",     __func__, hparams.n_expert_groups);
        LLAMA_LOG_INFO("%s: n_group_used          = %d\n",     __func__, hparams.n_group_used);
        LLAMA_LOG_INFO("%s: causal attn           = %d\n",     __func__, hparams.causal_attn);
        LLAMA_LOG_INFO("%s: pooling type          = %d\n",     __func__, hparams.pooling_type);
        LLAMA_LOG_INFO("%s: rope type             = %d\n",     __func__, hparams.rope_type);
        LLAMA_LOG_INFO("%s: rope scaling          = %s\n",     __func__, rope_scaling_type.c_str());
        LLAMA_LOG_INFO("%s: freq_base_train       = %.1f\n",   __func__, hparams.rope_freq_base_train);
        LLAMA_LOG_INFO("%s: freq_scale_train      = %g\n",     __func__, hparams.rope_freq_scale_train);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            LLAMA_LOG_INFO("%s: freq_base_swa         = %.1f\n",   __func__, hparams.rope_freq_base_train_swa);
            LLAMA_LOG_INFO("%s: freq_scale_swa        = %g\n",     __func__, hparams.rope_freq_scale_train_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_k_swa     = %u\n",     __func__, hparams.n_embd_head_k_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_v_swa     = %u\n",     __func__, hparams.n_embd_head_v_swa);
            LLAMA_LOG_INFO("%s: n_rot_swa             = %u\n",     __func__, hparams.n_rot_swa);
        }
        LLAMA_LOG_INFO("%s: n_ctx_orig_yarn       = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        LLAMA_LOG_INFO("%s: rope_yarn_log_mul     = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
        LLAMA_LOG_INFO("%s: rope_finetuned        = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        if (arch == LLM_ARCH_GRANITE &&
            std::any_of(hparams.deepstack_mapping_arr.begin(),
                        hparams.deepstack_mapping_arr.end(),
                        [](const auto & entry) { return entry >= 0; })) {
            LLAMA_LOG_INFO("%s: deepstack_mapping_arr = %s\n", __func__,
                           print_f([&](uint32_t il) { return hparams.deepstack_mapping_arr[il]; },
                           hparams.n_layer_all).c_str());
        }
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            LLAMA_LOG_INFO("%s: mrope sections        = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ) {
            LLAMA_LOG_INFO("%s: rope section order    = %s\n", __func__, llama_rope_section_order_name(hparams.rope_section_order).c_str());
        }
        if (!classifier_labels.empty()) {
            LLAMA_LOG_INFO("%s: n_cls_out             = %u\n", __func__, hparams.n_cls_out);

            size_t i = 0;
            for (const auto & label : classifier_labels) {
                LLAMA_LOG_INFO("%s: cls_label[%2zu]         = %s\n", __func__, i++, label.c_str());
            }
        }

        if (arch == LLM_ARCH_MAMBA ||
                arch == LLM_ARCH_MAMBA2 ||
                arch == LLM_ARCH_JAMBA ||
                arch == LLM_ARCH_FALCON_H1 ||
                arch == LLM_ARCH_PLAMO2 ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_QWEN3NEXT ||
                arch == LLM_ARCH_QWEN35 ||
                arch == LLM_ARCH_QWEN35MOE ||
                arch == LLM_ARCH_CLOVER_MOE ||
                arch == LLM_ARCH_ZONOS3 ||
                arch == LLM_ARCH_NEMOTRON_H ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: ssm_d_conv            = %u\n",     __func__, hparams.ssm_d_conv);
            LLAMA_LOG_INFO("%s: ssm_d_inner           = %u\n",     __func__, hparams.ssm_d_inner);
            LLAMA_LOG_INFO("%s: ssm_d_state           = %u\n",     __func__, hparams.ssm_d_state);
            LLAMA_LOG_INFO("%s: ssm_dt_rank           = %u\n",     __func__, hparams.ssm_dt_rank);
            LLAMA_LOG_INFO("%s: ssm_n_group           = %u\n",     __func__, hparams.ssm_n_group);
            LLAMA_LOG_INFO("%s: ssm_dt_b_c_rms        = %d\n",     __func__, hparams.ssm_dt_b_c_rms);
        }

        LLAMA_LOG_INFO("%s: model type            = %s\n",     __func__, type_name().c_str());
        if (pimpl->n_elements >= 1e12) {
            LLAMA_LOG_INFO("%s: model params          = %.2f T\n", __func__, pimpl->n_elements*1e-12);
        } else if (pimpl->n_elements >= 1e9) {
            LLAMA_LOG_INFO("%s: model params          = %.2f B\n", __func__, pimpl->n_elements*1e-9);
        } else if (pimpl->n_elements >= 1e6) {
            LLAMA_LOG_INFO("%s: model params          = %.2f M\n", __func__, pimpl->n_elements*1e-6);
        } else {
            LLAMA_LOG_INFO("%s: model params          = %.2f K\n", __func__, pimpl->n_elements*1e-3);
        }

        // general kv
        LLAMA_LOG_INFO("%s: general.name          = %s\n",    __func__, name.c_str());

        if (arch == LLM_ARCH_DEEPSEEK) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
        }

        if (arch == LLM_ARCH_DEEPSEEK2 || arch == LLM_ARCH_DEEPSEEK2OCR ||
                arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA ||
                arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_MISTRAL4 ||
                arch == LLM_ARCH_MISTRAL_LARGE4 || arch == LLM_ARCH_HY_V4 ||
                arch == LLM_ARCH_HY_V4_FLASH) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_lora_q              = %d\n",     __func__, hparams.n_lora_q);
            LLAMA_LOG_INFO("%s: n_lora_kv             = %d\n",     __func__, hparams.n_lora_kv);
            LLAMA_LOG_INFO("%s: n_embd_head_k_mla     = %d\n",     __func__, hparams.n_embd_head_k_mla());
            LLAMA_LOG_INFO("%s: n_embd_head_v_mla     = %d\n",     __func__, hparams.n_embd_head_v_mla());
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_QWEN2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_MELLUM ||
                arch == LLM_ARCH_COHERE2MOE ||
                arch == LLM_ARCH_QWEN3MOE ||
                arch == LLM_ARCH_OPENAI_MOE ||
                arch == LLM_ARCH_QWEN3VLMOE ||
                arch == LLM_ARCH_RND1) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
        }

        if (arch == LLM_ARCH_MINICPM ||
                arch == LLM_ARCH_GRANITE ||
                arch == LLM_ARCH_GRANITE_MOE ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_GRANITE_SWITCH ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: f_embedding_scale     = %f\n", __func__, hparams.f_embedding_scale);
            LLAMA_LOG_INFO("%s: f_residual_scale      = %f\n", __func__, hparams.f_residual_scale);
            LLAMA_LOG_INFO("%s: f_attention_scale     = %f\n", __func__, hparams.f_attention_scale);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n", __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_BAILINGMOE) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
        }

        if (arch == LLM_ARCH_BAILINGMOE2 || arch == LLM_ARCH_BAILINGMOE3) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
            LLAMA_LOG_INFO("%s: n_layer_nextn         = %d\n",     __func__, hparams.n_layer_nextn);
        }

        if (arch == LLM_ARCH_SMALLTHINKER || arch == LLM_ARCH_LFM2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_GROVEMOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %d\n",     __func__, hparams.n_ff_exp());
            LLAMA_LOG_INFO("%s: n_ff_chexp            = %d\n",     __func__, hparams.n_ff_chexp);
            LLAMA_LOG_INFO("%s: n_group_experts       = %d\n",     __func__, hparams.n_group_experts);
            LLAMA_LOG_INFO("%s: expert_group_scale    = %.2f\n",   __func__, hparams.expert_group_scale);
        }
    }

    vocab.print_info();
}

ggml_backend_dev_t llama_model::dev_layer(int il) const {
    return pimpl->dev_layer.at(il).dev;
}

ggml_backend_dev_t llama_model::dev_output() const {
    return pimpl->dev_output.dev;
}

template<typename F>
static bool buft_supported(ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev, F & fn) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
    ggml_tensor * op_tensor = fn(ctx.get());
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op_tensor->src[i] != nullptr) {
            assert(op_tensor->src[i]->buffer == nullptr);
            op_tensor->src[i]->buffer = buf.get();
        }
    }

    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

    return op_supported;
}

template<typename F>
static ggml_backend_buffer_type_t select_buft(const buft_list_t & buft_list, const F & fn) {
    for (const auto & cur : buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (buft_supported(cur_buft, cur_dev, fn)) {
            return cur_buft;
        }
    }

    throw std::runtime_error(format("no suitable buffer type found"));
}

ggml_backend_buffer_type_t llama_model::select_buft(int il) const {
    return ::select_buft(
            *pimpl->dev_layer.at(il).buft_list,
            [&](ggml_context * ctx) {
                ggml_tensor * cur = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                ggml_tensor * layer_dir = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                return ggml_add(ctx, cur, layer_dir);
            });
}

bool llama_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

const ggml_tensor * llama_model::get_tensor(const char * name) const {
    auto it = std::find_if(tensors_by_name.begin(), tensors_by_name.end(),
            [name](const std::pair<std::string, ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == tensors_by_name.end()) {
        return nullptr;
    }

    return it->second;
}

llama_rope_params llama_model::get_rope_params(const llama_cparams & cparams, int il) const {
    llama_rope_params res;

    res.n_rot       = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
    res.n_offs      = hparams.n_lora_kv > 0 ? hparams.n_embd_head_k(il) - hparams.n_rot(il) : 0;
    res.type        = hparams.rope_type;
    res.n_ctx_orig  = cparams.n_ctx_orig_yarn;
    res.freq_base   = get_rope_freq_base (cparams, il);
    res.freq_scale  = get_rope_freq_scale(cparams, il);
    res.ext_factor  = cparams.yarn_ext_factor;
    res.attn_factor = cparams.yarn_attn_factor;
    res.beta_fast   = cparams.yarn_beta_fast;
    res.beta_slow   = cparams.yarn_beta_slow;
    res.factors     = get_rope_factors(cparams, il);

    return res;
}

llama_rope_params llama_model::get_rope_params_indexer(const llama_cparams & cparams, int il) const {
    llama_rope_params res = get_rope_params(cparams, il);

    res.n_offs     = 0;
    res.type       = LLAMA_ROPE_TYPE_NEOX;
    res.freq_base  = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;
    res.factors    = nullptr;

    return res;
}

float llama_model::get_yarn_attn_factor(const llama_cparams & cparams) const {
    auto get_mscale = [](float scale, float mscale) {
        return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
    };

    if (cparams.yarn_ext_factor == 0.0f) {
        return cparams.yarn_attn_factor;
    }

    const float factor = 1.0f / cparams.rope_freq_scale;

    float yarn;
    if (hparams.rope_yarn_log_mul != 0.0f) {
        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        // note: we assume mscale == 1.0f
        // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
        const float mscale          = 1.0f;
        const float mscale_all_dims = hparams.rope_yarn_log_mul;

        yarn = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

        LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                __func__, yarn, mscale, mscale_all_dims);
    } else {
        yarn = get_mscale(factor, 1.0f);
    }

    return yarn;
}

float llama_model::get_rope_freq_base (const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float llama_model::get_rope_freq_scale(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * llama_model::get_rope_factors(const llama_cparams & cparams, int il) const {
    const uint32_t n_ctx_seq = cparams.n_ctx_seq;

    // choose long/short freq factors based on the context size
    if (layers[il].rope_freqs != nullptr) {
        return layers[il].rope_freqs;
    }

    if (n_ctx_seq > hparams.n_ctx_orig_yarn) {
        return layers[il].rope_long;
    }

    return layers[il].rope_short;
}

// LLAMA_SSM_STATE_TYPE=f16: store the recurrent (delta-net) state in 16 bits, halving the per-step state
// traffic (vLLM/radiance: --mamba-ssm-cache-dtype float16). Rollback (n_rs_seq > 0) keeps f32 unless
// LLAMA_GDN_REPLAY is active with the same conditions as llama_memory_recurrent (the replay path): the folded
// AR kernel reads and writes 16-bit state (math stays f32). Other rollback kernels read and write f32 only.
static ggml_type llama_recurrent_state_type(const llama_cparams & cparams, const llama_hparams & hparams) {
    // replay is gated off under tensor parallelism (same predicate as llama_memory_recurrent)
    const char * e = getenv("LLAMA_SSM_STATE_TYPE");
    const char * r = getenv("LLAMA_GDN_REPLAY");
    const bool gdn_replay = r != nullptr && r[0] == '1' && cparams.n_rs_seq > 0 && hparams.ssm_n_group > 0 &&
                            hparams.ssm_dt_rank > 0 &&
                            hparams.n_embd_s() == hparams.ssm_d_state * hparams.ssm_d_state * hparams.ssm_dt_rank &&
                            (!cparams.tensor_split || llama_tp_gdn_replay_enabled());
    const bool rollback_ok = cparams.n_rs_seq == 0 || gdn_replay;
    const ggml_type t = (e == nullptr || !rollback_ok || strcmp(e, "f16") != 0) ? GGML_TYPE_F32 : GGML_TYPE_F16;
    if (e != nullptr) {
        LLAMA_LOG_WARN("%s: LLAMA_SSM_STATE_TYPE=%s n_rs_seq=%u -> recurrent state %s\n", __func__, e, cparams.n_rs_seq, ggml_type_name(t));
    }
    return t;
}

llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    llama_memory_i * res;

    // the non-causal LFM2 and LFM3 decision graphs read the whole prompt in one batch, nothing is kept
    if (arch == LLM_ARCH_LFM2 && !hparams.causal_attn && hparams.n_layer_decision > 0) {
        return nullptr;
    }
    if (arch == LLM_ARCH_LFM3 && !hparams.causal_attn) {
        return nullptr;
    }

    switch (arch) {
        // Models that need specific instantiation should be handled in the
        // switch statement
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_KOKORO:
        case LLM_ARCH_TINY_VOCA:
            {
                res = nullptr;
            } break;
        case LLM_ARCH_MINIMAX_M3:
            {
                // only sparse (MSA) layers carry an indexer key cache
                llama_kv_cache::layer_filter_cb filter_idx =
                    [&](int32_t il) { return (uint32_t) il < hparams.n_layer() && hparams.is_indexer_full(il); };

                res = new llama_kv_cache_msa(
                        *this,
                        params.no_alloc,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        filter_idx,
                        nullptr);
            } break;
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DEEPSEEK32:
            {
                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
                    // The NextN/MTP draft head runs dense MLA (no DSA indexer), so the
                    // MTP context uses a plain attention KV cache holding only the
                    // nextn layer(s) - same pattern as the hybrid Qwen3.5 MTP context.
                    llama_kv_cache::layer_filter_cb filter =
                        [&](uint32_t il) { return il >= hparams.n_layer(); };

                    res = new llama_kv_cache(
                            *this,
                            params.no_alloc,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter,
                            nullptr,
                            nullptr);
                } else {
                    // Main context: DSA cache for the trunk layers only - the nextn
                    // layer(s) are never attended by the trunk graph.
                    llama_kv_cache::layer_filter_cb filter_mla = nullptr;
                    if (hparams.n_layer_nextn > 0) {
                        filter_mla = [&](uint32_t il) { return il < hparams.n_layer(); };
                    }
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return il < hparams.n_layer() && (arch != LLM_ARCH_GLM_DSA || hparams.is_indexer_full(il)); };

                    res = new llama_kv_cache_dsa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            filter_mla,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_MISTRAL_LARGE4:
            {
                // only "full" layers own an indexer, so the shared layers need no indexer cache
                llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return hparams.is_indexer_full(il); };

                // layers without own KV read the MLA cache of their source layer
                llama_kv_cache::layer_reuse_cb reuse = [&](int32_t il) -> int32_t {
                    return hparams.has_kv(il) ? -1 : (int32_t) hparams.kv_source(il);
                };

                res = new llama_kv_cache_dsa(
                        *this,
                        params.no_alloc,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        filter_lid,
                        reuse);
            } break;
        case LLM_ARCH_GLM5_NEXT:
            {
                // KDA layers are recurrent, the DSA layers use a K-only MLA cache plus an indexer cache.
                // tThe Nextn block is never attended by the trunk graph
                llama_memory_hybrid_idx::layer_filter_cb filter_attn = [&](uint32_t il) {
                    return il < hparams.n_layer() && !hparams.is_recr(il);
                };
                llama_memory_hybrid_idx::layer_filter_cb filter_idx = [&](uint32_t il) {
                    return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.is_indexer_full(il);
                };
                llama_memory_hybrid_idx::layer_filter_cb filter_recr = [&](uint32_t il) {
                    return il < hparams.n_layer() && hparams.is_recr(il);
                };

                // the draft head is a single DSA layer
                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                    if (hparams.n_layer_nextn == 0) {
                        throw std::runtime_error("GLM5-Next MTP requires the NextN block, convert without --no-mtp");
                    }
                    filter_attn = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    filter_idx  = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    filter_recr = [&](uint32_t)    { return false; };
                }

                res = new llama_memory_hybrid_idx(
                    /* model             */ *this,
                    /* no_alloc          */ params.no_alloc,
                    /* attn_type_k       */ params.type_k,
                    /* attn_type_v       */ params.type_v,
                    // fork: the indexer cache does not follow -ctk/-ctv (read with ggml_get_rows), as for qwen4exp
                    /* idx_type_k        */ GGML_TYPE_F16,
                    /* idx_type_v        */ GGML_TYPE_F16,
                    /* attn_v_trans      */ !cparams.flash_attn,
                    /* attn_kv_size      */ cparams.n_ctx_seq,
                    /* attn_n_swa        */ hparams.n_swa,
                    /* attn_swa_type     */ hparams.swa_type,
                    /* recurrent_type_r  */ GGML_TYPE_F32,
                    /* recurrent_type_s  */ llama_recurrent_state_type(cparams, hparams),
                    /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                    /* n_seq_max         */ cparams.n_seq_max,
                    /* n_rs_seq          */ cparams.n_rs_seq,
                    /* rs_replay         */ cparams.rs_replay,
                    /* offload           */ cparams.offload_kqv,
                    /* unified           */ cparams.kv_unified,
                    /* filter_attn       */ std::move(filter_attn),
                    /* filter_recr       */ std::move(filter_recr),
                    /* filter_idx        */ std::move(filter_idx));
            } break;
        case LLM_ARCH_MOSHI:
            {
                // every layer attends to the same sliding window: one cache that masks it, the cells past the window are reused
                res = new llama_kv_cache(
                        *this,
                        params.no_alloc,
                        hparams,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        hparams.n_swa,
                        LLAMA_SWA_TYPE_STANDARD,
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr);
            } break;
        case LLM_ARCH_HY_V4:
            {
                if (hparams.indexer_top_k == 0) {
                    // full-attention checkpoint: no indexer, so no indexer key cache
                    res = new llama_kv_cache(
                            *this,
                            params.no_alloc,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr);
                } else {
                    // only "full" layers own an indexer, so the shared layers need no indexer cache
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return hparams.is_indexer_full(il); };

                    res = new llama_kv_cache_dsa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_HY_V4_FLASH:
            {
                GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
                    // MTP draft context: plain attention KV cache holding only the nextn layer
                    llama_kv_cache::layer_filter_cb filter =
                        [&](uint32_t il) { return il >= hparams.n_layer(); };

                    res = new llama_kv_cache(
                            *this,
                            params.no_alloc,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter,
                            nullptr,
                            nullptr);
                } else {
                    // main context: DSA cache for the trunk full-attention layers plus a window-sized SWA cache
                    llama_kv_cache::layer_filter_cb filter_mla = nullptr;
                    if (hparams.n_layer_nextn > 0) {
                        filter_mla = [&](uint32_t il) { return il < hparams.n_layer(); };
                    }
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return il < hparams.n_layer() && hparams.is_indexer_full(il); };

                    res = new llama_kv_cache_dsa_iswa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            filter_mla,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
            {
                GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP || params.ctx_type == LLAMA_CONTEXT_TYPE_DSPARK) {
                    const llama_memory_i::layer_filter_cb filter_mtp = [&](int32_t il) {
                        return il >= (int32_t) hparams.n_layer();
                    };

                    res = new llama_kv_cache_iswa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            nullptr,
                            filter_mtp,
                            nullptr,
                            nullptr,
                            // MAD-LAB: has_kv is false for the nextn layers by construction, so this filter must be authoritative.
                            true);
                } else {
                    res = new llama_kv_cache_dsv4(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            cparams.n_rs_seq,
                            nullptr,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DFLASH:
            {
                // DSV4 and ML4 DSpark stages store a single MLA-style K per position (window = the draft ring)
                if (hparams.dsv4_hc_mult > 0 || hparams.n_lora_kv > 0) {
                    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                    res = new llama_kv_cache_iswa(
                            *this,
                            params.no_alloc,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr);
                    break;
                }
            }
            [[fallthrough]];
        // Models that need standard caching should rely on recurrent/hybrid
        // checks
        default:
            {
                // Dense MTP heads use a plain attention KV cache instead of the hybrid wrapper.
                const bool mtp_on_hybrid_qwen =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                    (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE ||
                     arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_BAILINGMOE3);

                const bool mtp_on_hybrid_nemotron =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && arch == LLM_ARCH_NEMOTRON_H_MOE;

                uint32_t mtp_draft_swa = 0;
                if (mtp_on_hybrid_qwen) {
                    const char * env = std::getenv("WP_MTP_DRAFT_SWA");
                    if (env != nullptr && env[0] != '\0') {
                        char * end = nullptr;
                        const long value = std::strtol(env, &end, 10);
                        if (value > 0 && end != env && *end == '\0') {
                            mtp_draft_swa = (uint32_t) std::min<uint64_t>(
                                    cparams.n_ctx_seq, std::max<uint64_t>(256, (uint64_t) value));
                        }
                    }
                }

                if (llm_arch_is_recurrent(arch)) {
                    res = new llama_memory_recurrent(
                            *this,
                            params.no_alloc,
                            GGML_TYPE_F32,
                            GGML_TYPE_F32,
                            cparams.offload_kqv,
                            std::max((uint32_t) 1, cparams.n_seq_max),
                            cparams.n_seq_max,
                            cparams.n_rs_seq,
                            false,
                            nullptr);
                } else if (llm_arch_is_hybrid(arch) && !mtp_on_hybrid_qwen && !mtp_on_hybrid_nemotron) {
                    // The main difference between hybrid architectures is the
                    // layer filters, so pick the right one here
                    llama_memory_hybrid::layer_filter_cb filter_attn = nullptr;
                    llama_memory_hybrid::layer_filter_cb filter_recr = nullptr;
                    // llama_memory_hybrid_idx is used only by the sparse-attention architectures;
                    // filter_idx null within it means the GGUF carries no indexer tensors
                    llama_memory_hybrid::layer_filter_cb filter_idx  = nullptr;
                    const bool needs_mem_idx = (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_KIMI_K31);
                    if (arch == LLM_ARCH_KIMI_K31) {
                        // DSA layers keep a K-only MLA cache plus a per-token indexer key cache,
                        // the KDA layers stay recurrent
                        filter_attn = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il);
                        };
                        filter_recr = [&](uint32_t il) {
                            return il < hparams.n_layer() && hparams.is_recr(il);
                        };
                        filter_idx = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il) && hparams.is_indexer_full(il);
                        };
                    } else if (arch == LLM_ARCH_FALCON_H1 || arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP || arch == LLM_ARCH_ZAYA1) {
                        filter_attn = [&](uint32_t) { return true; };
                        filter_recr = [&](uint32_t) { return true; };
                    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
                        filter_attn = [&](uint32_t il) {
                            return !hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                        filter_recr = [&](uint32_t il) {
                            return hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                    } else if (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_MINIMAX_01 ||
                               arch == LLM_ARCH_ZONOS3) {
                        filter_attn = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il);
                        };
                        filter_recr = [&](uint32_t il) {
                            return il < hparams.n_layer() && hparams.is_recr(il);
                        };

                        if (arch == LLM_ARCH_QWEN4EXP && hparams.indexer_head_size > 0) {
                            // QSA runs on the dense-attention layers only
                            filter_idx = [&](uint32_t il) {
                                return il < hparams.n_layer() && !hparams.is_recr(il);
                            };
                        }

                        // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
                        if (arch == LLM_ARCH_QWEN4EXP && params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter_attn = [&](uint32_t il) { return il >= hparams.n_layer(); };
                            filter_recr = [&](uint32_t)    { return false; };
                            if (filter_idx) {
                                filter_idx = [&](uint32_t il) { return il >= hparams.n_layer(); };
                            }
                        }
                    }

                    // A hybrid cache owns two independent layer stores. Apply
                    // the band before either store is constructed so neither
                    // allocates state for a layer this process did not load.
                    // The non-banded path keeps the original callbacks.
                    if (pipeline_band_enabled()) {
                        const int32_t band_first = pipeline_layer_first();
                        const int32_t band_last  = pipeline_layer_last();
                        const auto filter_attn_prev = filter_attn;
                        const auto filter_recr_prev = filter_recr;
                        filter_attn = [filter_attn_prev, band_first, band_last](uint32_t il) {
                            return (int32_t) il >= band_first && (int32_t) il <= band_last &&
                                (!filter_attn_prev || filter_attn_prev(il));
                        };
                        filter_recr = [filter_recr_prev, band_first, band_last](uint32_t il) {
                            return (int32_t) il >= band_first && (int32_t) il <= band_last &&
                                (!filter_recr_prev || filter_recr_prev(il));
                        };
                    }

                    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        // Use hybrid-iswa for hybrid models with SWA
                        res = new llama_memory_hybrid_iswa(
                            /* model             */ *this,
                            /* no_alloc          */ params.no_alloc,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_swa_full     */ params.swa_full,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_ubatch     */ cparams.n_ubatch,
                            /* recurrent_type_r  */ GGML_TYPE_F32,
                            /* recurrent_type_s  */ llama_recurrent_state_type(cparams, hparams),
                            /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr));
                    } else if (needs_mem_idx) {
                        // sparse attention over a per-token indexer cache: a separate memory
                        // type, so the plain hybrid path is untouched
                        res = new llama_memory_hybrid_idx(
                            /* model             */ *this,
                            /* no_alloc          */ params.no_alloc,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            // QSA reads this cache with ggml_get_rows in qwen4exp.cpp build_qsa_top_k,
                            // not an attention kernel, so keep it in F16. Turbo4 cache allocation and
                            // rotated-row handling are not needed for these 128-dim pooled keys.
                            /* idx_type_k        */ GGML_TYPE_F16,
                            /* idx_type_v        */ GGML_TYPE_F16,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ llama_recurrent_state_type(cparams, hparams),
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* rs_replay         */ cparams.rs_replay,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* filter_idx        */ std::move(filter_idx));
                    } else {
                        // Phase 3.6: when --kv-tier-paged-blocks is set,
                        // route the attn sub-cache through llama_kv_cache_paged.
                        // SWA hybrids are still TBD (would need a paged-iswa
                        // variant); for now they fall back to the regular
                        // hybrid_iswa path above.
                        //
                        // MAD-117 sizing (mirrors the standard-arch path):
                        //   - non-tiered: hot_tokens = n_ctx_seq * n_seq_max * 1.5
                        //   - tiered:     hot_tokens = total_ctx * (hot_pct / 100), floored at n_ctx_seq
                        uint32_t paged_n_blocks       = 0;
                        uint32_t paged_bsize          = 16;
                        uint32_t paged_max_bps        = 0;
                        uint32_t paged_n_warm_blocks  = 0;
                        uint32_t paged_n_cold_blocks  = 0;
                        std::string paged_ssd_path;
                        if (params.kv_tier_paged_blocks) {
                            paged_bsize     = params.kv_tier_paged_block_size > 0
                                                ? (uint32_t) params.kv_tier_paged_block_size : 16u;
                            const uint32_t blocks_for_ctx      = (cparams.n_ctx_seq + paged_bsize - 1) / paged_bsize;
                            const uint32_t total_ctx_all_slots = cparams.n_ctx_seq * cparams.n_seq_max;

                            uint32_t hot_tokens;
                            uint32_t warm_tokens = 0;
                            uint32_t cold_tokens = 0;
                            if (params.kv_tier_enabled) {
                                const uint32_t total_ctx = params.kv_tier_total_ctx > 0
                                                              ? (uint32_t) params.kv_tier_total_ctx
                                                              : total_ctx_all_slots;
                                hot_tokens = (uint32_t)((double) total_ctx * (params.kv_tier_hot_pct / 100.0));
                                if (hot_tokens < cparams.n_ctx_seq) hot_tokens = cparams.n_ctx_seq;
                                warm_tokens = (uint32_t)((double) total_ctx * (params.kv_tier_warm_pct / 100.0));
                                // MAD-121: cold tier sized from --kv-tiered cold_pct
                                cold_tokens = (uint32_t)((double) total_ctx * (params.kv_tier_cold_pct / 100.0));
                                if (params.kv_tier_ssd_path && *params.kv_tier_ssd_path) {
                                    paged_ssd_path = params.kv_tier_ssd_path;
                                }
                            } else {
                                hot_tokens = (uint32_t)((double) total_ctx_all_slots * 1.5);
                            }

                            paged_n_blocks       = (hot_tokens + paged_bsize - 1) / paged_bsize;
                            paged_max_bps        = blocks_for_ctx;
                            paged_n_warm_blocks  = (warm_tokens + paged_bsize - 1) / paged_bsize;
                            paged_n_cold_blocks  = (cold_tokens + paged_bsize - 1) / paged_bsize;

                            if (params.kv_tier_enabled) {
                                LLAMA_LOG_INFO("llama_model: hybrid attn routed to llama_kv_cache_paged (tiered) "
                                               "(n_blocks=%u, n_warm_blocks=%u, n_cold_blocks=%u, "
                                               "block_size=%u, ctx=%u, n_seq_max=%u, hot_pct=%.1f%%, "
                                               "warm_pct=%.1f%%, cold_pct=%.1f%%, "
                                               "hot_tokens=%u, warm_tokens=%u, cold_tokens=%u)\n",
                                               paged_n_blocks, paged_n_warm_blocks, paged_n_cold_blocks,
                                               paged_bsize, cparams.n_ctx_seq, cparams.n_seq_max,
                                               params.kv_tier_hot_pct, params.kv_tier_warm_pct,
                                               params.kv_tier_cold_pct,
                                               hot_tokens, warm_tokens, cold_tokens);
                            } else {
                                LLAMA_LOG_INFO("llama_model: hybrid attn routed to llama_kv_cache_paged "
                                               "(n_blocks=%u, block_size=%u, ctx=%u, n_seq_max=%u)\n",
                                               paged_n_blocks, paged_bsize, cparams.n_ctx_seq, cparams.n_seq_max);
                            }
                        }
                        res = new llama_memory_hybrid(
                            /* model             */ *this,
                            /* no_alloc          */ params.no_alloc,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ llama_recurrent_state_type(cparams, hparams),
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* rs_replay         */ cparams.rs_replay,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* paged_n_blocks            */ paged_n_blocks,
                            /* paged_block_size          */ paged_bsize,
                            /* paged_max_blocks_per_seq  */ paged_max_bps,
                            /* paged_n_warm_blocks       */ paged_n_warm_blocks,
                            /* paged_n_cold_blocks       */ paged_n_cold_blocks,
                            /* paged_ssd_path            */ paged_ssd_path,
                            /* paged_cold_resume         */ params.kv_tier_cold_resume,
                            /* paged_instance_id         */ params.kv_tier_instance_id ? std::string(params.kv_tier_instance_id) : std::string(),
                            /* paged_cold_budget_mb      */ (uint32_t) std::max(0, params.kv_tier_cold_budget_mb));
                    }
                } else {
                    llama_kv_cache::layer_filter_cb filter = nullptr;
                    llama_memory_i::layer_reuse_cb reuse = nullptr;
                    llama_kv_cache::layer_share_cb share = nullptr;
                    bool filter_authoritative = false;

                    if (arch == LLM_ARCH_GEMMA3N || arch == LLM_ARCH_GEMMA4) {
                        reuse = [&](int32_t il) -> int32_t {
                            return hparams.has_kv(il) ? -1 : (int32_t) hparams.kv_source(il);
                        };
                    }

                    if (mtp_on_hybrid_qwen || mtp_on_hybrid_nemotron) {
                        filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                        filter_authoritative = true;
                    }

                    // don't filter when n_layer_nextn is repurposed for a router layer the trunk attends
                    // or when a model is entirely n_layer_nextn layers and has no trunk
                    if (hparams.n_layer_nextn > 0 && hparams.n_layer() > 0 && hparams.router_layer < 0) {
                        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                            filter_authoritative = true;
                        } else {
                            filter = [&](uint32_t il) { return il <  hparams.n_layer(); };
                        }
                    }

                    if ((params.ctx_type == LLAMA_CONTEXT_TYPE_MTP || params.ctx_type == LLAMA_CONTEXT_TYPE_DSPARK) &&
                            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41)) {
                        // DS4 MTP head — same shape as the qwen35 case above (MAD-388).
                        // deepseek4.cpp sets n_layer_kv_from_start = n_layer_all -
                        // n_layer_nextn, so hparams.has_kv(il) is false for exactly the
                        // MTP layers — precisely the set this filter selects. Without the
                        // authoritative flag llama_kv_cache discards them and the cache is
                        // built with zero layers (map_layer_ids.at() then throws).
                        filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                        filter_authoritative = true;
                    }

    // Cross-machine pipeline band: allocate KV only for owned
                    // layers. Composes with the arch filters above. Absolute
                    // layer indices are preserved (map_layer_ids still keys on
                    // the global il), so attention inputs keep addressing the
                    // real depth.
                    //
                    // EXCEPT draft (MTP/DSPARK) contexts: their authoritative
                    // filters select the nextn layers (il >= n_layer), which sit
                    // outside every trunk band by construction. The head band
                    // carries the nextn tensors, so banding the draft cache
                    // would intersect to an empty layer set and
                    // map_layer_ids.at() throws (MAD-388 family, 2026-08-15).
                    const bool draft_ctx = params.ctx_type == LLAMA_CONTEXT_TYPE_MTP ||
                                           params.ctx_type == LLAMA_CONTEXT_TYPE_DSPARK;
                    if (pipeline_band_enabled() && !(draft_ctx && filter_authoritative)) {
                        const int32_t band_first = pipeline_layer_first();
                        const int32_t band_last  = pipeline_layer_last();
                        auto filter_prev = filter;
                        filter = [filter_prev, band_first, band_last](uint32_t il) {
                            if ((int32_t) il < band_first || (int32_t) il > band_last) {
                                return false;
                            }
                            return filter_prev ? filter_prev(il) : true;
                        };
                    }

                    if (arch == LLM_ARCH_DEEPSEEK4) {
                        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                        res = new llama_kv_cache_dsv4(
                                *this,
                                params.no_alloc,
                                params.type_k,
                                params.type_v,
                                !cparams.flash_attn,
                                cparams.offload_kqv,
                                params.swa_full,
                                cparams.kv_unified,
                                cparams.n_ctx_seq,
                                cparams.n_seq_max,
                                cparams.n_ubatch,
                                cparams.n_rs_seq,   // upstream #25784: recurrent-state snapshots for spec rollback
                                filter,
                                reuse,
                                filter_authoritative);
                    } else if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        GGML_ASSERT(hparams.is_swa_any());

                        if (arch == LLM_ARCH_GEMMA4_ASSISTANT) {
                            llama_memory_t mem_other = llama_get_memory(cparams.ctx_other);

                            share = [&](int32_t il) {
                                const llama_model * model_other = llama_get_model(cparams.ctx_other);

                                if (hparams.is_swa(il)) {
                                    return llama_model_n_layer(model_other) - 2;
                                }

                                return llama_model_n_layer(model_other) - 1;
                            };

                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.no_alloc,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    mem_other,
                                    filter,
                                    reuse,
                                    share,
                                    filter_authoritative);
                        } else {
                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.no_alloc,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    nullptr,
                                    filter,
                                    reuse,
                                    share,
                                    filter_authoritative);
                        }
                    } else {
                        GGML_ASSERT(!hparams.is_swa_any());

                        const uint32_t mtp_draft_kv_size = mtp_draft_swa > 0
                                ? GGML_PAD(std::min(cparams.n_ctx_seq,
                                        mtp_draft_swa * (cparams.kv_unified ? cparams.n_seq_max : 1) + cparams.n_ubatch), 256)
                                : cparams.n_ctx_seq;

                        if (mtp_draft_swa > 0) {
                            LLAMA_LOG_INFO("create_memory: MTP draft KV window (WP_MTP_DRAFT_SWA) n_swa=%u, size=%u cells\n",
                                           mtp_draft_swa, mtp_draft_kv_size);
                        }

                        // MAD-LAB (draft-KV-paged, 2026-09-12): let the draft-mtp
                        // nextn-layer cache use the same llama_kv_cache_paged /
                        // GGML_OP_PAGED_ATTN_MT (AITER) path the target uses,
                        // when the operator asked for it via
                        // --spec-cache-type-k/-v naming a paged type (the server
                        // sets params.kv_tier_paged_blocks for this ctx in that
                        // case — see tools/server/server-context.cpp). Sizing
                        // mirrors the hybrid-inline paged path above (non-tiered:
                        // 1.5x headroom over the full per-slot working set), but
                        // uses mtp_draft_kv_size (this context's own n_ctx, via
                        // --spec-draft-n-ctx / WP_MTP_DRAFT_SWA) instead of the
                        // target's cparams.n_ctx_seq. WP_MTP_DRAFT_SWA's ring
                        // buffer has no paged-cache equivalent (paged eviction
                        // is block-granular, not a SWA window), so the two are
                        // mutually exclusive — reject with a clear error rather
                        // than silently picking one.
                        if (mtp_draft_swa > 0 && params.kv_tier_paged_blocks) {
                            throw std::runtime_error(
                                "create_memory: WP_MTP_DRAFT_SWA and a paged draft "
                                "KV cache (--spec-cache-type-k/-v naming a paged "
                                "type) are mutually exclusive on the draft-mtp "
                                "context; unset WP_MTP_DRAFT_SWA or drop the paged "
                                "draft cache type.");
                        }

                        if (params.kv_tier_paged_blocks) {
                            const uint32_t bsize = params.kv_tier_paged_block_size > 0
                                                 ? (uint32_t) params.kv_tier_paged_block_size : 16u;
                            const uint32_t max_blocks_per_seq = (mtp_draft_kv_size + bsize - 1) / bsize;
                            // MAD-LAB (draft-KV-paged, 2026-09-12 REVISION): mirror
                            // the plain llama_kv_cache draft's OWN degree of
                            // multiplexing (n_stream = kv_unified ? 1 : n_seq_max,
                            // src/llama-kv-cache.cpp:155) instead of the Phase 3.4a
                            // / hybrid-inline paged-cache convention of
                            // n_ctx_seq * n_seq_max * 1.5 non-tiered headroom. That
                            // convention is correct for the TARGET's own paged
                            // cache (a long-lived, block-table-multiplexed pool
                            // that must genuinely be able to hold up to n_seq_max
                            // independent full-depth sequences at once), but the
                            // f16 draft-mtp cache this branch used to build never
                            // provisioned that way — it allocates kv_size *
                            // n_stream cells total, i.e. exactly mtp_draft_kv_size
                            // cells when kv_unified (all sequences share one ring)
                            // and mtp_draft_kv_size * n_seq_max only when NOT
                            // unified. The original (pre-revision) version of this
                            // code always multiplied by n_seq_max AND added 1.5x
                            // headroom regardless of kv_unified, which measured out
                            // to several GB of unintended VRAM growth per device
                            // (16.4/32 GB peak vs. the plain f16 draft's much
                            // smaller footprint) — see
                            // draft-kv-paged-0912.txt "MEASURED + REVISION".
                            const uint32_t n_stream_draft = cparams.kv_unified ? 1u : cparams.n_seq_max;
                            const uint32_t n_blocks_total = (mtp_draft_kv_size * n_stream_draft + bsize - 1) / bsize;

                            LLAMA_LOG_INFO("create_memory: draft-mtp attn routed to llama_kv_cache_paged "
                                           "(n_blocks=%u, block_size=%u, ctx=%u, n_seq_max=%u, n_stream=%u, "
                                           "kv_unified=%d, type_k=%s, type_v=%s)\n",
                                           n_blocks_total, bsize, mtp_draft_kv_size, cparams.n_seq_max,
                                           n_stream_draft, (int) cparams.kv_unified,
                                           ggml_type_name(params.type_k), ggml_type_name(params.type_v));

                            res = new llama_kv_cache_paged(
                                    *this, /*buft (unused, placed per layer) =*/ nullptr,
                                    /*n_blocks_total     =*/ n_blocks_total,
                                    /*block_size         =*/ bsize,
                                    /*n_seq_max          =*/ cparams.n_seq_max,
                                    /*max_blocks_per_seq =*/ max_blocks_per_seq,
                                    /*n_warm_blocks      =*/ 0,
                                    /*n_cold_blocks      =*/ 0,
                                    /*ssd_path           =*/ std::string(),
                                    /*cold_resume        =*/ false,
                                    // draft-paged-holes-0912: explicit, not the
                                    // pid-default fallback -- ctx_tgt and ctx_dft
                                    // share a process/pid, so leaving this empty
                                    // (as before) made the two caches indistinguishable
                                    // to instance_id()-keyed logging/diagnostics
                                    // (e.g. WP_PAGED_HOLE_CHECK below).
                                    /*instance_id        =*/ std::string("draft-mtp"),
                                    /*cold_budget_mb     =*/ 0,
                                    /*filter             =*/ filter,
                                    /*type_k             =*/ params.type_k,
                                    /*type_v             =*/ params.type_v);
                            break;
                        }

                        res = new llama_kv_cache(
                                *this,
                                params.no_alloc,
                                hparams,
                                params.type_k,
                                params.type_v,
                                !cparams.flash_attn,
                                cparams.offload_kqv,
                                cparams.kv_unified,
                                mtp_draft_kv_size,
                                cparams.n_seq_max,
                                mtp_draft_swa > 0 ? mtp_draft_swa : hparams.n_swa,
                                mtp_draft_swa > 0 ? LLAMA_SWA_TYPE_STANDARD : hparams.swa_type,
                                nullptr,
                                filter,
                                nullptr,
                                nullptr,
                                filter_authoritative,
                                mtp_draft_swa > 0 ? "mtp_draft_" : "",
                                /* warn_first_swa_evict */ mtp_draft_swa > 0);
                    }
                }
            }
    }

    // Phase 3.4a: when --kv-tier-paged-blocks is set AND the model is a
    // standard (non-hybrid, non-recurrent, non-SWA) attention model, swap
    // the standard llama_kv_cache for llama_kv_cache_paged. Hybrid /
    // recurrent / SWA models stay on their existing memory backends for
    // now — adding paged variants for those is a follow-up phase.
    //
    // Block sizing (MAD-117):
    //   - non-tiered:  hot_tokens = n_ctx_seq * n_seq_max * 1.5     (covers all slots + headroom)
    //   - tiered:      hot_tokens = total_ctx * (hot_pct / 100)      (only the GPU-resident slice)
    // Floor at n_ctx_seq so the GPU pool can always hold at least one slot's full
    // context (otherwise a single seq couldn't fit, which would be unusable).
    //
    // total_ctx defaults to n_ctx_seq * n_seq_max (the full request); if the user
    // sets --kv-tier-total-ctx explicitly, that overrides (e.g., for an "agent army"
    // where n_ctx_seq is the per-slot active window but total budget is much larger).
    //
    // The 25% hot tier with turbo4 KV is what makes 128k-per-slot fit on 8 GB
    // consumer GPUs (per-token cost ≈ 8.5 KiB at HEAD_SIZE=256 / n_kv_heads=4 /
    // 16 paged layers / turbo4).
    if (res && params.kv_tier_paged_blocks
        && !llm_arch_is_recurrent(arch)
        && !llm_arch_is_hybrid(arch)
        && hparams.swa_type == LLAMA_SWA_TYPE_NONE) {

        delete res;  // discard the standard cache we just built
        const uint32_t bsize = params.kv_tier_paged_block_size > 0
                             ? (uint32_t) params.kv_tier_paged_block_size : 16u;
        const uint32_t blocks_for_ctx       = (cparams.n_ctx_seq + bsize - 1) / bsize;
        const uint32_t total_ctx_all_slots  = cparams.n_ctx_seq * cparams.n_seq_max;

        uint32_t hot_tokens;
        uint32_t warm_tokens = 0;
        uint32_t cold_tokens = 0;
        std::string ssd_path;
        if (params.kv_tier_enabled) {
            const uint32_t total_ctx = params.kv_tier_total_ctx > 0
                                          ? (uint32_t) params.kv_tier_total_ctx
                                          : total_ctx_all_slots;
            hot_tokens = (uint32_t)((double) total_ctx * (params.kv_tier_hot_pct / 100.0));
            if (hot_tokens < cparams.n_ctx_seq) hot_tokens = cparams.n_ctx_seq;
            warm_tokens = (uint32_t)((double) total_ctx * (params.kv_tier_warm_pct / 100.0));
            // MAD-121: cold tier sizing
            cold_tokens = (uint32_t)((double) total_ctx * (params.kv_tier_cold_pct / 100.0));
            if (params.kv_tier_ssd_path && *params.kv_tier_ssd_path) {
                ssd_path = params.kv_tier_ssd_path;
            }
        } else {
            hot_tokens = (uint32_t)((double) total_ctx_all_slots * 1.5);
        }

        const uint32_t n_blocks_total = (hot_tokens + bsize - 1) / bsize;
        const uint32_t n_warm_blocks  = (warm_tokens + bsize - 1) / bsize;
        const uint32_t n_cold_blocks  = (cold_tokens + bsize - 1) / bsize;

        res = new llama_kv_cache_paged(
                *this, /*buft (unused, placed per layer) =*/ nullptr,
                /*n_blocks_total     =*/ n_blocks_total,
                /*block_size         =*/ bsize,
                /*n_seq_max          =*/ cparams.n_seq_max,
                /*max_blocks_per_seq =*/ blocks_for_ctx,
                /*n_warm_blocks      =*/ n_warm_blocks,
                /*n_cold_blocks      =*/ n_cold_blocks,
                /*ssd_path           =*/ ssd_path);

        if (params.kv_tier_enabled) {
            LLAMA_LOG_INFO("llama_model: routed to llama_kv_cache_paged (tiered) "
                           "(n_blocks=%u, n_warm_blocks=%u, n_cold_blocks=%u, block_size=%u, "
                           "ctx=%u, n_seq_max=%u, hot_pct=%.1f%%, warm_pct=%.1f%%, cold_pct=%.1f%%, "
                           "hot_tokens=%u, warm_tokens=%u, cold_tokens=%u)\n",
                           n_blocks_total, n_warm_blocks, n_cold_blocks, bsize,
                           cparams.n_ctx_seq, cparams.n_seq_max,
                           params.kv_tier_hot_pct, params.kv_tier_warm_pct, params.kv_tier_cold_pct,
                           hot_tokens, warm_tokens, cold_tokens);
        } else {
            LLAMA_LOG_INFO("llama_model: routed to llama_kv_cache_paged "
                           "(n_blocks=%u, block_size=%u, ctx=%u, n_seq_max=%u)\n",
                           n_blocks_total, bsize, cparams.n_ctx_seq, cparams.n_seq_max);
        }
    }

    // Phase 2 rewrite: tiered KV wrapper. When --kv-tiered is set, wrap the
    // inner cache in mt::llama_memory_tiered. In Phase 2d-pt the wrapper is
    // pure passthrough; tier behaviour is wired in subsequent sub-iterations.
    if (res && params.kv_tier_enabled) {
        mt::TieredConfig tcfg;
        tcfg.hot_pct             = params.kv_tier_hot_pct;
        tcfg.warm_pct            = params.kv_tier_warm_pct;
        tcfg.cold_pct            = params.kv_tier_cold_pct;
        tcfg.total_ctx           = params.kv_tier_total_ctx > 0
                                       ? (uint32_t) params.kv_tier_total_ctx
                                       : cparams.n_ctx_seq;
        if (params.kv_tier_ssd_path && params.kv_tier_ssd_path[0]) {
            tcfg.ssd_path = params.kv_tier_ssd_path;
        }
        tcfg.eviction            = (mt::EvictionPolicy) params.kv_tier_eviction_policy;
        tcfg.compression         = (mt::Compression)    params.kv_tier_compression;
        tcfg.attention_threshold = params.kv_tier_attention_threshold;
        tcfg.warm_device         = params.kv_tier_warm_device;
        tcfg.warm_mlock          = params.kv_tier_warm_mlock;
        if (params.kv_tier_semantic_index && params.kv_tier_semantic_index[0]) {
            tcfg.semantic_index = params.kv_tier_semantic_index;
            if (params.kv_tier_semantic_query_prefix) {
                tcfg.semantic_query_prefix = params.kv_tier_semantic_query_prefix;
            }
            if (params.kv_tier_semantic_doc_prefix) {
                tcfg.semantic_doc_prefix = params.kv_tier_semantic_doc_prefix;
            }
        }
        tcfg.semantic_threshold  = params.kv_tier_semantic_threshold;
        tcfg.semantic_top_k      = params.kv_tier_semantic_topk;
        tcfg.semantic_parallel   = params.kv_tier_semantic_parallel;
        tcfg.semantic_threads    = params.kv_tier_semantic_threads;
        tcfg.paged_blocks        = params.kv_tier_paged_blocks;
        if (params.kv_tier_paged_block_size > 0) {
            tcfg.paged_block_size = (uint32_t) params.kv_tier_paged_block_size;
        }

        res = new mt::llama_memory_tiered(
                std::unique_ptr<llama_memory_i>(res), tcfg, cparams.n_seq_max);
    }

    return res;
}

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    // WP_QWEN4EXP_LAYER_CUT (Stage 3): a non-terminal stage (stage_il in
    // [0, n_layer)) has no t_embd yet -- build_pooling/build_dense_out assert on
    // that when cparams.embeddings is set, so skip both until the terminal head
    // stage (stage_il == n_layer) actually publishes it. build_sampling is safe
    // to call unconditionally: it no-ops itself when res->t_logits is null.
    const bool is_staged_non_terminal =
        params.layer_cut && params.stage_il >= 0 && params.stage_il < (int32_t) hparams.n_layer();

    if (!is_staged_non_terminal) {
        // add on pooling layer
        llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);
    }

    // add the LM head (if the context outputs logits)
    llm->build_logits();

    // add backend sampling layers (if any)
    llm->build_sampling();

    // LLAMA_GPU_ARGMAX: in-graph argmax of the logits
    llm->build_argmax();

    if (!is_staged_non_terminal) {
        // if the gguf model was converted with --sentence-transformers-dense-modules
        // there will be two additional dense projection layers
        // dense linear projections are applied after pooling
        // TODO: move reranking logic here and generalize
        llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);
    }

    llm->build_layer_inp_dev();

    llm->build_h_nextn_dev();

    llm->res->set_outputs(params);

    return llm->res->get_gf();
}


//
// interface implementation
//

llama_model_params llama_model_default_params() {
    llama_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.load_mode                   =*/ LLAMA_LOAD_MODE_AUTO,
        /*.lazy_mode                   =*/ LLAMA_LAZY_MODE_AUTO,
        /*.main_gpu                    =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.tensor_split_attn           =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.override_arch               =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
        /*.no_alloc                    =*/ false,
        /*.load_mtp                    =*/ false,
        /*.weight_paging_enabled       =*/ false,
        /*.weight_paging_slots         =*/ -1,
        /*.weight_paging_prefetch      =*/ false,
        /*.weight_paging_resident_device =*/ "auto",
        /*.weight_paging_ffn_island_device =*/ nullptr,
        /*.weight_paging_resident_experts =*/ nullptr,
        /*.weight_paging_device_layers =*/ nullptr,
        /*.sidecar_files               =*/ nullptr,
        /*.n_sidecar_files             =*/ 0,
        /*.weight_paging_blob_files    =*/ nullptr,
        /*.weight_paging_n_blob_files  =*/ 0,
        /*.weight_paging_blob_entries  =*/ nullptr,
        /*.weight_paging_n_blob_entries =*/ 0,
        /*.pipeline_layer_first         =*/ -1,
        /*.pipeline_layer_last          =*/ -1,
        /*.tp_world                     =*/ 0,
        /*.tp_rank_first                =*/ 0,
        /*.tp_head_devices              =*/ 0,
    };

    return result;
}

const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}

void llama_model_free(llama_model * model) {
    delete model;
}

int32_t llama_model_n_ctx_train(const llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_embd(const llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_model_n_embd_inp(const llama_model * model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_model_n_embd_out(const llama_model * model) {
    return model->hparams.n_embd_out();
}

int32_t llama_model_n_layer(const llama_model * model) {
    return model->hparams.n_layer();
}

int32_t llama_model_n_layer_nextn(const llama_model * model) {
    return model->hparams.n_layer_nextn;
}

llama_dflash_variant llama_model_dflash_variant(const llama_model * model) {
    // D1: the fork keeps the monolithic DFlash class only (no dflash2/dspark/lilicorr variants)
    const auto * dflash = dynamic_cast<const llama_model_dflash *>(model);
    if (dflash == nullptr) {
        return LLAMA_DFLASH_VARIANT_NONE;
    }

    return LLAMA_DFLASH_VARIANT_DFLASH;
}

int32_t llama_model_dflash_selector_top_k(const llama_model * model) {
    return model->hparams.dflash_selector_top_k;
}

int32_t llama_model_n_head(const llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_model_n_head_kv(const llama_model * model) {
    return model->hparams.n_head_kv();
}

int32_t llama_model_n_swa(const llama_model * model) {
    // dsv4 kv-cache has SWA but it cannot be used as a rollback because of
    // other compression ratios, so we return 0 here
    if (model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) {
        return 0;
    }
    return model->hparams.n_swa;
}


uint32_t llama_model_n_cls_out(const struct llama_model * model) {
    return model->hparams.n_cls_out;
}

const char * llama_model_cls_label(const struct llama_model * model, uint32_t i) {
    if (i < model->classifier_labels.size()) {
        return model->classifier_labels[i].c_str();
    }

    return nullptr;
}

const char * llama_model_decision_label(const struct llama_model * model, uint32_t i) {
    if (i < model->decision_labels.size()) {
        return model->decision_labels[i].c_str();
    }

    return nullptr;
}

llama_rope_type llama_model_rope_type(const llama_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_CLIP:
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_MAMBA2:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
        case LLM_ARCH_RWKV7:
        case LLM_ARCH_ARWKV7:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_KOKORO:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_DECI:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_MUSE_GLIMMER:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_PLM:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_GRANITE_SWITCH:
        case LLM_ARCH_GRANITE_SWA:
        case LLM_ARCH_CHAMELEON:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_ARCEE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_MAINCODER:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_POCKETTTS:
        case LLM_ARCH_MOSHI:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_LIMITE:
        case LLM_ARCH_TINY_VOCA:
            return LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_BAILINGMOE3:
            // VL files carry mrope sections; text-only files keep NORM rope
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        // HY_V4 rotates consecutive pairs, matching the reference implementation
        case LLM_ARCH_HY_V4:
            return LLAMA_ROPE_TYPE_NORM;
        // HY_V4_FLASH keeps the interleaved rope rows and reorders them in the graph for M-RoPE (see src/models/hy-v4-flash.cpp)
        case LLM_ARCH_HY_V4_FLASH:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_IMROPE : LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_FALCON:
        case LLM_ARCH_FALCON_H1:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_VLLM_DECISION2:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_RICURSIVE:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_PLAMO2:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_GEMMA4_ASSISTANT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_ORION:
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_EXAONE4:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_MINICPM3:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_JAIS2:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_HUNYUAN_DENSE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_LFM3:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_COGVLM:
        case LLM_ARCH_PANGU_EMBED:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_SPARK2_5:
        case LLM_ARCH_TALKIE:
        case LLM_ARCH_K2_HORIZON:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_HRM_TEXT:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_DOMYN_EDGE:
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_DFLASH:
            // drafts for M-RoPE targets carry rope sections and follow the target's temporal dim
            if (const auto & s = model->hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return LLAMA_ROPE_TYPE_MROPE;
            }
            // DSV4 and ML4 DSpark drafters use normal RoPE; legacy DFlash backbones are NeoX
            return model->hparams.dsv4_hc_mult > 0 || model->hparams.n_lora_kv > 0 ? LLAMA_ROPE_TYPE_NORM : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_SENSENOVA_U1:
        case LLM_ARCH_QWEN2VL:
        case LLM_ARCH_PADDLEOCR:
            return LLAMA_ROPE_TYPE_MROPE;
        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_QWEN35_MTP:
        case LLM_ARCH_QWEN35MOE_MTP:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_QWEN3TTS:
            return LLAMA_ROPE_TYPE_IMROPE;

        case LLM_ARCH_GLM4:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_GLM4_MOE:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_HUNYUAN_VL:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

float llama_model_rope_freq_scale_train(const llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

int32_t llama_model_meta_val_str(const llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const llama_model * model) {
    return (int)model->gguf_kv.size();
}

const char * llama_model_meta_key_str(llama_model_meta_key key) {
    switch (key) {
        case LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case LLAMA_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

int32_t llama_model_meta_key_by_index(const llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_arr_n(const llama_model * model, const char * key) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || it->second.size() > (size_t) INT32_MAX) {
        return -1;
    }
    return (int32_t) it->second.size();
}

const char * llama_model_meta_arr_str(const llama_model * model, const char * key, int32_t i) {
    const auto it = model->gguf_kv_arr.find(key);
    if (it == model->gguf_kv_arr.end() || i < 0 || (size_t) i >= it->second.size()) {
        return nullptr;
    }
    return it->second[i].c_str();
}

int32_t llama_model_desc(const llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s", model->desc().c_str());
}

llama_ftype llama_model_ftype(const llama_model * model) {
    return model->ftype();
}

uint64_t llama_model_size(const llama_model * model) {
    return model->size();
}

const char * llama_model_chat_template(const llama_model * model, const char * name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        // one-off fix for very popular models (so we are not flooded with issues)
        // do not extend this list unless absolutely necessary
        // Mistral-Small-2503 does not have built-in chat template
        llama_vocab_pre_type pre_type = model->vocab.get_pre_type();
        if (!name && pre_type == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
            return "mistral-v7-tekken";
        }

        return nullptr;
    }

    return it->second.c_str();
}

uint64_t llama_model_n_params(const llama_model * model) {
    return model->n_elements();
}

// MAD-LAB: a sidecar speculative draft (DFlash/DSpark, EAGLE3) ships no output.weight --
// it is trained against the target's output space and used to borrow the target's head
// through ctx_other. Callers use this to detect that the draft cannot produce logits in
// its own graph and that the projection must be routed through the target context.
bool llama_model_has_output_head(const llama_model * model) {
    return model != nullptr && model->output != nullptr;
}

void llama_model_pipeline_band(const llama_model * model, int32_t * first, int32_t * last) {
    if (model == nullptr) {
        return;
    }
    if (first) {
        *first = model->pipeline_layer_first();
    }
    if (last) {
        *last = model->pipeline_layer_last();
    }
}

bool llama_model_has_encoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_DFLASH:    return true;
        default:                 return false;
    }
}

bool llama_model_has_decoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5ENCODER: return false;
        default:                 return true;
    }
}

llama_token llama_model_decoder_start_token(const llama_model * model) {
    return model->hparams.dec_start_token_id;
}

bool llama_model_is_recurrent(const llama_model * model) {
    return llm_arch_is_recurrent(model->arch);
}

bool llama_model_is_hybrid(const llama_model * model) {
    return llm_arch_is_hybrid(model->arch);
}

bool llama_model_is_diffusion(const llama_model * model) {
    return llm_arch_is_diffusion(model->arch);
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model) {
    return model->tensors_by_name;
}

int32_t llama_model_n_expert(const struct llama_model * model) {
    return model->hparams.n_expert;
}

int32_t llama_model_n_devices(const struct llama_model * model) {
    return (int32_t)model->devices.size();
}

ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i) {
    if (i < 0 || i >= (int)model->devices.size()) {
        return nullptr;
    }
    return model->devices[i].dev;
}

void llama_model_set_attn_rot(struct llama_model * model, bool value) {
    model->attn_rot = value;
}

//
// llama_model_base
//

llama_model_base::llama_model_base(const struct llama_model_params & params) : llama_model(params), model(this), tn(model->arch),
    TENSOR_DUPLICATED     (llama_model_loader::TENSOR_DUPLICATED),
    TENSOR_NOT_REQUIRED   (llama_model_loader::TENSOR_NOT_REQUIRED),
    TENSOR_SKIP           (llama_model_loader::TENSOR_SKIP),
    TENSOR_SKIP_IF_VIRTUAL(llama_model_loader::TENSOR_SKIP_IF_VIRTUAL),
    TENSOR_ALLOW_RESHAPE  (llama_model_loader::TENSOR_ALLOW_RESHAPE),
    TENSOR_READ_LAZY      (llama_model_loader::TENSOR_READ_LAZY),
    TENSOR_NO_SCALE       (llama_model_loader::TENSOR_NO_SCALE) {}

ggml_tensor * llama_model_base::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,    "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        return;
    }

    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid,
        int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
        int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;

    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias",   bid), {n_embd_qkv},          skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", bid), {n_embd_, n_embd_q_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", bid), {n_embd_, n_embd_k_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", bid), {n_embd_, n_embd_v_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   bid), {n_embd_q_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   bid), {n_embd_k_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   bid), {n_embd_v_},           skip);
        return;
    }

    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
        if (!layer.wqkv_b) {
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
        }
    } else {
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd_, n_embd_q_}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd_, n_embd_k_}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd_, n_embd_v_}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
    }
}

llama_model_base::nextn_flags_t llama_model_base::nextn_flags(llama_model_loader & ml, llm_tensor trunk_probe) const {
    int trunk = 0;
    int mtp   = 0;

    // a file without the first trunk layer is MTP-only, a file without the first NextN layer is trunk-only
    if (hparams.n_layer_nextn > 0) {
        if (ml.get_weight(tn(trunk_probe, "weight", 0).str().c_str()) == nullptr) {
            trunk = TENSOR_NOT_REQUIRED;
        }
        if (ml.get_weight(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", hparams.n_layer()).str().c_str()) == nullptr) {
            mtp = TENSOR_NOT_REQUIRED;
        }
    }

    if (!ml.load_mtp) {
        mtp |= TENSOR_SKIP;
    }

    return { trunk, mtp };
}

void llama_model_base::load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first) {
    if (ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, false)) {
        return;
    }

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern, false);
    hparams.set_swa_pattern(n_pattern, dense_first);
}

const int32_t * llama_model_target_layer_ids(const struct llama_model * model) {
    const auto & v = model->target_layer_ids;
    return v.empty() ? nullptr : v.data();
}

uint32_t llama_model_target_layer_ids_n(const struct llama_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}

uint32_t llama_model_dflash_hc_mult(const struct llama_model * model) {
    return model->dflash_hc_mult;
}

uint32_t llama_model_dflash_block_size(const struct llama_model * model) {
    return model->dflash_block_size;
}

uint32_t llama_model_n_embd_inp_enc(const struct llama_model * model) {
    return model->hparams.n_embd_inp_enc();
}

uint32_t llama_model_dsv4_hc_mult(const struct llama_model * model) {
    return model->hparams.dsv4_hc_mult;
}

bool llama_model_dspark_fused_enc(const struct llama_model * model) {
    static const bool s_on = [] {
        const char * e = std::getenv("WP_DSPARK_FUSED_ENC");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return s_on && model->arch == LLM_ARCH_DEEPSEEK41 && model->fc != nullptr;
}

bool llama_model_has_dspark_markov(const struct llama_model * model) {
    return model->dspark_markov_w1 != nullptr;
}

int llama_wp_on_draft_tokens(struct llama_context * ctx,
                             const llama_token * tokens,
                             int n_tokens) {
    if (ctx == nullptr) {
        return 0;
    }
    const llama_model & model = ctx->get_model();
    if (model.wp_pager == nullptr) {
        return 0;
    }
    if (!llama_wp_draft_prefetch_config_get().enabled) {
        // Still allow clear (n_tokens<=0) so retain pins can drop.
        if (n_tokens <= 0 || tokens == nullptr) {
            model.wp_pager->set_draft_window(0);
        }
        return 0;
    }
    if (n_tokens <= 0 || tokens == nullptr) {
        model.wp_pager->set_draft_window(0);
        return 0;
    }
    model.wp_pager->set_draft_window(n_tokens);
    return model.wp_pager->prefetch_hot_experts(tokens, n_tokens, /*source=*/1);
}

int llama_wp_on_sampled_token(struct llama_context * ctx, llama_token id) {
    if (ctx == nullptr || id < 0) {
        return 0;
    }
    const llama_model & model = ctx->get_model();
    if (model.wp_pager == nullptr) {
        return 0;
    }
    // WP_SAMPLE_ORACLE=0 disables. Default ON: ground-truth next input token.
    static int s_sample_oracle = -1;
    if (s_sample_oracle < 0) {
        const char * v = std::getenv("WP_SAMPLE_ORACLE");
        s_sample_oracle = (v != nullptr && v[0] == '0') ? 0 : 1;
    }
    if (s_sample_oracle == 0) {
        return 0;
    }
    return model.wp_pager->note_sampled_token((int32_t) id);
}

bool llama_wp_draft_oracle_should_run(struct llama_context * ctx) {
    if (ctx == nullptr) {
        return true;
    }
    const llama_model & model = ctx->get_model();
    if (model.wp_pager == nullptr) {
        return true; // no pager: leave draft behavior to the server
    }
    if (!llama_wp_draft_prefetch_config_get().enabled) {
        return false; // draft oracle disabled entirely
    }
    return model.wp_pager->draft_oracle_should_run();
}

// read rows [row0, row0 + n_rows) of a 2D tensor as F32
static void llama_tensor_rows_to_f32(const ggml_tensor * tensor, int64_t row0, int64_t n_rows, float * out) {
    const size_t   nelements = (size_t) n_rows * tensor->ne[0];
    const size_t   offset    = (size_t) row0 * tensor->nb[1];
    const size_t   nbytes    = ggml_row_size(tensor->type, tensor->ne[0]) * n_rows;

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, out, offset, nbytes);
        return;
    }

    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(tensor, buf.data(), offset, nbytes);

    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) buf.data(), out, nelements);
    } else if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) buf.data(), out, nelements);
    } else if (ggml_is_quantized(tensor->type) && traits->to_float != nullptr) {
        traits->to_float(buf.data(), out, nelements);
    } else {
        GGML_ABORT("unsupported tensor type for dequantization: %s", ggml_type_name(tensor->type));
    }
}

uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    const size_t nelements = ggml_nelements(tensor);
    GGML_ASSERT(nelements <= UINT32_MAX); // for the return type

    if (out == nullptr) {
        return (uint32_t) nelements;
    }

    llama_tensor_rows_to_f32(tensor, 0, tensor->ne[1], out);

    return (uint32_t) nelements;
}

uint32_t llama_model_n_tokens_delay(const struct llama_model * model) {
    return model->hparams.n_tokens_delay;
}

bool llama_model_classifier_free_guidance(const struct llama_model * model) {
    return model->hparams.classifier_free_guidance;
}

uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr || tokens == nullptr || out == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    for (uint32_t i = 0; i < n_tokens; i++) {
        if (tokens[i] < 0 || tokens[i] >= tensor->ne[1]) {
            return 0;
        }
        llama_tensor_rows_to_f32(tensor, tokens[i], 1, out + (size_t) i * tensor->ne[0]);
    }

    return n_tokens * (uint32_t) tensor->ne[0];
}

// MAD-LAB: draft-side half of WP_DFLASH_BORROW_META for the LM head.
//
// A DFlash2 / shared-head draft has no output.weight and borrows the target's through
// ctx_other. Under -sm tensor the target's output.weight lives in a Meta buffer (vocab
// AXIS_1 split), which the draft's single-device scheduler cannot place. Copy the FULL
// head (gathered by the meta buffer's get_tensor) plus its ml8 sidecars into a buffer on
// the draft's own device, and point the draft at that copy. The draft then computes its
// logits in-graph exactly like a model with its own head, and the draft's ml8 registry
// carries the sidecars. Costs one head's worth of VRAM on the draft device.
bool llama_model_localize_borrowed_head(llama_model * draft, const llama_model * target) {
    if (draft == nullptr || target == nullptr) {
        return false;
    }
    if (draft->output != nullptr || target->output == nullptr || target->output->buffer == nullptr) {
        return false;
    }
    if (!ggml_backend_buffer_is_meta(target->output->buffer)) {
        return false; // target isn't Meta-split: the ctx_other borrow works as before
    }
    const char * gate = std::getenv("WP_DFLASH_BORROW_META");
    if (gate == nullptr || std::strcmp(gate, "1") != 0) {
        return false;
    }
    if (draft->borrowed_head_buf != nullptr) {
        return true; // already localized
    }
    if (draft->output_norm == nullptr || draft->output_norm->buffer == nullptr ||
            ggml_backend_buffer_is_meta(draft->output_norm->buffer)) {
        return false;
    }
    // The draft's own device: any draft-owned tensor names it (single-device draft).
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(draft->output_norm->buffer);

    // Source tensors: [0] head, [1] output_s (optional), then the ml8 sidecars of the head.
    std::vector<const ggml_tensor *> src = { target->output };
    if (target->output_s != nullptr) {
        src.push_back(target->output_s);
    }
    const ml8_sidecars * sc = target->ml8_reg.find(target->output);
    size_t i_cent = 0, i_rot = 0, i_awq = 0; // 0 = absent
    if (sc != nullptr) {
        if (sc->centroids    != nullptr) { src.push_back(sc->centroids);    i_cent = src.size() - 1; }
        if (sc->rotation_h_a != nullptr) { src.push_back(sc->rotation_h_a); i_rot  = src.size() - 1; }
        if (sc->awq_scale    != nullptr) { src.push_back(sc->awq_scale);    i_awq  = src.size() - 1; }
    }
    for (const ggml_tensor * t : src) {
        if (!ggml_is_contiguous(t)) {
            LLAMA_LOG_WARN("%s: borrowed head tensor '%s' is not contiguous; keeping the ctx_other borrow\n",
                    __func__, t->name);
            return false;
        }
    }

    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * src.size() + 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }
    std::vector<ggml_tensor *> dst;
    dst.reserve(src.size());
    for (const ggml_tensor * s : src) {
        ggml_tensor * d = ggml_new_tensor(ctx, s->type, GGML_MAX_DIMS, s->ne);
        ggml_set_name(d, s->name);
        dst.push_back(d);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        LLAMA_LOG_WARN("%s: could not allocate %zu bytes for the borrowed head on the draft device\n",
                __func__, ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft));
        ggml_free(ctx);
        return false;
    }

    // Gather through the target's buffers (meta get_tensor reassembles the vocab split).
    size_t total = 0;
    for (size_t k = 0; k < src.size(); ++k) {
        const size_t nb = ggml_nbytes(src[k]);
        std::vector<uint8_t> host(nb);
        ggml_backend_tensor_get(src[k], host.data(), 0, nb);
        ggml_backend_tensor_set(dst[k], host.data(), 0, nb);
        total += nb;
    }

    draft->borrowed_head_ctx = ctx;
    draft->borrowed_head_buf = buf;
    draft->output   = dst[0];
    draft->output_s = dst.size() > 1 && target->output_s != nullptr ? dst[1] : nullptr;
    if (sc != nullptr) {
        ml8_sidecars local;
        local.centroids    = i_cent ? dst[i_cent] : nullptr;
        local.rotation_h_a = i_rot  ? dst[i_rot]  : nullptr;
        local.awq_scale    = i_awq  ? dst[i_awq]  : nullptr;
        local.rotation_b_dim            = sc->rotation_b_dim;
        local.rotation_block_hadamard   = sc->rotation_block_hadamard;
        draft->ml8_reg.register_weight(dst[0], local);
    }

    LLAMA_LOG_INFO("%s: localized the borrowed LM head onto the draft device (%.1f MiB, %zu tensors%s)\n",
            __func__, total / (1024.0 * 1024.0), dst.size(), sc != nullptr ? ", ml8 sidecars" : "");
    return true;
}
