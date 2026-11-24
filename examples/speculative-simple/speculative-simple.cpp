#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "spec-adapt.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <string>
#include <vector>
#include <utility>

// DSPARK_STEP_TIMING=1: target-side host phases of the speculative loop, same line format as the library hooks
// ("DSPARK_STEP_TIMING t=<ms> dt=<ms> tgt spec <phase>"). Off = one cached bool check.
static bool dspark_spec_timing() {
    static const bool on = [] { const char * e = std::getenv("DSPARK_STEP_TIMING"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
}
static void dspark_spec_phase(const char * what, std::chrono::steady_clock::time_point & t_last) {
    if (!dspark_spec_timing()) {
        return;
    }
    const auto t = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t.time_since_epoch()).count();
    const double dt = std::chrono::duration<double, std::milli>(t - t_last).count();
    fprintf(stderr, "DSPARK_STEP_TIMING t=%.3f dt=%.3f tgt spec %s\n", ms, dt, what);
    t_last = t;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    if (params.n_predict < -1) {
        LOG_ERR("%s: --n-predict must be >= -1\n", __func__);
        return 1;
    }

    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    // init llama.cpp
    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model * model_tgt = NULL;

    llama_context * ctx_tgt = NULL;

    // load the target model
    auto llama_init_tgt = common_init_from_params(params);

    model_tgt = llama_init_tgt->model();
    ctx_tgt   = llama_init_tgt->context();

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    // load the draft model (if any) - this also creates the MTP draft context when MTP speculation is enabled
    common_speculative_init_result_ptr spec_init;

    {
        common_params params_dft = common_base_params_to_speculative(params);

        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);

        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
    }

    llama_context * ctx_dft = params.speculative.draft.ctx_dft;

    // check if the context supports partial sequence removal
    const bool use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

    if (use_ckpt_tgt) {
        LOG_INF("speculative decoding will use checkpoints (context does not support partial sequence removal)\n");
    }

    // Tokenize the prompt
    std::vector<llama_token> inp;
    inp = common_tokenize(ctx_tgt, params.prompt, true, true);

    if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the context size (%d tokens, ctx %d)\n", __func__, (int) inp.size(), llama_n_ctx(ctx_tgt));

        return 1;
    }

    if (llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the batch size (%d tokens, batch %d)\n", __func__, (int) inp.size(), llama_n_batch(ctx_tgt));

        return 1;
    }

    LOG("\n\n");

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;

    // used to determine end of generation
    bool has_eos = false;

    llama_seq_id seq_id = 0;

    // ================================================
    // everything until here is standard initialization
    // the relevant stuff for speculative decoding starts here

    const auto t_enc_start = ggml_time_us();

    // target model sampling context
    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));

    // init the speculator
    const auto & params_spec = params.speculative;

    struct common_speculative * spec = nullptr;
    try {
        spec = common_speculative_init(params.speculative, 1);
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
    }

    if (spec == nullptr) {
        LOG_ERR("%s", "failed to initialize speculative decoding\n");
        return 1;
    }

    // eval the prompt on the target and feed it to the speculative implementation(s)
    {
        common_batch batch_prompt(ctx_tgt);
        for (size_t i = 0; i < inp.size() - 1; ++i) {
            batch_prompt.add(inp[i], i, seq_id, false);
        }

        // a failed target decode leaves its tap / embedding rows unwritten (zeros): never feed them to the drafter
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get()) != 0) {
            LOG_ERR("%s", "target decode of the prompt failed\n");
            return 1;
        }

        if (!common_speculative_process(spec, batch_prompt)) {
            LOG_ERR("%s", "failed to process speculative prompt\n");
            return 1;
        }
    }

    // note: keep the last token separate!
    llama_token id_last = inp.back();

    // DSPARK_TOKENS=1: one stderr line per step (prompt ids, then drafted / committed ids) for offline replay
    const bool dspark_tokens = [](){ const char * e = std::getenv("DSPARK_TOKENS"); return e && e[0] == '1'; }();
    int64_t dspark_tok_step = 0;
    const bool adapt_check = [](){ const char * e = std::getenv("DSPARK_ADAPT_CHECK"); return e && e[0] == '1'; }();
    int64_t adapt_check_step = 0;
    if (dspark_tokens) {
        fprintf(stderr, "DSPARK_TOKENS prompt n=%d ids=", (int) inp.size());
        for (size_t i = 0; i < inp.size(); ++i) { fprintf(stderr, "%s%d", i ? "," : "", (int) inp[i]); }
        fprintf(stderr, "\n");
    }

    // all tokens currently in the target context
    llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
    prompt_tgt.reserve(llama_n_ctx(ctx_tgt));

    int n_past = inp.size() - 1;

    common_speculative_begin(spec, seq_id, prompt_tgt);

    common_batch batch_tgt(ctx_tgt);

    llama_tokens draft;

    common_prompt_checkpoint ckpt;

    const auto t_enc_end = ggml_time_us();

    const auto t_dec_start = ggml_time_us();

    // DSPARK_ADAPT_PROFILE=1 is a no-op: dummy target steps (decode + seq_rm) are not side-effect free on the
    // fast engine (the next real decode rewinds / re-prefills), so the cost(T) table is seeded from real steps.
    if (common_spec_adapt_get().on && common_spec_adapt_get().profile) {
        LOG_WRN("%s: DSPARK_ADAPT_PROFILE is a no-op (dummy steps are not side-effect free); cost(T) is seeded online\n", __func__);
    }

    while (true) {
        // generate or reuse draft tokens
        //
        // this is the most important part of the speculation. the more probable tokens that are provided here
        // the better the performance will be. in theory, this computation can be performed asynchronously and even
        // offloaded to a remote device. it doesn't even have to be based on an LLM. instead, it can provide tokens
        // from a cache or lookup tables.
        //
        if (draft.empty()) {
            ckpt.update_pos(
                    prompt_tgt.size(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));

            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }

            // determine the max draft that fits the remaining context and generation budget
            int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
            if (params.n_predict >= 0) {
                n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
            }
            n_draft_max = std::max(n_draft_max, 0);

            // generate a new draft (DSPARK_ADAPT: a sequence parked at k=0 skips the drafter, probing now and then)
            auto & adapt = common_spec_adapt_get();
            if (!adapt.on || adapt.allow_draft(seq_id)) {
                common_speculative_get_draft_params(spec, seq_id) = {
                    /* .drafting   = */ true,
                    /* .n_max      = */ n_draft_max,
                    /* .pos0       = */ n_past,
                    /* .id_last    = */ id_last,
                    /* .prompt     = */ &prompt_tgt,
                    /* .result     = */ &draft, // output
                };
                const auto t_dr0 = std::chrono::steady_clock::now();
                common_speculative_draft(spec);
                if (adapt.on) {
                    adapt.observe_draft(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dr0).count(), 1);
                    if (!draft.empty()) {
                        std::vector<int> ks;
                        adapt.plan({ { (int) seq_id, (int) draft.size() } }, 1, 1, ks);
                        // k = 0 -> plain decode; truncation only shrinks the draft, the target sampler decides every token
                        draft.resize(std::min(draft.size(), (size_t) std::max(ks[0], 0)));
                    }
                }
            }

            // save a checkpoint of the target context before evaluating the draft
            // this allows us to restore the state if partial draft acceptance occurs
            if (!draft.empty()) {
                if (use_ckpt_tgt) {
                    auto t_ck = std::chrono::steady_clock::now();
                    ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    dspark_spec_phase("ckpt.update_tgt (state save)", t_ck);
                }
            }

            // reset the draft context to the checkpoint before verification
            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }
        } else {
            // we have a previous (partial) draft to reuse from checkpoint restoration
            if (use_ckpt_tgt) {
                GGML_ASSERT(!ckpt.empty());
            }
        }

        const auto t_step0 = std::chrono::steady_clock::now();
        auto t_spec = t_step0;   // DSPARK_STEP_TIMING phase clock (target-side host phases)

        // always have a token to evaluate from before - id_last
        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, seq_id, true);
        dspark_spec_phase("batch_build", t_spec);

        // evaluate the target model on [id_last, draft0, draft1, ..., draftN-1]
        {
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], n_past + i, seq_id, true);
            }


            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
                LOG_ERR("%s", "target decode of the verify batch failed\n");
                break;
            }
        }
        dspark_spec_phase("llama_process(verify) returned", t_spec);

        // feed the batch to the speculative implementation(s) - this drives the draft model, MTP, Eagle3, etc.
        if (!common_speculative_process(spec, batch_tgt)) {
            LOG_ERR("%s", "failed to process speculative batch\n");
            break;
        }
        dspark_spec_phase("common_speculative_process (drafter feed)", t_spec);

        if (common_spec_adapt_get().on) { // target step wall time (verify + injection) for the cost(T) table
            common_spec_adapt_get().observe_step((int) batch_tgt.size(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count());
        }

        // only save the sampler sampler state if we use checkpoints
        common_sampler_ptr smpl_save;
        if (use_ckpt_tgt) {
            smpl_save.reset(common_sampler_clone(smpl.get()));
        }

        // save the size of the draft being verified
        const size_t n_draft = draft.size();

        // sample from the full target batch and return the accepted tokens based on the target sampler
        //
        // for each token to be accepted, the sampler would have to sample that same token
        // in such cases, instead of decoding the sampled token as we normally do, we simply continue with the
        // available logits from the batch and sample the next token until we run out of logits or the sampler
        // disagrees with the draft
        //
        auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
        dspark_spec_phase("sample_and_accept_n (sync + logits D2H + sampler)", t_spec);

        //LOG_DBG("ids: %s\n", string_from(ctx_tgt, ids).c_str());

        GGML_ASSERT(ids.size() > 0); // there will always be at least one accepted token

        // check for partial draft acceptance:
        // if the context doesn't support partial sequence removal, restore the checkpoint
        // and make the accepted tokens the new partial draft for the next iteration
        if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
            LOG_DBG("partial acceptance: %zu < %zu, restoring checkpoint\n", ids.size() - 1, n_draft);

            draft = std::move(ids);

            {
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
            }

            if (ctx_dft) {
                GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }

            prompt_tgt.resize(ckpt.n_tokens);
            smpl = std::move(smpl_save);

            n_past = (int) prompt_tgt.size();

            continue;
        }

        // DSPARK_ADAPT_CHECK=1: one line per verify step with the committed token ids (same format for adaptive and
        // plain runs, so the stderr lines of two runs can be diffed; the concatenation is the full output)
        if (adapt_check) {
            fprintf(stderr, "DSPARK_ADAPT_CHECK step=%lld committed=", (long long) ++adapt_check_step);
            for (size_t i = 0; i < ids.size(); ++i) { fprintf(stderr, "%s%d", i ? "," : "", (int) ids[i]); }
            fprintf(stderr, "\n");
        }

        if (dspark_tokens) {
            // anchor_pos = position of id_last (n_past was already advanced past the anchor above)
            fprintf(stderr, "DSPARK_TOKENS step=%lld anchor_pos=%d id_last=%d n_drafted=%d n_accepted=%d drafted=",
                    (long long) ++dspark_tok_step, (int) n_past - 1, (int) id_last, (int) n_draft, (int) ids.size() - 1);
            for (size_t i = 0; i < draft.size(); ++i) { fprintf(stderr, "%s%d", i ? "," : "", (int) draft[i]); }
            fprintf(stderr, " committed=");
            for (size_t i = 0; i < ids.size(); ++i) { fprintf(stderr, "%s%d", i ? "," : "", (int) ids[i]); }
            fprintf(stderr, "\n");
        }

        if (common_spec_adapt_get().on && n_draft > 0) {
            common_spec_adapt_get().observe_verify((int) seq_id, (int) n_draft, (int) ids.size() - 1);
        }

        common_speculative_accept(spec, seq_id, ids.size() - 1);

        // full acceptance: consume the draft and commit accepted tokens
        n_past    += ids.size() - 1;
        n_drafted += n_draft; // note: we ignore the discarded small drafts
        n_accept  += ids.size() - 1;
        n_predict += ids.size();

        // process the accepted tokens and update contexts
        //
        // this is the standard token post-processing that we normally do
        // in this case, we do it for a group of accepted tokens at once
        //
        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);

            id_last = ids[i];

            if (llama_vocab_is_eog(vocab, id_last)) {
                has_eos = true;
                break;
            }

            const std::string token_str = common_token_to_piece(ctx_tgt, id_last);

            if (params.use_color && i + 1 < ids.size()) {
                LOG("\u001b[%dm%s\u001b[37m", (36 - 0 % 6), token_str.c_str());
            } else {
                LOG("%s", token_str.c_str());
            }
        }

        LOG_DBG("accepted %d/%d draft tokens, the last target token is: (%d)\n", (int) ids.size() - 1, (int) draft.size(), id_last);

        // clear the draft since it has been consumed
        draft.clear();

        {
            LOG_DBG("clear kv cache from any extra tokens, n_past = %d\n", n_past);

            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);
            dspark_spec_phase("tgt seq_rm (accept trim)", t_spec);

            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            }
        }

        if ((params.n_predict >= 0 && n_predict > params.n_predict) || has_eos) {
            break;
        }
    }

    auto t_dec_end = ggml_time_us();

    const int n_input = inp.size();

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, inp.size() / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict  / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", params_spec.draft.n_max);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("accept    = %.3f%%\n", 100.0f * n_accept / n_drafted);

    LOG_INF("\n");
    LOG_INF("draft:\n\n");
    common_speculative_print_stats(spec);

    LOG_INF("\n");
    LOG_INF("target:\n\n");
    common_perf_print(ctx_tgt, smpl.get());


    common_speculative_free(spec);

    llama_backend_free();

    LOG("\n\n");

    return 0;
}
