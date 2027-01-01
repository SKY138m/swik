// Record which MoE experts llama.cpp selects for every token.
//
// Built against the llama.cpp checkout in $LLAMA_CPP_DIR (see build.sh).
// The public eval callback is used to read the ffn_moe_topk-<layer> tensors.
//
// Record binary layout (little endian):
//   char     magic[8]              "SWIKEXP1"
//   uint32   version               1
//   uint32   n_layers              28
//   uint32   n_experts             512
//   uint32   n_used                10
//   uint32   n_prompt_tokens
//   uint32   n_generated_tokens
//   uint32   n_total_tokens
//   int32    layer_ids[n_layers]   actual block indices, ascending
//   uint16   experts[n_total_tokens][n_layers][10]
//
// The metadata JSON written next to the binary carries the prompt/answer split,
// token counts, layer ids, sampling settings and model configuration.

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "llama.h"

#include "ggml-backend.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

static constexpr int kExpectedLayers = 28;
static constexpr int kExpectedExperts = 512;
static constexpr int kExpectedUsed = 10;

struct Capture {
    std::mutex mu;
    int64_t n_tokens = -1;
    std::map<int, std::vector<std::array<uint16_t, kExpectedUsed>>> layers;
    std::string error;
};

struct RecordBuilder {
    std::vector<uint16_t> data;
    std::vector<int> layer_ids;
    int64_t n_tokens = 0;

    void clear() {
        data.clear();
        layer_ids.clear();
        n_tokens = 0;
    }
};

static bool parse_topk_layer(const char * name, int * layer) {
    if (!name) {
        return false;
    }
    const char * prefix = "ffn_moe_topk-";
    const size_t n = std::strlen(prefix);
    if (std::strncmp(name, prefix, n) != 0) {
        return false;
    }
    char * end = nullptr;
    const long v = std::strtol(name + n, &end, 10);
    if (end == name + n || *end != '\0' || v < 0) {
        return false;
    }
    *layer = static_cast<int>(v);
    return true;
}

static void capture_reset(Capture & cap) {
    std::lock_guard<std::mutex> lock(cap.mu);
    cap.n_tokens = -1;
    cap.layers.clear();
    cap.error.clear();
}

static bool capture_cb(ggml_tensor * t, bool ask, void * user_data) {
    Capture * cap = static_cast<Capture *>(user_data);
    int layer = -1;
    if (!parse_topk_layer(t->name, &layer)) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (layer < 0) {
        return true;
    }

    std::lock_guard<std::mutex> lock(cap->mu);
    if (!cap->error.empty()) {
        return true;
    }
    if (t->type != GGML_TYPE_I32) {
        cap->error = "ffn_moe_topk is not I32";
        return true;
    }
    if (t->ne[2] != 1 || t->ne[3] != 1) {
        cap->error = "ffn_moe_topk has unexpected dimensions";
        return true;
    }
    const int64_t n_used = t->ne[0];
    const int64_t n_tokens = t->ne[1];
    if (n_used != kExpectedUsed) {
        cap->error = "ffn_moe_topk has unexpected n_used";
        return true;
    }
    if (cap->n_tokens < 0) {
        cap->n_tokens = n_tokens;
    } else if (cap->n_tokens != n_tokens) {
        cap->error = "ffn_moe_topk token count changed within a batch";
        return true;
    }
    if (t->nb[0] != static_cast<size_t>(ggml_element_size(t))) {
        cap->error = "ffn_moe_topk has an unsupported element stride";
        return true;
    }
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    if (buf == nullptr) {
        cap->error = "ffn_moe_topk has no buffer";
        return true;
    }

    // ffn_moe_topk is a view of the full [n_expert, n_tokens] argsort
    // result: only the first n_used columns are exposed, with nb[1] still
    // covering all n_expert entries. Read one token row at a time.
    const size_t row_stride = t->nb[1];
    const bool is_host = ggml_backend_buffer_is_host(buf);
    const uint8_t * host_data = static_cast<const uint8_t *>(t->data);
    std::vector<int32_t> row(static_cast<size_t>(n_used));

    auto & dst = cap->layers[layer];
    dst.resize(static_cast<size_t>(n_tokens));
    for (int64_t j = 0; j < n_tokens; ++j) {
        const int32_t * row_data = nullptr;
        if (is_host) {
            row_data = reinterpret_cast<const int32_t *>(host_data + j * row_stride);
        } else {
            ggml_backend_tensor_get(t, row.data(), j * row_stride,
                                    static_cast<size_t>(n_used) * sizeof(int32_t));
            row_data = row.data();
        }
        bool seen[kExpectedExperts] = {false};
        for (int64_t k = 0; k < n_used; ++k) {
            const int32_t v = row_data[k];
            if (v < 0 || v >= kExpectedExperts) {
                cap->error = "expert id out of range in ffn_moe_topk";
                return true;
            }
            if (seen[v]) {
                cap->error = "duplicate expert id within a token";
                return true;
            }
            seen[v] = true;
            dst[static_cast<size_t>(j)][static_cast<size_t>(k)] = static_cast<uint16_t>(v);
        }
    }
    return true;
}

static bool append_capture(Capture & cap, int64_t expected_tokens, RecordBuilder & rb, std::string & err) {
    std::lock_guard<std::mutex> lock(cap.mu);
    if (!cap.error.empty()) {
        err = cap.error;
        return false;
    }
    if (cap.n_tokens != expected_tokens) {
        err = "ffn_moe_topk token count does not match the submitted batch";
        return false;
    }
    if (static_cast<int>(cap.layers.size()) != kExpectedLayers) {
        err = "expected 28 MoE layers, saw " + std::to_string(cap.layers.size());
        return false;
    }
    std::vector<int> ids;
    ids.reserve(cap.layers.size());
    for (const auto & [id, vec] : cap.layers) {
        if (static_cast<int64_t>(vec.size()) != expected_tokens) {
            err = "layer " + std::to_string(id) + " has a short topk tensor";
            return false;
        }
        ids.push_back(id);
    }
    if (rb.layer_ids.empty()) {
        rb.layer_ids = ids;
    } else if (rb.layer_ids != ids) {
        err = "MoE layer set changed between batches";
        return false;
    }
    for (int64_t j = 0; j < expected_tokens; ++j) {
        for (const int id : rb.layer_ids) {
            const auto & arr = cap.layers.at(id)[static_cast<size_t>(j)];
            rb.data.insert(rb.data.end(), arr.begin(), arr.end());
        }
    }
    rb.n_tokens += expected_tokens;
    return true;
}

static void write_u32(std::ostream & os, uint32_t v) {
    const uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xff),
        static_cast<uint8_t>((v >> 8) & 0xff),
        static_cast<uint8_t>((v >> 16) & 0xff),
        static_cast<uint8_t>((v >> 24) & 0xff),
    };
    os.write(reinterpret_cast<const char *>(b), sizeof(b));
}

static void write_u16(std::ostream & os, uint16_t v) {
    const uint8_t b[2] = {
        static_cast<uint8_t>(v & 0xff),
        static_cast<uint8_t>((v >> 8) & 0xff),
    };
    os.write(reinterpret_cast<const char *>(b), sizeof(b));
}

static bool write_record(const std::string & path,
                         const RecordBuilder & rb,
                         int64_t n_prompt_tokens,
                         int64_t n_generated_tokens,
                         std::string & err) {
    if (rb.n_tokens != n_prompt_tokens + n_generated_tokens) {
        err = "record token count mismatch";
        return false;
    }
    if (static_cast<int>(rb.layer_ids.size()) != kExpectedLayers) {
        err = "record does not have 28 layers";
        return false;
    }
    if (rb.data.size() != static_cast<size_t>(rb.n_tokens) * rb.layer_ids.size() * kExpectedUsed) {
        err = "record data size mismatch";
        return false;
    }
    std::ofstream os(path, std::ios::binary);
    if (!os) {
        err = "cannot open record for writing: " + path;
        return false;
    }
    const char magic[8] = {'S', 'W', 'I', 'K', 'E', 'X', 'P', '1'};
    os.write(magic, sizeof(magic));
    write_u32(os, 1);
    write_u32(os, static_cast<uint32_t>(rb.layer_ids.size()));
    write_u32(os, kExpectedExperts);
    write_u32(os, kExpectedUsed);
    write_u32(os, static_cast<uint32_t>(n_prompt_tokens));
    write_u32(os, static_cast<uint32_t>(n_generated_tokens));
    write_u32(os, static_cast<uint32_t>(rb.n_tokens));
    for (const int id : rb.layer_ids) {
        write_u32(os, static_cast<uint32_t>(id));
    }
    for (const uint16_t v : rb.data) {
        write_u16(os, v);
    }
    if (!os) {
        err = "failed while writing record: " + path;
        return false;
    }
    return true;
}

static int find_int_arg(int argc, char ** argv, const char * name) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], name) == 0) {
            return std::atoi(argv[i + 1]);
        }
    }
    return -1;
}

struct CustomArgs {
    std::string out_bin;
    std::string out_meta;
    std::string tools_file;
    std::string replay_meta;
    bool raw_prompt = false;
    bool print_answer = false;
};

static bool find_subsequence(const std::vector<llama_token> & hay,
                             const std::vector<llama_token> & needle,
                             size_t from,
                             size_t * at) {
    if (needle.empty() || needle.size() > hay.size()) {
        return false;
    }
    for (size_t i = from; i + needle.size() <= hay.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (hay[i + j] != needle[j]) {
                match = false;
                break;
            }
        }
        if (match) {
            *at = i;
            return true;
        }
    }
    return false;
}

static llama_sampler * make_sampler(const common_params & params) {
    if (params.sampling.temp <= 0.0f) {
        return llama_sampler_init_greedy();
    }
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (params.sampling.top_k > 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(params.sampling.top_k));
    }
    if (params.sampling.top_p > 0.0f && params.sampling.top_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(params.sampling.top_p, 1));
    }
    if (params.sampling.min_p > 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(params.sampling.min_p, 1));
    }
    llama_sampler_chain_add(chain, llama_sampler_init_temp(params.sampling.temp));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(params.sampling.seed));
    return chain;
}

static bool decode_batch(llama_context * ctx,
                         llama_batch_ext * batch,
                         const std::vector<llama_token> & tokens,
                         size_t begin,
                         size_t count,
                         llama_pos pos0,
                         bool want_logits,
                         Capture & cap,
                         RecordBuilder & rb,
                         std::string & err) {
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < count; ++i) {
        const llama_pos pos = pos0 + static_cast<llama_pos>(i);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[begin + i]);
        if (idx < 0) {
            err = "llama_batch_ext_add_token failed";
            return false;
        }
        if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
            err = "llama_batch_ext_set_pos failed";
            return false;
        }
        if (want_logits && i + 1 == count) {
            if (!llama_batch_ext_set_output_logits(batch, idx, true)) {
                err = "llama_batch_ext_set_output_logits failed";
                return false;
            }
        }
    }
    capture_reset(cap);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        err = "llama_process failed";
        return false;
    }
    return append_capture(cap, static_cast<int64_t>(count), rb, err);
}

int main(int argc, char ** argv) {
    CustomArgs custom;
    std::vector<char *> cargv;
    cargv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out-bin" && i + 1 < argc) {
            custom.out_bin = argv[++i];
            continue;
        }
        if (a == "--out-meta" && i + 1 < argc) {
            custom.out_meta = argv[++i];
            continue;
        }
        if (a == "--tools-file" && i + 1 < argc) {
            custom.tools_file = argv[++i];
            continue;
        }
        if (a == "--replay-meta" && i + 1 < argc) {
            custom.replay_meta = argv[++i];
            continue;
        }
        if (a == "--raw-prompt") {
            custom.raw_prompt = true;
            continue;
        }
        if (a == "--print-answer") {
            custom.print_answer = true;
            continue;
        }
        cargv.push_back(argv[i]);
    }
    cargv.push_back(nullptr);
    const int cargc = static_cast<int>(cargv.size()) - 1;

    common_params params;
    if (!common_params_parse(cargc, cargv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    if (params.model.path.empty()) {
        std::fprintf(stderr, "expert_record: -m MODEL is required\n");
        return 1;
    }
    params.warmup = false;
    params.no_perf = true;
    params.display_prompt = false;

    Capture cap;
    params.cb_eval = capture_cb;
    params.cb_eval_user_data = &cap;

    llama_backend_init();
    common_init_result_ptr init;
    try {
        init = common_init_from_params(params);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "expert_record: init failed: %s\n", e.what());
        llama_backend_free();
        return 1;
    }
    llama_model * model = init ? init->model() : nullptr;
    llama_context * ctx = init ? init->context() : nullptr;
    if (model == nullptr || ctx == nullptr) {
        std::fprintf(stderr, "expert_record: failed to load model/context\n");
        llama_backend_free();
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_ctx = static_cast<int>(llama_n_ctx(ctx));
    const int n_batch = static_cast<int>(llama_n_batch(ctx));
    const int n_ubatch = static_cast<int>(llama_n_ubatch(ctx));
    const int chunk_limit = std::max(1, std::min(n_batch, n_ubatch));

    // Replay mode: load the reference metadata before rendering so the prompt
    // uses the reference token sequence/template, not the target file's own
    // chat template (QQ/quant conversions can differ by a byte or two).
    bool replay_mode = false;
    json replay_meta;
    if (!custom.replay_meta.empty()) {
        std::ifstream ris(custom.replay_meta);
        if (!ris) {
            std::fprintf(stderr, "expert_record: cannot open replay meta: %s\n",
                         custom.replay_meta.c_str());
            return 1;
        }
        try {
            ris >> replay_meta;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "expert_record: cannot parse replay meta: %s\n", e.what());
            return 1;
        }
        replay_mode = true;
    }

    std::string rendered;
    if (replay_mode) {
        rendered = replay_meta.value("rendered_prompt", std::string());
    } else if (custom.raw_prompt) {
        rendered = params.prompt;
    } else {
        common_chat_templates_ptr tmpls;
        try {
            tmpls = common_chat_templates_init(model, params.chat_template);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "expert_record: chat template init failed: %s\n", e.what());
            return 1;
        }
        common_chat_templates_inputs inputs;
        inputs.use_jinja = params.use_jinja;
        inputs.add_generation_prompt = true;
        inputs.chat_template_kwargs = params.default_template_kwargs;
        if (!custom.tools_file.empty()) {
            std::ifstream tfs(custom.tools_file);
            json tools_json;
            try {
                tfs >> tools_json;
            } catch (const std::exception & e) {
                std::fprintf(stderr, "expert_record: cannot read tools file: %s\n", e.what());
                return 1;
            }
            for (const auto & tool : tools_json) {
                common_chat_tool ct;
                ct.name = tool.value("name", "");
                ct.description = tool.value("description", "");
                if (tool.contains("parameters")) {
                    ct.parameters = tool["parameters"].dump();
                } else {
                    ct.parameters = "{}";
                }
                inputs.tools.push_back(ct);
            }
        }
        if (!params.system_prompt.empty()) {
            common_chat_msg sys;
            sys.role = "system";
            sys.content = params.system_prompt;
            inputs.messages.push_back(sys);
        }
        if (params.prompt.empty()) {
            std::fprintf(stderr, "expert_record: empty prompt\n");
            return 1;
        }
        common_chat_msg user;
        user.role = "user";
        user.content = params.prompt;
        inputs.messages.push_back(user);
        try {
            const auto chat = common_chat_templates_apply(tmpls.get(), inputs);
            rendered = chat.prompt.str();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "expert_record: chat template apply failed: %s\n", e.what());
            return 1;
        }
    }
    if (rendered.empty()) {
        std::fprintf(stderr, "expert_record: rendered prompt is empty\n");
        return 1;
    }

    std::vector<llama_token> prompt_tokens;
    try {
        bool add_special = custom.raw_prompt;
        if (replay_mode) {
            add_special = replay_meta.value("prompt_format", std::string("chat")) == "raw";
        }
        prompt_tokens = common_tokenize(vocab, rendered, add_special, true);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "expert_record: tokenize failed: %s\n", e.what());
        return 1;
    }
    if (prompt_tokens.empty()) {
        std::fprintf(stderr, "expert_record: prompt tokenized to zero tokens\n");
        return 1;
    }
    if (static_cast<int>(prompt_tokens.size()) > n_ctx) {
        std::fprintf(stderr, "expert_record: prompt (%zu tokens) does not fit n_ctx=%d\n",
                     prompt_tokens.size(), n_ctx);
        return 1;
    }

    // Replay mode: force the exact answer token ids recorded from another
    // (reference) run instead of sampling. This lets us compare expert routing
    // across quantizations while holding the token sequence fixed.
    std::vector<llama_token> replay_tokens;
    std::string replay_error;
    bool replay_answer_matches = false;
    if (replay_mode) {
        if (replay_meta.value("n_prompt_tokens", -1) !=
            static_cast<int64_t>(prompt_tokens.size())) {
            std::fprintf(stderr,
                         "expert_record: replay prompt token count %zu != source %lld\n",
                         prompt_tokens.size(),
                         static_cast<long long>(replay_meta.value("n_prompt_tokens", -1)));
            return 1;
        }
        if (!replay_meta.contains("generated_token_ids") ||
            !replay_meta["generated_token_ids"].is_array()) {
            std::fprintf(stderr, "expert_record: replay meta lacks generated_token_ids\n");
            return 1;
        }
        try {
            replay_tokens = replay_meta["generated_token_ids"].get<std::vector<llama_token>>();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "expert_record: bad generated_token_ids: %s\n", e.what());
            return 1;
        }
        if (replay_tokens.size() !=
            replay_meta.value("n_generated_tokens", (int64_t)-1)) {
            std::fprintf(stderr, "expert_record: replay answer token count mismatch\n");
            return 1;
        }
        if (prompt_tokens.size() + replay_tokens.size() > static_cast<size_t>(n_ctx)) {
            std::fprintf(stderr,
                         "expert_record: replay prompt+answer (%zu) does not fit n_ctx=%d\n",
                         prompt_tokens.size() + replay_tokens.size(), n_ctx);
            return 1;
        }
    }

    int max_tokens = replay_mode ? static_cast<int>(replay_tokens.size())
                                 : (params.n_predict > 0 ? params.n_predict : 512);
    RecordBuilder rb;
    std::string err;
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_sampler * smpl = make_sampler(params);
    if (!batch || !smpl) {
        std::fprintf(stderr, "expert_record: could not allocate batch/sampler\n");
        return 1;
    }

    // Prefill the prompt in chunks. The callback gives one ffn_moe_topk tensor
    // per MoE layer for each chunk; append_capture transposes it into
    // token-major records.
    size_t pos = 0;
    while (pos < prompt_tokens.size()) {
        const size_t count = std::min<size_t>(chunk_limit, prompt_tokens.size() - pos);
        const bool last_prompt_chunk = pos + count == prompt_tokens.size();
        if (!decode_batch(ctx, batch, prompt_tokens, pos, count, static_cast<llama_pos>(pos),
                          last_prompt_chunk, cap, rb, err)) {
            std::fprintf(stderr, "expert_record: prompt decode failed: %s\n", err.c_str());
            return 1;
        }
        pos += count;
    }
    const int64_t n_prompt_tokens = static_cast<int64_t>(prompt_tokens.size());

    std::vector<llama_token> generated_tokens;
    std::string answer;
    std::string stop_reason;
    generated_tokens.reserve(static_cast<size_t>(max_tokens));
    if (replay_mode) {
        for (size_t i = 0; i < replay_tokens.size(); ++i) {
            const llama_token tok = replay_tokens[i];
            const int64_t next_pos = n_prompt_tokens + static_cast<int64_t>(i);
            llama_batch_ext_clear(batch);
            const llama_pos p = static_cast<llama_pos>(next_pos);
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p) ||
                !llama_batch_ext_set_output_logits(batch, idx, true)) {
                std::fprintf(stderr, "expert_record: could not build replay batch\n");
                return 1;
            }
            capture_reset(cap);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                std::fprintf(stderr, "expert_record: replay decode failed\n");
                return 1;
            }
            if (!append_capture(cap, 1, rb, err)) {
                std::fprintf(stderr, "expert_record: replay capture failed: %s\n",
                             err.c_str());
                return 1;
            }
            answer += common_token_to_piece(vocab, tok, true);
            generated_tokens.push_back(tok);
        }
        stop_reason = "replay";
    }
    while (!replay_mode && static_cast<int>(generated_tokens.size()) < max_tokens) {
        const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) {
            stop_reason = "eog";
            break;
        }
        const int64_t next_pos = n_prompt_tokens + static_cast<int64_t>(generated_tokens.size());
        if (next_pos >= n_ctx) {
            stop_reason = "context";
            break;
        }
        // Decode the sampled token to get the next logits and its expert ids.
        llama_batch_ext_clear(batch);
        const llama_pos p = static_cast<llama_pos>(next_pos);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p) ||
            !llama_batch_ext_set_output_logits(batch, idx, true)) {
            std::fprintf(stderr, "expert_record: could not build generation batch\n");
            return 1;
        }
        capture_reset(cap);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "expert_record: generation decode failed\n");
            return 1;
        }
        if (!append_capture(cap, 1, rb, err)) {
            std::fprintf(stderr, "expert_record: generation capture failed: %s\n", err.c_str());
            return 1;
        }
        llama_sampler_accept(smpl, tok);
        answer += common_token_to_piece(vocab, tok, true);
        generated_tokens.push_back(tok);
        if (static_cast<int>(generated_tokens.size()) >= max_tokens) {
            stop_reason = "length";
            break;
        }
    }
    if (stop_reason.empty()) {
        stop_reason = "length";
    }

    const int64_t n_generated_tokens = static_cast<int64_t>(generated_tokens.size());
    if (rb.n_tokens != n_prompt_tokens + n_generated_tokens) {
        std::fprintf(stderr, "expert_record: internal token count mismatch\n");
        return 1;
    }

    // Split reasoning from the final answer using the tag token sequences the
    // model actually emitted. llama.cpp's chat display uses human-readable
    // "[Start thinking]" markers, while the raw token stream uses [THINK].
    int64_t thinking_tokens = 0;
    int64_t final_tokens = n_generated_tokens;
    std::string thinking_start;
    std::string thinking_end;
    int64_t thinking_chars = 0;
    int64_t final_chars = static_cast<int64_t>(answer.size());
    bool thinking_found = false;
    bool thinking_closed = false;
    int64_t thinking_range_begin = n_prompt_tokens;
    int64_t thinking_range_end = n_prompt_tokens;
    int64_t final_range_begin = n_prompt_tokens;
    int64_t final_range_end = rb.n_tokens;
    std::string thinking_text;
    std::string final_answer = answer;
    struct TagPair {
        const char * start;
        const char * end;
    };
    const TagPair tag_pairs[] = {
        {"[THINK]", "[/THINK]"},
        {"[Start thinking]", "[End thinking]"},
        {"<think\n>", "</think>"},
        {"<think", "</think>"},
    };
    for (const auto & tags : tag_pairs) {
        std::vector<llama_token> st;
        std::vector<llama_token> en;
        try {
            st = common_tokenize(vocab, tags.start, false, true);
            en = common_tokenize(vocab, tags.end, false, true);
        } catch (const std::exception &) {
            continue;
        }
        size_t s = 0;
        size_t e = 0;
        if (!find_subsequence(generated_tokens, st, 0, &s)) {
            continue;
        }
        thinking_found = true;
        thinking_start = tags.start;
        thinking_end = tags.end;
        const int64_t think_begin = n_prompt_tokens + static_cast<int64_t>(s + st.size());
        if (find_subsequence(generated_tokens, en, s + st.size(), &e)) {
            thinking_closed = true;
            thinking_tokens = static_cast<int64_t>(e - (s + st.size()));
            final_tokens = n_generated_tokens - static_cast<int64_t>(e + en.size());
            thinking_range_begin = think_begin;
            thinking_range_end = n_prompt_tokens + static_cast<int64_t>(e);
            final_range_begin = n_prompt_tokens + static_cast<int64_t>(e + en.size());
            final_range_end = rb.n_tokens;
            const size_t cs = answer.find(thinking_start);
            const size_t ce = answer.find(thinking_end, cs + thinking_start.size());
            if (cs != std::string::npos && ce != std::string::npos) {
                thinking_chars = static_cast<int64_t>(ce - (cs + thinking_start.size()));
                final_chars = static_cast<int64_t>(answer.size() - (ce + thinking_end.size()));
                thinking_text = answer.substr(cs + thinking_start.size(),
                                              static_cast<size_t>(thinking_chars));
                final_answer = answer.substr(ce + thinking_end.size());
            }
        } else {
            // The model ran out of tokens before closing its thinking block.
            thinking_tokens = n_generated_tokens - static_cast<int64_t>(s + st.size());
            final_tokens = 0;
            thinking_range_begin = think_begin;
            thinking_range_end = rb.n_tokens;
            final_range_begin = rb.n_tokens;
            final_range_end = rb.n_tokens;
            const size_t cs = answer.find(thinking_start);
            if (cs != std::string::npos) {
                thinking_chars = static_cast<int64_t>(answer.size() -
                                                      (cs + thinking_start.size()));
                final_chars = 0;
                thinking_text = answer.substr(cs + thinking_start.size());
                final_answer.clear();
            }
        }
        break;
    }

    json meta;
    meta["schema"] = 1;
    meta["model_path"] = params.model.path;
    char model_desc[256] = {0};
    llama_model_desc(model, model_desc, sizeof(model_desc));
    meta["model_desc"] = model_desc;
    meta["llama_cpp_build"] = "b1-96585a5";
    meta["system_info"] = llama_print_system_info();
    meta["prompt_format"] = custom.raw_prompt ? "raw" : "chat";
    meta["prompt"] = params.prompt;
    meta["rendered_prompt"] = rendered;
    meta["answer"] = answer;
    meta["n_prompt_tokens"] = n_prompt_tokens;
    meta["n_generated_tokens"] = n_generated_tokens;
    meta["n_total_tokens"] = rb.n_tokens;
    meta["prompt_token_range"] = json::array({0, n_prompt_tokens});
    meta["answer_token_range"] = json::array({n_prompt_tokens, rb.n_tokens});
    meta["n_layers"] = static_cast<int>(rb.layer_ids.size());
    meta["layer_ids"] = rb.layer_ids;
    meta["n_experts"] = kExpectedExperts;
    meta["n_expert_used"] = kExpectedUsed;
    meta["stop_reason"] = stop_reason;
    meta["thinking_tokens"] = thinking_tokens;
    meta["final_tokens"] = final_tokens;
    meta["thinking_chars"] = thinking_chars;
    meta["final_chars"] = final_chars;
    meta["thinking_found"] = thinking_found;
    meta["thinking_closed"] = thinking_closed;
    meta["thinking_token_range"] = json::array({thinking_range_begin, thinking_range_end});
    meta["final_token_range"] = json::array({final_range_begin, final_range_end});
    meta["thinking"] = thinking_text;
    meta["final_answer"] = final_answer;
    meta["thinking_start_tag"] = thinking_start;
    meta["thinking_end_tag"] = thinking_end;
    if (!custom.tools_file.empty()) {
        meta["tools_file"] = custom.tools_file;
    }
    meta["max_tokens"] = max_tokens;
    meta["n_ctx"] = n_ctx;
    meta["n_batch"] = n_batch;
    meta["n_ubatch"] = n_ubatch;
    meta["n_gpu_layers"] = params.n_gpu_layers;
    meta["n_cpu_moe"] = find_int_arg(argc, argv, "-ncmoe");
    if (meta["n_cpu_moe"].get<int>() < 0) {
        meta["n_cpu_moe"] = find_int_arg(argc, argv, "--n-cpu-moe");
    }
    meta["threads"] = params.cpuparams.n_threads;
    meta["sampling"] = {
        {"temp", params.sampling.temp},
        {"min_p", params.sampling.min_p},
        {"top_k", params.sampling.top_k},
        {"top_p", params.sampling.top_p},
        {"seed", params.sampling.seed},
        {"repeat_penalty", params.sampling.penalty_repeat},
    };
    meta["prompt_token_ids"] = prompt_tokens;
    meta["generated_token_ids"] = generated_tokens;
    meta["replay"] = replay_mode;
    if (replay_mode) {
        meta["replay_source"] = custom.replay_meta;
        meta["replay_source_model"] = replay_meta.value("model_path", std::string());
        meta["replay_original_n_generated"] = replay_meta.value("n_generated_tokens", -1);
        meta["replay_original_max_tokens"] = replay_meta.value("max_tokens", -1);
        meta["replay_original_stop_reason"] = replay_meta.value("stop_reason", std::string());
        meta["replay_original_dataset"] = replay_meta.value("dataset", json::object());
        meta["replay_original_run"] = replay_meta.value("run", json::object());
        meta["replay_answer_matches"] =
            answer == replay_meta.value("answer", std::string());
    }
    if (!custom.out_bin.empty()) {
        meta["record_bin"] = custom.out_bin;
        if (!write_record(custom.out_bin, rb, n_prompt_tokens, n_generated_tokens, err)) {
            std::fprintf(stderr, "expert_record: %s\n", err.c_str());
            return 1;
        }
    }
    meta["created_unix"] = static_cast<int64_t>(std::time(nullptr));

    if (!custom.out_meta.empty()) {
        std::ofstream os(custom.out_meta);
        if (!os) {
            std::fprintf(stderr, "expert_record: cannot open metadata file: %s\n",
                         custom.out_meta.c_str());
            return 1;
        }
        // A generated answer can end on a partial UTF-8 byte sequence.  The
        // record binary stores token ids, so replace such bytes in the
        // human-readable metadata instead of aborting after a long run.
        os << meta.dump(1, ' ', false,
                        json::error_handler_t::replace) << "\n";
        if (!os) {
            std::fprintf(stderr, "expert_record: failed writing metadata\n");
            return 1;
        }
    }
    if (custom.print_answer) {
        std::fputs(final_answer.c_str(), stdout);
        std::fputc('\n', stdout);
    }
    std::fprintf(stderr,
                 "expert_record: prompt=%lld generated=%lld layers=%zu stop=%s\n",
                 static_cast<long long>(n_prompt_tokens),
                 static_cast<long long>(n_generated_tokens),
                 rb.layer_ids.size(),
                 stop_reason.c_str());
    if (replay_mode) {
        std::fprintf(stderr, "expert_record: replay answer matches source: %s\n",
                     answer == replay_meta.value("answer", std::string()) ? "yes" : "no");
    }

    llama_sampler_free(smpl);
    llama_batch_ext_free(batch);
    llama_backend_free();
    return 0;
}
