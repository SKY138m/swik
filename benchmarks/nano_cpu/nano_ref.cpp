// CPU reference harness for the NemoChonk Nano model on top of the local
// llama.cpp checkout.
//
// Modes:
//   generate  tokenize a raw prompt, greedily generate N tokens, write tokens.json
//   eval      evaluate all tokens at a chosen batch size and write SWIKLOG1 logits
//   capture   evaluate tokens 0..P with batch 1 and dump selected graph tensors
//
// The harness only uses the CPU backend device: n_gpu_layers = 0, offload_kqv
// disabled, and an explicit CPU-only device list.  The model is memory mapped
// (load_mode = mmap) and extra weight-repacking buffer types are disabled so
// that weights stay in the mmap mapping instead of being copied into RAM.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;

static constexpr uint32_t kLogVersion = 1;
static constexpr const char * kLogMagic = "SWIKLOG1";

// ---------------------------------------------------------------------------
// small utilities
// ---------------------------------------------------------------------------

static void require_little_endian() {
    const uint32_t one = 1;
    if (*reinterpret_cast<const uint8_t *>(&one) != 1) {
        throw std::runtime_error("big-endian hosts are not supported");
    }
    static_assert(sizeof(float) == 4, "float must be 32-bit");
    static_assert(sizeof(int32_t) == 4, "int32_t must be 32-bit");
}

static std::string json_dump(const json & j) {
    return j.dump(2) + "\n";
}

static void write_text_file(const fs::path & path, const std::string & text) {
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open for writing: " + path.string());
    }
    if (!text.empty()) {
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    out.close();
    if (!out) {
        throw std::runtime_error("write failed: " + path.string());
    }
}

static void write_binary_file(const fs::path & path, const void * data, size_t size) {
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open for writing: " + path.string());
    }
    if (size != 0) {
        out.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
    }
    out.close();
    if (!out) {
        throw std::runtime_error("write failed: " + path.string());
    }
}

static int parse_int(const std::string & text, const char * what) {
    if (text.empty()) {
        throw std::runtime_error(std::string(what) + ": empty integer");
    }
    char * end = nullptr;
    errno = 0;
    const long long v = std::strtoll(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0' ||
        v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        throw std::runtime_error(std::string(what) + ": invalid integer: " + text);
    }
    return static_cast<int>(v);
}

static uint32_t parse_u32(const std::string & text, const char * what) {
    const int v = parse_int(text, what);
    if (v <= 0) {
        throw std::runtime_error(std::string(what) + ": must be positive: " + text);
    }
    return static_cast<uint32_t>(v);
}

static int default_threads() {
    const unsigned int hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<int>(hc) : 1;
}

// ---------------------------------------------------------------------------
// command line
// ---------------------------------------------------------------------------

static void print_usage(std::FILE * out) {
    std::fputs(
        "nano_ref: CPU reference harness for NemoChonk Nano (llama.cpp)\n"
        "\n"
        "Usage:\n"
        "  nano_ref generate --model PATH --prompt TEXT --n-gen N --out-dir DIR\n"
        "                    [--n-ctx N] [--n-batch N] [--n-ubatch N]\n"
        "                    [--threads N] [--threads-batch N] [--stop-eog]\n"
        "  nano_ref eval     --model PATH --tokens-file FILE --batch-size N|all --logits-out FILE\n"
        "  nano_ref capture  --model PATH --tokens-file FILE --position P --capture-dir DIR\n"
        "  nano_ref capture-batch --model PATH --tokens-file FILE --position P\n"
        "                        --batch-size N --capture-dir DIR\n"
        "  nano_ref expert-one --model PATH --layer L --expert E --latent FILE\n"
        "                      --up-out FILE --down-out FILE [--threads N]\n"
        "\n"
        "Common defaults / notes:\n"
        "  generate: --n-gen 8, --n-ctx 512, --n-batch 2048, --n-ubatch 512,\n"
        "            --threads <hardware concurrency>; greedy argmax sampling,\n"
        "            add_bos=true, no chat template.\n"
        "  eval/capture: context settings (n_ctx, n_batch, n_ubatch, n_outputs_max,\n"
        "            threads) are read from tokens.json so they match generate.\n"
        "  eval: --batch-size all means all tokens in one chunk. Each chunk\n"
        "            is at most the recorded n_batch / n_outputs_max tokens.\n"
        "  capture: position is 0-based; tokens 0..P are evaluated one at a time.\n"
        "\n"
        "Options also accept the --option=value form. --help prints this text.\n",
        out);
}

static void parse_options(int argc, char ** argv, int start,
                          const std::set<std::string> & value_opts,
                          const std::set<std::string> & flag_opts,
                          std::map<std::string, std::string> & opts,
                          std::set<std::string> & flags) {
    for (int i = start; i < argc; ++i) {
        std::string a = argv[i];
        if (a.empty() || a[0] != '-') {
            throw std::runtime_error("unexpected positional argument: " + a);
        }
        std::string name = a;
        std::string value;
        bool has_inline_value = false;
        const size_t eq = a.find('=');
        if (eq != std::string::npos) {
            name = a.substr(0, eq);
            value = a.substr(eq + 1);
            has_inline_value = true;
        }
        if (flag_opts.count(name) != 0) {
            if (has_inline_value) {
                throw std::runtime_error("option does not take a value: " + name);
            }
            flags.insert(name);
        } else if (value_opts.count(name) != 0) {
            if (!has_inline_value) {
                if (i + 1 >= argc) {
                    throw std::runtime_error("option requires a value: " + name);
                }
                value = argv[++i];
            }
            opts[name] = value;
        } else {
            throw std::runtime_error("unknown option: " + name);
        }
    }
}

static const std::string & require_opt(const std::map<std::string, std::string> & opts,
                                       const std::string & name) {
    const auto it = opts.find(name);
    if (it == opts.end()) {
        throw std::runtime_error("missing required option: " + name);
    }
    return it->second;
}

static std::string opt_or(const std::map<std::string, std::string> & opts,
                          const std::string & name, const std::string & fallback) {
    const auto it = opts.find(name);
    return it == opts.end() ? fallback : it->second;
}

// ---------------------------------------------------------------------------
// llama.cpp session (CPU-only, mmap)
// ---------------------------------------------------------------------------

struct ContextConfig {
    uint32_t n_ctx = 512;
    uint32_t n_batch = 2048;
    uint32_t n_ubatch = 512;
    uint32_t n_outputs_max = 0;         // 0 -> context default
    uint32_t n_outputs_max_per_seq = 0; // 0 -> context default
    int32_t n_threads = 0;
    int32_t n_threads_batch = 0;
};

struct ModelDeleter {
    void operator()(llama_model * m) const {
        if (m) llama_model_free(m);
    }
};

struct ContextDeleter {
    void operator()(llama_context * c) const {
        if (c) llama_free(c);
    }
};

struct Session {
    std::unique_ptr<llama_model, ModelDeleter> model;
    std::unique_ptr<llama_context, ContextDeleter> ctx;
    const llama_vocab * vocab = nullptr;
    int n_ctx = 0;
    int n_batch = 0;
    int n_ubatch = 0;
    int n_threads = 0;
    int n_threads_batch = 0;
    int n_vocab = 0;
    int n_layer = 0;

    Session(const std::string & model_path,
            const ContextConfig & cfg,
            ggml_backend_sched_eval_callback cb,
            void * cb_user_data) {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error("CPU backend device is not available");
        }
        ggml_backend_dev_t devices[] = {cpu_dev, nullptr};

        llama_model_params mparams = llama_model_default_params();
        mparams.devices = devices;
        mparams.n_gpu_layers = 0;
        mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
        // Keep weights in the mmap'd CPU default buffer. Extra CPU buffer types
        // repack weights and would copy the 32 GB model into anonymous RAM.
        mparams.use_extra_bufts = false;

        model.reset(llama_model_load_from_file(model_path.c_str(), mparams));
        if (!model) {
            throw std::runtime_error("failed to load model: " + model_path);
        }
        vocab = llama_model_get_vocab(model.get());
        n_vocab = llama_vocab_n_tokens(vocab);
        n_layer = llama_model_n_layer(model.get());

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = cfg.n_ctx;
        cparams.n_batch = cfg.n_batch;
        cparams.n_ubatch = cfg.n_ubatch;
        cparams.n_threads = cfg.n_threads;
        cparams.n_threads_batch = cfg.n_threads_batch;
        cparams.n_outputs_max = cfg.n_outputs_max;
        cparams.n_outputs_max_per_seq = cfg.n_outputs_max_per_seq;
        cparams.cb_eval = cb;
        cparams.cb_eval_user_data = cb_user_data;
        cparams.offload_kqv = false;
        cparams.op_offload = false;
        cparams.embeddings = false;
        cparams.no_perf = true;

        ctx.reset(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            throw std::runtime_error("failed to create llama context");
        }

        n_ctx = static_cast<int>(llama_n_ctx(ctx.get()));
        n_batch = static_cast<int>(llama_n_batch(ctx.get()));
        n_ubatch = static_cast<int>(llama_n_ubatch(ctx.get()));
        n_threads = llama_n_threads(ctx.get());
        n_threads_batch = llama_n_threads_batch(ctx.get());
    }
};

struct BackendGuard {
    BackendGuard() {
        llama_backend_init();
    }
    ~BackendGuard() {
        llama_backend_free();
    }
    BackendGuard(const BackendGuard &) = delete;
    BackendGuard & operator=(const BackendGuard &) = delete;
};

// ---------------------------------------------------------------------------
// tokenization / detokenization / greedy sampling
// ---------------------------------------------------------------------------

static std::vector<llama_token> tokenize_prompt(const llama_vocab * vocab,
                                                const std::string & text,
                                                bool add_bos) {
    const int32_t text_len = static_cast<int32_t>(text.size());
    std::vector<llama_token> tokens(text.size() + 2);
    int32_t n = llama_tokenize(vocab, text.data(), text_len, tokens.data(),
                               static_cast<int32_t>(tokens.size()), add_bos, true);
    if (n == INT32_MIN) {
        throw std::runtime_error("tokenization overflow");
    }
    if (n < 0) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.data(), text_len, tokens.data(),
                           static_cast<int32_t>(tokens.size()), add_bos, true);
        if (n != static_cast<int32_t>(tokens.size())) {
            throw std::runtime_error("tokenization size changed between calls");
        }
    } else {
        tokens.resize(static_cast<size_t>(n));
    }
    return tokens;
}

static std::string token_piece(const llama_vocab * vocab, llama_token tok) {
    std::string out;
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, static_cast<int32_t>(sizeof(buf)), 0, true);
    if (n == INT32_MIN) {
        throw std::runtime_error("detokenization overflow");
    }
    if (n < 0) {
        out.resize(static_cast<size_t>(-n));
        n = llama_token_to_piece(vocab, tok, out.data(), static_cast<int32_t>(out.size()), 0, true);
        if (n < 0) {
            throw std::runtime_error("detokenization failed");
        }
        out.resize(static_cast<size_t>(n));
    } else {
        out.assign(buf, static_cast<size_t>(n));
    }
    return out;
}

static llama_token argmax_token(const float * logits, int n_vocab) {
    int best = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v != v) { // NaN
            continue;
        }
        if (best < 0 || v > best_val) {
            best_val = v;
            best = i;
        }
    }
    if (best < 0) {
        throw std::runtime_error("all logits are NaN");
    }
    return static_cast<llama_token>(best);
}

struct BatchDeleter {
    void operator()(llama_batch_ext * b) const {
        if (b) llama_batch_ext_free(b);
    }
};

static std::unique_ptr<llama_batch_ext, BatchDeleter> make_batch(llama_context * ctx) {
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    if (!b) {
        throw std::runtime_error("llama_batch_ext_init failed");
    }
    return std::unique_ptr<llama_batch_ext, BatchDeleter>(b);
}

static void add_batch_token(llama_batch_ext * batch,
                            llama_token tok,
                            llama_pos pos,
                            bool want_logits,
                            const char * what) {
    const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
    if (idx < 0) {
        throw std::runtime_error(std::string(what) + ": llama_batch_ext_add_token failed");
    }
    if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
        throw std::runtime_error(std::string(what) + ": llama_batch_ext_set_pos failed");
    }
    if (want_logits && !llama_batch_ext_set_output_logits(batch, idx, true)) {
        throw std::runtime_error(std::string(what) + ": llama_batch_ext_set_output_logits failed");
    }
}

// ---------------------------------------------------------------------------
// tokens.json
// ---------------------------------------------------------------------------

struct TokensFile {
    json root;
    std::string prompt;
    std::vector<llama_token> prompt_tokens;
    std::vector<llama_token> answer_tokens;
    std::vector<llama_token> all_tokens;
    ContextConfig cfg;
    int n_vocab_expected = 0;
    bool has_n_vocab = false;
};

static std::vector<llama_token> json_token_vector(const json & j, const char * key) {
    if (!j.contains(key)) {
        throw std::runtime_error(std::string("tokens file missing key: ") + key);
    }
    if (!j[key].is_array()) {
        throw std::runtime_error(std::string("tokens file key is not an array: ") + key);
    }
    std::vector<llama_token> out;
    out.reserve(j[key].size());
    for (const auto & v : j[key]) {
        if (!v.is_number_integer()) {
            throw std::runtime_error(std::string("non-integer token in ") + key);
        }
        const long long x = v.get<long long>();
        if (x < std::numeric_limits<llama_token>::min() ||
            x > std::numeric_limits<llama_token>::max()) {
            throw std::runtime_error(std::string("token out of range in ") + key);
        }
        out.push_back(static_cast<llama_token>(x));
    }
    return out;
}

static TokensFile read_tokens_file(const std::string & path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open tokens file: " + path);
    }
    json root;
    try {
        in >> root;
    } catch (const std::exception & e) {
        throw std::runtime_error("cannot parse tokens file " + path + ": " + e.what());
    }
    TokensFile tf;
    tf.root = root;
    if (!root.contains("prompt") || !root["prompt"].is_string()) {
        throw std::runtime_error("tokens file missing string key: prompt");
    }
    tf.prompt = root["prompt"].get<std::string>();
    tf.prompt_tokens = json_token_vector(root, "prompt_tokens");
    tf.answer_tokens = json_token_vector(root, "answer_tokens");
    tf.all_tokens = json_token_vector(root, "all_tokens");

    std::vector<llama_token> joined = tf.prompt_tokens;
    joined.insert(joined.end(), tf.answer_tokens.begin(), tf.answer_tokens.end());
    if (joined != tf.all_tokens) {
        throw std::runtime_error("tokens file: all_tokens != prompt_tokens + answer_tokens");
    }
    if (tf.all_tokens.empty()) {
        throw std::runtime_error("tokens file: all_tokens is empty");
    }
    if (!root.contains("n_ctx") || !root["n_ctx"].is_number_integer()) {
        throw std::runtime_error("tokens file missing integer key: n_ctx");
    }
    const int n_ctx = root["n_ctx"].get<int>();
    if (n_ctx <= 0) {
        throw std::runtime_error("tokens file: n_ctx must be positive");
    }
    tf.cfg.n_ctx = static_cast<uint32_t>(n_ctx);
    tf.cfg.n_batch = root.value("n_batch", n_ctx) > 0
        ? static_cast<uint32_t>(root.value("n_batch", n_ctx))
        : static_cast<uint32_t>(n_ctx);
    tf.cfg.n_ubatch = root.value("n_ubatch", static_cast<int>(tf.cfg.n_batch)) > 0
        ? static_cast<uint32_t>(root.value("n_ubatch", static_cast<int>(tf.cfg.n_batch)))
        : tf.cfg.n_batch;
    tf.cfg.n_outputs_max = root.value("n_outputs_max", static_cast<int>(tf.cfg.n_batch)) > 0
        ? static_cast<uint32_t>(root.value("n_outputs_max", static_cast<int>(tf.cfg.n_batch)))
        : tf.cfg.n_batch;
    tf.cfg.n_outputs_max_per_seq =
        root.value("n_outputs_max_per_seq", static_cast<int>(tf.cfg.n_outputs_max)) > 0
        ? static_cast<uint32_t>(root.value("n_outputs_max_per_seq", static_cast<int>(tf.cfg.n_outputs_max)))
        : tf.cfg.n_outputs_max;
    tf.cfg.n_threads = root.value("n_threads", default_threads());
    tf.cfg.n_threads_batch = root.value("n_threads_batch", tf.cfg.n_threads);
    if (tf.cfg.n_threads <= 0 || tf.cfg.n_threads_batch <= 0) {
        throw std::runtime_error("tokens file: thread counts must be positive");
    }
    if (tf.cfg.n_ubatch > tf.cfg.n_batch) {
        throw std::runtime_error("tokens file: n_ubatch > n_batch");
    }
    if (tf.cfg.n_outputs_max > tf.cfg.n_batch) {
        throw std::runtime_error("tokens file: n_outputs_max > n_batch");
    }
    if (root.contains("n_vocab")) {
        if (!root["n_vocab"].is_number_integer()) {
            throw std::runtime_error("tokens file: n_vocab is not an integer");
        }
        tf.n_vocab_expected = root["n_vocab"].get<int>();
        tf.has_n_vocab = true;
    }
    if (tf.all_tokens.size() > tf.cfg.n_ctx) {
        throw std::runtime_error("tokens file: n_tokens exceeds n_ctx");
    }
    return tf;
}

static void validate_tokens_against_model(const TokensFile & tf, const Session & sess) {
    if (tf.has_n_vocab && tf.n_vocab_expected != sess.n_vocab) {
        throw std::runtime_error("tokens file n_vocab does not match model vocab");
    }
    for (const llama_token tok : tf.all_tokens) {
        if (tok < 0 || tok >= sess.n_vocab) {
            throw std::runtime_error("token id out of range in tokens file: " + std::to_string(tok));
        }
    }
    const std::vector<llama_token> check = tokenize_prompt(sess.vocab, tf.prompt, true);
    if (check != tf.prompt_tokens) {
        throw std::runtime_error("tokens file prompt_tokens do not match tokenizing prompt with add_bos=true");
    }
}

static void validate_context_matches(const TokensFile & tf, const Session & sess) {
    if (sess.n_ctx != static_cast<int>(tf.cfg.n_ctx)) {
        throw std::runtime_error("context n_ctx does not match tokens file");
    }
    if (sess.n_batch != static_cast<int>(tf.cfg.n_batch)) {
        throw std::runtime_error("context n_batch does not match tokens file");
    }
    if (sess.n_ubatch != static_cast<int>(tf.cfg.n_ubatch)) {
        throw std::runtime_error("context n_ubatch does not match tokens file");
    }
    if (sess.n_threads != tf.cfg.n_threads || sess.n_threads_batch != tf.cfg.n_threads_batch) {
        throw std::runtime_error("context thread counts do not match tokens file");
    }
}

// ---------------------------------------------------------------------------
// generate
// ---------------------------------------------------------------------------

static int run_generate(int argc, char ** argv) {
    std::map<std::string, std::string> opts;
    std::set<std::string> flags;
    parse_options(argc, argv, 2,
                  {"--model", "--prompt", "--n-gen", "--out-dir",
                   "--n-ctx", "--n-batch", "--n-ubatch",
                   "--threads", "--threads-batch"},
                  {"--stop-eog"}, opts, flags);

    const std::string model_path = require_opt(opts, "--model");
    const std::string prompt = require_opt(opts, "--prompt");
    const std::string out_dir = require_opt(opts, "--out-dir");
    const int n_gen = opts.count("--n-gen") ? parse_int(opts.at("--n-gen"), "--n-gen") : 8;
    if (n_gen < 0) {
        throw std::runtime_error("--n-gen must be >= 0");
    }

    const ContextConfig requested = [&]() {
        ContextConfig c;
        c.n_ctx = opts.count("--n-ctx") ? parse_u32(opts.at("--n-ctx"), "--n-ctx") : 512;
        c.n_batch = opts.count("--n-batch") ? parse_u32(opts.at("--n-batch"), "--n-batch") : 2048;
        c.n_ubatch = opts.count("--n-ubatch") ? parse_u32(opts.at("--n-ubatch"), "--n-ubatch") : 512;
        c.n_threads = opts.count("--threads") ? parse_int(opts.at("--threads"), "--threads") : default_threads();
        c.n_threads_batch = opts.count("--threads-batch")
            ? parse_int(opts.at("--threads-batch"), "--threads-batch")
            : c.n_threads;
        if (c.n_threads <= 0 || c.n_threads_batch <= 0) {
            throw std::runtime_error("thread counts must be positive");
        }
        const uint32_t batch_eff = std::min<uint32_t>(c.n_ctx, c.n_batch);
        const uint32_t ubatch_eff = std::min<uint32_t>(batch_eff, c.n_ubatch);
        c.n_batch = batch_eff;
        c.n_ubatch = ubatch_eff;
        c.n_outputs_max = batch_eff;
        c.n_outputs_max_per_seq = batch_eff;
        return c;
    }();

    const bool stop_eog = flags.count("--stop-eog") != 0;

    BackendGuard backend;
    Session sess(model_path, requested, nullptr, nullptr);
    if (sess.n_ctx != static_cast<int>(requested.n_ctx) ||
        sess.n_batch != static_cast<int>(requested.n_batch) ||
        sess.n_ubatch != static_cast<int>(requested.n_ubatch)) {
        throw std::runtime_error("effective context dimensions differ from requested values");
    }
    if (sess.n_vocab <= 0 || sess.n_layer <= 0) {
        throw std::runtime_error("model reported invalid vocab/layer count");
    }
    if (sess.n_vocab != llama_vocab_n_tokens(sess.vocab)) {
        throw std::runtime_error("model vocab size changed");
    }

    const std::vector<llama_token> prompt_tokens = tokenize_prompt(sess.vocab, prompt, true);
    const std::vector<llama_token> check_tokens = tokenize_prompt(sess.vocab, prompt, true);
    if (check_tokens != prompt_tokens) {
        throw std::runtime_error("prompt tokenization was not deterministic");
    }
    if (prompt_tokens.empty()) {
        throw std::runtime_error("prompt tokenized to zero tokens");
    }
    for (const llama_token tok : prompt_tokens) {
        if (tok < 0 || tok >= sess.n_vocab) {
            throw std::runtime_error("prompt token out of range: " + std::to_string(tok));
        }
    }
    if (static_cast<int64_t>(prompt_tokens.size()) + n_gen > sess.n_ctx) {
        throw std::runtime_error("prompt + n-gen does not fit n_ctx=" + std::to_string(sess.n_ctx));
    }

    auto batch = make_batch(sess.ctx.get());
    llama_context * ctx = sess.ctx.get();

    // Prefill the prompt in chunks of at most n_batch tokens. Logits are
    // requested for the last token of each chunk; only the last chunk's logits
    // are sampled.
    const float * cur_logits = nullptr;
    size_t pos = 0;
    while (pos < prompt_tokens.size()) {
        const size_t count = std::min<size_t>(static_cast<size_t>(sess.n_batch), prompt_tokens.size() - pos);
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < count; ++i) {
            const llama_pos p = static_cast<llama_pos>(pos + i);
            add_batch_token(batch.get(), prompt_tokens[pos + i], p, i + 1 == count, "prefill");
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            throw std::runtime_error("prefill llama_process failed with code " + std::to_string(rc));
        }
        cur_logits = llama_get_logits_ith(ctx, static_cast<int32_t>(count - 1));
        if (cur_logits == nullptr) {
            throw std::runtime_error("prefill did not return logits");
        }
        pos += count;
    }
    if (cur_logits == nullptr) {
        throw std::runtime_error("prefill produced no logits");
    }

    std::vector<llama_token> answer_tokens;
    answer_tokens.reserve(static_cast<size_t>(n_gen));
    std::vector<int> eog_positions;
    bool stopped_on_eog = false;
    std::string stop_reason;

    while (true) {
        if (static_cast<int>(answer_tokens.size()) >= n_gen) {
            stop_reason = "length";
            break;
        }
        const llama_token tok = argmax_token(cur_logits, sess.n_vocab);
        const bool is_eog = llama_vocab_is_eog(sess.vocab, tok);
        if (stop_eog && is_eog) {
            stop_reason = "eog";
            stopped_on_eog = true;
            break;
        }
        answer_tokens.push_back(tok);
        if (is_eog) {
            eog_positions.push_back(static_cast<int>(answer_tokens.size() - 1));
        }
        if (static_cast<int>(answer_tokens.size()) >= n_gen) {
            stop_reason = "length";
            break;
        }
        // Decode the just-sampled token to obtain logits for the next token.
        const llama_pos p = static_cast<llama_pos>(prompt_tokens.size() + answer_tokens.size() - 1);
        llama_batch_ext_clear(batch.get());
        add_batch_token(batch.get(), tok, p, true, "generation");
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            throw std::runtime_error("generation llama_process failed with code " + std::to_string(rc));
        }
        cur_logits = llama_get_logits_ith(ctx, 0);
        if (cur_logits == nullptr) {
            throw std::runtime_error("generation did not return logits");
        }
    }
    if (stop_reason.empty()) {
        stop_reason = "length";
    }

    std::vector<llama_token> all_tokens = prompt_tokens;
    all_tokens.insert(all_tokens.end(), answer_tokens.begin(), answer_tokens.end());
    if (all_tokens.size() > static_cast<size_t>(sess.n_ctx)) {
        throw std::runtime_error("prompt + answer exceeds n_ctx");
    }

    std::string generated_text;
    for (const llama_token tok : answer_tokens) {
        generated_text += token_piece(sess.vocab, tok);
    }

    const fs::path dir(out_dir);
    fs::create_directories(dir);
    fs::path tokens_path = dir / "tokens.json";
    fs::path generated_path = dir / "generated.txt";

    json j;
    j["model"] = model_path;
    j["prompt"] = prompt;
    j["n_ctx"] = sess.n_ctx;
    j["n_batch"] = sess.n_batch;
    j["n_ubatch"] = sess.n_ubatch;
    j["n_outputs_max"] = requested.n_outputs_max;
    j["n_outputs_max_per_seq"] = requested.n_outputs_max_per_seq;
    j["n_threads"] = sess.n_threads;
    j["n_threads_batch"] = sess.n_threads_batch;
    j["n_gpu_layers"] = 0;
    j["backend"] = "cpu";
    j["mmap"] = true;
    j["add_bos"] = true;
    j["parse_special"] = true;
    j["chat_template"] = false;
    j["prompt_tokens_validated"] = true;
    j["n_vocab"] = sess.n_vocab;
    j["model_n_layer"] = sess.n_layer;
    j["sampling"] = {{"method", "greedy_argmax"}, {"temperature", 0.0}, {"seed", 0}};
    j["n_gen_requested"] = n_gen;
    j["n_generated"] = static_cast<int>(answer_tokens.size());
    j["stop_eog"] = stop_eog;
    j["stopped_on_eog"] = stopped_on_eog;
    j["stop_reason"] = stop_reason;
    j["eog_positions"] = eog_positions;
    j["n_prompt_tokens"] = static_cast<int>(prompt_tokens.size());
    j["n_answer_tokens"] = static_cast<int>(answer_tokens.size());
    j["n_total_tokens"] = static_cast<int>(all_tokens.size());
    j["prompt_tokens"] = prompt_tokens;
    j["answer_tokens"] = answer_tokens;
    j["all_tokens"] = all_tokens;
    j["generated_text"] = generated_text;

    write_text_file(tokens_path, json_dump(j));
    write_text_file(generated_path, generated_text);

    std::cout << "generate: model=" << model_path << "\n"
              << "  n_ctx=" << sess.n_ctx << " n_batch=" << sess.n_batch
              << " n_ubatch=" << sess.n_ubatch << " n_outputs_max=" << requested.n_outputs_max
              << " threads=" << sess.n_threads << "/" << sess.n_threads_batch << "\n"
              << "  prompt_tokens (" << prompt_tokens.size() << "):";
    for (const llama_token tok : prompt_tokens) {
        std::cout << " " << tok;
    }
    std::cout << "\n  answer_tokens (" << answer_tokens.size() << ", stop_reason="
              << stop_reason << ", stopped_on_eog=" << (stopped_on_eog ? "true" : "false") << "):";
    for (const llama_token tok : answer_tokens) {
        std::cout << " " << tok;
    }
    std::cout << "\n  generated_text: " << generated_text << "\n"
              << "  wrote " << tokens_path.string() << "\n"
              << "  wrote " << generated_path.string() << "\n";
    std::cout.flush();
    return 0;
}

// ---------------------------------------------------------------------------
// eval
// ---------------------------------------------------------------------------

static void write_swiklog1(const fs::path & path,
                           const std::vector<llama_token> & tokens,
                           int n_vocab,
                           const std::vector<float> & logits) {
    if (tokens.size() > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("too many tokens for SWIKLOG1");
    }
    const size_t n_tokens = tokens.size();
    if (n_vocab <= 0) {
        throw std::runtime_error("invalid n_vocab");
    }
    if (logits.size() != n_tokens * static_cast<size_t>(n_vocab)) {
        throw std::runtime_error("internal logits size mismatch");
    }
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open for writing: " + path.string());
    }
    const uint32_t version = kLogVersion;
    const uint32_t n_tokens_u32 = static_cast<uint32_t>(n_tokens);
    const uint32_t n_vocab_u32 = static_cast<uint32_t>(n_vocab);
    out.write(kLogMagic, 8);
    out.write(reinterpret_cast<const char *>(&version), sizeof(version));
    out.write(reinterpret_cast<const char *>(&n_tokens_u32), sizeof(n_tokens_u32));
    out.write(reinterpret_cast<const char *>(&n_vocab_u32), sizeof(n_vocab_u32));
    for (const llama_token tok : tokens) {
        const int32_t t = static_cast<int32_t>(tok);
        out.write(reinterpret_cast<const char *>(&t), sizeof(t));
    }
    out.write(reinterpret_cast<const char *>(logits.data()),
              static_cast<std::streamsize>(logits.size() * sizeof(float)));
    out.close();
    if (!out) {
        throw std::runtime_error("write failed: " + path.string());
    }
}

static int run_eval(int argc, char ** argv) {
    std::map<std::string, std::string> opts;
    std::set<std::string> flags;
    parse_options(argc, argv, 2,
                  {"--model", "--tokens-file", "--batch-size", "--logits-out"},
                  {}, opts, flags);

    const std::string model_path = require_opt(opts, "--model");
    const std::string tokens_file = require_opt(opts, "--tokens-file");
    const std::string batch_arg = require_opt(opts, "--batch-size");
    const std::string logits_out = require_opt(opts, "--logits-out");

    TokensFile tf = read_tokens_file(tokens_file);
    const size_t n_tokens = tf.all_tokens.size();

    size_t requested_batch = 0;
    if (batch_arg == "all") {
        requested_batch = n_tokens;
    } else {
        const int b = parse_int(batch_arg, "--batch-size");
        if (b <= 0) {
            throw std::runtime_error("--batch-size must be positive or 'all'");
        }
        requested_batch = static_cast<size_t>(b);
    }
    if (requested_batch == 0) {
        throw std::runtime_error("no tokens to evaluate");
    }

    BackendGuard backend;
    Session sess(model_path, tf.cfg, nullptr, nullptr);
    validate_context_matches(tf, sess);
    validate_tokens_against_model(tf, sess);

    if (requested_batch > static_cast<size_t>(sess.n_batch)) {
        throw std::runtime_error("batch size exceeds recorded n_batch=" + std::to_string(sess.n_batch));
    }
    if (requested_batch > static_cast<size_t>(tf.cfg.n_outputs_max)) {
        throw std::runtime_error("batch size exceeds recorded n_outputs_max=" +
                                 std::to_string(tf.cfg.n_outputs_max));
    }

    auto batch = make_batch(sess.ctx.get());
    llama_context * ctx = sess.ctx.get();
    std::vector<float> all_logits(n_tokens * static_cast<size_t>(sess.n_vocab));

    size_t pos = 0;
    size_t n_chunks = 0;
    while (pos < n_tokens) {
        const size_t count = std::min(requested_batch, n_tokens - pos);
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < count; ++i) {
            const llama_pos p = static_cast<llama_pos>(pos + i);
            add_batch_token(batch.get(), tf.all_tokens[pos + i], p, true, "eval");
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            throw std::runtime_error("eval llama_process failed with code " + std::to_string(rc) +
                                     " at token position " + std::to_string(pos));
        }
        for (size_t i = 0; i < count; ++i) {
            const float * row = llama_get_logits_ith(ctx, static_cast<int32_t>(i));
            if (row == nullptr) {
                throw std::runtime_error("eval logits missing for batch index " + std::to_string(i));
            }
            std::memcpy(all_logits.data() + (pos + i) * static_cast<size_t>(sess.n_vocab),
                        row, static_cast<size_t>(sess.n_vocab) * sizeof(float));
        }
        pos += count;
        ++n_chunks;
    }

    write_swiklog1(logits_out, tf.all_tokens, sess.n_vocab, all_logits);

    const fs::path out_path(logits_out);
    const uint64_t expected_size = 20ull +
        static_cast<uint64_t>(n_tokens) * 4ull +
        static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(sess.n_vocab) * 4ull;
    std::cout << "eval: model=" << model_path << "\n"
              << "  tokens_file=" << tokens_file << " n_tokens=" << n_tokens
              << " n_vocab=" << sess.n_vocab << "\n"
              << "  batch_size=" << requested_batch << " chunks=" << n_chunks
              << " n_ctx=" << sess.n_ctx << " n_batch=" << sess.n_batch
              << " n_ubatch=" << sess.n_ubatch << " threads=" << sess.n_threads
              << "/" << sess.n_threads_batch << "\n"
              << "  wrote " << out_path.string() << " (" << expected_size << " bytes)\n";
    std::cout.flush();
    return 0;
}

// ---------------------------------------------------------------------------
// capture
// ---------------------------------------------------------------------------

enum class TensorKind {
    None,
    LOut,
    ResultNorm,
    TopK,
    Weights,
    Up,
    Down,
};

struct NameInfo {
    TensorKind kind = TensorKind::None;
    int layer = -1;
};

static NameInfo classify_tensor_name(const char * name) {
    if (name == nullptr) {
        return {};
    }
    if (std::strcmp(name, "result_norm") == 0) {
        return {TensorKind::ResultNorm, -1};
    }
    struct Prefix {
        const char * text;
        TensorKind kind;
    };
    static const Prefix prefixes[] = {
        {"l_out-", TensorKind::LOut},
        {"ffn_moe_topk-", TensorKind::TopK},
        {"ffn_moe_weights-", TensorKind::Weights},
        {"ffn_moe_up-", TensorKind::Up},
        {"ffn_moe_down-", TensorKind::Down},
    };
    for (const Prefix & p : prefixes) {
        const size_t n = std::strlen(p.text);
        if (std::strncmp(name, p.text, n) != 0) {
            continue;
        }
        const char * s = name + n;
        if (*s < '0' || *s > '9') {
            return {};
        }
        char * end = nullptr;
        errno = 0;
        const long v = std::strtol(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0' || v < 0 || v > INT_MAX) {
            return {};
        }
        return {p.kind, static_cast<int>(v)};
    }
    return {};
}

struct CapturedTensor {
    TensorKind kind = TensorKind::None;
    int layer = -1;
    std::string dtype;
    std::array<int64_t, 4> ne = {0, 0, 0, 0};
    std::vector<uint8_t> bytes;
};

struct CaptureState {
    std::atomic<bool> active{false};
    // Batch self-noise captures only need l_out; skip MoE tensors so the
    // batch dimension does not complicate the manifest.
    bool l_out_only = false;
    std::mutex mu;
    std::map<std::string, CapturedTensor> tensors;
    std::string error;
};

static bool capture_eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    CaptureState * cap = static_cast<CaptureState *>(user_data);
    if (!cap->active.load(std::memory_order_relaxed)) {
        return false;
    }
    const NameInfo info = classify_tensor_name(t ? t->name : nullptr);
    if (info.kind == TensorKind::None) {
        return false;
    }
    if (cap->l_out_only && info.kind != TensorKind::LOut) {
        return false;
    }
    if (ask) {
        return true;
    }

    std::lock_guard<std::mutex> lock(cap->mu);
    if (!cap->error.empty()) {
        return true;
    }
    const std::string name = t->name;
    const ggml_type expected_type = info.kind == TensorKind::TopK ? GGML_TYPE_I32 : GGML_TYPE_F32;
    if (t->type != expected_type) {
        cap->error = "unexpected type for " + name + ": " + ggml_type_name(t->type);
        return true;
    }
    if (!ggml_is_contiguous(t)) {
        cap->error = "non-contiguous tensor: " + name;
        return true;
    }
    const size_t nbytes = ggml_nbytes(t);
    const size_t nelements = static_cast<size_t>(ggml_nelements(t));
    if (nbytes != nelements * ggml_element_size(t)) {
        cap->error = "tensor byte count is not contiguous element size: " + name;
        return true;
    }
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    if (buf == nullptr) {
        cap->error = "tensor has no buffer: " + name;
        return true;
    }
    std::vector<uint8_t> bytes(nbytes);
    if (ggml_backend_buffer_is_host(buf)) {
        if (t->data == nullptr) {
            cap->error = "host tensor has null data: " + name;
            return true;
        }
        if (nbytes != 0) {
            std::memcpy(bytes.data(), t->data, nbytes);
        }
    } else {
        if (nbytes != 0) {
            ggml_backend_tensor_get(t, bytes.data(), 0, nbytes);
        }
    }

    CapturedTensor data;
    data.kind = info.kind;
    data.layer = info.layer;
    data.dtype = info.kind == TensorKind::TopK ? "i32" : "f32";
    for (int i = 0; i < 4; ++i) {
        data.ne[i] = t->ne[i];
    }
    data.bytes = std::move(bytes);

    auto it = cap->tensors.find(name);
    if (it != cap->tensors.end()) {
        if (it->second.dtype != data.dtype || it->second.ne != data.ne ||
            it->second.bytes != data.bytes) {
            cap->error = "tensor changed within the capture: " + name;
        }
        return true;
    }
    cap->tensors.emplace(name, std::move(data));
    return true;
}

static int run_capture(int argc, char ** argv) {
    std::map<std::string, std::string> opts;
    std::set<std::string> flags;
    parse_options(argc, argv, 2,
                  {"--model", "--tokens-file", "--position", "--capture-dir"},
                  {}, opts, flags);

    const std::string model_path = require_opt(opts, "--model");
    const std::string tokens_file = require_opt(opts, "--tokens-file");
    const int position = parse_int(require_opt(opts, "--position"), "--position");
    const std::string capture_dir = require_opt(opts, "--capture-dir");
    if (position < 0) {
        throw std::runtime_error("--position must be >= 0");
    }

    TokensFile tf = read_tokens_file(tokens_file);
    if (static_cast<size_t>(position) >= tf.all_tokens.size()) {
        throw std::runtime_error("--position " + std::to_string(position) +
                                 " is out of range for n_tokens=" + std::to_string(tf.all_tokens.size()));
    }

    CaptureState cap;
    BackendGuard backend;
    Session sess(model_path, tf.cfg, capture_eval_cb, &cap);
    validate_context_matches(tf, sess);
    validate_tokens_against_model(tf, sess);

    const fs::path dir(capture_dir);
    fs::create_directories(dir);
    const fs::path manifest_path = dir / "manifest.tsv";
    std::error_code ec;
    fs::remove(manifest_path, ec);

    auto batch = make_batch(sess.ctx.get());
    llama_context * ctx = sess.ctx.get();

    // Evaluate tokens 0..=position one at a time. The callback only captures
    // during the final decode; all other decodes have it inactive.
    for (int i = 0; i <= position; ++i) {
        llama_batch_ext_clear(batch.get());
        const llama_pos p = static_cast<llama_pos>(i);
        add_batch_token(batch.get(), tf.all_tokens[static_cast<size_t>(i)], p, true, "capture");
        cap.active.store(i == position, std::memory_order_relaxed);
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        cap.active.store(false, std::memory_order_relaxed);
        if (rc != 0) {
            throw std::runtime_error("capture llama_process failed with code " + std::to_string(rc) +
                                     " at position " + std::to_string(i));
        }
    }

    {
        std::lock_guard<std::mutex> lock(cap.mu);
        if (!cap.error.empty()) {
            throw std::runtime_error("capture callback error: " + cap.error);
        }
    }

    // Classify and validate the captured set.
    std::set<int> l_layers;
    std::set<int> topk_layers;
    std::set<int> weights_layers;
    std::set<int> up_layers;
    std::set<int> down_layers;
    bool have_result_norm = false;
    for (const auto & [name, t] : cap.tensors) {
        if (t.ne[2] != 1 || t.ne[3] != 1) {
            throw std::runtime_error("captured tensor has unexpected batch dimensions: " + name);
        }
        switch (t.kind) {
            case TensorKind::LOut: l_layers.insert(t.layer); break;
            case TensorKind::ResultNorm: have_result_norm = true; break;
            case TensorKind::TopK: topk_layers.insert(t.layer); break;
            case TensorKind::Weights: weights_layers.insert(t.layer); break;
            case TensorKind::Up: up_layers.insert(t.layer); break;
            case TensorKind::Down: down_layers.insert(t.layer); break;
            default: break;
        }
    }

    std::string missing;
    for (int il = 0; il < sess.n_layer; ++il) {
        if (l_layers.count(il) == 0) {
            missing += " l_out-" + std::to_string(il);
        }
    }
    if (!have_result_norm) {
        missing += " result_norm";
    }
    if (missing.empty()) {
        if (l_layers.size() != static_cast<size_t>(sess.n_layer)) {
            throw std::runtime_error("unexpected l_out layer set");
        }
    } else {
        throw std::runtime_error("missing capture tensors:" + missing);
    }
    if (topk_layers.empty()) {
        throw std::runtime_error("no ffn_moe_topk tensors were captured");
    }
    if (weights_layers != topk_layers || up_layers != topk_layers || down_layers != topk_layers) {
        throw std::runtime_error("MoE tensor layer sets do not match");
    }

    // Deterministic manifest order: l_out-0..n_layer-1, result_norm, then
    // for each MoE layer topk, weights, up, down.
    std::vector<std::pair<std::string, TensorKind>> ordered;
    ordered.reserve(static_cast<size_t>(sess.n_layer) + 1 + topk_layers.size() * 4);
    for (int il = 0; il < sess.n_layer; ++il) {
        ordered.emplace_back("l_out-" + std::to_string(il), TensorKind::LOut);
    }
    ordered.emplace_back("result_norm", TensorKind::ResultNorm);
    for (const int il : topk_layers) {
        ordered.emplace_back("ffn_moe_topk-" + std::to_string(il), TensorKind::TopK);
        ordered.emplace_back("ffn_moe_weights-" + std::to_string(il), TensorKind::Weights);
        ordered.emplace_back("ffn_moe_up-" + std::to_string(il), TensorKind::Up);
        ordered.emplace_back("ffn_moe_down-" + std::to_string(il), TensorKind::Down);
    }
    if (ordered.size() != cap.tensors.size()) {
        throw std::runtime_error("captured tensor count does not match expected name set");
    }

    std::string manifest;
    uint64_t total_bytes = 0;
    for (const auto & [name, kind] : ordered) {
        const auto it = cap.tensors.find(name);
        if (it == cap.tensors.end()) {
            throw std::runtime_error("missing tensor in capture: " + name);
        }
        const CapturedTensor & t = it->second;
        if (t.kind != kind) {
            throw std::runtime_error("internal tensor kind mismatch: " + name);
        }
        const std::string filename = name + ".bin";
        write_binary_file(dir / filename, t.bytes.data(), t.bytes.size());
        total_bytes += t.bytes.size();

        manifest += name;
        manifest += '\t';
        manifest += t.dtype;
        manifest += '\t';
        for (int i = 0; i < 4; ++i) {
            if (i != 0) {
                manifest += ',';
            }
            manifest += std::to_string(t.ne[i]);
        }
        manifest += '\t';
        manifest += filename;
        manifest += '\n';
    }
    write_text_file(manifest_path, manifest);

    std::cout << "capture: model=" << model_path << "\n"
              << "  tokens_file=" << tokens_file << " position=" << position
              << " evaluated_tokens=" << (position + 1) << "\n"
              << "  n_ctx=" << sess.n_ctx << " n_batch=" << sess.n_batch
              << " n_ubatch=" << sess.n_ubatch << " threads=" << sess.n_threads
              << "/" << sess.n_threads_batch << "\n"
              << "  tensors=" << ordered.size() << " (l_out=" << l_layers.size()
              << ", result_norm=1, moe_layers=" << topk_layers.size() << ")\n"
              << "  raw_bytes=" << total_bytes << "\n"
              << "  wrote " << manifest_path.string() << "\n";
    std::cout.flush();
    return 0;
}

// Capture only l_out-* for the target token while evaluating a prefix in
// chunks of --batch-size.  This is the llama.cpp self-noise reference for the
// per-layer comparison: the same token sequence and model as `capture`, but
// the prompt/prefix is processed in a batch instead of one token at a time.
static int run_capture_batch(int argc, char ** argv) {
    std::map<std::string, std::string> opts;
    std::set<std::string> flags;
    parse_options(argc, argv, 2,
                  {"--model", "--tokens-file", "--position", "--capture-dir", "--batch-size"},
                  {}, opts, flags);

    const std::string model_path = require_opt(opts, "--model");
    const std::string tokens_file = require_opt(opts, "--tokens-file");
    const int position = parse_int(require_opt(opts, "--position"), "--position");
    const std::string capture_dir = require_opt(opts, "--capture-dir");
    const uint32_t batch_size = opts.count("--batch-size")
        ? parse_u32(opts.at("--batch-size"), "--batch-size")
        : 32u;
    if (position < 0) {
        throw std::runtime_error("--position must be >= 0");
    }

    TokensFile tf = read_tokens_file(tokens_file);
    if (static_cast<size_t>(position) >= tf.all_tokens.size()) {
        throw std::runtime_error("--position " + std::to_string(position) +
                                 " is out of range for n_tokens=" + std::to_string(tf.all_tokens.size()));
    }

    CaptureState cap;
    cap.l_out_only = true;
    BackendGuard backend;
    Session sess(model_path, tf.cfg, capture_eval_cb, &cap);
    validate_context_matches(tf, sess);
    validate_tokens_against_model(tf, sess);
    if (batch_size > static_cast<uint32_t>(sess.n_batch)) {
        throw std::runtime_error("--batch-size " + std::to_string(batch_size) +
                                 " exceeds n_batch=" + std::to_string(sess.n_batch));
    }

    const fs::path dir(capture_dir);
    fs::create_directories(dir);
    const fs::path manifest_path = dir / "manifest.tsv";
    std::error_code ec;
    fs::remove(manifest_path, ec);

    auto batch = make_batch(sess.ctx.get());
    llama_context * ctx = sess.ctx.get();
    const size_t target = static_cast<size_t>(position);
    size_t chunk_start = 0;
    size_t chunk_size = 0;
    for (size_t start = 0; start <= target; start += batch_size) {
        const size_t end = std::min<size_t>(target + 1, start + batch_size);
        llama_batch_ext_clear(batch.get());
        for (size_t i = start; i < end; ++i) {
            const llama_pos p = static_cast<llama_pos>(i);
            add_batch_token(batch.get(), tf.all_tokens[i], p, true, "capture-batch");
        }
        const bool contains = target >= start && target < end;
        cap.active.store(contains, std::memory_order_relaxed);
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        cap.active.store(false, std::memory_order_relaxed);
        if (rc != 0) {
            throw std::runtime_error("capture-batch llama_process failed with code " + std::to_string(rc) +
                                     " at chunk start " + std::to_string(start));
        }
        if (contains) {
            chunk_start = start;
            chunk_size = end - start;
            break;
        }
    }

    {
        std::lock_guard<std::mutex> lock(cap.mu);
        if (!cap.error.empty()) {
            throw std::runtime_error("capture-batch callback error: " + cap.error);
        }
    }

    std::set<int> l_layers;
    for (const auto & [name, t] : cap.tensors) {
        if (t.kind == TensorKind::LOut) {
            l_layers.insert(t.layer);
        } else {
            throw std::runtime_error("unexpected captured tensor in batch capture: " + name);
        }
    }
    std::string missing;
    for (int il = 0; il < sess.n_layer; ++il) {
        if (l_layers.count(il) == 0) {
            missing += " l_out-" + std::to_string(il);
        }
    }
    if (!missing.empty() || l_layers.size() != static_cast<size_t>(sess.n_layer)) {
        throw std::runtime_error("missing capture tensors:" + missing);
    }

    std::string manifest;
    uint64_t total_bytes = 0;
    for (int il = 0; il < sess.n_layer; ++il) {
        const std::string name = "l_out-" + std::to_string(il);
        const auto it = cap.tensors.find(name);
        if (it == cap.tensors.end()) {
            throw std::runtime_error("missing tensor in batch capture: " + name);
        }
        const CapturedTensor & t = it->second;
        const std::string filename = name + ".bin";
        write_binary_file(dir / filename, t.bytes.data(), t.bytes.size());
        total_bytes += t.bytes.size();
        manifest += name;
        manifest += '\t';
        manifest += t.dtype;
        manifest += '\t';
        for (int i = 0; i < 4; ++i) {
            if (i != 0) {
                manifest += ',';
            }
            manifest += std::to_string(t.ne[i]);
        }
        manifest += '\t';
        manifest += filename;
        manifest += '\n';
    }
    write_text_file(manifest_path, manifest);
    const size_t target_index = target - chunk_start;
    std::string meta;
    meta += "target_position\t" + std::to_string(position) + "\n";
    meta += "target_index\t" + std::to_string(target_index) + "\n";
    meta += "chunk_start\t" + std::to_string(chunk_start) + "\n";
    meta += "chunk_size\t" + std::to_string(chunk_size) + "\n";
    meta += "batch_size\t" + std::to_string(batch_size) + "\n";
    write_text_file(dir / "batch_meta.txt", meta);

    std::cout << "capture-batch: model=" << model_path << "\n"
              << "  tokens_file=" << tokens_file << " position=" << position
              << " batch_size=" << batch_size << " chunk_start=" << chunk_start
              << " chunk_size=" << chunk_size << " target_index=" << target_index << "\n"
              << "  tensors=" << l_layers.size() << " raw_bytes=" << total_bytes << "\n"
              << "  wrote " << manifest_path.string() << "\n";
    std::cout.flush();
    return 0;
}

// ---------------------------------------------------------------------------
// expert-one: run one expert's full up/down with ggml CPU on one latent input
// ---------------------------------------------------------------------------

static std::vector<float> read_f32_file(const fs::path & path, size_t expected) {
    const auto bytes = fs::file_size(path);
    if (bytes != expected * sizeof(float)) {
        throw std::runtime_error("f32 file size mismatch: " + path.string() +
                                 " expected " + std::to_string(expected * sizeof(float)) +
                                 " got " + std::to_string(bytes));
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open f32 file: " + path.string());
    }
    std::vector<float> out(expected);
    in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(bytes));
    if (!in) {
        throw std::runtime_error("read failed: " + path.string());
    }
    return out;
}

static std::vector<uint8_t> read_expert_slice(const std::string & model_path,
                                              struct gguf_context * gctx,
                                              const std::string & name,
                                              int64_t layer, int64_t expert,
                                              int64_t & ne0, int64_t & ne1,
                                              ggml_type & dtype, int64_t & n_expert) {
    const std::string tensor_name = "blk." + std::to_string(layer) + "." + name;
    const int64_t tid = gguf_find_tensor(gctx, tensor_name.c_str());
    if (tid < 0) {
        throw std::runtime_error("missing tensor: " + tensor_name);
    }
    const int64_t * ne = gguf_get_tensor_ne(gctx, tid);
    ne0 = ne[0];
    ne1 = ne[1];
    n_expert = ne[2];
    if (ne[3] != 1 || n_expert <= 0 || expert < 0 || expert >= n_expert) {
        throw std::runtime_error("bad expert tensor dims/selection: " + tensor_name +
                                 " expert=" + std::to_string(expert) +
                                 " n_expert=" + std::to_string(n_expert));
    }
    dtype = gguf_get_tensor_type(gctx, tid);
    const size_t tensor_size = gguf_get_tensor_size(gctx, tid);
    if (tensor_size % static_cast<size_t>(n_expert) != 0) {
        throw std::runtime_error("tensor size is not divisible by n_expert: " + tensor_name);
    }
    const size_t per_expert = tensor_size / static_cast<size_t>(n_expert);
    const size_t offset = gguf_get_data_offset(gctx) +
                          gguf_get_tensor_offset(gctx, tid) +
                          static_cast<size_t>(expert) * per_expert;
    std::ifstream in(model_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open model: " + model_path);
    }
    in.seekg(static_cast<std::streamoff>(offset));
    std::vector<uint8_t> bytes(per_expert);
    in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(per_expert));
    if (!in) {
        throw std::runtime_error("cannot read expert slice: " + tensor_name);
    }
    return bytes;
}

static std::vector<float> ggml_single_expert_mm(const std::string & what,
                                                ggml_type dtype,
                                                int64_t ne0, int64_t ne1,
                                                const std::vector<uint8_t> & weight,
                                                const std::vector<float> & x,
                                                int n_threads) {
    if (static_cast<int64_t>(x.size()) != ne0) {
        throw std::runtime_error(what + ": input length does not match ne0");
    }
    const size_t mem_size = 64ull << 20;
    struct ggml_init_params ip{};
    ip.mem_size = mem_size;
    ip.mem_buffer = nullptr;
    ip.no_alloc = false;
    struct ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for " + what);
    }
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, dtype, ne0, ne1);
    if (w == nullptr) {
        ggml_free(ctx);
        throw std::runtime_error("ggml_new_tensor_2d failed for " + what);
    }
    if (ggml_nbytes(w) != weight.size()) {
        ggml_free(ctx);
        throw std::runtime_error(what + ": ggml weight bytes mismatch");
    }
    std::memcpy(w->data, weight.data(), weight.size());
    struct ggml_tensor * xt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    std::memcpy(xt->data, x.data(), x.size() * sizeof(float));
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, xt);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    const enum ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(what + ": ggml graph compute failed");
    }
    std::vector<float> out(static_cast<size_t>(ne1));
    std::memcpy(out.data(), y->data, out.size() * sizeof(float));
    ggml_free(ctx);
    return out;
}

static int run_expert_one(int argc, char ** argv) {
    const std::set<std::string> value_opts = {"--model", "--layer", "--expert", "--latent", "--up-out", "--down-out", "--threads"};
    const std::set<std::string> flag_opts = {};
    std::map<std::string, std::string> opts;
    std::set<std::string> flags;
    parse_options(argc, argv, 2, value_opts, flag_opts, opts, flags);
    const std::string model_path = require_opt(opts, "--model");
    const int64_t layer = parse_int(require_opt(opts, "--layer"), "--layer");
    const int64_t expert = parse_int(require_opt(opts, "--expert"), "--expert");
    const std::string latent_path = require_opt(opts, "--latent");
    const std::string up_path = require_opt(opts, "--up-out");
    const std::string down_path = require_opt(opts, "--down-out");
    const int n_threads = opts.count("--threads") ? parse_int(require_opt(opts, "--threads"), "--threads") : default_threads();

    struct gguf_init_params gp{};
    gp.no_alloc = true;
    gp.ctx = nullptr;
    struct gguf_context * gctx = gguf_init_from_file(model_path.c_str(), gp);
    if (gctx == nullptr) {
        throw std::runtime_error("cannot read GGUF metadata: " + model_path);
    }
    try {
        int64_t up_d = 0, up_f = 0, up_n = 0;
        ggml_type up_type;
        const auto up_bytes = read_expert_slice(model_path, gctx, "ffn_up_exps.weight",
                                                layer, expert, up_d, up_f, up_type, up_n);
        int64_t down_d = 0, down_f = 0, down_n = 0;
        ggml_type down_type;
        const auto down_bytes = read_expert_slice(model_path, gctx, "ffn_down_exps.weight",
                                                  layer, expert, down_d, down_f, down_type, down_n);
        if (down_d != up_f || down_f != up_d || down_n != up_n) {
            throw std::runtime_error("up/down expert dims do not match");
        }
        const auto latent = read_f32_file(fs::path(latent_path), static_cast<size_t>(up_d));
        auto up = ggml_single_expert_mm("expert up", up_type, up_d, up_f, up_bytes, latent, n_threads);
        std::vector<float> act(up.size());
        for (size_t i = 0; i < up.size(); i++) {
            const float y = 16.0f * std::tanh(up[i] / 16.0f);
            const float r = y > 0.0f ? y : 0.0f;
            act[i] = r * r;
        }
        auto down = ggml_single_expert_mm("expert down", down_type, down_d, down_f, down_bytes, act, n_threads);
        write_binary_file(fs::path(up_path), up.data(), up.size() * sizeof(float));
        write_binary_file(fs::path(down_path), down.data(), down.size() * sizeof(float));
        std::cout << "[expert-one] layer=" << layer << " expert=" << expert
                  << " up=" << ggml_type_name(up_type) << "[" << up_d << "," << up_f << "," << up_n << "]"
                  << " down=" << ggml_type_name(down_type) << "[" << down_d << "," << down_f << "," << down_n << "]"
                  << " latent_f32=" << latent.size() << " up_f32=" << up.size()
                  << " down_f32=" << down.size() << " threads=" << n_threads << "\n";
        std::cout.flush();
    } catch (...) {
        gguf_free(gctx);
        throw;
    }
    gguf_free(gctx);
    return 0;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    try {
        require_little_endian();
        if (argc < 2 || std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
            print_usage(argc < 2 ? stderr : stdout);
            return argc < 2 ? 1 : 0;
        }
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
                print_usage(stdout);
                return 0;
            }
        }
        const std::string mode = argv[1];
        if (mode == "generate") {
            return run_generate(argc, argv);
        }
        if (mode == "eval") {
            return run_eval(argc, argv);
        }
        if (mode == "capture") {
            return run_capture(argc, argv);
        }
        if (mode == "capture-batch") {
            return run_capture_batch(argc, argv);
        }
        if (mode == "expert-one") {
            return run_expert_one(argc, argv);
        }
        std::fprintf(stderr, "nano_ref: unknown mode: %s\n\n", mode.c_str());
        print_usage(stderr);
        return 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "nano_ref: error: %s\n", e.what());
        return 1;
    }
}
