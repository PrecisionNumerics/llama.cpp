#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>

static constexpr int64_t n_embd   = 8;
static constexpr int64_t n_expert = 2;
static constexpr int64_t n_layer  = 3;

struct temp_dir {
    std::filesystem::path path;

    temp_dir() {
        const auto parent = std::filesystem::temp_directory_path();
        std::random_device random;
        do {
            path = parent / ("test-flint-lora-" + std::to_string(random()));
        } while (!std::filesystem::create_directory(path));
    }

    ~temp_dir() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

static std::string path_to_utf8(const std::filesystem::path & path) {
    const auto utf8 = path.u8string();
    return std::string(utf8.begin(), utf8.end());
}

static void * add_tensor(gguf_context * gguf, ggml_context * ctx, const std::string & name,
        ggml_type type, int64_t n_in, int64_t n_out, int64_t n_slices) {
    auto * tensor = ggml_new_tensor_3d(ctx, type, n_in, n_out, n_slices);
    ggml_set_name(tensor, name.c_str());
    std::memset(tensor->data, 0, ggml_nbytes(tensor));
    gguf_add_tensor(gguf, tensor);
    return tensor->data;
}

static float * add_tensor(gguf_context * gguf, ggml_context * ctx, const std::string & name,
        int64_t n_in, int64_t n_out = 1, int64_t n_slices = 1) {
    return static_cast<float *>(add_tensor(gguf, ctx, name, GGML_TYPE_F32, n_in, n_out, n_slices));
}

static void write_model(const char * path, uint32_t n_expert_used) {
    gguf_context_ptr gguf(gguf_init_empty());
    ggml_context_ptr ctx(ggml_init({64 * 1024, nullptr, false}));
    const char * tokens[n_embd] = { "a", "b", "c", "d", "e", "f", "g", "h" };
    const uint32_t swa_pattern[n_layer] = { 0, 1, 0 };
    const uint32_t rope_pattern[n_layer] = { 1, 0, 1 };
    gguf_set_val_str(gguf.get(), "general.architecture", "flint");
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "test");
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tokens, n_embd);
    gguf_set_val_u32(gguf.get(), "flint.context_length", 32);
    gguf_set_val_u32(gguf.get(), "flint.vocab_size", n_embd);
    gguf_set_val_u32(gguf.get(), "flint.embedding_length", n_embd);
    gguf_set_val_u32(gguf.get(), "flint.block_count", n_layer);
    gguf_set_val_u32(gguf.get(), "flint.leading_dense_block_count", 0);
    gguf_set_val_u32(gguf.get(), "flint.attention.head_count", 1);
    gguf_set_val_u32(gguf.get(), "flint.attention.sliding_window", 8);
    gguf_set_arr_data(gguf.get(), "flint.attention.sliding_window_pattern", GGUF_TYPE_UINT32, swa_pattern, n_layer);
    gguf_set_arr_data(gguf.get(), "flint.attention.rope_pattern", GGUF_TYPE_UINT32, rope_pattern, n_layer);
    gguf_set_val_f32(gguf.get(), "flint.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gguf.get(), "flint.expert_count", n_expert);
    gguf_set_val_u32(gguf.get(), "flint.expert_used_count", n_expert_used);
    gguf_set_val_u32(gguf.get(), "flint.expert_shared_count", 1);
    gguf_set_val_u32(gguf.get(), "flint.expert_feed_forward_length", n_embd);
    gguf_set_val_u32(gguf.get(), "flint.expert_shared_feed_forward_length", n_embd);
    gguf_set_val_bool(gguf.get(), "flint.expert_weights_norm", true);
    gguf_set_val_u32(gguf.get(), "flint.expert_gating_func", 2); // sigmoid

    add_tensor(gguf.get(), ctx.get(), "token_embd.weight", n_embd, n_embd)[0] = 1.0f;
    std::fill_n(add_tensor(gguf.get(), ctx.get(), "output_norm.weight", n_embd), n_embd, 1.0f);
    auto * output = add_tensor(gguf.get(), ctx.get(), "output.weight", n_embd, n_embd);
    for (int64_t i = 0; i < n_embd; ++i) {
        output[i * (n_embd + 1)] = 1.0f;
    }

    for (int64_t il = 0; il < n_layer; ++il) {
        const std::string prefix = "blk." + std::to_string(il) + ".";
        auto add = [&](const char * name, int64_t n_in, int64_t n_out = 1, int64_t n_slices = 1) {
            return add_tensor(gguf.get(), ctx.get(), prefix + name, n_in, n_out, n_slices);
        };
        for (const char * name : { "attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "ffn_norm.weight" }) {
            std::fill_n(add(name, n_embd), n_embd, 1.0f);
        }
        add("attn_qkv.weight", n_embd, 3 * n_embd)[2 * n_embd * n_embd] = 1.0f;
        add("attn_output.weight", n_embd, n_embd);
        add("attn_sinks.weight", 1);
        add("ffn_gate_inp.weight", n_embd, n_expert)[0] = 0.125f;

        // The CPU grouped matmul needs a to_float conversion, which F32 lacks.
        auto add_packed = [&](const std::string & suffix, int64_t output_row) {
            auto * gate_up = static_cast<ggml_fp16_t *>(add_tensor(gguf.get(), ctx.get(),
                prefix + "ffn_gate_up_exps" + suffix, GGML_TYPE_F16, n_embd, 2 * n_embd, 1));
            auto * down = static_cast<ggml_fp16_t *>(add_tensor(gguf.get(), ctx.get(),
                prefix + "ffn_down_exps" + suffix, GGML_TYPE_F16, n_embd, n_embd, 1));
            const auto one = ggml_fp32_to_fp16(1.0f);
            gate_up[0] = gate_up[n_embd * n_embd] = one;
            down[output_row * n_embd] = one;
        };
        // Test ungrouped experts, grouped experts with ordinary shared weights, and grouped experts with fused shared weights.
        if (il == 0) {
            auto * gate = add("ffn_gate_exps.weight", n_embd, n_embd, n_expert);
            auto * up   = add("ffn_up_exps.weight",   n_embd, n_embd, n_expert);
            auto * down = add("ffn_down_exps.weight", n_embd, n_embd, n_expert);
            for (int64_t ie = 0; ie < n_expert; ++ie) {
                const int64_t offset = ie * n_embd * n_embd;
                gate[offset] = up[offset] = down[offset + (ie + 1) * n_embd] = 1.0f;
            }
        } else {
            add_packed(".g0.weight", 1);
            add_packed(".g1.weight", 2);
        }
        if (il == 2) {
            add_packed(".shared.weight", 3);
        } else {
            add("ffn_gate_shexp.weight", n_embd, n_embd)[0] = 1.0f;
            add("ffn_up_shexp.weight",   n_embd, n_embd)[0] = 1.0f;
            add("ffn_down_shexp.weight", n_embd, n_embd)[3 * n_embd] = 1.0f;
        }
    }
    GGML_ASSERT(gguf_write_to_file(gguf.get(), path, false));
}

static void write_adapter(const char * path, const std::string & name, int64_t n_out, int64_t n_slices) {
    gguf_context_ptr gguf(gguf_init_empty());
    ggml_context_ptr ctx(ggml_init({4 * 1024, nullptr, false}));
    gguf_set_val_str(gguf.get(), "general.architecture", "flint");
    gguf_set_val_str(gguf.get(), "general.type", "adapter");
    gguf_set_val_str(gguf.get(), "adapter.type", "lora");
    auto * a = add_tensor(gguf.get(), ctx.get(), name + ".lora_a", n_embd, 1, n_slices);
    auto * b = add_tensor(gguf.get(), ctx.get(), name + ".lora_b", 1, n_out, n_slices);
    for (int64_t i = 0; i < n_slices; ++i) {
        a[i * n_embd] = b[i * n_out + 1] = 1.0f;
    }
    GGML_ASSERT(gguf_write_to_file(gguf.get(), path, false));
}

static float decode_logit(llama_context * ctx) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_token token = 0;
    GGML_ASSERT(llama_decode(ctx, llama_batch_get_one(&token, 1)) == 0);
    const float * logits = llama_get_logits_ith(ctx, 0);
    GGML_ASSERT(logits);
    return logits[1];
}

int main() {
    const temp_dir dir;
    const auto model_path = path_to_utf8(dir.path / "model.gguf");
    const auto adapter_path = path_to_utf8(dir.path / "adapter.gguf");
    llama_backend_init();

    std::string error;
    llama_log_set([](ggml_log_level level, const char * text, void * data) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            static_cast<std::string *>(data)->append(text);
        }
    }, &error);

    for (uint32_t n_expert_used : { 1, 2 }) {
        write_model(model_path.c_str(), n_expert_used);
        auto mparams = llama_model_default_params();
        ggml_backend_dev_t devices[] = {nullptr};
        mparams.devices = devices;
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
        llama_model_ptr model(llama_model_load_from_file(model_path.c_str(), mparams));
        if (!model) {
            fprintf(stderr, "failed to load Flint fixture: %s\n", error.c_str());
            return 1;
        }

        auto cparams = llama_context_default_params();
        cparams.n_threads = cparams.n_threads_batch = 1;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            fprintf(stderr, "failed to create Flint context: %s\n", error.c_str());
            return 1;
        }
        const float baseline = decode_logit(ctx.get());

        const struct {
            const char * name;
            int64_t n_out;
            int64_t n_slices;
            bool packed;
        } cases[] = {
            { "blk.1.ffn_gate_up_exps.g0.weight",     2 * n_embd, 1,        true  },
            { "blk.1.ffn_down_exps.g1.weight",        n_embd,     1,        true  },
            { "blk.2.ffn_gate_up_exps.shared.weight", 2 * n_embd, 1,        true  },
            { "blk.2.ffn_down_exps.shared.weight",    n_embd,     1,        true  },
            { "blk.2.ffn_gate_inp.weight",            n_expert,   1,        false },
            { "blk.2.attn_output.weight",            n_embd,     1,        false },
            { "blk.0.ffn_down_exps.weight",           n_embd,     n_expert, false },
            { "blk.1.ffn_down_shexp.weight",          n_embd,     1,        false },
        };
        for (const auto & test : cases) {
            write_adapter(adapter_path.c_str(), test.name, test.n_out, test.n_slices);
            error.clear();
            llama_adapter_lora_ptr adapter(llama_adapter_lora_init(model.get(), adapter_path.c_str()));
            if (test.packed) {
                if (adapter) {
                    fprintf(stderr, "unexpectedly loaded packed Flint expert adapter for %s\n", test.name);
                    return 1;
                }
                if (error.find(test.name) == std::string::npos || error.find("packed Flint expert") == std::string::npos) {
                    fprintf(stderr, "expected a packed expert rejection for %s: %s\n", test.name, error.c_str());
                    return 1;
                }
                continue;
            }

            if (!adapter) {
                fprintf(stderr, "failed to load adapter for %s: %s\n", test.name, error.c_str());
                return 1;
            }
            auto * adapter_ptr = adapter.get();
            float scale = 1.0f;
            GGML_ASSERT(llama_set_adapters_lora(ctx.get(), &adapter_ptr, 1, &scale) == 0);
            const float adapted = decode_logit(ctx.get());
            GGML_ASSERT(llama_set_adapters_lora(ctx.get(), nullptr, 0, nullptr) == 0);
            if (std::fabs(adapted - baseline) <= 1e-4f || !std::isfinite(adapted) || !std::isfinite(baseline)) {
                fprintf(stderr, "adapter for %s did not change logit 1: %g -> %g\n", test.name, baseline, adapted);
                return 1;
            }
        }
    }

    llama_log_set(nullptr, nullptr);
    llama_backend_free();
    return 0;
}
