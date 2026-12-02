#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cstdio>

int main() {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, false}));
    GGML_ASSERT(ctx);

    auto * f16  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16,  2, 1, 1);
    auto * bf16 = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_BF16, 2, 1, 1);
    const std::array<float, 2> f16_values  = { 1, 2};
    const std::array<float, 2> bf16_values = {-1, 4};
    ggml_fp32_to_fp16_row(f16_values.data(), static_cast<ggml_fp16_t *>(f16->data), f16_values.size());
    ggml_fp32_to_bf16_row(bf16_values.data(), static_cast<ggml_bf16_t *>(bf16->data), bf16_values.size());
    ggml_tensor * experts[] = {f16, bf16};

    auto * input   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 2, 1, 3);
    auto * ids     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 3);
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2, 3);
    const std::array<float,   6> input_values = {1, 2, -2, 3, 4, -1};
    const std::array<int32_t, 6> expert_ids   = {0, 1, 1, 0, 0, 1};
    const std::array<float,   6> mixing       = {0.25f, 0.75f, 0.5f, 0.5f, 0.75f, 0.25f};
    std::copy(input_values.begin(), input_values.end(), static_cast<float *>(input->data));
    std::copy(expert_ids.begin(), expert_ids.end(), static_cast<int32_t *>(ids->data));
    std::copy(mixing.begin(), mixing.end(), static_cast<float *>(weights->data));

    auto * out = ggml_mul_mat_id_multi(ctx.get(), experts, 2, input, ids, weights, nullptr, false);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    if (ggml_graph_compute_with_ctx(ctx.get(), graph, 2) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "Mixed-expert CPU graph failed\n");
        return 1;
    }

    // Dot products in routing order are (5, 7), (14, 4), and (2, -8).
    const std::array<float, 3> expected = {6.5f, 9.0f, -0.5f};
    GGML_ASSERT(ggml_nelements(out) == static_cast<int64_t>(expected.size()));
    const auto * actual = static_cast<const float *>(out->data);
    for (size_t token = 0; token < expected.size(); ++token) {
        if (actual[token] != expected[token]) {
            std::fprintf(stderr, "Token %zu: expected %g, got %g\n", token, expected[token], actual[token]);
            return 1;
        }
    }
    std::printf("Mixed-expert CPU results: %g, %g, %g\n", actual[0], actual[1], actual[2]);
    return 0;
}
