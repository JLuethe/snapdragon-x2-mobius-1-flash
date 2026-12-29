#pragma once
#include <cmath>

// The shared slot contains the graph inputs in order. GGML consumes them
// synchronously before the device output replaces them.
static bool attention_graph(ggml_backend_t dev, ggml_backend_buffer_t buf, float *slot, int op, int n,
                            int keys) {
    if (!slot || n < 1 || n > 512)
        return false;
    if (op == -6 && keys != n)
        return false;
    if (op == -1 && (keys < n || keys > 4096))
        return false;
    if (op == -2 && n > 448)
        return false;
    auto ctx = ggml_init({2u << 20, nullptr, true});
    auto arena = ggml_tallocr_new(buf);
    size_t offset = 0;
    auto input = [&](int d, int a, int b, ggml_type type = GGML_TYPE_F32) {
        auto t = ggml_new_tensor_4d(ctx, type, d, a, b, 1);
        size_t bytes = ggml_nbytes(t);
        if (offset + bytes > (24u << 20) || ggml_tallocr_alloc(&arena, t) != GGML_STATUS_SUCCESS)
            std::exit(24);
        ggml_backend_tensor_set(t, (char *)slot + offset, 0, bytes);
        offset += bytes;
        return t;
    };
    ggml_tensor *y;
    if (op == -1 || op == -6) {
        auto q = input(256, n, 16);
        auto k = input(256, keys, 4, GGML_TYPE_F16);
        auto v = input(256, keys, 4, GGML_TYPE_F16);
        auto mask = op == -6 ? input(keys, n, 1, GGML_TYPE_F16) : nullptr;
        y = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / 16, 0, 0);
        ggml_set_name(y, mask ? "mobius.masked" : "mobius.document");
    } else {
        auto q = input(128, 32, n);
        auto k = input(128, 32, n);
        auto v = input(128, 32, n);
        auto g = input(1, 32, n);
        auto beta = input(1, 32, n);
        auto state = input(128, 128, 32);
        y = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
        ggml_set_name(y, "mobius.delta");
    }
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    if (ggml_nbytes(y) > (24u << 20) || ggml_tallocr_alloc(&arena, y) != GGML_STATUS_SUCCESS ||
        !ggml_backend_supports_op(dev, y) || ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "Device rejected %s length=%d keys=%d\n", y->name, n, keys);
        return false;
    }
    ggml_backend_tensor_get(y, slot, 0, ggml_nbytes(y));
    for (int64_t i = 0; i < ggml_nelements(y); ++i)
        if (!std::isfinite(slot[i]))
            return false;
    ggml_free(ctx);
    return true;
}

// The three projections have the same input. Submit one graph and read each
// output into its own region of the shared slot after the graph completes.
static bool qkv_graph(ggml_backend_t dev, ggml_backend_buffer_t buf, float *slot, int n,
                      ggml_tensor **weights) {
    if (!slot || n < 1 || n > 512)
        return false;
    auto ctx = ggml_init({2u << 20, nullptr, true});
    auto arena = ggml_tallocr_new(buf);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, n);
    if (ggml_tallocr_alloc(&arena, x) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_set(x, slot, 0, ggml_nbytes(x));
    auto graph = ggml_new_graph(ctx);
    ggml_tensor *out[3];
    for (int i = 0; i < 3; ++i) {
        if (weights[i]->ne[0] != 4096 || weights[i]->ne[1] != (i ? 1024 : 8192))
            return false;
        out[i] = ggml_mul_mat(ctx, weights[i], x);
        if (ggml_tallocr_alloc(&arena, out[i]) != GGML_STATUS_SUCCESS ||
            !ggml_backend_supports_op(dev, out[i]))
            return false;
        ggml_build_forward_expand(graph, out[i]);
    }
    if (ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS)
        return false;
    for (auto t : out) {
        ggml_backend_tensor_get(t, slot, 0, ggml_nbytes(t));
        for (int i = 0, size = ggml_nelements(t); i < size; ++i)
            if (!std::isfinite(slot[i]))
                return false;
        slot += ggml_nelements(t);
    }
    ggml_free(ctx);
    return true;
}
