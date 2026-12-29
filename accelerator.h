#pragma once

// Auxiliary tensors are separate from the immutable, tile-packed base model.
struct Extra {
    ggml_context *ctx = ggml_init({6u << 20, nullptr, true});
    std::vector<ggml_backend_buffer_t> buffers;
    std::vector<ggml_tensor *> tensors;
    ggml_tallocr arena{};
    size_t capacity = 0;

    ggml_tensor *put(ggml_backend_t dev, int d, int rows, const char *&data, size_t &remaining) {
        auto t = ggml_new_tensor_2d(ctx, rows == 1 ? GGML_TYPE_F32 : GGML_TYPE_F16, d, rows);
        auto buft = ggml_backend_get_default_buffer_type(dev);
        size_t bytes = ggml_nbytes(t);
        size_t need = ggml_backend_buft_get_alloc_size(buft, t) + ggml_backend_buft_get_alignment(buft);
        if (bytes > remaining || need > (128u << 20))
            std::exit(40);
        if (arena.offset + need > capacity) {
            capacity = 128u << 20;
            auto buf = ggml_backend_alloc_buffer(dev, capacity);
            if (!buf)
                std::exit(41);
            buffers.push_back(buf);
            arena = ggml_tallocr_new(buf);
        }
        if (ggml_tallocr_alloc(&arena, t) != GGML_STATUS_SUCCESS)
            std::exit(42);
        ggml_backend_tensor_set(t, data, 0, bytes);
        data += bytes;
        remaining -= bytes;
        tensors.push_back(t);
        return t;
    }
    void close() {
        for (auto b : buffers)
            ggml_backend_buffer_free(b);
        ggml_free(ctx);
    }
};

struct Graph {
    ggml_backend_t dev;
    ggml_context *ctx = ggml_init({8u << 20, nullptr, true});
    ggml_gallocr_t alloc;
    std::vector<ggml_tensor *> inputs;
    explicit Graph(ggml_backend_t d)
        : dev(d), alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(d))) {}
    ~Graph() {
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }
    ggml_tensor *input(int d, int n, int h = 1) {
        auto t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, n, h);
        ggml_set_input(t);
        inputs.push_back(t);
        return t;
    }
    bool compute(ggml_tensor *y, float *slot) {
        auto graph = ggml_new_graph_custom(ctx, 4096, false);
        ggml_set_output(y);
        ggml_build_forward_expand(graph, y);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto t = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(dev, t)) {
                fprintf(stderr, "Rejected %s %ld x %ld\n", ggml_op_desc(t), long(t->ne[0]), long(t->ne[1]));
                return false;
            }
        }
        if (!ggml_gallocr_alloc_graph(alloc, graph))
            return false;
        size_t offset = 0;
        for (auto t : inputs) {
            if (offset + ggml_nbytes(t) > (24u << 20))
                return false;
            ggml_backend_tensor_set(t, (char *)slot + offset, 0, ggml_nbytes(t));
            offset += ggml_nbytes(t);
        }
        if (ggml_nbytes(y) > (24u << 20) || y->type != GGML_TYPE_F32 ||
            ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS)
            return false;
        ggml_backend_tensor_get(y, slot, 0, ggml_nbytes(y));
        for (int i = 0, count = ggml_nelements(y); i < count; ++i)
            if (!std::isfinite(slot[i]))
                return false;
        return true;
    }
};

// One image or paired video moment. All 27 blocks stay on Vulkan.
static bool vision(ggml_backend_t dev, Extra &weights, float *slot, int n, const char *pack, size_t bytes) {
    if (!slot || !pack || n < 4 || n > 1024 || n % 4)
        return false;
    Graph graph(dev);
    auto c = graph.ctx;
    bool first = weights.tensors.empty();
    size_t index = 0;
    auto weight = [&](int width, int rows = 1) {
        if (index == weights.tensors.size())
            weights.put(dev, width, rows, pack, bytes);
        return weights.tensors[index++];
    };
    auto mm = [&](ggml_tensor *w, ggml_tensor *x) {
        auto t = ggml_mul_mat(c, w, x);
        if (!ggml_prec_set_acc(t, GGML_PREC_F32))
            std::exit(43);
        return t;
    };
    auto linear = [&](ggml_tensor *x, int rows) {
        auto y = mm(weight(x->ne[0], rows), x);
        return ggml_add(c, y, weight(rows));
    };
    auto norm = [&](ggml_tensor *x) {
        auto t = ggml_mul(c, ggml_norm(c, x, 1e-6f), weight(1152));
        return ggml_add(c, t, weight(1152));
    };
    auto patches = graph.input(1536, n);
    auto pos = graph.input(1152, n);
    auto cosine = graph.input(72, 1, n);
    auto sine = graph.input(72, 1, n);
    auto x = ggml_add(c, linear(patches, 1152), pos);
    for (int i = 0; i < 27; ++i) {
        auto qkv = linear(norm(x), 3456);
        auto heads = [&](int part) {
            auto t = ggml_view_3d(c, qkv, 72, 16, n, 72 * 4, 3456 * 4, part * 1152 * 4);
            if (part < 2) {
                auto a = ggml_view_3d(c, t, 36, 16, n, 72 * 4, 3456 * 4, 0);
                auto b = ggml_view_3d(c, t, 36, 16, n, 72 * 4, 3456 * 4, 36 * 4);
                auto swapped = ggml_concat(c, ggml_cont(c, b), ggml_cont(c, a), 0);
                t = ggml_add(c, ggml_mul(c, ggml_cont(c, t), cosine), ggml_mul(c, swapped, sine));
            }
            return ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3));
        };
        auto q = heads(0);
        auto k = heads(1);
        auto v = ggml_cont(c, ggml_transpose(c, heads(2)));
        auto probs = ggml_soft_max(c, ggml_scale(c, mm(k, q), 1.0f / std::sqrt(72.0f)));
        auto mix = ggml_cont_2d(c, ggml_permute(c, mm(v, probs), 0, 2, 1, 3), 1152, n);
        x = ggml_add(c, x, linear(mix, 1152));
        x = ggml_add(c, x, linear(ggml_gelu(c, linear(norm(x), 4304)), 1152));
    }
    x = ggml_reshape_2d(c, norm(x), 4608, n / 4);
    auto y = linear(ggml_gelu_erf(c, linear(x, 4608)), 4096);
    if (first && bytes)
        return false;
    return graph.compute(y, slot);
}

// Run base and rank-16 adapter together. Negative base IDs select an auxiliary
// gate matrix, positive and zero IDs reference the packed language weights.
static bool adapted(ggml_backend_t dev, ggml_backend_buffer_t buf, Extra &aux,
                    const std::vector<ggml_tensor *> &base, float *slot, const int *hdr) {
    int n = hdr[1], id = hdr[2], lo = hdr[3], hi = hdr[4];
    int total = int(aux.tensors.size());
    if (!slot || n < 1 || n > 512 || id < -total || id >= int(base.size()) || lo >= total || hi >= total)
        return false;
    auto w = id < 0 ? aux.tensors[-1 - id] : base[id];
    auto ctx = ggml_init({2u << 20, nullptr, true});
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w->ne[0], n);
    auto y = ggml_mul_mat(ctx, w, x);
    if (lo >= 0 && hi >= 0) {
        auto a = aux.tensors[lo], b = aux.tensors[hi];
        if (a->ne[0] != w->ne[0] || a->ne[1] != 16 || b->ne[0] != 16 || b->ne[1] != w->ne[1])
            return false;
        auto reduced = ggml_mul_mat(ctx, a, x);
        auto correction = ggml_mul_mat(ctx, b, reduced);
        ggml_set_name(reduced, "mobius.lora.down");
        ggml_set_name(correction, "mobius.lora.up");
        y = ggml_add(ctx, y, correction);
    }
    auto graph = allocate_graph(ctx, dev, buf, y);
    if (!graph)
        return false;
    ggml_backend_tensor_set(x, slot, 0, ggml_nbytes(x));
    if (ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(y, slot, 0, ggml_nbytes(y));
    for (int i = 0, count = ggml_nelements(y); i < count; ++i)
        if (!std::isfinite(slot[i]))
            return false;
    ggml_free(ctx);
    return true;
}

static bool normalize(ggml_backend_t dev, ggml_backend_buffer_t buf, float *slot, int n, int d) {
    if (!slot || n < 1 || (d != 256 && d != 4096) || n > 512 * 16 || (n + 1) * d > 512 * 12288)
        return false;
    auto ctx = ggml_init({2u << 20, nullptr, true});
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n);
    auto gain = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
    auto y = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), gain);
    ggml_set_name(y, "mobius.norm");
    auto graph = allocate_graph(ctx, dev, buf, y);
    if (!graph)
        return false;
    ggml_backend_tensor_set(x, slot, 0, ggml_nbytes(x));
    ggml_backend_tensor_set(gain, slot + n * d, 0, ggml_nbytes(gain));
    if (ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(y, slot, 0, ggml_nbytes(y));
    ggml_free(ctx);
    return true;
}

// The three MLP projections have distinct LoRA factors. Apply each correction
// before the activation that consumes it. Only input and output cross the slot.
static bool adapter_mlp(ggml_backend_t dev, ggml_backend_buffer_t buf, Extra &aux,
                        const std::vector<ggml_tensor *> &weights, float *slot, int n, int first, int a) {
    if (!slot || n < 1 || n > 512 || first < 0 || first > int(weights.size()) - 3 || a < 0 ||
        a > int(aux.tensors.size()) - 6)
        return false;
    auto ctx = ggml_init({2u << 20, nullptr, true});
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, n);
    auto project = [&](int i, ggml_tensor *input) {
        auto w = weights[first + i];
        auto down = aux.tensors[a + 2 * i], up = aux.tensors[a + 2 * i + 1];
        if (w->ne[0] != input->ne[0] || w->ne[1] != (i == 2 ? 4096 : 12288) || down->ne[0] != w->ne[0] ||
            down->ne[1] != 16 || up->ne[0] != 16 || up->ne[1] != w->ne[1])
            std::exit(50);
        auto reduced = ggml_mul_mat(ctx, down, input);
        auto correction = ggml_mul_mat(ctx, up, reduced);
        ggml_set_name(reduced, "mobius.lora.down");
        ggml_set_name(correction, "mobius.lora.up");
        return ggml_add(ctx, ggml_mul_mat(ctx, w, input), correction);
    };
    auto gate = project(0, x);
    auto up = project(1, x);
    auto y = project(2, ggml_swiglu_split(ctx, gate, up));
    auto graph = allocate_graph(ctx, dev, buf, y);
    if (!graph)
        return false;
    ggml_backend_tensor_set(x, slot, 0, ggml_nbytes(x));
    if (ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(y, slot, 0, ggml_nbytes(y));
    for (int i = 0; i < n * 4096; ++i)
        if (!std::isfinite(slot[i]))
            return false;
    ggml_free(ctx);
    return true;
}
