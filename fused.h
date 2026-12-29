#pragma once
static ggml_tensor *branch_ops(ggml_context *ctx, int n, ggml_tensor *x, ggml_tensor *w, ggml_tensor *g,
                               ggml_tensor *beta, ggml_tensor *prev, ggml_tensor *gate, ggml_tensor *gain,
                               ggml_tensor *&delta) {
    auto tx = ggml_cont(ctx, ggml_transpose(ctx, x));
    auto conv = ggml_silu(ctx, ggml_ssm_conv(ctx, tx, w));
    auto extract = [&](int start, int channels) {
        auto slice = ggml_view_2d(ctx, conv, channels, n, conv->nb[1], start * sizeof(float));
        return ggml_cont(ctx, slice);
    };
    auto pair = [&](int start) {
        auto heads = ggml_reshape_2d(ctx, extract(start, 2048), 128, n * 16);
        auto unit = ggml_scale(ctx, ggml_rms_norm(ctx, heads, 1e-6f / 128), 1.0f / std::sqrt(128.0f));
        auto head = ggml_reshape_3d(ctx, unit, 128, 1, n * 16);
        return ggml_reshape_3d(ctx, ggml_concat(ctx, head, head, 1), 128, 32, n);
    };
    auto q = pair(0);
    auto k = pair(2048);
    auto v = ggml_reshape_3d(ctx, extract(4096, 4096), 128, 32, n);
    delta = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, prev, nullptr, nullptr, nullptr, nullptr, false);
    auto out = ggml_view_2d(ctx, delta, 128, 32 * n, 128 * sizeof(float), 0);
    auto norm = ggml_mul(ctx, ggml_rms_norm(ctx, out, 1e-6f), gain);
    auto y = ggml_swiglu_split(ctx, gate, norm);
    ggml_set_name(y, "mobius.gated");
    ggml_set_name(delta, "mobius.recurrent");
    return y;
}

static ggml_cgraph *allocate_graph(ggml_context *ctx, ggml_backend_t dev, ggml_backend_buffer_t buf,
                                   ggml_tensor *y) {
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto arena = ggml_tallocr_new(buf);
    for (auto t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        auto status = t->view_src ? ggml_backend_view_init(t) : ggml_tallocr_alloc(&arena, t);
        if (status != GGML_STATUS_SUCCESS)
            return nullptr;
        if (!t->view_src && t->op != GGML_OP_NONE && !ggml_backend_supports_op(dev, t)) {
            fprintf(stderr, "Rejected %s %ld x %ld\n", ggml_op_name(t->op), long(t->ne[0]), long(t->ne[1]));
            return nullptr;
        }
    }
    return graph;
}

// One contiguous branch. Prefix history is supplied explicitly so siblings
// cannot read one another. Keep all intermediate activations on HTP.
static bool fused_branch(ggml_backend_t dev, ggml_backend_buffer_t buf, float *slot, int n) {
    if (!slot || n < 1 || n > 384)
        return false;
    auto ctx = ggml_init({2u << 20, nullptr, true});
    auto input = [&](int d, int a, int b = 1) { return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, a, b, 1); };
    auto x = input(8192, n + 3);
    auto w = input(4, 8192);
    auto g = input(1, 32, n);
    auto beta = input(1, 32, n);
    auto prev = input(128, 128, 32);
    auto gate = input(128, 32 * n);
    auto gain = input(128, 1);
    ggml_tensor *delta;
    auto y = branch_ops(ctx, n, x, w, g, beta, prev, gate, gain, delta);
    auto graph = allocate_graph(ctx, dev, buf, y);
    if (!graph)
        return false;
    size_t offset = 0;
    for (auto t : {x, w, g, beta, prev, gate, gain}) {
        auto bytes = ggml_nbytes(t);
        if (offset + bytes > (24u << 20))
            return false;
        ggml_backend_tensor_set(t, (char *)slot + offset, 0, bytes);
        offset += bytes;
    }
    if (ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(y, slot, 0, ggml_nbytes(y));
    ggml_backend_tensor_get(delta, slot + n * 4096, ggml_nbytes(y), ggml_nbytes(prev));
    for (int i = 0; i < n * 4096 + 32 * 128 * 128; ++i)
        if (!std::isfinite(slot[i]))
            return false;
    ggml_free(ctx);
    return true;
}

// Create all branches behind a single document in one graph. Only the
// document's convolution tail and state are exported to later question runs.
static bool recurrent_block(ggml_backend_t dev, ggml_backend_buffer_t buf, float *slot, int n,
                            const std::vector<int> &lengths, ggml_tensor **weights,bool full) {
    if (!slot || n < 3 || n > 512 || lengths[0] < 3)
        return false;
    for (int i = 0; i < 3; ++i)
        if (weights[i]->ne[0] != 4096 || weights[i]->ne[1] != (i == 0 ? 8192 : 4096))
            return false;
    auto ctx = ggml_init({4u << 20, nullptr, true});
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, n);
    auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8192);
    auto g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, n);
    auto beta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, n);
    auto gain = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    auto zero = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 3);
    auto initial = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 128, 32, 1);
    auto mixed = ggml_mul_mat(ctx, weights[0], x);
    auto gates = ggml_mul_mat(ctx, weights[1], x);
    auto tail = ggml_view_2d(ctx, mixed, 8192, 3, mixed->nb[1], (lengths[0] - 3) * mixed->nb[1]);
    ggml_tensor *doc = nullptr, *memory = nullptr, *joined = nullptr;
    int pos = 0;
    for (int len : lengths) {
        if (len < 1 || len > n - pos)
            return false;
        auto part = [&](ggml_tensor *t) {
            return ggml_view_2d(ctx, t, t->ne[0], len, t->nb[1], pos * t->nb[1]);
        };
        auto seq = ggml_concat(ctx, pos ? tail : zero, part(mixed), 1);
        auto fade = ggml_reshape_3d(ctx, part(g), 1, 32, len);
        auto b = ggml_reshape_3d(ctx, part(beta), 1, 32, len);
        auto gate = ggml_reshape_2d(ctx, part(gates), 128, 32 * len);
        ggml_tensor *delta;
        auto y = branch_ops(ctx, len, seq, w, fade, b, pos ? memory : initial, gate, gain, delta);
        if (!pos) {
            doc = delta;
            memory = ggml_view_4d(ctx, doc, 128, 128, 32, 1, 512, 65536, 2097152, len * 4096 * sizeof(float));
        }
        auto flat = ggml_reshape_2d(ctx, y, 4096, len);
        joined = joined ? ggml_concat(ctx, joined, flat, 1) : flat;
        pos += len;
    }
    if (pos != n)
        return false;
    auto result = ggml_mul_mat(ctx, weights[2], joined);
    std::vector<ggml_tensor*> inputs{x,w,g,beta,gain};
    if(full){
        if(n>320 || weights[3]->ne[0]!=4096 || weights[3]->ne[1]!=12288 ||
           weights[4]->ne[0]!=4096 || weights[4]->ne[1]!=12288 ||
           weights[5]->ne[0]!=12288 || weights[5]->ne[1]!=4096) return false;
        auto residual=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,4096,n);
        auto scale=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,4096);
        inputs.push_back(residual);
        inputs.push_back(scale);
        auto sum=ggml_add(ctx,residual,result);
        auto norm=ggml_mul(ctx,ggml_rms_norm(ctx,sum,1e-6f),scale);
        auto gate=ggml_mul_mat(ctx,weights[3],norm);
        auto up=ggml_mul_mat(ctx,weights[4],norm);
        auto down=ggml_mul_mat(ctx,weights[5],ggml_swiglu_split(ctx,gate,up));
        result=ggml_add(ctx,sum,down);
    }
    auto graph = allocate_graph(ctx, dev, buf, result);
    if (!graph)
        return false;
    size_t offset = 0;
    for (auto t : inputs) {
        ggml_backend_tensor_set(t, (char *)slot + offset, 0, ggml_nbytes(t));
        offset += ggml_nbytes(t);
    }
    ggml_backend_tensor_memset(zero, 0, 0, ggml_nbytes(zero));
    ggml_backend_tensor_memset(initial, 0, 0, ggml_nbytes(initial));
    if (ggml_backend_graph_compute(dev, graph) != GGML_STATUS_SUCCESS)
        return false;
    ggml_backend_tensor_get(result, slot, 0, ggml_nbytes(result));
    ggml_backend_tensor_get(mixed, slot + n * 4096, (lengths[0] - 3) * mixed->nb[1], 3 * mixed->nb[1]);
    ggml_backend_tensor_get(doc, slot + n * 4096 + 3 * 8192, lengths[0] * 4096 * sizeof(float),
                            ggml_nbytes(initial));
    for (int i = 0; i < n * 4096 + 3 * 8192 + 32 * 128 * 128; ++i)
        if (!std::isfinite(slot[i]))
            return false;
    ggml_free(ctx);
    return true;
}
