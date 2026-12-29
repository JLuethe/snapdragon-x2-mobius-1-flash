// Adapted from JLuethe/snapdragon-x2-llada-diffusion npu/worker.cpp (MIT).
// One explicit device with no scheduler and no host compute fallback.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <memory>
#include <algorithm>
#include <sys/socket.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cstdint>
#include "htp-common.h"
#include "attention.h"
#include "fused.h"
#include "accelerator.h"

int main(int argc, char **argv) {
    if ((argc != 4 && argc != 6) || !ggml_backend_load(argv[1]))
        return 2;
    constexpr size_t max_activation = 512u * 12288 * sizeof(float);
    float *shared = nullptr;
    const char *pack = nullptr;
    bool tiled = getenv("MOBIUS_TILED") != nullptr;
    if (tiled && (argc != 6 || strcmp(argv[3], "HTP0")))
        return 29;
    size_t pack_size = 0;
    if (argc == 6) {
        int pack_fd = atoi(argv[4]), shared_fd = atoi(argv[5]);
        struct stat st{};
        if (fstat(pack_fd, &st) || st.st_size <= 0)
            return 21;
        pack_size = st.st_size;
        pack = static_cast<const char *>(mmap(nullptr, pack_size, PROT_READ, MAP_PRIVATE, pack_fd, 0));
        if (fstat(shared_fd, &st) || st.st_size != (off_t)max_activation)
            return 21;
        shared = static_cast<float *>(
            mmap(nullptr, max_activation, PROT_READ | PROT_WRITE, MAP_SHARED, shared_fd, 0));
        if (pack == MAP_FAILED || shared == MAP_FAILED)
            return 21;
    }
    int fd = atoi(argv[2]);
    auto dev = ggml_backend_init_by_name(argv[3], nullptr);
    if (!dev || strcmp(ggml_backend_name(dev), argv[3]))
        return 3;

    auto wc = ggml_init({4u << 20, nullptr, true});
    std::vector<ggml_tensor *> weights;
    std::vector<ggml_backend_buffer_t> buffers;
    ggml_tallocr arena{};
    const auto buft = ggml_backend_get_default_buffer_type(dev);
    size_t capacity = 0, scratch_size = 0;
    ggml_backend_buffer_t scratch = nullptr;
    std::vector<float> values;
    std::unique_ptr<char[]> staging;
    size_t staged_capacity = 0, weight_bytes = 0, allocations = 0;
    Extra aux;
    int extra_calls = 0;
    int hdr[5], calls = 0, flash = 0, delta = 0;
    for (;;) {
        auto n = recv(fd, hdr, sizeof hdr, MSG_WAITALL);
        if (n == 0)
            break;
        if (n != sizeof hdr)
            return 4;
        if (hdr[0] == -11) {
            int d = hdr[2], rows = hdr[3];
            if (!shared || strcmp(argv[3], "HTP0") || hdr[1] != int(aux.tensors.size()) || d < 1 ||
                d > 12288 || rows < 2 || rows > 12288 || d * rows > 512 * 12288 || hdr[1] >= 4096)
                return 45;
            const char *data = (const char *)shared;
            size_t bytes = 2 * d * rows;
            aux.put(dev, d, rows, data, bytes);
            if (send(fd, "!", 1, MSG_NOSIGNAL) != 1)
                return 12;
            continue;
        }
        if (hdr[0] == -12 || hdr[0] == -13 || hdr[0] == -14) {
            if (strcmp(argv[3], "HTP0") || !shared)
                return 46;
            if (scratch_size < (240u << 20)) {
                if (scratch)
                    ggml_backend_buffer_free(scratch);
                scratch_size = 240u << 20;
                scratch = ggml_backend_alloc_buffer(dev, scratch_size);
            }
            if (!scratch)
                return 47;
            if (hdr[0] == -14) {
                if (!adapter_mlp(dev, scratch, aux, weights, shared, hdr[1], hdr[2], hdr[3]))
                    return 51;
                calls += 3;
            } else if (hdr[0] == -12) {
                if (!adapted(dev, scratch, aux, weights, shared, hdr))
                    return 48;
                if (hdr[2] >= 0)
                    ++calls;
            } else if (!normalize(dev, scratch, shared, hdr[1], hdr[2]))
                return 49;
            ++extra_calls;
            if (send(fd, "!", 1, MSG_NOSIGNAL) != 1)
                return 12;
            continue;
        }
        if (hdr[0] == -10) {
            if (strcmp(argv[3], "Vulkan0") || !vision(dev, aux, shared, hdr[1], pack, pack_size))
                return 44;
            ++extra_calls;
            if (send(fd, "!", 1, MSG_NOSIGNAL) != 1)
                return 12;
            continue;
        }
        if (hdr[0] == -7 || hdr[0] == -8) {
            const bool masked = hdr[0] == -8;
            const int id = hdr[3];
            if (id < 0 || id > (int)weights.size() - (masked ? 4 : 3) || !shared)
                return 31;
            const size_t needed = size_t(masked ? 160 : 40) << 20;
            if (scratch_size < needed) {
                if (scratch)
                    ggml_backend_buffer_free(scratch);
                scratch_size = needed;
                scratch = ggml_backend_alloc_buffer(dev, scratch_size);
            }
            auto execute = masked ? masked_layer : qkv_graph;
            if (!scratch || !execute(dev, scratch, shared, hdr[1], &weights[id]))
                return 32;
            calls += masked ? 4 : 3;
            flash += masked;
            if (send(fd, "!", 1, MSG_NOSIGNAL) != 1)
                return 12;
            continue;
        }
        if (hdr[0] == -4 || hdr[0] == -5) {
            const bool full = hdr[0] == -5;
            const int count = hdr[2], id = hdr[3];
            if (count < 1 || count > 9 || id < 0 || id > (int)weights.size() - (full ? 6 : 3))
                return 26;
            std::vector<int> lengths(count);
            auto len = (ssize_t)(count * sizeof(int));
            if (recv(fd, lengths.data(), len, MSG_WAITALL) != len)
                return 27;
            if (scratch_size < (320u << 20)) {
                if (scratch)
                    ggml_backend_buffer_free(scratch);
                scratch_size = 320u << 20;
                scratch = ggml_backend_alloc_buffer(dev, scratch_size);
            }
            if (!scratch || !recurrent_block(dev, scratch, shared, hdr[1], lengths, &weights[id], full, hdr[4] == 1))
                return 28;
            delta += count;
            calls += full ? 6 : 3;
            if (send(fd, "!", 1, MSG_NOSIGNAL) != 1)
                return 12;
            continue;
        }
        if (hdr[0] == -3) {
            if (scratch_size < (160u << 20)) {
                if (scratch)
                    ggml_backend_buffer_free(scratch);
                scratch_size = 160u << 20;
                scratch = ggml_backend_alloc_buffer(dev, scratch_size);
            }
            if (!scratch || !fused_branch(dev, scratch, shared, hdr[1]))
                return 25;
            ++delta;
            if (send(fd, "!", 1, MSG_NOSIGNAL) != 1)
                return 12;
            continue;
        }
        if (hdr[0] == -1 || hdr[0] == -2 || hdr[0] == -6) {
            if (!scratch) {
                scratch_size = size_t(40) << 20;
                scratch = ggml_backend_alloc_buffer(dev, scratch_size);
            }
            if (!scratch || !attention_graph(dev, scratch, shared, hdr[0], hdr[1], hdr[2]))
                return 23;
            if (hdr[0] != -2)
                ++flash;
            else
                ++delta;
            if (send(fd, "!", 1, MSG_NOSIGNAL) != 1)
                return 12;
            continue;
        }
        // Zero width loads one matrix. Negative width selects a complete MLP.
        bool mlp = hdr[1] < 0;
        if (hdr[1] < -512 || hdr[1] > 512)
            return 5;
        int i = hdr[0], width = std::abs(hdr[1]);
        if (i < 0 || i >= 256 || i > (int)weights.size())
            return 5;
        int d = hdr[2], rows = hdr[3];
        auto type = (ggml_type)hdr[4];
        if ((d != 4096 && d != 12288) ||
            (rows != 4096 && rows != 12288 && rows != 8192 && rows != 1024 && rows != 512 && rows != 2048) ||
            (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q4_0 && type != GGML_TYPE_Q8_0))
            return 14;
        if (i == (int)weights.size()) {
            auto w = ggml_new_tensor_2d(wc, type, d, rows);
            char name[64];
            if (recv(fd, name, sizeof name, MSG_WAITALL) != sizeof name)
                return 15;
            name[63] = 0;
            ggml_set_name(w, name);
            // recv overwrites the whole buffer. Do not zero-fill each matrix.
            const size_t bytes = tiled ? htp_tiled_row_size(type, d) * rows : ggml_nbytes(w);
            if (tiled && (type != GGML_TYPE_Q4_K || !htp_is_tiled_weight_tensor(w) ||
                          ggml_backend_buft_get_alloc_size(buft, w) != bytes))
                return 30;
            const char *data;
            if (pack) {
                uint64_t offset;
                if (recv(fd, &offset, sizeof offset, MSG_WAITALL) != sizeof offset || offset > pack_size ||
                    bytes > pack_size - offset)
                    return 22;
                data = pack + offset;
            } else {
                if (bytes > staged_capacity) {
                    staging.reset(new char[bytes]);
                    staged_capacity = bytes;
                    ++allocations;
                }
                if (recv(fd, staging.get(), bytes, MSG_WAITALL) != (ssize_t)bytes)
                    return 6;
                data = staging.get();
            }
            weight_bytes += bytes;
            // HTP has 64 map slots. Pack multiple projections into each allocation.
            size_t need = ggml_backend_buft_get_alloc_size(buft, w) + ggml_backend_buft_get_alignment(buft);
            if (arena.offset + need > capacity) {
                if (buffers.size() >= 48)
                    return 17;
                capacity = std::max(size_t(192) << 20, need);
                auto buf = ggml_backend_alloc_buffer(dev, capacity);
                if (!buf)
                    return 7;
                ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                buffers.push_back(buf);
                arena = ggml_tallocr_new(buf);
            }
            if (ggml_tallocr_alloc(&arena, w) != GGML_STATUS_SUCCESS)
                return 18;
            if (tiled) {
                memcpy(w->data, data, bytes);
                ggml_hexagon_tensor_set_flags(w, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
            } else {
                ggml_backend_tensor_set(w, data, 0, bytes);
            }

            weights.push_back(w);
        }
        if (weights[i]->ne[0] != d || weights[i]->ne[1] != rows || weights[i]->type != type)
            return 16;
        if (!width)
            continue;
        auto ctx = ggml_init({4u << 20, nullptr, true});
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, width);
        std::vector<ggml_tensor *> tensors{x};
        auto project = [&](int id, ggml_tensor *input) {
            auto out = ggml_mul_mat(ctx, weights[id], input);
            if (!strcmp(argv[3], "Vulkan0") && !ggml_prec_set_acc(out, GGML_PREC_F32))
                std::exit(19);
            ggml_format_name(out, "mobius.mm.%d", id);
            tensors.push_back(out);
            return out;
        };
        auto y = project(i, x);
        if (mlp) {
            if (i + 2 >= (int)weights.size() || d != 4096 || rows != 12288 || weights[i + 1]->ne[0] != d ||
                weights[i + 1]->ne[1] != rows || weights[i + 2]->ne[0] != rows || weights[i + 2]->ne[1] != d)
                return 20;
            auto up = project(i + 1, x);
            auto act = ggml_swiglu_split(ctx, y, up);
            tensors.push_back(act);
            y = project(i + 2, act);
            rows = d;
        }
        auto gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        size_t bytes_needed = 0;
        for (auto t : tensors)
            bytes_needed += ggml_backend_buft_get_alloc_size(buft, t) + ggml_backend_buft_get_alignment(buft);
        if (bytes_needed > scratch_size) {
            if (scratch)
                ggml_backend_buffer_free(scratch);
            scratch_size = std::max(size_t(40) << 20, bytes_needed);
            scratch = ggml_backend_alloc_buffer(dev, scratch_size);
            if (!scratch)
                return 8;
        }
        auto tmp = ggml_tallocr_new(scratch);
        for (auto t : tensors) {
            if (ggml_tallocr_alloc(&tmp, t) != GGML_STATUS_SUCCESS ||
                (t != x && !ggml_backend_supports_op(dev, t)))
                return 8;
        }
        if (!shared)
            values.resize(std::max(d, rows) * width);
        float *io = shared ? shared : values.data();
        auto bytes = (ssize_t)ggml_nbytes(x);
        if (!shared && recv(fd, io, bytes, MSG_WAITALL) != bytes)
            return 9;
        ggml_backend_tensor_set(x, io, 0, bytes);
        if (ggml_backend_graph_compute(dev, gf) != GGML_STATUS_SUCCESS)
            return 10;
        bytes = ggml_nbytes(y);
        ggml_backend_tensor_get(y, io, 0, bytes);
        for (int j = 0; j < rows * width; ++j)
            if (!__builtin_isfinite(io[j]))
                return 11;
        if (shared) {
            if (send(fd, "!", 1, MSG_NOSIGNAL) != 1)
                return 12;
        } else {
            for (ssize_t sent = 0; sent < bytes;) {
                auto wrote = send(fd, (char *)io + sent, bytes - sent, MSG_NOSIGNAL);
                if (wrote <= 0)
                    return 12;
                sent += wrote;
            }
        }
        calls += mlp ? 3 : 1;

        ggml_free(ctx);
    }
    fprintf(stderr, "flash=%d delta=%d\n", flash, delta);
    fprintf(stderr, "%s projections=%d matrices=%zu\n", argv[3], calls, weights.size());
    fprintf(stderr, "weight_bytes=%zu staging_allocations=%zu weight_buffers=%zu\n", weight_bytes,
            allocations, buffers.size());
    if (scratch)
        ggml_backend_buffer_free(scratch);
    for (auto b : buffers)
        ggml_backend_buffer_free(b);
    aux.close();
    if (extra_calls) fprintf(stderr,"%s extra_graphs=%d\n",argv[3], extra_calls);
    ggml_free(wc);
    ggml_backend_free(dev);
    // On this FastRPC build, its listener can race the driver's exit-time
    // destructors. After explicit GGML cleanup terminate this dedicated HTP
    // child as a unit. Keep all earlier error statuses and Vulkan teardown.
    if (!strcmp(argv[3], "HTP0")) {
        fflush(stderr);
        std::_Exit((calls || flash || delta || extra_calls) ? 0 : 13);
    }
    return (calls || flash || delta || extra_calls) ? 0 : 13;
}
