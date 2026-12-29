// Use the same tile layout implementation as the pinned Hexagon plugin.
#include "htp-repack.h"
#include <cstdio>
#include <vector>
#include <cstdint>

int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    FILE *src = fopen(argv[1], "rb");
    FILE *dst = fopen(argv[2], "wbx");
    if (!src || !dst)
        return 2;
    auto ctx = ggml_init({2u << 20, nullptr, true});
    std::vector<char> raw, tiled;
    for (int i = 0; i < 200; i++) {
        int cols, rows, type;
        long offset, bytes;
        if (scanf("%d %d %d %ld %ld", &cols, &rows, &type, &offset, &bytes) != 5 ||
            (cols != 4096 && cols != 12288) || rows < 1 || rows > 12288 ||
            (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q8_0))
            return 3;
        auto t = ggml_new_tensor_2d(ctx, (ggml_type)type, cols, rows);
        if (!htp_is_tiled_weight_tensor(t) || bytes != (long)ggml_nbytes(t) || ftell(src) != offset)
            return 4;
        raw.resize(bytes);
        if (fread(raw.data(), 1, bytes, src) != raw.size())
            return 5;
        tiled.resize(rows * htp_tiled_row_size(t->type, cols));
        t->data = tiled.data();
        htp_repack_tensor_tiled(t, raw.data(), bytes);
        printf("%ld %zu\n", ftell(dst), tiled.size());
        if (fwrite(tiled.data(), 1, tiled.size(), dst) != tiled.size())
            return 6;
    }
    ggml_free(ctx);
    if (fgetc(src) != EOF || ferror(src) || fclose(dst))
        return 7;
    return 0;
}
