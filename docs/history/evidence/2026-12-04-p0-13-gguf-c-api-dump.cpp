#include <gguf.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = nullptr;
    gguf_context * ctx = gguf_init_from_file(argv[1], params);
    if (!ctx) return 3;
    int64_t arch = gguf_find_key(ctx, "general.architecture");
    std::printf("#meta\tversion\t%u\talignment\t%zu\tdata_offset\t%zu\tarchitecture\t%s\ttensors\t%lld\n",
        gguf_get_version(ctx), gguf_get_alignment(ctx), gguf_get_data_offset(ctx),
        arch >= 0 ? gguf_get_val_str(ctx, arch) : "", (long long)gguf_get_n_tensors(ctx));
    for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
        const int64_t * ne = gguf_get_tensor_ne(ctx, i);
        int dims = GGML_MAX_DIMS;
        while (dims > 1 && ne[dims - 1] == 1) --dims;
        std::printf("%s\t%d\t", gguf_get_tensor_name(ctx, i), (int)gguf_get_tensor_type(ctx, i));
        for (int d = 0; d < dims; ++d) std::printf("%s%lld", d ? "," : "", (long long)ne[d]);
        std::printf("\t%zu\t%zu\n", gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, i), gguf_get_tensor_size(ctx, i));
    }
    gguf_free(ctx);
    return 0;
}
