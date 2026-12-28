/* Optional cuDNN 9 CNN library. Only the 3x3 stride-one NHWC training path
 * uses this adapter. Weights and gradients stay OIHW, as in the portable path.
 * Shapes share one descriptor set on the serialized training stream. */
#define DNN_API(X) \
    X(Create, void **) \
    X(SetStream, void *, CUstream) \
    X(CreateTensorDescriptor, void **) \
    X(CreateFilterDescriptor, void **) \
    X(CreateConvolutionDescriptor, void **) \
    X(SetTensor4dDescriptor, void *, int, int, int, int, int, int) \
    X(SetFilter4dDescriptor, void *, int, int, int, int, int, int) \
    X(SetConvolution2dDescriptor, void *, int, int, int, int, int, int, int, int) \
    X(SetConvolutionMathType, void *, int) \
    X(ConvolutionForward, void *, const void *, void *, const void *, void *, const void *, void *, int, void *, size_t, const void *, void *, void *) \
    X(ConvolutionBackwardFilter, void *, const void *, void *, const void *, void *, const void *, void *, int, void *, size_t, const void *, void *, void *) \
    X(ConvolutionBackwardData, void *, const void *, void *, const void *, void *, const void *, void *, int, void *, size_t, const void *, void *, void *)

#define DNN_DECLARE(name, ...) static int (WINCALL *dnn_##name)(__VA_ARGS__);
DNN_API(DNN_DECLARE)
#undef DNN_DECLARE

typedef struct {
    int status;
    void *ctx, *x, *w, *y, *conv;
    CUdeviceptr w_buf;
    size_t w_bytes;
    CUdeviceptr dw_buf;
    size_t dw_bytes;
} MarrowDnn;
static MarrowDnn g_dnn_devices[MARROW_CUDA_MAX_DEVICES];
#define g_dnn (g_dnn_devices[g_active_dev_idx])

static int tr_dnn_init(void) {
    if (g_dnn.status) return g_dnn.status == 2 ? 0 : g_dnn.status;
    const char *library = getenv("MARROW_CUDNN");
    if (!library || !*library || strcmp(library, "0") == 0) {
        g_dnn.status = 2;
        return 0;
    }
    g_dnn.status = -1;
    if (strcmp(library, "1") != 0) return -1;
#ifdef _WIN32
    void *module = shim_dlopen("cudnn64_9.dll");
#else
    void *module = shim_dlopen("libcudnn.so.9");
#endif
    if (!module) return -1;
    size_t (WINCALL *version)(void) = shim_dlsym(module, "cudnnGetVersion");
    if (!version || version() / 10000u != 9u) return -1;
#define DNN_LOAD(name, ...) if (!(dnn_##name = shim_dlsym(module, "cudnn" #name))) return -1;
    DNN_API(DNN_LOAD)
#undef DNN_LOAD
    if (dnn_Create(&g_dnn.ctx) || dnn_SetStream(g_dnn.ctx, g_train.stream) ||
        dnn_CreateTensorDescriptor(&g_dnn.x) || dnn_CreateTensorDescriptor(&g_dnn.y) ||
        dnn_CreateFilterDescriptor(&g_dnn.w) || dnn_CreateConvolutionDescriptor(&g_dnn.conv)) return -1;
    g_dnn.status = 1;
    return g_dnn.status;
}
#undef DNN_API

static void tr_cast_conv(CUfunction fn, CUdeviceptr src, CUdeviceptr dst, uint64_t count) {
    void *args[] = { &src, &dst, &count };
    tr_launch_1d(fn, count, args);
}

MARROW_API int32_t marrow_cuda_train_conv3(
    uint64_t x, uint64_t w, uint64_t y, uint64_t dw, uint64_t dx,
    uint64_t batch, uint64_t ci, uint64_t co, uint64_t h, uint64_t width, int32_t prec
) {
    if (prec != 1 && prec != 2) return 0;
    int ready = tr_dnn_init();
    if (ready <= 0) return ready;
    if (!batch || !ci || !co || !h || !width || batch > INT32_MAX || ci > INT32_MAX ||
        co > INT32_MAX || h > INT32_MAX || width > INT32_MAX) return -2;
    enum { F32 = 0, F16 = 2, NHWC = 1, XCORR = 1, DEFAULT_MATH = 0, TENSOR_OP_MATH = 1 };
    const int half = prec == 2;
    const int dtype = half ? F16 : F32;
    if (dnn_SetTensor4dDescriptor(g_dnn.x, NHWC, dtype, batch, ci, h, width) ||
        dnn_SetTensor4dDescriptor(g_dnn.y, NHWC, dtype, batch, co, h, width) ||
        dnn_SetFilter4dDescriptor(g_dnn.w, dtype, NHWC, co, ci, 3, 3) ||
        dnn_SetConvolution2dDescriptor(g_dnn.conv, 1, 1, 1, 1, 1, 1, XCORR, F32) ||
        dnn_SetConvolutionMathType(g_dnn.conv, half ? TENSOR_OP_MATH : DEFAULT_MATH)) return -3;
    float one = 1, zero = 0;
    void *ws = (void *)(uintptr_t)g_train.ws;
    // Allocate dedicated OHWI weights and dW buffers so g_train.ws stays 100% available for cuDNN workspace.
    size_t pack = ((size_t)ci * co * 9u * sizeof(float) + 255u) & ~(size_t)255u;
    if (tr_ensure_tmp(&g_dnn.w_buf, &g_dnn.w_bytes, pack) ||
        tr_ensure_tmp(&g_dnn.dw_buf, &g_dnn.dw_bytes, pack)) return -4;
    size_t bytes = g_tr_ws_bytes;
    uint64_t weight = g_dnn.w_buf;
    uint64_t grad = g_dnn.dw_buf;
    if (!dw || dx) marrow_cuda_train_nchw_to_nhwc(w, weight, co, ci, 9);
    const uint64_t nw = ci * co * 9;
    const uint64_t max_channels = ci > co ? ci : co;
    if (batch > SIZE_MAX / 2 / h / width / max_channels) return -4;
    const uint64_t nx = batch * h * width * ci, ny = batch * h * width * co;
    CUdeviceptr input = x, output = y, filter = weight, filter_grad = grad, input_grad = dx;
    if (half) {
        // Reuse the GEMM cast buffers on the same serialized stream. Backward
        // data runs after dW and no longer needs the forward activation.
        if (tr_ensure_tmp(&g_train.a16, &g_train.a16_bytes, nx * 2) ||
            tr_ensure_tmp(&g_train.b16, &g_train.b16_bytes, ny * 2) ||
            tr_ensure_tmp(&g_train.c16, &g_train.c16_bytes, nw * 2)) return -5;
        input = input_grad = g_train.a16;
        output = g_train.b16;
        filter = g_train.c16;
        filter_grad = weight;
        tr_cast_conv(g_train.fn_f32_to_f16, x, input, nx);
        if (!dw || dx) tr_cast_conv(g_train.fn_f32_to_f16, weight, filter, nw);
        if (dw) tr_cast_conv(g_train.fn_f32_to_f16, y, output, ny);
    } else if (dw) {
        marrow_cuda_train_nchw_to_nhwc(dw, grad, co, ci, 9);
    }
    // Algorithm 1 in each cuDNN 9 enum. Accumulate in F32 even when
    // the inputs and outputs of the convolution are stored in half.
    int rc;
    if (!dw) {
        rc = dnn_ConvolutionForward(g_dnn.ctx, &one, g_dnn.x, (void *)input, g_dnn.w, (void *)filter,
            g_dnn.conv, 1, ws, bytes, &zero, g_dnn.y, (void *)output);
        if (!rc && half) tr_cast_conv(g_train.fn_f16_to_f32, output, y, ny);
    } else {
        rc = dnn_ConvolutionBackwardFilter(g_dnn.ctx, &one, g_dnn.x, (void *)input, g_dnn.y, (void *)output,
            g_dnn.conv, 1, ws, bytes, half ? &zero : &one, g_dnn.w, (void *)filter_grad);
        if (!rc && half) {
            tr_cast_conv(g_train.fn_f16_to_f32, filter_grad, grad, nw);
            marrow_cuda_train_nhwc_to_nchw_bias(grad, 0, 0, weight, co, ci, 9);
            marrow_cuda_train_add_inplace(dw, weight, nw);
        } else if (!rc) {
            marrow_cuda_train_nhwc_to_nchw_bias(grad, 0, 0, dw, co, ci, 9);
        }
        if (!rc && dx) rc = dnn_ConvolutionBackwardData(g_dnn.ctx, &one, g_dnn.w, (void *)filter,
            g_dnn.y, (void *)output, g_dnn.conv, 1, ws, bytes, &zero, g_dnn.x, (void *)input_grad);
        if (!rc && dx && half) tr_cast_conv(g_train.fn_f16_to_f32, input_grad, dx, nx);
    }
    if (rc) return -100 - rc;
    if (half) g_train.f16_hits++;
    else g_train.f32_hits++;
    return 1;
}
