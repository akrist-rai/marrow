/* Portable C99 stateful tensor handles and DLPack C ABI bridge for marrow_py. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define MPY_API __declspec(dllexport)
#else
#define MPY_API __attribute__((visibility("default")))
#endif

#define K_DL_CPU 1
#define K_DL_FLOAT 2
#define MPY_MAX_HANDLES 1024
#define MPY_MAX_RANK 8

typedef struct {
    int32_t device_type;
    int32_t device_id;
} DLDevice;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void* data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensor* self);
} DLManagedTensor;

typedef struct {
    int32_t active;
    int32_t ref_count;
    int32_t ndim;
    int64_t shape[MPY_MAX_RANK];
    uint64_t numel;
    float* data;
} MpyTensorSlot;

typedef struct {
    uint64_t handle;
    int64_t shape[MPY_MAX_RANK];
    int64_t strides[MPY_MAX_RANK];
} MpyDlPackCtx;

static MpyTensorSlot g_slots[MPY_MAX_HANDLES];
static uint64_t g_live_handles = 0u;

static int32_t mpy_find_free_slot(void) {
    for (int32_t i = 0; i < MPY_MAX_HANDLES; ++i) {
        if (!g_slots[i].active) return i;
    }
    return -1;
}

static uint64_t mpy_compute_numel(const int64_t* shape, int32_t ndim) {
    uint64_t total = 1u;
    for (int32_t i = 0; i < ndim; ++i) {
        if (shape[i] < 0) return 0u;
        total *= (uint64_t)shape[i];
    }
    return total;
}

static MpyTensorSlot* mpy_get_slot(uint64_t handle) {
    if (handle == 0u || handle > (uint64_t)MPY_MAX_HANDLES) return NULL;
    MpyTensorSlot* slot = &g_slots[handle - 1u];
    return slot->active ? slot : NULL;
}

static void mpy_release_slot(uint64_t handle) {
    MpyTensorSlot* slot = mpy_get_slot(handle);
    if (!slot) return;
    slot->ref_count -= 1;
    if (slot->ref_count <= 0) {
        if (slot->data) {
            free(slot->data);
            slot->data = NULL;
        }
        slot->active = 0;
        slot->ref_count = 0;
        slot->ndim = 0;
        slot->numel = 0u;
        if (g_live_handles > 0u) g_live_handles -= 1u;
    }
}

MPY_API uint64_t marrow_py_live_handles(void) {
    return g_live_handles;
}

MPY_API uint64_t marrow_py_tensor_create_f32(const float* data, const int64_t* shape, int32_t ndim) {
    if (ndim < 0 || ndim > MPY_MAX_RANK || (ndim > 0 && !shape)) return 0u;
    uint64_t numel = mpy_compute_numel(shape, ndim);
    int32_t idx = mpy_find_free_slot();
    if (idx < 0) return 0u;
    float* buf = NULL;
    if (numel > 0u) {
        buf = (float*)malloc((size_t)numel * sizeof(float));
        if (!buf) return 0u;
        if (data) memcpy(buf, data, (size_t)numel * sizeof(float));
        else memset(buf, 0, (size_t)numel * sizeof(float));
    }
    MpyTensorSlot* slot = &g_slots[idx];
    slot->active = 1;
    slot->ref_count = 1;
    slot->ndim = ndim;
    slot->numel = numel;
    slot->data = buf;
    for (int32_t i = 0; i < ndim; ++i) slot->shape[i] = shape[i];
    g_live_handles += 1u;
    return (uint64_t)(idx + 1);
}

MPY_API void marrow_py_tensor_free(uint64_t handle) {
    mpy_release_slot(handle);
}

MPY_API int32_t marrow_py_tensor_ndim(uint64_t handle) {
    MpyTensorSlot* slot = mpy_get_slot(handle);
    return slot ? slot->ndim : -1;
}

MPY_API int32_t marrow_py_tensor_shape(uint64_t handle, int64_t* out_shape, int32_t max_rank) {
    MpyTensorSlot* slot = mpy_get_slot(handle);
    if (!slot || !out_shape || max_rank < slot->ndim) return -1;
    for (int32_t i = 0; i < slot->ndim; ++i) out_shape[i] = slot->shape[i];
    return slot->ndim;
}

MPY_API int32_t marrow_py_tensor_copy_f32(uint64_t handle, float* out_data, uint64_t max_numel) {
    MpyTensorSlot* slot = mpy_get_slot(handle);
    if (!slot || max_numel < slot->numel) return -1;
    if (slot->numel > 0u && out_data && slot->data) {
        memcpy(out_data, slot->data, (size_t)slot->numel * sizeof(float));
    }
    return 0;
}

MPY_API uint64_t marrow_py_tensor_add(uint64_t lhs_handle, uint64_t rhs_handle) {
    MpyTensorSlot* lhs = mpy_get_slot(lhs_handle);
    MpyTensorSlot* rhs = mpy_get_slot(rhs_handle);
    if (!lhs || !rhs || lhs->ndim != rhs->ndim || lhs->numel != rhs->numel) return 0u;
    for (int32_t i = 0; i < lhs->ndim; ++i) {
        if (lhs->shape[i] != rhs->shape[i]) return 0u;
    }
    uint64_t out_h = marrow_py_tensor_create_f32(NULL, lhs->shape, lhs->ndim);
    MpyTensorSlot* out = mpy_get_slot(out_h);
    if (!out) return 0u;
    for (uint64_t i = 0u; i < lhs->numel; ++i) out->data[i] = lhs->data[i] + rhs->data[i];
    return out_h;
}

MPY_API uint64_t marrow_py_tensor_matmul(uint64_t lhs_handle, uint64_t rhs_handle) {
    MpyTensorSlot* lhs = mpy_get_slot(lhs_handle);
    MpyTensorSlot* rhs = mpy_get_slot(rhs_handle);
    if (!lhs || !rhs || lhs->ndim != 2 || rhs->ndim != 2) return 0u;
    int64_t m = lhs->shape[0];
    int64_t k = lhs->shape[1];
    int64_t rk = rhs->shape[0];
    int64_t n = rhs->shape[1];
    if (k != rk || m < 0 || k < 0 || n < 0) return 0u;
    int64_t out_shape[2] = { m, n };
    uint64_t out_h = marrow_py_tensor_create_f32(NULL, out_shape, 2);
    MpyTensorSlot* out = mpy_get_slot(out_h);
    if (!out) return 0u;
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (int64_t inner = 0; inner < k; ++inner) {
                acc += lhs->data[row * k + inner] * rhs->data[inner * n + col];
            }
            out->data[row * n + col] = acc;
        }
    }
    return out_h;
}

static void mpy_dlpack_deleter(DLManagedTensor* managed) {
    if (!managed) return;
    MpyDlPackCtx* ctx = (MpyDlPackCtx*)managed->manager_ctx;
    if (ctx) {
        mpy_release_slot(ctx->handle);
        free(ctx);
    }
    free(managed);
}

MPY_API DLManagedTensor* marrow_py_to_dlpack(uint64_t handle) {
    MpyTensorSlot* slot = mpy_get_slot(handle);
    if (!slot) return NULL;
    DLManagedTensor* managed = (DLManagedTensor*)calloc(1, sizeof(DLManagedTensor));
    MpyDlPackCtx* ctx = (MpyDlPackCtx*)calloc(1, sizeof(MpyDlPackCtx));
    if (!managed || !ctx) {
        free(managed);
        free(ctx);
        return NULL;
    }
    slot->ref_count += 1;
    ctx->handle = handle;
    int64_t stride = 1;
    for (int32_t i = slot->ndim - 1; i >= 0; --i) {
        ctx->shape[i] = slot->shape[i];
        ctx->strides[i] = stride;
        stride *= (slot->shape[i] > 0) ? slot->shape[i] : 1;
    }
    managed->dl_tensor.data = slot->data;
    managed->dl_tensor.device.device_type = K_DL_CPU;
    managed->dl_tensor.device.device_id = 0;
    managed->dl_tensor.ndim = slot->ndim;
    managed->dl_tensor.dtype.code = K_DL_FLOAT;
    managed->dl_tensor.dtype.bits = 32u;
    managed->dl_tensor.dtype.lanes = 1u;
    managed->dl_tensor.shape = ctx->shape;
    managed->dl_tensor.strides = ctx->strides;
    managed->dl_tensor.byte_offset = 0u;
    managed->manager_ctx = ctx;
    managed->deleter = mpy_dlpack_deleter;
    return managed;
}

static int32_t mpy_is_contiguous(const DLTensor* tensor) {
    if (!tensor->strides) return 1;
    int64_t expected = 1;
    for (int32_t i = tensor->ndim - 1; i >= 0; --i) {
        if (tensor->shape[i] > 1 && tensor->strides[i] != expected) return 0;
        expected *= (tensor->shape[i] > 0) ? tensor->shape[i] : 1;
    }
    return 1;
}

MPY_API uint64_t marrow_py_from_dlpack(DLManagedTensor* managed) {
    if (!managed) return 0u;
    const DLTensor* dt = &managed->dl_tensor;
    int32_t valid = (dt->device.device_type == K_DL_CPU) &&
                    (dt->dtype.code == K_DL_FLOAT && dt->dtype.bits == 32u && dt->dtype.lanes == 1u) &&
                    (dt->ndim >= 0 && dt->ndim <= MPY_MAX_RANK) &&
                    mpy_is_contiguous(dt);
    uint64_t out_h = 0u;
    if (valid) {
        const float* base = (const float*)((const uint8_t*)dt->data + dt->byte_offset);
        out_h = marrow_py_tensor_create_f32(base, dt->shape, dt->ndim);
    }
    if (managed->deleter) {
        managed->deleter(managed);
    }
    return out_h;
}
