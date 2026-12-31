/* Portable C99 stateful tensor handles and DLPack C ABI bridge for marrow_py. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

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
    DLManagedTensor* owned_dlpack;
} MpyTensorSlot;

typedef struct {
    uint64_t handle;
    int64_t shape[MPY_MAX_RANK];
    int64_t strides[MPY_MAX_RANK];
} MpyDlPackCtx;

static MpyTensorSlot g_slots[MPY_MAX_HANDLES];
static uint64_t g_live_handles = 0u;

#ifdef _WIN32
static SRWLOCK g_slots_lock = SRWLOCK_INIT;
static void mpy_lock(void) { AcquireSRWLockExclusive(&g_slots_lock); }
static void mpy_unlock(void) { ReleaseSRWLockExclusive(&g_slots_lock); }
#else
static pthread_mutex_t g_slots_lock = PTHREAD_MUTEX_INITIALIZER;
static void mpy_lock(void) { pthread_mutex_lock(&g_slots_lock); }
static void mpy_unlock(void) { pthread_mutex_unlock(&g_slots_lock); }
#endif

static int32_t mpy_find_free_slot(void) {
    for (int32_t i = 0; i < MPY_MAX_HANDLES; ++i) {
        if (!g_slots[i].active) return i;
    }
    return -1;
}

static int32_t mpy_compute_numel_checked(const int64_t* shape, int32_t ndim, uint64_t* out_numel) {
    uint64_t total = 1u;
    const uint64_t max_elems = (uint64_t)SIZE_MAX / sizeof(float);
    for (int32_t i = 0; i < ndim; ++i) {
        if (shape[i] < 0) return -1;
        uint64_t d = (uint64_t)shape[i];
        if (d == 0u) {
            total = 0u;
        } else if (total > max_elems / d) {
            return -1;
        } else {
            total *= d;
        }
    }
    *out_numel = total;
    return 0;
}

static MpyTensorSlot* mpy_get_slot_locked(uint64_t handle) {
    if (handle == 0u || handle > (uint64_t)MPY_MAX_HANDLES) return NULL;
    MpyTensorSlot* slot = &g_slots[handle - 1u];
    return slot->active ? slot : NULL;
}

static DLManagedTensor* mpy_release_slot_locked(uint64_t handle) {
    MpyTensorSlot* slot = mpy_get_slot_locked(handle);
    if (!slot) return NULL;
    slot->ref_count -= 1;
    DLManagedTensor* to_delete = NULL;
    if (slot->ref_count <= 0) {
        to_delete = slot->owned_dlpack;
        if (!to_delete && slot->data) {
            free(slot->data);
        }
        slot->data = NULL;
        slot->owned_dlpack = NULL;
        slot->active = 0;
        slot->ref_count = 0;
        slot->ndim = 0;
        slot->numel = 0u;
        if (g_live_handles > 0u) g_live_handles -= 1u;
    }
    return to_delete;
}

static void mpy_release_slot(uint64_t handle) {
    mpy_lock();
    DLManagedTensor* to_delete = mpy_release_slot_locked(handle);
    mpy_unlock();
    if (to_delete && to_delete->deleter) {
        to_delete->deleter(to_delete);
    }
}

MPY_API uint64_t marrow_py_live_handles(void) {
    mpy_lock();
    uint64_t n = g_live_handles;
    mpy_unlock();
    return n;
}

MPY_API uint64_t marrow_py_tensor_create_f32(const float* data, const int64_t* shape, int32_t ndim) {
    if (ndim < 0 || ndim > MPY_MAX_RANK || (ndim > 0 && !shape)) return 0u;
    uint64_t numel = 0u;
    if (mpy_compute_numel_checked(shape, ndim, &numel) != 0) return 0u;
    float* buf = NULL;
    if (numel > 0u) {
        buf = (float*)malloc((size_t)numel * sizeof(float));
        if (!buf) return 0u;
        if (data) memcpy(buf, data, (size_t)numel * sizeof(float));
        else memset(buf, 0, (size_t)numel * sizeof(float));
    }
    mpy_lock();
    int32_t idx = mpy_find_free_slot();
    if (idx < 0) {
        mpy_unlock();
        free(buf);
        return 0u;
    }
    MpyTensorSlot* slot = &g_slots[idx];
    slot->active = 1;
    slot->ref_count = 1;
    slot->ndim = ndim;
    slot->numel = numel;
    slot->data = buf;
    slot->owned_dlpack = NULL;
    for (int32_t i = 0; i < ndim; ++i) slot->shape[i] = shape[i];
    g_live_handles += 1u;
    mpy_unlock();
    return (uint64_t)(idx + 1);
}

MPY_API void marrow_py_tensor_free(uint64_t handle) {
    mpy_release_slot(handle);
}

MPY_API int32_t marrow_py_tensor_ndim(uint64_t handle) {
    mpy_lock();
    MpyTensorSlot* slot = mpy_get_slot_locked(handle);
    int32_t nd = slot ? slot->ndim : -1;
    mpy_unlock();
    return nd;
}

MPY_API int32_t marrow_py_tensor_shape(uint64_t handle, int64_t* out_shape, int32_t max_rank) {
    mpy_lock();
    MpyTensorSlot* slot = mpy_get_slot_locked(handle);
    if (!slot || !out_shape || max_rank < slot->ndim) {
        mpy_unlock();
        return -1;
    }
    int32_t nd = slot->ndim;
    for (int32_t i = 0; i < nd; ++i) out_shape[i] = slot->shape[i];
    mpy_unlock();
    return nd;
}

MPY_API int32_t marrow_py_tensor_copy_f32(uint64_t handle, float* out_data, uint64_t max_numel) {
    mpy_lock();
    MpyTensorSlot* slot = mpy_get_slot_locked(handle);
    if (!slot || max_numel < slot->numel) {
        mpy_unlock();
        return -1;
    }
    if (slot->numel > 0u && out_data && slot->data) {
        memcpy(out_data, slot->data, (size_t)slot->numel * sizeof(float));
    }
    mpy_unlock();
    return 0;
}

MPY_API uint64_t marrow_py_tensor_add(uint64_t lhs_handle, uint64_t rhs_handle) {
    mpy_lock();
    MpyTensorSlot* lhs = mpy_get_slot_locked(lhs_handle);
    MpyTensorSlot* rhs = mpy_get_slot_locked(rhs_handle);
    if (!lhs || !rhs || lhs->ndim != rhs->ndim || lhs->numel != rhs->numel) {
        mpy_unlock();
        return 0u;
    }
    int64_t shape[MPY_MAX_RANK];
    int32_t ndim = lhs->ndim;
    uint64_t numel = lhs->numel;
    for (int32_t i = 0; i < ndim; ++i) {
        if (lhs->shape[i] != rhs->shape[i]) {
            mpy_unlock();
            return 0u;
        }
        shape[i] = lhs->shape[i];
    }
    lhs->ref_count += 1;
    rhs->ref_count += 1;
    float* ld = lhs->data;
    float* rd = rhs->data;
    mpy_unlock();
    uint64_t out_h = marrow_py_tensor_create_f32(NULL, shape, ndim);
    if (out_h != 0u) {
        mpy_lock();
        MpyTensorSlot* out = mpy_get_slot_locked(out_h);
        if (out) {
            for (uint64_t i = 0u; i < numel; ++i) out->data[i] = ld[i] + rd[i];
        }
        mpy_unlock();
    }
    mpy_release_slot(lhs_handle);
    mpy_release_slot(rhs_handle);
    return out_h;
}

MPY_API uint64_t marrow_py_tensor_matmul(uint64_t lhs_handle, uint64_t rhs_handle) {
    mpy_lock();
    MpyTensorSlot* lhs = mpy_get_slot_locked(lhs_handle);
    MpyTensorSlot* rhs = mpy_get_slot_locked(rhs_handle);
    if (!lhs || !rhs || lhs->ndim != 2 || rhs->ndim != 2) {
        mpy_unlock();
        return 0u;
    }
    int64_t m = lhs->shape[0];
    int64_t k = lhs->shape[1];
    int64_t rk = rhs->shape[0];
    int64_t n = rhs->shape[1];
    if (k != rk || m < 0 || k < 0 || n < 0) {
        mpy_unlock();
        return 0u;
    }
    lhs->ref_count += 1;
    rhs->ref_count += 1;
    float* ld = lhs->data;
    float* rd = rhs->data;
    mpy_unlock();
    int64_t out_shape[2] = { m, n };
    uint64_t out_h = marrow_py_tensor_create_f32(NULL, out_shape, 2);
    if (out_h != 0u) {
        mpy_lock();
        MpyTensorSlot* out = mpy_get_slot_locked(out_h);
        if (out) {
            for (int64_t row = 0; row < m; ++row) {
                for (int64_t col = 0; col < n; ++col) {
                    float acc = 0.0f;
                    for (int64_t inner = 0; inner < k; ++inner) {
                        acc += ld[row * k + inner] * rd[inner * n + col];
                    }
                    out->data[row * n + col] = acc;
                }
            }
        }
        mpy_unlock();
    }
    mpy_release_slot(lhs_handle);
    mpy_release_slot(rhs_handle);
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

MPY_API void marrow_py_dlpack_release(DLManagedTensor* managed) {
    if (managed && managed->deleter) managed->deleter(managed);
}

MPY_API DLManagedTensor* marrow_py_to_dlpack(uint64_t handle) {
    DLManagedTensor* managed = (DLManagedTensor*)calloc(1, sizeof(DLManagedTensor));
    MpyDlPackCtx* ctx = (MpyDlPackCtx*)calloc(1, sizeof(MpyDlPackCtx));
    if (!managed || !ctx) {
        free(managed);
        free(ctx);
        return NULL;
    }
    mpy_lock();
    MpyTensorSlot* slot = mpy_get_slot_locked(handle);
    if (!slot) {
        mpy_unlock();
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
    mpy_unlock();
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
    uint64_t numel = 0u;
    int32_t valid = (dt->device.device_type == K_DL_CPU) &&
                    (dt->dtype.code == K_DL_FLOAT && dt->dtype.bits == 32u && dt->dtype.lanes == 1u) &&
                    (dt->ndim >= 0 && dt->ndim <= MPY_MAX_RANK) &&
                    (dt->ndim == 0 || dt->shape != NULL) &&
                    mpy_is_contiguous(dt) &&
                    (mpy_compute_numel_checked(dt->shape, dt->ndim, &numel) == 0);
    if (!valid || (numel > 0u && !dt->data)) {
        if (managed->deleter) managed->deleter(managed);
        return 0u;
    }
    mpy_lock();
    int32_t idx = mpy_find_free_slot();
    if (idx < 0) {
        mpy_unlock();
        if (managed->deleter) managed->deleter(managed);
        return 0u;
    }
    MpyTensorSlot* slot = &g_slots[idx];
    slot->active = 1;
    slot->ref_count = 1;
    slot->ndim = dt->ndim;
    slot->numel = numel;
    slot->data = (numel > 0u) ? (float*)((uint8_t*)dt->data + dt->byte_offset) : NULL;
    slot->owned_dlpack = managed;
    for (int32_t i = 0; i < dt->ndim; ++i) slot->shape[i] = dt->shape[i];
    g_live_handles += 1u;
    mpy_unlock();
    return (uint64_t)(idx + 1);
}
