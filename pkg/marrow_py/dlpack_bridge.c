/* Portable C99 stateful tensor handles and DLPack C ABI bridge for marrow_py. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#endif

#if defined(_WIN32)
#define MPY_API __declspec(dllexport)
#else
#define MPY_API __attribute__((visibility("default")))
#endif

#define K_DL_CPU 1
#define K_DL_CUDA 2
#define K_DL_FLOAT 2
#define MPY_INIT_HANDLES 1024
#define MPY_MAX_RANK 8
#define MPY_MM_TILE 64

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
    uint32_t gen;
    int32_t device_type;
    int32_t device_id;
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

static MpyTensorSlot* g_slots = NULL;
static int32_t g_slots_cap = 0;
static uint64_t g_live_handles = 0u;

typedef int32_t (*mpy_cuMemcpyDtoH_t)(void*, uint64_t, size_t);
typedef int32_t (*mpy_cuCtxSynchronize_t)(void);
typedef int (*mpy_pycapsule_is_valid_t)(void*, const char*);
typedef void* (*mpy_pycapsule_get_ptr_t)(void*, const char*);
static mpy_cuMemcpyDtoH_t g_cu_d2h = NULL;
static mpy_cuCtxSynchronize_t g_cu_sync = NULL;
static int32_t g_cu_tried = 0;
static mpy_pycapsule_is_valid_t g_py_cap_is_valid = NULL;
static mpy_pycapsule_get_ptr_t g_py_cap_get_ptr = NULL;

#ifdef _WIN32
static SRWLOCK g_slots_lock = SRWLOCK_INIT;
static void mpy_lock(void) { AcquireSRWLockExclusive(&g_slots_lock); }
static void mpy_unlock(void) { ReleaseSRWLockExclusive(&g_slots_lock); }
#else
static pthread_mutex_t g_slots_lock = PTHREAD_MUTEX_INITIALIZER;
static void mpy_lock(void) { pthread_mutex_lock(&g_slots_lock); }
static void mpy_unlock(void) { pthread_mutex_unlock(&g_slots_lock); }
#endif

static int32_t mpy_ensure_cuda_copy(mpy_cuMemcpyDtoH_t* out_d2h, mpy_cuCtxSynchronize_t* out_sync) {
    mpy_lock();
    if (!g_cu_tried) {
        g_cu_tried = 1;
#ifdef _WIN32
        HMODULE mod = LoadLibraryA("nvcuda.dll");
        if (mod) {
            g_cu_d2h = (mpy_cuMemcpyDtoH_t)GetProcAddress(mod, "cuMemcpyDtoH_v2");
            g_cu_sync = (mpy_cuCtxSynchronize_t)GetProcAddress(mod, "cuCtxSynchronize");
        }
#else
        void* mod = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (mod) {
            g_cu_d2h = (mpy_cuMemcpyDtoH_t)dlsym(mod, "cuMemcpyDtoH_v2");
            g_cu_sync = (mpy_cuCtxSynchronize_t)dlsym(mod, "cuCtxSynchronize");
        }
#endif
    }
    mpy_cuMemcpyDtoH_t d2h = g_cu_d2h;
    mpy_cuCtxSynchronize_t sync = g_cu_sync;
    mpy_unlock();
    if (out_d2h) *out_d2h = d2h;
    if (out_sync) *out_sync = sync;
    return d2h ? 0 : -1;
}

static uint64_t mpy_encode_handle(int32_t idx, uint32_t gen) {
    return ((uint64_t)gen << 32) | (uint64_t)(uint32_t)(idx + 1);
}

static int32_t mpy_ensure_slots_locked(void) {
    if (g_slots && g_slots_cap > 0) return 0;
    MpyTensorSlot* arr = (MpyTensorSlot*)calloc((size_t)MPY_INIT_HANDLES, sizeof(MpyTensorSlot));
    if (!arr) return -1;
    for (int32_t i = 0; i < MPY_INIT_HANDLES; ++i) arr[i].gen = 1u;
    g_slots = arr;
    g_slots_cap = MPY_INIT_HANDLES;
    return 0;
}

static int32_t mpy_find_free_slot_locked(void) {
    if (mpy_ensure_slots_locked() != 0) return -1;
    for (int32_t i = 0; i < g_slots_cap; ++i) {
        if (!g_slots[i].active) return i;
    }
    int32_t new_cap = g_slots_cap * 2;
    if (new_cap <= g_slots_cap) return -1;
    MpyTensorSlot* grown = (MpyTensorSlot*)realloc(g_slots, (size_t)new_cap * sizeof(MpyTensorSlot));
    if (!grown) return -1;
    memset(grown + g_slots_cap, 0, (size_t)(new_cap - g_slots_cap) * sizeof(MpyTensorSlot));
    for (int32_t i = g_slots_cap; i < new_cap; ++i) grown[i].gen = 1u;
    int32_t idx = g_slots_cap;
    g_slots = grown;
    g_slots_cap = new_cap;
    return idx;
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
    if (handle == 0u || !g_slots) return NULL;
    uint32_t raw_idx = (uint32_t)(handle & 0xFFFFFFFFu);
    uint32_t gen = (uint32_t)(handle >> 32);
    if (raw_idx == 0u || gen == 0u) return NULL;
    uint32_t idx = raw_idx - 1u;
    if (idx >= (uint32_t)g_slots_cap) return NULL;
    MpyTensorSlot* slot = &g_slots[idx];
    if (!slot->active || slot->gen != gen) return NULL;
    return slot;
}

static DLManagedTensor* mpy_release_slot_locked(uint64_t handle) {
    MpyTensorSlot* slot = mpy_get_slot_locked(handle);
    if (!slot) return NULL;
    slot->ref_count -= 1;
    DLManagedTensor* to_delete = NULL;
    if (slot->ref_count <= 0) {
        to_delete = slot->owned_dlpack;
        if (!to_delete && slot->data && slot->device_type == K_DL_CPU) {
            free(slot->data);
        }
        slot->data = NULL;
        slot->owned_dlpack = NULL;
        slot->active = 0;
        slot->ref_count = 0;
        slot->ndim = 0;
        slot->numel = 0u;
        slot->device_type = K_DL_CPU;
        slot->device_id = 0;
        slot->gen += 1u;
        if (slot->gen == 0u) slot->gen = 1u;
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
    int32_t idx = mpy_find_free_slot_locked();
    if (idx < 0) {
        mpy_unlock();
        free(buf);
        return 0u;
    }
    MpyTensorSlot* slot = &g_slots[idx];
    if (slot->gen == 0u) slot->gen = 1u;
    slot->active = 1;
    slot->ref_count = 1;
    slot->device_type = K_DL_CPU;
    slot->device_id = 0;
    slot->ndim = ndim;
    slot->numel = numel;
    slot->data = buf;
    slot->owned_dlpack = NULL;
    for (int32_t i = 0; i < ndim; ++i) slot->shape[i] = shape[i];
    uint64_t handle = mpy_encode_handle(idx, slot->gen);
    g_live_handles += 1u;
    mpy_unlock();
    return handle;
}

MPY_API void marrow_py_tensor_free(uint64_t handle) {
    mpy_release_slot(handle);
}

MPY_API int32_t marrow_py_tensor_device(uint64_t handle, int32_t* out_type, int32_t* out_id) {
    if (!out_type || !out_id) return -1;
    mpy_lock();
    MpyTensorSlot* slot = mpy_get_slot_locked(handle);
    if (!slot) {
        mpy_unlock();
        return -1;
    }
    *out_type = slot->device_type;
    *out_id = slot->device_id;
    mpy_unlock();
    return 0;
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
    int32_t dev_type = slot->device_type;
    uint64_t numel = slot->numel;
    float* ptr = slot->data;
    slot->ref_count += 1;
    mpy_unlock();
    int32_t rc = 0;
    if (numel > 0u) {
        if (!out_data || !ptr) {
            rc = -1;
        } else if (dev_type == K_DL_CPU) {
            memcpy(out_data, ptr, (size_t)numel * sizeof(float));
        } else if (dev_type == K_DL_CUDA) {
            mpy_cuMemcpyDtoH_t d2h = NULL;
            mpy_cuCtxSynchronize_t sync = NULL;
            if (mpy_ensure_cuda_copy(&d2h, &sync) != 0) {
                rc = -2;
            } else {
                if (sync) (void)sync();
                rc = d2h(out_data, (uint64_t)(uintptr_t)ptr, (size_t)numel * sizeof(float));
            }
        } else {
            rc = -3;
        }
    }
    mpy_release_slot(handle);
    return rc;
}

MPY_API uint64_t marrow_py_tensor_add(uint64_t lhs_handle, uint64_t rhs_handle) {
    mpy_lock();
    MpyTensorSlot* lhs = mpy_get_slot_locked(lhs_handle);
    MpyTensorSlot* rhs = mpy_get_slot_locked(rhs_handle);
    if (!lhs || !rhs || lhs->device_type != K_DL_CPU || rhs->device_type != K_DL_CPU ||
        lhs->ndim != rhs->ndim || lhs->numel != rhs->numel) {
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
        float* od = out ? out->data : NULL;
        mpy_unlock();
        if (od && numel > 0u) {
            for (uint64_t i = 0u; i < numel; ++i) od[i] = ld[i] + rd[i];
        }
    }
    mpy_release_slot(lhs_handle);
    mpy_release_slot(rhs_handle);
    return out_h;
}

MPY_API uint64_t marrow_py_tensor_matmul(uint64_t lhs_handle, uint64_t rhs_handle) {
    mpy_lock();
    MpyTensorSlot* lhs = mpy_get_slot_locked(lhs_handle);
    MpyTensorSlot* rhs = mpy_get_slot_locked(rhs_handle);
    if (!lhs || !rhs || lhs->device_type != K_DL_CPU || rhs->device_type != K_DL_CPU ||
        lhs->ndim != 2 || rhs->ndim != 2) {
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
        float* od = out ? out->data : NULL;
        mpy_unlock();
        if (od && m > 0 && n > 0 && k > 0) {
            /* Cache-blocked 64x64 ikj tiling for contiguous spatial locality. */
            for (int64_t i0 = 0; i0 < m; i0 += MPY_MM_TILE) {
                int64_t i_end = (i0 + MPY_MM_TILE < m) ? (i0 + MPY_MM_TILE) : m;
                for (int64_t p0 = 0; p0 < k; p0 += MPY_MM_TILE) {
                    int64_t p_end = (p0 + MPY_MM_TILE < k) ? (p0 + MPY_MM_TILE) : k;
                    for (int64_t j0 = 0; j0 < n; j0 += MPY_MM_TILE) {
                        int64_t j_end = (j0 + MPY_MM_TILE < n) ? (j0 + MPY_MM_TILE) : n;
                        for (int64_t i = i0; i < i_end; ++i) {
                            float* oc = od + i * n;
                            const float* la = ld + i * k;
                            for (int64_t p = p0; p < p_end; ++p) {
                                float a_ip = la[p];
                                const float* rb = rd + p * n;
                                for (int64_t j = j0; j < j_end; ++j) {
                                    oc[j] += a_ip * rb[j];
                                }
                            }
                        }
                    }
                }
            }
        }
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

MPY_API void marrow_py_register_capsule_api(void* is_valid_fn, void* get_ptr_fn) {
    mpy_lock();
    g_py_cap_is_valid = (mpy_pycapsule_is_valid_t)is_valid_fn;
    g_py_cap_get_ptr = (mpy_pycapsule_get_ptr_t)get_ptr_fn;
    mpy_unlock();
}

MPY_API void marrow_py_dlpack_capsule_destructor(void* capsule) {
    if (!capsule) return;
    mpy_lock();
    mpy_pycapsule_is_valid_t is_valid = g_py_cap_is_valid;
    mpy_pycapsule_get_ptr_t get_ptr = g_py_cap_get_ptr;
    mpy_unlock();
    if (!is_valid || !get_ptr) return;
    if (is_valid(capsule, "dltensor")) {
        DLManagedTensor* managed = (DLManagedTensor*)get_ptr(capsule, "dltensor");
        if (managed && managed->deleter) {
            managed->deleter(managed);
        }
    }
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
    managed->dl_tensor.device.device_type = slot->device_type;
    managed->dl_tensor.device.device_id = slot->device_id;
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

static int32_t mpy_is_contiguous(const DLTensor* tensor, uint64_t numel) {
    if (numel == 0u || !tensor->strides) return 1;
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
    int32_t dev_ok = (dt->device.device_type == K_DL_CPU || dt->device.device_type == K_DL_CUDA);
    int32_t valid = dev_ok &&
                    (dt->dtype.code == K_DL_FLOAT && dt->dtype.bits == 32u && dt->dtype.lanes == 1u) &&
                    (dt->ndim >= 0 && dt->ndim <= MPY_MAX_RANK) &&
                    (dt->ndim == 0 || dt->shape != NULL) &&
                    ((dt->byte_offset % sizeof(float)) == 0u) &&
                    (mpy_compute_numel_checked(dt->shape, dt->ndim, &numel) == 0) &&
                    mpy_is_contiguous(dt, numel);
    if (!valid || (numel > 0u && !dt->data)) {
        if (managed->deleter) managed->deleter(managed);
        return 0u;
    }
    mpy_lock();
    int32_t idx = mpy_find_free_slot_locked();
    if (idx < 0) {
        mpy_unlock();
        if (managed->deleter) managed->deleter(managed);
        return 0u;
    }
    MpyTensorSlot* slot = &g_slots[idx];
    if (slot->gen == 0u) slot->gen = 1u;
    slot->active = 1;
    slot->ref_count = 1;
    slot->device_type = dt->device.device_type;
    slot->device_id = dt->device.device_id;
    slot->ndim = dt->ndim;
    slot->numel = numel;
    slot->data = (numel > 0u) ? (float*)((uint8_t*)dt->data + dt->byte_offset) : NULL;
    slot->owned_dlpack = managed;
    for (int32_t i = 0; i < dt->ndim; ++i) slot->shape[i] = dt->shape[i];
    uint64_t handle = mpy_encode_handle(idx, slot->gen);
    g_live_handles += 1u;
    mpy_unlock();
    return handle;
}
