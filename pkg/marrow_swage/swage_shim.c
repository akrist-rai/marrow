/*
 * Dynamic C ABI bridge for swage_native.dll / libswage_native.so.
 * Zero link-time dependency on swage; resolves via explicit path, SWAGE_NATIVE_LIB,
 * executable directory, or default swage cache/build directories.
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#define SWAGE_API __declspec(dllexport)
#define LIB_NAME "swage_native.dll"
#else
#define _GNU_SOURCE
#include <dlfcn.h>
#include <unistd.h>
#define SWAGE_API __attribute__((visibility("default")))
#define LIB_NAME "libswage_native.so"
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef const char* (*fn_lm_identity_t)(int32_t*);
typedef int32_t (*fn_lm_has_vendor_t)(void);
typedef int32_t (*fn_lm_supports_qk_norm_t)(void);
typedef const char* (*fn_lm_create_v13_t)(
    void**, const int32_t*, size_t, int32_t, const float*, float, float, float,
    int32_t, int32_t, void*, int32_t, int32_t, int32_t, float, int32_t, int32_t, int32_t, int32_t
);
typedef const char* (*fn_lm_create_v7_t)(
    void**, const int32_t*, size_t, int32_t, const float*, float, float, float,
    int32_t, int32_t, void*
);
typedef const char* (*fn_lm_tensor_v2_t)(void*, int32_t, void*, int32_t, int32_t, int32_t);
typedef const char* (*fn_lm_packed_v2_t)(void*, void*, size_t, int32_t);
typedef const char* (*fn_lm_check_base_t)(void*);
typedef int32_t (*fn_lm_nf4_count_t)(void*);
typedef const char* (*fn_lm_prefill_t)(void*, const int32_t*, int32_t, float*);
typedef const char* (*fn_lm_decode_step_t)(void*, int32_t, float*);
typedef const char* (*fn_lm_decode_step_greedy_t)(void*, int32_t, int32_t*);
typedef int32_t (*fn_lm_kv_len_t)(void*);
typedef const char* (*fn_lm_kv_truncate_t)(void*, int32_t);
typedef const char* (*fn_lm_set_arch_options_t)(
    void*, int32_t, int32_t, float, int32_t, const int32_t*, const float*, int32_t, int32_t
);
typedef const char* (*fn_lm_set_lora_enabled_t)(void*, int32_t);
typedef void (*fn_lm_close_t)(void*);

typedef struct {
    void* h;
    int32_t layers;
    int32_t layer_base_slots;
    int32_t layer_swage_slots;
    int32_t q_after_offset;
} SwageWrap;

static int g_sw_loaded = 0;
static char g_sw_path[1024];
static char g_sw_err[1024];
#ifdef _WIN32
static HMODULE g_sw_mod = NULL;
#else
static void* g_sw_mod = NULL;
#endif

static fn_lm_identity_t g_fn_identity = NULL;
static fn_lm_has_vendor_t g_fn_has_vendor = NULL;
static fn_lm_supports_qk_norm_t g_fn_supports_qk_norm = NULL;
static fn_lm_create_v13_t g_fn_create_v13 = NULL;
static fn_lm_create_v7_t g_fn_create_v7 = NULL;
static fn_lm_tensor_v2_t g_fn_tensor_v2 = NULL;
static fn_lm_packed_v2_t g_fn_packed_v2 = NULL;
static fn_lm_check_base_t g_fn_check_base = NULL;
static fn_lm_nf4_count_t g_fn_nf4_count = NULL;
static fn_lm_prefill_t g_fn_prefill = NULL;
static fn_lm_decode_step_t g_fn_decode_step = NULL;
static fn_lm_decode_step_greedy_t g_fn_decode_greedy = NULL;
static fn_lm_kv_len_t g_fn_kv_len = NULL;
static fn_lm_kv_truncate_t g_fn_kv_truncate = NULL;
static fn_lm_set_arch_options_t g_fn_set_arch = NULL;
static fn_lm_set_lora_enabled_t g_fn_set_lora = NULL;
static fn_lm_close_t g_fn_close = NULL;

static void sw_set_err(const char* msg) {
    if (!msg) { g_sw_err[0] = '\0'; return; }
    snprintf(g_sw_err, sizeof(g_sw_err), "%s", msg);
}

static int sw_file_exists(const char* path) {
    if (!path || !path[0]) return 0;
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static void* sw_sym(const char* name) {
#ifdef _WIN32
    return g_sw_mod ? (void*)GetProcAddress(g_sw_mod, name) : NULL;
#else
    return g_sw_mod ? dlsym(g_sw_mod, name) : NULL;
#endif
}

#ifdef _WIN32
static void sw_add_dll_dir_utf8(const char* dir_utf8) {
    if (!dir_utf8 || !dir_utf8[0]) return;
    wchar_t wdir[1024];
    int n = MultiByteToWideChar(CP_UTF8, 0, dir_utf8, -1, wdir, 1024);
    if (n > 0) {
        SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        AddDllDirectory(wdir);
    }
}

static int sw_open_lib(const char* path) {
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s", path);
    char* slash = strrchr(dir, '\\');
    char* fslash = strrchr(dir, '/');
    if (fslash && (!slash || fslash > slash)) slash = fslash;
    if (slash) {
        *slash = '\0';
        sw_add_dll_dir_utf8(dir);
    }
    const char* cuda_path = getenv("CUDA_PATH");
    if (cuda_path && cuda_path[0]) {
        char cbin[1024];
        snprintf(cbin, sizeof(cbin), "%s\\bin\\x64", cuda_path);
        sw_add_dll_dir_utf8(cbin);
        snprintf(cbin, sizeof(cbin), "%s\\bin", cuda_path);
        sw_add_dll_dir_utf8(cbin);
    }
    wchar_t wpath[1024];
    if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 1024) <= 0) {
        sw_set_err("invalid UTF-8 library path");
        return -2;
    }
    HMODULE mod = LoadLibraryExW(wpath, NULL, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
    if (!mod) {
        char msg[256];
        snprintf(msg, sizeof(msg), "LoadLibraryExW failed err=%lu", (unsigned long)GetLastError());
        sw_set_err(msg);
        return -3;
    }
    g_sw_mod = mod;
    return 0;
}
#else
static int sw_open_lib(const char* path) {
    void* mod = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!mod) {
        sw_set_err(dlerror());
        return -3;
    }
    g_sw_mod = mod;
    return 0;
}
#endif

static int sw_resolve_exe_sibling(char* out, size_t out_cap) {
    char exe[1024];
    exe[0] = '\0';
#ifdef _WIN32
    DWORD len = GetModuleFileNameA(NULL, exe, (DWORD)sizeof(exe));
    if (len == 0 || len >= sizeof(exe)) return 0;
    char* sep = strrchr(exe, '\\');
    char* fsep = strrchr(exe, '/');
    if (fsep && (!sep || fsep > sep)) sep = fsep;
    if (!sep) return 0;
    *sep = '\0';
    snprintf(out, out_cap, "%s\\%s", exe, LIB_NAME);
#else
    ssize_t len = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (len <= 0) return 0;
    exe[len] = '\0';
    char* sep = strrchr(exe, '/');
    if (!sep) return 0;
    *sep = '\0';
    snprintf(out, out_cap, "%s/%s", exe, LIB_NAME);
#endif
    return 1;
}

static int sw_try_load_path(const char* path) {
    if (!sw_file_exists(path)) return -1;
    if (sw_open_lib(path) != 0) return -3;
    g_fn_identity = (fn_lm_identity_t)sw_sym("lm_identity");
    g_fn_has_vendor = (fn_lm_has_vendor_t)sw_sym("lm_has_vendor");
    g_fn_supports_qk_norm = (fn_lm_supports_qk_norm_t)sw_sym("lm_supports_qk_norm");
    g_fn_create_v13 = (fn_lm_create_v13_t)sw_sym("lm_create_v13");
    g_fn_create_v7 = (fn_lm_create_v7_t)sw_sym("lm_create_v7");
    g_fn_tensor_v2 = (fn_lm_tensor_v2_t)sw_sym("lm_tensor_v2");
    g_fn_packed_v2 = (fn_lm_packed_v2_t)sw_sym("lm_packed_v2");
    g_fn_check_base = (fn_lm_check_base_t)sw_sym("lm_check_base");
    g_fn_nf4_count = (fn_lm_nf4_count_t)sw_sym("lm_nf4_count");
    g_fn_prefill = (fn_lm_prefill_t)sw_sym("lm_prefill");
    g_fn_decode_step = (fn_lm_decode_step_t)sw_sym("lm_decode_step");
    g_fn_decode_greedy = (fn_lm_decode_step_greedy_t)sw_sym("lm_decode_step_greedy");
    g_fn_kv_len = (fn_lm_kv_len_t)sw_sym("lm_kv_len");
    g_fn_kv_truncate = (fn_lm_kv_truncate_t)sw_sym("lm_kv_truncate");
    g_fn_set_arch = (fn_lm_set_arch_options_t)sw_sym("lm_set_arch_options");
    g_fn_set_lora = (fn_lm_set_lora_enabled_t)sw_sym("lm_set_lora_enabled");
    g_fn_close = (fn_lm_close_t)sw_sym("lm_close");
    if (!g_fn_identity || !g_fn_create_v7 || !g_fn_tensor_v2 || !g_fn_close) {
#ifdef _WIN32
        FreeLibrary(g_sw_mod);
#else
        dlclose(g_sw_mod);
#endif
        g_sw_mod = NULL;
        sw_set_err("swage library missing required symbols");
        return -4;
    }
    snprintf(g_sw_path, sizeof(g_sw_path), "%s", path);
    sw_set_err("");
    g_sw_loaded = 1;
    return 0;
}

SWAGE_API int32_t marrow_swage_load(const uint8_t* explicit_ptr, uint64_t explicit_len) {
    if (g_sw_loaded) return 0;
    if (explicit_ptr && explicit_len > 0) {
        if (explicit_len >= 1024u) {
            sw_set_err("explicit swage library path too long");
            return -1;
        }
        char buf[1024];
        memcpy(buf, explicit_ptr, (size_t)explicit_len);
        buf[explicit_len] = '\0';
        int rc = sw_try_load_path(buf);
        if (rc == 0) return 0;
        if (rc != -1) return rc;
        sw_set_err("explicit swage library path not found");
        return -1;
    }
    const char* env_p = getenv("SWAGE_NATIVE_LIB");
    if (env_p && env_p[0]) {
        int rc = sw_try_load_path(env_p);
        if (rc == 0) return 0;
        if (rc != -1) return rc;
        sw_set_err("SWAGE_NATIVE_LIB path not found");
        return -1;
    }
    char cand[1024];
    if (sw_resolve_exe_sibling(cand, sizeof(cand)) && sw_try_load_path(cand) == 0) return 0;
#ifdef _WIN32
    const char* home = getenv("USERPROFILE");
    if (home && home[0]) {
        snprintf(cand, sizeof(cand), "%s\\Documents\\swage\\build\\native\\%s", home, LIB_NAME);
        if (sw_try_load_path(cand) == 0) return 0;
        snprintf(cand, sizeof(cand), "%s\\.cache\\swage\\native\\%s", home, LIB_NAME);
        if (sw_try_load_path(cand) == 0) return 0;
    }
#else
    const char* home = getenv("HOME");
    if (home && home[0]) {
        snprintf(cand, sizeof(cand), "%s/Documents/swage/build/native/%s", home, LIB_NAME);
        if (sw_try_load_path(cand) == 0) return 0;
        snprintf(cand, sizeof(cand), "%s/swage/build/native/%s", home, LIB_NAME);
        if (sw_try_load_path(cand) == 0) return 0;
        snprintf(cand, sizeof(cand), "%s/.cache/swage/native/%s", home, LIB_NAME);
        if (sw_try_load_path(cand) == 0) return 0;
    }
#endif
    sw_set_err("swage_native library not found in SWAGE_NATIVE_LIB, exe dir, or default cache/build dirs");
    return -1;
}

SWAGE_API int32_t marrow_swage_is_loaded(void) { return g_sw_loaded; }

SWAGE_API int32_t marrow_swage_loaded_path(uint8_t* dst, uint64_t cap, uint64_t* out_len) {
    size_t n = strlen(g_sw_path);
    if (out_len) *out_len = (uint64_t)n;
    if (dst && cap > 0) {
        size_t cp = n < (size_t)cap ? n : (size_t)cap;
        memcpy(dst, g_sw_path, cp);
    }
    return g_sw_loaded ? 0 : -1;
}

SWAGE_API int32_t marrow_swage_last_error(uint8_t* dst, uint64_t cap, uint64_t* out_len) {
    size_t n = strlen(g_sw_err);
    if (out_len) *out_len = (uint64_t)n;
    if (dst && cap > 0) {
        size_t cp = n < (size_t)cap ? n : (size_t)cap;
        memcpy(dst, g_sw_err, cp);
    }
    return 0;
}

SWAGE_API int32_t marrow_swage_identity(uint8_t* dst, uint64_t cap, uint64_t* out_len, int32_t* out_abi) {
    if (!g_sw_loaded || !g_fn_identity) return -1;
    int32_t key[9] = {0};
    const char* err = g_fn_identity(key);
    if (err != NULL) {
        sw_set_err(err);
        if (out_abi) *out_abi = 0;
        if (out_len) *out_len = 0;
        return -2;
    }
    if (out_abi) *out_abi = key[7];
    char ident[160];
    snprintf(ident, sizeof(ident), "sm_%d_sms_%d_drv_%d_rt_%d_lt_%d", key[7], key[8], key[4], key[5], key[6]);
    size_t n = strlen(ident);
    if (out_len) *out_len = (uint64_t)n;
    if (dst && cap > 0) {
        size_t cp = n < (size_t)cap ? n : (size_t)cap;
        memcpy(dst, ident, cp);
    }
    return 0;
}

SWAGE_API int32_t marrow_swage_has_vendor(void) {
    return (g_sw_loaded && g_fn_has_vendor) ? g_fn_has_vendor() : 0;
}

SWAGE_API int32_t marrow_swage_supports_qk_norm(void) {
    return (g_sw_loaded && g_fn_supports_qk_norm) ? g_fn_supports_qk_norm() : 0;
}

SWAGE_API int32_t marrow_swage_create(
    uint64_t* out_handle,
    const int32_t* cfg,
    uint64_t cfg_len,
    int32_t quant_mode,
    float rms_eps,
    float rope_theta,
    float attn_scale,
    int32_t max_seq,
    int32_t tied_emb,
    int32_t head_dim_override,
    int32_t qk_norm
) {
    (void)attn_scale;
    if (!g_sw_loaded || !cfg || cfg_len < 6u) return -1;
    /* cfg = [hidden, heads, kv_heads, intermediate, vocab, layers, qkv_bias_opt, quant_lm_head_opt] */
    int32_t hidden = cfg[0];
    int32_t heads = cfg[1];
    int32_t kv_heads = cfg[2];
    int32_t intermediate = cfg[3];
    int32_t vocab = cfg[4];
    int32_t layers = cfg[5];
    int32_t qkv_bias = (cfg_len > 6u) ? cfg[6] : 0;
    int32_t quantize_lm_head = (cfg_len > 7u) ? cfg[7] : 0;
    if (hidden <= 0 || heads <= 0 || kv_heads <= 0 || intermediate <= 0 || vocab <= 0 || layers <= 0 || max_seq <= 0) {
        sw_set_err("invalid swage model dimensions");
        return -2;
    }
    int32_t head_dim = (head_dim_override > 0) ? head_dim_override : (hidden / heads);
    if (head_dim <= 0) {
        sw_set_err("invalid swage head_dim");
        return -2;
    }
    size_t q_dim = (size_t)heads * (size_t)head_dim;
    size_t kv_dim = (size_t)kv_heads * (size_t)head_dim;
    size_t h_sz = (size_t)hidden;
    size_t ff_sz = (size_t)intermediate;
    size_t v_sz = (size_t)vocab;
    size_t per_layer = h_sz
        + q_dim * h_sz + kv_dim * h_sz + kv_dim * h_sz + h_sz * q_dim
        + (qk_norm ? (size_t)(2 * head_dim) : 0u)
        + (qkv_bias ? (q_dim + 2u * kv_dim) : 0u)
        + h_sz
        + ff_sz * h_sz + ff_sz * h_sz + h_sz * ff_sz;
    size_t frozen_count = v_sz * h_sz + (size_t)layers * per_layer + h_sz + (tied_emb ? 0u : (v_sz * h_sz));
    /* Dummy rank-1 LoRA on q_proj (target_mask = 1) avoids swage's 4x FP32 full-finetune buffers
     * and enables NF4 mode; disabled immediately via lm_set_lora_enabled(h, 0). */
    size_t trainable_count = (size_t)layers * (h_sz + q_dim);
    if (frozen_count == 0u || trainable_count == 0u || trainable_count >= (size_t)INT32_MAX) {
        sw_set_err("swage parameter count exceeds int32 limit");
        return -2;
    }

    int32_t layout[19];
    layout[0] = 1;                  /* batch */
    layout[1] = max_seq;            /* length */
    layout[2] = hidden;
    layout[3] = heads;
    layout[4] = kv_heads;
    layout[5] = intermediate;
    layout[6] = vocab;
    layout[7] = 1;                  /* dummy lora rank=1 for inference */
    layout[8] = layers;
    layout[9] = 1;                  /* bf16 */
    layout[10] = 1;                 /* flash */
    layout[11] = tied_emb ? 1 : 0;
    layout[12] = 0;                 /* checkpoint_blocks */
    layout[13] = qk_norm ? 2 : (qkv_bias ? 1 : 0);
    layout[14] = 0;                 /* native attention */
    layout[15] = 64;                /* workspace_mib */
    layout[16] = 0;                 /* storage_idx */
    layout[17] = 0;                 /* attention */
    layout[18] = quant_mode;        /* 0=BF16, 1=NF4 */

    size_t half_dim = (size_t)head_dim / 2u;
    size_t rope_len = (size_t)max_seq * (size_t)head_dim;
    float* rope = (float*)calloc(rope_len, sizeof(float));
    if (!rope) { sw_set_err("oom allocating swage rope"); return -2; }
    for (int32_t pos = 0; pos < max_seq; ++pos) {
        float* row = rope + (size_t)pos * (size_t)head_dim;
        for (size_t pair = 0; pair < half_dim; ++pair) {
            double freq = pow((double)rope_theta, -((double)(pair * 2u)) / (double)head_dim);
            double angle = (double)pos * freq;
            row[pair] = (float)cos(angle);
            row[pair + half_dim] = (float)sin(angle);
        }
    }

    void* h = NULL;
    const char* err = NULL;
    const float dummy_lr = 1.0e-4f;
    if (g_fn_create_v13) {
        err = g_fn_create_v13(&h, layout, frozen_count, (int32_t)trainable_count, rope, rms_eps, dummy_lr, 0.0f,
            1, 0, NULL, 0, 0, 1, 1.0f, 0, 0, head_dim, quantize_lm_head);
    } else if (g_fn_create_v7) {
        err = g_fn_create_v7(&h, layout, frozen_count, (int32_t)trainable_count, rope, rms_eps, dummy_lr, 0.0f,
            1, 0, NULL);
    } else {
        free(rope);
        sw_set_err("no lm_create symbol available");
        return -2;
    }
    free(rope);
    if (err) { sw_set_err(err); return -3; }
    if (g_fn_set_lora) {
        const char* lerr = g_fn_set_lora(h, 0);
        if (lerr) {
            g_fn_close(h);
            sw_set_err(lerr);
            return -3;
        }
    }
    SwageWrap* w = (SwageWrap*)malloc(sizeof(SwageWrap));
    if (!w) {
        g_fn_close(h);
        sw_set_err("oom allocating swage wrapper");
        return -2;
    }
    w->h = h;
    w->layers = layers;
    w->layer_base_slots = 9 + (qk_norm ? 2 : 0) + (qkv_bias ? 3 : 0);
    w->layer_swage_slots = w->layer_base_slots + 2;
    w->q_after_offset = 1 + (qkv_bias ? 1 : 0);
    /* swage checks p.loaded for every param including disabled dummy LoRA slots. */
    size_t max_lora = h_sz > q_dim ? h_sz : q_dim;
    float* zbuf = (float*)calloc(max_lora, sizeof(float));
    if (!zbuf) {
        free(w);
        g_fn_close(h);
        sw_set_err("oom allocating dummy lora buffer");
        return -2;
    }
    for (int32_t l = 0; l < layers; ++l) {
        int32_t la_slot = 1 + l * w->layer_swage_slots + w->q_after_offset + 1;
        const char* e1 = g_fn_tensor_v2(h, la_slot, (void*)zbuf, (int32_t)h_sz, 0, 4);
        const char* e2 = e1 ? e1 : g_fn_tensor_v2(h, la_slot + 1, (void*)zbuf, (int32_t)q_dim, 0, 4);
        if (e2) {
            free(zbuf);
            free(w);
            g_fn_close(h);
            sw_set_err(e2);
            return -3;
        }
    }
    free(zbuf);
    if (out_handle) *out_handle = (uint64_t)(uintptr_t)w;
    return 0;
}

SWAGE_API int32_t marrow_swage_tensor_v2(uint64_t handle, int32_t slot, const uint8_t* data, int32_t rows, int32_t cols, int32_t dtype_code) {
    if (!g_sw_loaded || !g_fn_tensor_v2 || !handle) return -1;
    SwageWrap* w = (SwageWrap*)(uintptr_t)handle;
    int32_t swage_slot = slot;
    int32_t layer_total = w->layers * w->layer_base_slots;
    if (slot >= 1 && slot < 1 + layer_total) {
        int32_t rel = slot - 1;
        int32_t layer = rel / w->layer_base_slots;
        int32_t within = rel % w->layer_base_slots;
        swage_slot = 1 + layer * w->layer_swage_slots + within + (within > w->q_after_offset ? 2 : 0);
    } else if (slot >= 1 + layer_total) {
        swage_slot = slot + 2 * w->layers;
    }
    if (rows <= 0 || cols < 0) {
        sw_set_err("invalid swage tensor dimensions");
        return -2;
    }
    int64_t count64 = (cols > 0) ? ((int64_t)rows * (int64_t)cols) : (int64_t)rows;
    if (count64 <= 0 || count64 > (int64_t)INT32_MAX) {
        sw_set_err("swage tensor element count exceeds int32 limit");
        return -2;
    }
    int32_t count = (int32_t)count64;
    const char* err = g_fn_tensor_v2(w->h, swage_slot, (void*)data, count, 0, dtype_code);
    if (err && dtype_code == 2 && strstr(err, "Mismatched tensor dtype") != NULL) {
        float* tmp = (float*)malloc((size_t)count * sizeof(float));
        if (!tmp) { sw_set_err("oom converting bf16 tensor to fp32"); return -2; }
        const uint16_t* src = (const uint16_t*)data;
        for (int32_t i = 0; i < count; ++i) {
            uint32_t u = ((uint32_t)src[i]) << 16;
            memcpy(&tmp[i], &u, sizeof(float));
        }
        err = g_fn_tensor_v2(w->h, swage_slot, (void*)tmp, count, 0, 4);
        free(tmp);
    }
    if (err) { sw_set_err(err); return -2; }
    return 0;
}

SWAGE_API int32_t marrow_swage_check_base(uint64_t handle) {
    if (!g_sw_loaded || !g_fn_check_base || !handle) return -1;
    SwageWrap* w = (SwageWrap*)(uintptr_t)handle;
    const char* err = g_fn_check_base(w->h);
    if (err) { sw_set_err(err); return -2; }
    return 0;
}

SWAGE_API int32_t marrow_swage_prefill(uint64_t handle, const int32_t* tokens, int32_t n_tokens, float* out_logits) {
    if (!g_sw_loaded || !g_fn_prefill || !handle) return -1;
    SwageWrap* w = (SwageWrap*)(uintptr_t)handle;
    const char* err = g_fn_prefill(w->h, tokens, n_tokens, out_logits);
    if (err) { sw_set_err(err); return -2; }
    return 0;
}

SWAGE_API int32_t marrow_swage_decode_greedy(uint64_t handle, int32_t token_id, int32_t* out_next) {
    if (!g_sw_loaded || !g_fn_decode_greedy || !handle) return -1;
    SwageWrap* w = (SwageWrap*)(uintptr_t)handle;
    const char* err = g_fn_decode_greedy(w->h, token_id, out_next);
    if (err) { sw_set_err(err); return -2; }
    return 0;
}

SWAGE_API int32_t marrow_swage_decode_step(uint64_t handle, int32_t token_id, float* out_logits) {
    if (!g_sw_loaded || !g_fn_decode_step || !handle) return -1;
    SwageWrap* w = (SwageWrap*)(uintptr_t)handle;
    const char* err = g_fn_decode_step(w->h, token_id, out_logits);
    if (err) { sw_set_err(err); return -2; }
    return 0;
}

SWAGE_API int32_t marrow_swage_kv_len(uint64_t handle) {
    if (!g_sw_loaded || !g_fn_kv_len || !handle) return -1;
    SwageWrap* w = (SwageWrap*)(uintptr_t)handle;
    return g_fn_kv_len(w->h);
}

SWAGE_API int32_t marrow_swage_kv_truncate(uint64_t handle, int32_t new_len) {
    if (!g_sw_loaded || !g_fn_kv_truncate || !handle) return -1;
    SwageWrap* w = (SwageWrap*)(uintptr_t)handle;
    const char* err = g_fn_kv_truncate(w->h, new_len);
    if (err) { sw_set_err(err); return -2; }
    return 0;
}

SWAGE_API void marrow_swage_close(uint64_t handle) {
    if (g_sw_loaded && g_fn_close && handle) {
        SwageWrap* w = (SwageWrap*)(uintptr_t)handle;
        g_fn_close(w->h);
        free(w);
    }
}
