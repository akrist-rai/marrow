/* Paged KV-cache batched decode pool on Metal (PAGE_TOKENS=16, max_batch=32) with F32/FP16/INT8 KV,
 * CoW fork refcounting, O(kv_len * d) online-softmax GQA SDPA, modern arch flags (GeGLU,
 * unit-offset RMSNorm, attn/final softcap, sliding_window/swa_pattern), and hidden-state embeddings.
 */
#ifndef MARROW_METAL_KV_PAGED_H
#define MARROW_METAL_KV_PAGED_H

#define METAL_KV_PAGE_TOKENS 16u
#define METAL_KV_MAX_BATCH 32u
#define METAL_KV_MAX_PAGED_POOLS 8

static NSString *const kMarrowMetalPagedMsl = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint MP_PAGE_TOKENS = 16u;

static inline float mp_softcap(float x, float cap) {
    return (cap > 0.0f) ? (cap * tanh(x / cap)) : x;
}

static inline float mp_gelu_tanh(float x) {
    float c = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(c));
}

struct MpEmbP { uint64_t n_ids; uint64_t dim; uint64_t group_size; uint32_t kind; uint32_t _pad; };
kernel void mp_emb_any(
    device const void *w [[buffer(0)]],
    device const void *scales [[buffer(1)]],
    device const void *zeros [[buffer(2)]],
    device const uint *ids [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant MpEmbP &p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.n_ids * p.dim;
    if ((uint64_t)gid >= total) return;
    uint64_t r = (uint64_t)gid / p.dim;
    uint64_t c = (uint64_t)gid % p.dim;
    uint64_t tid = (uint64_t)ids[r];
    if (p.kind == 1u) {
        out[gid] = (float)((device const half *)w)[tid * p.dim + c];
    } else if (p.kind == 2u) {
        out[gid] = (float)((device const char *)w)[tid * p.dim + c] * ((device const float *)scales)[tid];
    } else if (p.kind == 3u) {
        uint64_t groups = p.dim / p.group_size;
        uint64_t g = c / p.group_size;
        uchar bv = ((device const uchar *)w)[tid * (p.dim >> 1) + (c >> 1)];
        float qv = (float)(((c & 1u) == 0u) ? (bv & 0xFu) : (bv >> 4));
        uint64_t si = tid * groups + g;
        out[gid] = qv * (float)((device const half *)scales)[si] + (float)((device const half *)zeros)[si];
    } else {
        out[gid] = ((device const float *)w)[tid * p.dim + c];
    }
}

struct MpRmsP { uint64_t rows; uint64_t cols; float eps; int32_t unit_offset; };
kernel void mp_rmsnorm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MpRmsP &p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint64_t r = (uint64_t)bid;
    if (r >= p.rows || p.cols == 0u) return;
    threadgroup float sm[8];
    uint64_t base = r * p.cols;
    float s = 0.0f;
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        float v = x[base + c];
        s += v * v;
    }
    s = simd_sum(s);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 8u) ? sm[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sm[0] = rsqrt(t / (float)p.cols + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint64_t c = tid; c < p.cols; c += 256u) {
        float g = p.unit_offset ? (w[c] + 1.0f) : w[c];
        y[base + c] = x[base + c] * inv * g;
    }
}

struct MpBiasP { uint64_t rows; uint64_t cols; };
kernel void mp_add_bias(
    device float *x [[buffer(0)]],
    device const float *b [[buffer(1)]],
    constant MpBiasP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t total = p.rows * p.cols;
    if ((uint64_t)gid >= total) return;
    x[gid] += b[(uint64_t)gid % p.cols];
}

struct MpLinP { uint64_t m; uint64_t n; uint64_t k; uint64_t group_size; uint32_t kind; int32_t add_to_out; };
kernel void mp_linear_any(
    device const float *x [[buffer(0)]],
    device const void *w [[buffer(1)]],
    device const void *scales [[buffer(2)]],
    device const void *zeros [[buffer(3)]],
    device float *y [[buffer(4)]],
    constant MpLinP &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint64_t n_tiles = (p.n + 3u) >> 2;
    uint64_t bm = (uint64_t)tgid / n_tiles;
    uint64_t row = ((uint64_t)tgid % n_tiles) * 4u + (uint64_t)(tid >> 5);
    if (bm >= p.m || row >= p.n) return;
    device const float *xr = x + bm * p.k;
    float acc = 0.0f;
    if (p.kind == 1u) {
        device const half *wr = ((device const half *)w) + row * p.k;
        for (uint64_t j = (uint64_t)lane; j < p.k; j += 32u) acc += xr[j] * (float)wr[j];
    } else if (p.kind == 2u) {
        device const char *wr = ((device const char *)w) + row * p.k;
        float sc = ((device const float *)scales)[row];
        for (uint64_t j = (uint64_t)lane; j < p.k; j += 32u) acc += xr[j] * (float)wr[j];
        acc *= sc;
    } else if (p.kind == 3u) {
        uint64_t groups = p.k / p.group_size;
        device const uchar *wr = ((device const uchar *)w) + row * (p.k >> 1);
        device const half *sr = ((device const half *)scales) + row * groups;
        device const half *zr = ((device const half *)zeros) + row * groups;
        for (uint64_t j = (uint64_t)lane; j < p.k; j += 32u) {
            uint64_t g = j / p.group_size;
            uchar bv = wr[j >> 1];
            float qv = (float)(((j & 1u) == 0u) ? (bv & 0xFu) : (bv >> 4));
            acc += xr[j] * (qv * (float)sr[g] + (float)zr[g]);
        }
    } else {
        device const float *wr = ((device const float *)w) + row * p.k;
        for (uint64_t j = (uint64_t)lane; j < p.k; j += 32u) acc += xr[j] * wr[j];
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        uint64_t oi = bm * p.n + row;
        y[oi] = p.add_to_out ? (y[oi] + acc) : acc;
    }
}

struct MpActP { uint64_t n; int32_t act; int32_t _pad; };
kernel void mp_gated_act(
    device float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    constant MpActP &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((uint64_t)gid >= p.n) return;
    float g = gate[gid];
    float a = (p.act == 1) ? mp_gelu_tanh(g) : (g / (1.0f + exp(-g)));
    gate[gid] = a * up[gid];
}

struct MpSoftcapP { uint64_t n; float cap; uint32_t _pad; };
kernel void mp_softcap_vec(
    device float *x [[buffer(0)]],
    constant MpSoftcapP &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((uint64_t)gid >= p.n || p.cap <= 0.0f) return;
    x[gid] = p.cap * tanh(x[gid] / p.cap);
}

struct MpRopeP {
    uint64_t batch_n; uint64_t max_blocks; uint64_t heads; uint64_t kv_heads; uint64_t head_dim;
    float mscale; uint32_t kv_dtype;
};
kernel void mp_paged_rope_q(
    device const float *q_in [[buffer(0)]],
    device float *q_rot [[buffer(1)]],
    device const uint *slot_pos [[buffer(2)]],
    device const float *inv_freq [[buffer(3)]],
    constant MpRopeP &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t half_d = p.head_dim >> 1;
    uint64_t total = p.batch_n * p.heads * half_d;
    if ((uint64_t)gid >= total) return;
    uint64_t j = (uint64_t)gid % half_d;
    uint64_t tmp = (uint64_t)gid / half_d;
    uint64_t h = tmp % p.heads;
    uint64_t b = tmp / p.heads;
    float ang = (float)slot_pos[b] * inv_freq[j];
    float cs = cos(ang) * p.mscale;
    float sn = sin(ang) * p.mscale;
    uint64_t off = (b * p.heads + h) * p.head_dim;
    float q0 = q_in[off + j];
    float q1 = q_in[off + j + half_d];
    q_rot[off + j] = q0 * cs - q1 * sn;
    q_rot[off + j + half_d] = q0 * sn + q1 * cs;
}

kernel void mp_paged_kv_append(
    device const float *k_in [[buffer(0)]],
    device const float *v_in [[buffer(1)]],
    device void *k_pool [[buffer(2)]],
    device void *v_pool [[buffer(3)]],
    device float *k_scale_pool [[buffer(4)]],
    device float *v_scale_pool [[buffer(5)]],
    device const int *block_table [[buffer(6)]],
    device const uint *slot_pos [[buffer(7)]],
    device const float *inv_freq [[buffer(8)]],
    constant MpRopeP &p [[buffer(9)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if ((uint64_t)bid >= p.batch_n * p.kv_heads) return;
    uint64_t b = (uint64_t)bid / p.kv_heads;
    uint64_t kh = (uint64_t)bid % p.kv_heads;
    uint pos = slot_pos[b];
    int pb = block_table[b * p.max_blocks + (uint64_t)(pos / MP_PAGE_TOKENS)];
    if (pb < 0) return;
    uint64_t pit = (uint64_t)(pos % MP_PAGE_TOKENS);
    uint64_t half_d = p.head_dim >> 1;
    uint64_t koff = (b * p.kv_heads + kh) * p.head_dim;
    uint64_t soff = ((uint64_t)pb * p.kv_heads + kh) * MP_PAGE_TOKENS + pit;
    uint64_t poff = soff * p.head_dim;

    if (p.kv_dtype != 2u) {
        for (uint64_t j = tid; j < half_d; j += 128u) {
            float ang = (float)pos * inv_freq[j];
            float cs = cos(ang) * p.mscale;
            float sn = sin(ang) * p.mscale;
            float k0 = k_in[koff + j], k1 = k_in[koff + j + half_d];
            float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
            float v0 = v_in[koff + j], v1 = v_in[koff + j + half_d];
            if (p.kv_dtype == 1u) {
                ((device half *)k_pool)[poff + j] = (half)rk0;
                ((device half *)k_pool)[poff + j + half_d] = (half)rk1;
                ((device half *)v_pool)[poff + j] = (half)v0;
                ((device half *)v_pool)[poff + j + half_d] = (half)v1;
            } else {
                ((device float *)k_pool)[poff + j] = rk0;
                ((device float *)k_pool)[poff + j + half_d] = rk1;
                ((device float *)v_pool)[poff + j] = v0;
                ((device float *)v_pool)[poff + j + half_d] = v1;
            }
        }
        return;
    }
    threadgroup float sm[8];
    threadgroup float sk[256];
    threadgroup float sv[256];
    float kmax = 0.0f, vmax = 0.0f;
    for (uint64_t j = tid; j < half_d; j += 128u) {
        float ang = (float)pos * inv_freq[j];
        float cs = cos(ang) * p.mscale;
        float sn = sin(ang) * p.mscale;
        float k0 = k_in[koff + j], k1 = k_in[koff + j + half_d];
        float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
        float v0 = v_in[koff + j], v1 = v_in[koff + j + half_d];
        if (j < 128u) { sk[j] = rk0; sk[j + half_d] = rk1; sv[j] = v0; sv[j + half_d] = v1; }
        kmax = max(kmax, max(fabs(rk0), fabs(rk1)));
        vmax = max(vmax, max(fabs(v0), fabs(v1)));
    }
    kmax = simd_max(kmax);
    vmax = simd_max(vmax);
    if (lane == 0u) { sm[sg] = kmax; sm[sg + 4u] = vmax; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float km = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float vm = max(max(sm[4], sm[5]), max(sm[6], sm[7]));
        float ks = (km > 1e-12f) ? (km / 127.0f) : 1.0f;
        float vs = (vm > 1e-12f) ? (vm / 127.0f) : 1.0f;
        k_scale_pool[soff] = ks; v_scale_pool[soff] = vs;
        sm[0] = ks; sm[1] = vs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ik = 1.0f / sm[0];
    float iv = 1.0f / sm[1];
    for (uint64_t d = tid; d < p.head_dim; d += 128u) {
        float rk = (d < 256u) ? sk[d] : 0.0f;
        float rv = (d < 256u) ? sv[d] : v_in[koff + d];
        int qk = clamp((int)rint(rk * ik), -127, 127);
        int qv = clamp((int)rint(rv * iv), -127, 127);
        ((device char *)k_pool)[poff + d] = (char)qk;
        ((device char *)v_pool)[poff + d] = (char)qv;
    }
}

struct MpSdpaP {
    uint64_t batch_n; uint64_t max_blocks; uint64_t heads; uint64_t kv_heads; uint64_t head_dim;
    uint64_t sliding_window; float scale; float softcap; uint32_t kv_dtype; uint32_t _pad;
};
kernel void mp_paged_gqa_sdpa(
    device const float *q_rot [[buffer(0)]],
    device const void *k_pool [[buffer(1)]],
    device const void *v_pool [[buffer(2)]],
    device const float *k_scale_pool [[buffer(3)]],
    device const float *v_scale_pool [[buffer(4)]],
    device const int *block_table [[buffer(5)]],
    device const uint *slot_pos [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant MpSdpaP &p [[buffer(8)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if ((uint64_t)bid >= p.batch_n * p.heads) return;
    uint64_t b = (uint64_t)bid / p.heads;
    uint64_t h = (uint64_t)bid % p.heads;
    uint64_t kh = h / (p.heads / p.kv_heads);
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start = (p.sliding_window > 0u && kv_len > p.sliding_window) ? (kv_len - p.sliding_window) : 0u;
    device const float *q = q_rot + (b * p.heads + h) * p.head_dim;
    device float *o = out + (b * p.heads + h) * p.head_dim;
    device const int *row_tbl = block_table + b * p.max_blocks;

    threadgroup float sm[8];
    uint64_t d0 = tid;
    uint64_t d1 = tid + 128u;
    float q0 = (d0 < p.head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < p.head_dim) ? q[d1] : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    float m = -1.0e30f, l = 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int pb = row_tbl[t / MP_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t soff = ((uint64_t)pb * p.kv_heads + kh) * MP_PAGE_TOKENS + (t % MP_PAGE_TOKENS);
        uint64_t poff = soff * p.head_dim;
        float ks = (p.kv_dtype == 2u) ? k_scale_pool[soff] : 1.0f;
        float vs = (p.kv_dtype == 2u) ? v_scale_pool[soff] : 1.0f;
        float k0 = 0.0f, k1 = 0.0f;
        if (d0 < p.head_dim) {
            if (p.kv_dtype == 1u) k0 = (float)((device const half *)k_pool)[poff + d0];
            else if (p.kv_dtype == 2u) k0 = (float)((device const char *)k_pool)[poff + d0] * ks;
            else k0 = ((device const float *)k_pool)[poff + d0];
        }
        if (d1 < p.head_dim) {
            if (p.kv_dtype == 1u) k1 = (float)((device const half *)k_pool)[poff + d1];
            else if (p.kv_dtype == 2u) k1 = (float)((device const char *)k_pool)[poff + d1] * ks;
            else k1 = ((device const float *)k_pool)[poff + d1];
        }
        float dot = q0 * k0 + q1 * k1;
        dot = simd_sum(dot);
        if (lane == 0u) sm[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 4u) ? sm[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) sm[0] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = mp_softcap(sm[0] * p.scale, p.softcap);
        float m_new = max(m, score);
        float alpha = (m > -1.0e29f) ? exp(m - m_new) : 0.0f;
        float pr = exp(score - m_new);
        l = l * alpha + pr;
        m = m_new;
        if (d0 < p.head_dim) {
            float v0 = (p.kv_dtype == 1u) ? (float)((device const half *)v_pool)[poff + d0] :
                       (p.kv_dtype == 2u) ? ((float)((device const char *)v_pool)[poff + d0] * vs) :
                       ((device const float *)v_pool)[poff + d0];
            acc0 = acc0 * alpha + pr * v0;
        }
        if (d1 < p.head_dim) {
            float v1 = (p.kv_dtype == 1u) ? (float)((device const half *)v_pool)[poff + d1] :
                       (p.kv_dtype == 2u) ? ((float)((device const char *)v_pool)[poff + d1] * vs) :
                       ((device const float *)v_pool)[poff + d1];
            acc1 = acc1 * alpha + pr * v1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < p.head_dim) o[d0] = acc0 * inv_l;
    if (d1 < p.head_dim) o[d1] = acc1 * inv_l;
}
)MSL";

static int g_mp_ready = 0;
static id<MTLLibrary> g_mp_lib = nil;
static id<MTLComputePipelineState> g_mp_emb = nil;
static id<MTLComputePipelineState> g_mp_rms = nil;
static id<MTLComputePipelineState> g_mp_bias = nil;
static id<MTLComputePipelineState> g_mp_lin = nil;
static id<MTLComputePipelineState> g_mp_act = nil;
static id<MTLComputePipelineState> g_mp_softcap = nil;
static id<MTLComputePipelineState> g_mp_rope_q = nil;
static id<MTLComputePipelineState> g_mp_kv_append = nil;
static id<MTLComputePipelineState> g_mp_sdpa = nil;

static int32_t mp_ensure_init(void) {
    if (g_mp_ready) return 0;
    int32_t rc = marrow_metal_init();
    if (rc != 0) return rc;
    NSError *err = nil;
    g_mp_lib = [g_device newLibraryWithSource:kMarrowMetalPagedMsl options:nil error:&err];
    if (!g_mp_lib) {
        fprintf(stderr, "marrow_metal_paged: MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
        return -10;
    }
    id<MTLComputePipelineState> (^make_pso)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
        id<MTLFunction> fn = [g_mp_lib newFunctionWithName:name];
        if (!fn) return nil;
        NSError *pe = nil;
        return [g_device newComputePipelineStateWithFunction:fn error:&pe];
    };
    g_mp_emb = make_pso(@"mp_emb_any");
    g_mp_rms = make_pso(@"mp_rmsnorm");
    g_mp_bias = make_pso(@"mp_add_bias");
    g_mp_lin = make_pso(@"mp_linear_any");
    g_mp_act = make_pso(@"mp_gated_act");
    g_mp_softcap = make_pso(@"mp_softcap_vec");
    g_mp_rope_q = make_pso(@"mp_paged_rope_q");
    g_mp_kv_append = make_pso(@"mp_paged_kv_append");
    g_mp_sdpa = make_pso(@"mp_paged_gqa_sdpa");
    if (!g_mp_emb || !g_mp_rms || !g_mp_lin || !g_mp_rope_q || !g_mp_kv_append || !g_mp_sdpa) return -11;
    g_mp_ready = 1;
    return 0;
}

typedef struct {
    int32_t active;
    int32_t kv_dtype;
    uint64_t session_handle;
    uint64_t max_batch;
    uint64_t max_seq;
    uint64_t max_blocks_per_seq;
    uint64_t total_pages;
    uint64_t pages_used;
    uint64_t depth;
    uint64_t kv_heads;
    uint64_t head_dim;

    uint64_t *k_pool;
    uint64_t *v_pool;
    uint64_t *k_scale_pool;
    uint64_t *v_scale_pool;
    int32_t *h_block_table;
    uint32_t *h_slot_pos;
    uint32_t *h_page_refcount;
    int32_t *h_tbl_tmp;
    uint32_t *h_pos_tmp;
    uint64_t d_block_table;
    uint64_t d_slot_pos;
    uint64_t d_tokens;
    uint64_t d_x;
    uint64_t d_h;
    uint64_t d_q_in;
    uint64_t d_k_in;
    uint64_t d_v_in;
    uint64_t d_q_rot;
    uint64_t d_attn_out;
    uint64_t d_gate;
    uint64_t d_up;
    uint64_t d_logits;
    uint64_t d_dummy;
} MetalKvPagedPool;

static MetalKvPagedPool g_mt_kv_paged[METAL_KV_MAX_PAGED_POOLS];

static MetalKvPagedPool *mp_get_pool(uint64_t h) {
    if (h == 0u || h > (uint64_t)METAL_KV_MAX_PAGED_POOLS) return NULL;
    MetalKvPagedPool *p = &g_mt_kv_paged[h - 1u];
    return p->active ? p : NULL;
}

static uint64_t mp_elem_bytes(int32_t dt) {
    if (dt == 1) return 2u;
    if (dt == 2) return 1u;
    return 4u;
}

static int32_t mp_alloc_page(MetalKvPagedPool *p) {
    for (uint64_t i = 0u; i < p->total_pages; ++i) {
        if (p->h_page_refcount[i] == 0u) {
            p->h_page_refcount[i] = 1u;
            p->pages_used += 1u;
            return (int32_t)i;
        }
    }
    return -1;
}

static void mp_free_slot_pages(MetalKvPagedPool *p, uint64_t slot) {
    if (slot >= p->max_batch) return;
    uint64_t base = slot * p->max_blocks_per_seq;
    for (uint64_t b = 0u; b < p->max_blocks_per_seq; ++b) {
        int32_t pb = p->h_block_table[base + b];
        if (pb >= 0 && (uint64_t)pb < p->total_pages) {
            if (p->h_page_refcount[pb] > 0u) {
                p->h_page_refcount[pb] -= 1u;
                if (p->h_page_refcount[pb] == 0u && p->pages_used > 0u) p->pages_used -= 1u;
            }
        }
        p->h_block_table[base + b] = -1;
    }
    p->h_slot_pos[slot] = 0u;
}

void marrow_metal_kv_batch_close(uint64_t pool_handle) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (!p) return;
    if (p->k_pool) { for (uint64_t l = 0u; l < p->depth; ++l) if (p->k_pool[l]) marrow_metal_train_free(p->k_pool[l]); free(p->k_pool); }
    if (p->v_pool) { for (uint64_t l = 0u; l < p->depth; ++l) if (p->v_pool[l]) marrow_metal_train_free(p->v_pool[l]); free(p->v_pool); }
    if (p->k_scale_pool) { for (uint64_t l = 0u; l < p->depth; ++l) if (p->k_scale_pool[l]) marrow_metal_train_free(p->k_scale_pool[l]); free(p->k_scale_pool); }
    if (p->v_scale_pool) { for (uint64_t l = 0u; l < p->depth; ++l) if (p->v_scale_pool[l]) marrow_metal_train_free(p->v_scale_pool[l]); free(p->v_scale_pool); }
    if (p->h_block_table) free(p->h_block_table);
    if (p->h_slot_pos) free(p->h_slot_pos);
    if (p->h_page_refcount) free(p->h_page_refcount);
    if (p->h_tbl_tmp) free(p->h_tbl_tmp);
    if (p->h_pos_tmp) free(p->h_pos_tmp);
    if (p->d_block_table) marrow_metal_train_free(p->d_block_table);
    if (p->d_slot_pos) marrow_metal_train_free(p->d_slot_pos);
    if (p->d_tokens) marrow_metal_train_free(p->d_tokens);
    if (p->d_x) marrow_metal_train_free(p->d_x);
    if (p->d_h) marrow_metal_train_free(p->d_h);
    if (p->d_q_in) marrow_metal_train_free(p->d_q_in);
    if (p->d_k_in) marrow_metal_train_free(p->d_k_in);
    if (p->d_v_in) marrow_metal_train_free(p->d_v_in);
    if (p->d_q_rot) marrow_metal_train_free(p->d_q_rot);
    if (p->d_attn_out) marrow_metal_train_free(p->d_attn_out);
    if (p->d_gate) marrow_metal_train_free(p->d_gate);
    if (p->d_up) marrow_metal_train_free(p->d_up);
    if (p->d_logits) marrow_metal_train_free(p->d_logits);
    if (p->d_dummy) marrow_metal_train_free(p->d_dummy);
    memset(p, 0, sizeof(MetalKvPagedPool));
}

int32_t marrow_metal_kv_batch_create(
    uint64_t session_handle, uint64_t max_batch, uint64_t max_seq, uint64_t total_pages, uint64_t *out_pool
) {
    @autoreleasepool {
        if (mp_ensure_init() != 0) return -1;
        MetalKvSession *s = mt_kv_get(session_handle);
        if (!s || !s->finalized || !out_pool) return -1;
        if (max_batch == 0u || max_batch > METAL_KV_MAX_BATCH || max_seq == 0u || max_seq > 32768u) return -2;
        uint64_t max_blocks = (max_seq + METAL_KV_PAGE_TOKENS - 1u) / METAL_KV_PAGE_TOKENS;
        if (total_pages == 0u) total_pages = max_batch * max_blocks;
        int32_t idx = -1;
        for (int32_t i = 0; i < METAL_KV_MAX_PAGED_POOLS; ++i) {
            if (!g_mt_kv_paged[i].active) { idx = i; break; }
        }
        if (idx < 0) return -3;
        MetalKvPagedPool *p = &g_mt_kv_paged[idx];
        memset(p, 0, sizeof(MetalKvPagedPool));
        p->active = 1;
        p->kv_dtype = s->kv_dtype;
        p->session_handle = session_handle;
        p->max_batch = max_batch;
        p->max_seq = max_seq;
        p->max_blocks_per_seq = max_blocks;
        p->total_pages = total_pages;
        p->depth = s->depth;
        p->kv_heads = s->kv_heads;
        p->head_dim = s->head_dim;

        p->k_pool = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
        p->v_pool = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
        if (p->kv_dtype == 2) {
            p->k_scale_pool = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
            p->v_scale_pool = (uint64_t *)calloc((size_t)s->depth, sizeof(uint64_t));
        }
        p->h_block_table = (int32_t *)malloc((size_t)(max_batch * max_blocks) * sizeof(int32_t));
        p->h_slot_pos = (uint32_t *)calloc((size_t)max_batch, sizeof(uint32_t));
        p->h_page_refcount = (uint32_t *)calloc((size_t)total_pages, sizeof(uint32_t));
        p->h_tbl_tmp = (int32_t *)malloc((size_t)(max_batch * max_blocks) * sizeof(int32_t));
        p->h_pos_tmp = (uint32_t *)calloc((size_t)max_batch, sizeof(uint32_t));
        if (!p->k_pool || !p->v_pool || !p->h_block_table || !p->h_slot_pos || !p->h_page_refcount || !p->h_tbl_tmp || !p->h_pos_tmp) {
            marrow_metal_kv_batch_close((uint64_t)(idx + 1));
            return -4;
        }
        for (uint64_t i = 0u; i < max_batch * max_blocks; ++i) p->h_block_table[i] = -1;

        uint64_t layer_elems = total_pages * s->kv_heads * METAL_KV_PAGE_TOKENS * s->head_dim;
        uint64_t eb = mp_elem_bytes(p->kv_dtype);
        uint64_t scale_elems = total_pages * s->kv_heads * METAL_KV_PAGE_TOKENS;
        uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
        int32_t rc = 0;
        for (uint64_t l = 0u; l < s->depth; ++l) {
            rc |= marrow_metal_train_alloc(layer_elems * eb, &p->k_pool[l]);
            rc |= marrow_metal_train_alloc(layer_elems * eb, &p->v_pool[l]);
            if (p->kv_dtype == 2) {
                rc |= marrow_metal_train_alloc(scale_elems * sizeof(float), &p->k_scale_pool[l]);
                rc |= marrow_metal_train_alloc(scale_elems * sizeof(float), &p->v_scale_pool[l]);
            }
        }
        rc |= marrow_metal_train_alloc(max_batch * max_blocks * sizeof(int32_t), &p->d_block_table);
        rc |= marrow_metal_train_alloc(max_batch * sizeof(uint32_t), &p->d_slot_pos);
        rc |= marrow_metal_train_alloc(max_batch * sizeof(uint32_t), &p->d_tokens);
        rc |= marrow_metal_train_alloc(max_batch * s->dim * sizeof(float), &p->d_x);
        rc |= marrow_metal_train_alloc(max_batch * s->dim * sizeof(float), &p->d_h);
        rc |= marrow_metal_train_alloc(max_batch * qd * sizeof(float), &p->d_q_in);
        rc |= marrow_metal_train_alloc(max_batch * s->kv_dim * sizeof(float), &p->d_k_in);
        rc |= marrow_metal_train_alloc(max_batch * s->kv_dim * sizeof(float), &p->d_v_in);
        rc |= marrow_metal_train_alloc(max_batch * qd * sizeof(float), &p->d_q_rot);
        rc |= marrow_metal_train_alloc(max_batch * qd * sizeof(float), &p->d_attn_out);
        rc |= marrow_metal_train_alloc(max_batch * s->hidden * sizeof(float), &p->d_gate);
        rc |= marrow_metal_train_alloc(max_batch * s->hidden * sizeof(float), &p->d_up);
        rc |= marrow_metal_train_alloc(max_batch * s->vocab * sizeof(float), &p->d_logits);
        rc |= marrow_metal_train_alloc(64u, &p->d_dummy);
        if (rc != 0) {
            marrow_metal_kv_batch_close((uint64_t)(idx + 1));
            return -5;
        }
        *out_pool = (uint64_t)(idx + 1);
        return 0;
    }
}

int32_t marrow_metal_kv_batch_reset_slot(uint64_t pool_handle, uint64_t slot) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (!p || slot >= p->max_batch) return -1;
    mp_free_slot_pages(p, slot);
    return 0;
}

int32_t marrow_metal_kv_batch_fork_slot(uint64_t pool_handle, uint64_t src_slot, uint64_t dst_slot) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (!p || src_slot >= p->max_batch || dst_slot >= p->max_batch) return -1;
    if (src_slot == dst_slot) return 0;
    mp_free_slot_pages(p, dst_slot);
    uint64_t sb = src_slot * p->max_blocks_per_seq;
    uint64_t db = dst_slot * p->max_blocks_per_seq;
    for (uint64_t b = 0u; b < p->max_blocks_per_seq; ++b) {
        int32_t pb = p->h_block_table[sb + b];
        p->h_block_table[db + b] = pb;
        if (pb >= 0 && (uint64_t)pb < p->total_pages) p->h_page_refcount[pb] += 1u;
    }
    p->h_slot_pos[dst_slot] = p->h_slot_pos[src_slot];
    return 0;
}

uint64_t marrow_metal_kv_batch_slot_pos(uint64_t pool_handle, uint64_t slot) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (!p || slot >= p->max_batch) return 0u;
    return (uint64_t)p->h_slot_pos[slot];
}

void marrow_metal_kv_batch_stats(uint64_t pool_handle, uint64_t *out_used, uint64_t *out_total) {
    MetalKvPagedPool *p = mp_get_pool(pool_handle);
    if (out_used) *out_used = p ? p->pages_used : 0u;
    if (out_total) *out_total = p ? p->total_pages : 0u;
}

static void mp_encode_linear(
    id<MTLComputeCommandEncoder> e,
    const MetalKvWeight *w,
    uint64_t d_x, uint64_t d_y, uint64_t dummy,
    uint64_t m, uint64_t n, uint64_t k, int32_t add_to_out
) {
    id<MTLBuffer> bw = (w->kind == 1) ? mt_buf(w->d_f16) : (w->kind >= 2) ? mt_buf(w->d_q) : mt_buf(w->d_f32);
    id<MTLBuffer> bs = (w->kind >= 2 && w->d_scales) ? mt_buf(w->d_scales) : mt_buf(dummy);
    id<MTLBuffer> bz = (w->kind == 3 && w->d_zeros) ? mt_buf(w->d_zeros) : mt_buf(dummy);
    struct { uint64_t m, n, k, gs; uint32_t kind; int32_t add; } lp = { m, n, k, w->group_size ? w->group_size : 1u, (uint32_t)w->kind, add_to_out };
    [e setComputePipelineState:g_mp_lin];
    [e setBuffer:mt_buf(d_x) offset:0 atIndex:0];
    [e setBuffer:bw offset:0 atIndex:1];
    [e setBuffer:bs offset:0 atIndex:2];
    [e setBuffer:bz offset:0 atIndex:3];
    [e setBuffer:mt_buf(d_y) offset:0 atIndex:4];
    [e setBytes:&lp length:sizeof(lp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(((n + 3u) / 4u) * m), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static int32_t mp_encode_batch_body(
    id<MTLComputeCommandEncoder> e,
    MetalKvPagedPool *p, const MetalKvSession *s, uint64_t batch_n, int32_t run_final_norm
) {
    uint64_t qd = (s->q_dim > 0u) ? s->q_dim : s->dim;
    const MetalKvWeight *we = &s->weights[0];
    id<MTLBuffer> bwe = (we->kind == 1) ? mt_buf(we->d_f16) : (we->kind >= 2) ? mt_buf(we->d_q) : mt_buf(we->d_f32);
    id<MTLBuffer> bse = (we->kind >= 2 && we->d_scales) ? mt_buf(we->d_scales) : mt_buf(p->d_dummy);
    id<MTLBuffer> bze = (we->kind == 3 && we->d_zeros) ? mt_buf(we->d_zeros) : mt_buf(p->d_dummy);
    struct { uint64_t n_ids, dim, gs; uint32_t kind, pad; } ep = { batch_n, s->dim, we->group_size ? we->group_size : 1u, (uint32_t)we->kind, 0u };
    [e setComputePipelineState:g_mp_emb];
    [e setBuffer:bwe offset:0 atIndex:0]; [e setBuffer:bse offset:0 atIndex:1]; [e setBuffer:bze offset:0 atIndex:2];
    [e setBuffer:mt_buf(p->d_tokens) offset:0 atIndex:3]; [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:4];
    [e setBytes:&ep length:sizeof(ep) atIndex:5];
    [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * s->dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    float scale = 1.0f / sqrtf((float)s->head_dim);
    for (uint64_t l = 0u; l < s->depth; ++l) {
        uint64_t bw = 1u + l * 9u;
        struct { uint64_t rows, cols; float eps; int32_t uoff; } rp = { batch_n, s->dim, s->eps, s->rmsnorm_unit_offset };
        [e setComputePipelineState:g_mp_rms];
        [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->weights[bw].d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_h) offset:0 atIndex:2]; [e setBytes:&rp length:sizeof(rp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        mp_encode_linear(e, &s->weights[bw + 1u], p->d_h, p->d_q_in, p->d_dummy, batch_n, qd, s->dim, 0);
        mp_encode_linear(e, &s->weights[bw + 2u], p->d_h, p->d_k_in, p->d_dummy, batch_n, s->kv_dim, s->dim, 0);
        mp_encode_linear(e, &s->weights[bw + 3u], p->d_h, p->d_v_in, p->d_dummy, batch_n, s->kv_dim, s->dim, 0);

        if (s->d_q_bias[l]) {
            struct { uint64_t r, c; } bp = { batch_n, qd };
            [e setComputePipelineState:g_mp_bias]; [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_q_bias[l]) offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * qd), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_k_bias[l]) {
            struct { uint64_t r, c; } bp = { batch_n, s->kv_dim };
            [e setComputePipelineState:g_mp_bias]; [e setBuffer:mt_buf(p->d_k_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_k_bias[l]) offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * s->kv_dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_v_bias[l]) {
            struct { uint64_t r, c; } bp = { batch_n, s->kv_dim };
            [e setComputePipelineState:g_mp_bias]; [e setBuffer:mt_buf(p->d_v_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_v_bias[l]) offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
            [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * s->kv_dim), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_q_norm[l]) {
            struct { uint64_t rows, cols; float eps; int32_t uoff; } qnp = { batch_n * s->heads, s->head_dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mp_rms]; [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_q_norm[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:2]; [e setBytes:&qnp length:sizeof(qnp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (s->d_k_norm[l]) {
            struct { uint64_t rows, cols; float eps; int32_t uoff; } knp = { batch_n * s->kv_heads, s->head_dim, s->eps, s->rmsnorm_unit_offset };
            [e setComputePipelineState:g_mp_rms]; [e setBuffer:mt_buf(p->d_k_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->d_k_norm[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->d_k_in) offset:0 atIndex:2]; [e setBytes:&knp length:sizeof(knp) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->kv_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        struct { uint64_t bn, mb, h, kvh, hd; float ms; uint32_t dt; } rqp = { batch_n, p->max_blocks_per_seq, s->heads, s->kv_heads, s->head_dim, s->rope_mscale, (uint32_t)p->kv_dtype };
        [e setComputePipelineState:g_mp_rope_q];
        [e setBuffer:mt_buf(p->d_q_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(p->d_q_rot) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_slot_pos) offset:0 atIndex:2]; [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:3];
        [e setBytes:&rqp length:sizeof(rqp) atIndex:4];
        [e dispatchThreads:MTLSizeMake((NSUInteger)(batch_n * s->heads * (s->head_dim >> 1)), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        id<MTLBuffer> bks = (p->kv_dtype == 2) ? mt_buf(p->k_scale_pool[l]) : mt_buf(p->d_dummy);
        id<MTLBuffer> bvs = (p->kv_dtype == 2) ? mt_buf(p->v_scale_pool[l]) : mt_buf(p->d_dummy);
        [e setComputePipelineState:g_mp_kv_append];
        [e setBuffer:mt_buf(p->d_k_in) offset:0 atIndex:0]; [e setBuffer:mt_buf(p->d_v_in) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->k_pool[l]) offset:0 atIndex:2]; [e setBuffer:mt_buf(p->v_pool[l]) offset:0 atIndex:3];
        [e setBuffer:bks offset:0 atIndex:4]; [e setBuffer:bvs offset:0 atIndex:5];
        [e setBuffer:mt_buf(p->d_block_table) offset:0 atIndex:6]; [e setBuffer:mt_buf(p->d_slot_pos) offset:0 atIndex:7];
        [e setBuffer:mt_buf(s->d_inv_freq) offset:0 atIndex:8]; [e setBytes:&rqp length:sizeof(rqp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->kv_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint64_t eff_win = 0u;
        if (s->sliding_window > 0u) {
            int32_t is_local = (s->swa_pattern == 0u) || ((l % s->swa_pattern) != (s->swa_pattern - 1u));
            if (is_local) eff_win = s->sliding_window;
        }
        struct { uint64_t bn, mb, h, kvh, hd, win; float sc, cap; uint32_t dt, pad; } sp = {
            batch_n, p->max_blocks_per_seq, s->heads, s->kv_heads, s->head_dim, eff_win, scale, s->attn_logit_softcap, (uint32_t)p->kv_dtype, 0u
        };
        [e setComputePipelineState:g_mp_sdpa];
        [e setBuffer:mt_buf(p->d_q_rot) offset:0 atIndex:0];
        [e setBuffer:mt_buf(p->k_pool[l]) offset:0 atIndex:1]; [e setBuffer:mt_buf(p->v_pool[l]) offset:0 atIndex:2];
        [e setBuffer:bks offset:0 atIndex:3]; [e setBuffer:bvs offset:0 atIndex:4];
        [e setBuffer:mt_buf(p->d_block_table) offset:0 atIndex:5]; [e setBuffer:mt_buf(p->d_slot_pos) offset:0 atIndex:6];
        [e setBuffer:mt_buf(p->d_attn_out) offset:0 atIndex:7]; [e setBytes:&sp length:sizeof(sp) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)(batch_n * s->heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        mp_encode_linear(e, &s->weights[bw + 4u], p->d_attn_out, p->d_x, p->d_dummy, batch_n, s->dim, qd, 1);

        [e setComputePipelineState:g_mp_rms];
        [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->weights[bw + 5u].d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_h) offset:0 atIndex:2]; [e setBytes:&rp length:sizeof(rp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        mp_encode_linear(e, &s->weights[bw + 6u], p->d_h, p->d_gate, p->d_dummy, batch_n, s->hidden, s->dim, 0);
        mp_encode_linear(e, &s->weights[bw + 7u], p->d_h, p->d_up, p->d_dummy, batch_n, s->hidden, s->dim, 0);
        struct { uint64_t n; int32_t act, pad; } ap = { batch_n * s->hidden, s->ffn_act, 0 };
        [e setComputePipelineState:g_mp_act];
        [e setBuffer:mt_buf(p->d_gate) offset:0 atIndex:0]; [e setBuffer:mt_buf(p->d_up) offset:0 atIndex:1];
        [e setBytes:&ap length:sizeof(ap) atIndex:2];
        [e dispatchThreads:MTLSizeMake((NSUInteger)ap.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        mp_encode_linear(e, &s->weights[bw + 8u], p->d_gate, p->d_x, p->d_dummy, batch_n, s->dim, s->hidden, 1);
    }
    if (run_final_norm) {
        struct { uint64_t rows, cols; float eps; int32_t uoff; } rpf = { batch_n, s->dim, s->eps, s->rmsnorm_unit_offset };
        [e setComputePipelineState:g_mp_rms];
        [e setBuffer:mt_buf(p->d_x) offset:0 atIndex:0]; [e setBuffer:mt_buf(s->weights[s->n_weights - 2u].d_f32) offset:0 atIndex:1];
        [e setBuffer:mt_buf(p->d_h) offset:0 atIndex:2]; [e setBytes:&rpf length:sizeof(rpf) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return 0;
}

int32_t marrow_metal_kv_batch_decode_step(
    uint64_t pool_handle, const uint32_t *tokens, const uint64_t *slots, uint64_t batch_n, float *logits_out
) {
    @autoreleasepool {
        MetalKvPagedPool *p = mp_get_pool(pool_handle);
        if (!p || !tokens || !slots || !logits_out || batch_n == 0u || batch_n > p->max_batch) return -1;
        MetalKvSession *s = mt_kv_get(p->session_handle);
        if (!s || !s->finalized) return -2;
        uint64_t eb = mp_elem_bytes(p->kv_dtype);
        for (uint64_t b = 0u; b < batch_n; ++b) {
            uint64_t sl = slots[b];
            if (sl >= p->max_batch) return -4;
            uint32_t pos = p->h_slot_pos[sl];
            if ((uint64_t)pos >= p->max_seq) return -5;
            uint64_t lblk = (uint64_t)(pos / METAL_KV_PAGE_TOKENS);
            int32_t *row = &p->h_block_table[sl * p->max_blocks_per_seq];
            if (row[lblk] < 0) {
                int32_t np = mp_alloc_page(p);
                if (np < 0) return -6;
                row[lblk] = np;
            } else if (p->h_page_refcount[row[lblk]] > 1u) {
                int32_t old_p = row[lblk];
                int32_t new_p = mp_alloc_page(p);
                if (new_p < 0) return -6;
                uint64_t page_bytes = p->kv_heads * METAL_KV_PAGE_TOKENS * p->head_dim * eb;
                uint64_t so = (uint64_t)old_p * page_bytes;
                uint64_t doff = (uint64_t)new_p * page_bytes;
                id<MTLCommandBuffer> bcb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
                id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
                for (uint64_t l = 0u; l < p->depth; ++l) {
                    [blit copyFromBuffer:mt_buf(p->k_pool[l]) sourceOffset:so toBuffer:mt_buf(p->k_pool[l]) destinationOffset:doff size:page_bytes];
                    [blit copyFromBuffer:mt_buf(p->v_pool[l]) sourceOffset:so toBuffer:mt_buf(p->v_pool[l]) destinationOffset:doff size:page_bytes];
                    if (p->kv_dtype == 2) {
                        uint64_t sbytes = p->kv_heads * METAL_KV_PAGE_TOKENS * sizeof(float);
                        uint64_t sso = (uint64_t)old_p * sbytes;
                        uint64_t sdo = (uint64_t)new_p * sbytes;
                        [blit copyFromBuffer:mt_buf(p->k_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->k_scale_pool[l]) destinationOffset:sdo size:sbytes];
                        [blit copyFromBuffer:mt_buf(p->v_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->v_scale_pool[l]) destinationOffset:sdo size:sbytes];
                    }
                }
                [blit endEncoding];
                [bcb commit];
                [bcb waitUntilCompleted];
                p->h_page_refcount[old_p] -= 1u;
                row[lblk] = new_p;
            }
            memcpy(&p->h_tbl_tmp[b * p->max_blocks_per_seq], row, (size_t)p->max_blocks_per_seq * sizeof(int32_t));
            p->h_pos_tmp[b] = pos;
        }
        memcpy([mt_buf(p->d_block_table) contents], p->h_tbl_tmp, (size_t)(batch_n * p->max_blocks_per_seq * sizeof(int32_t)));
        memcpy([mt_buf(p->d_slot_pos) contents], p->h_pos_tmp, (size_t)(batch_n * sizeof(uint32_t)));
        memcpy([mt_buf(p->d_tokens) contents], tokens, (size_t)(batch_n * sizeof(uint32_t)));

        id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        mp_encode_batch_body(e, p, s, batch_n, 1);
        const MetalKvWeight *w_lm = (s->tied_lm_head && s->weights[s->n_weights - 1u].bytes == 0u)
            ? &s->weights[0] : &s->weights[s->n_weights - 1u];
        mp_encode_linear(e, w_lm, p->d_h, p->d_logits, p->d_dummy, batch_n, s->vocab, s->dim, 0);
        if (s->final_logit_softcap > 0.0f && g_mp_softcap) {
            struct { uint64_t n; float cap; uint32_t pad; } scp = { batch_n * s->vocab, s->final_logit_softcap, 0u };
            [e setComputePipelineState:g_mp_softcap];
            [e setBuffer:mt_buf(p->d_logits) offset:0 atIndex:0];
            [e setBytes:&scp length:sizeof(scp) atIndex:1];
            [e dispatchThreads:MTLSizeMake((NSUInteger)scp.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -5;
        memcpy(logits_out, [mt_buf(p->d_logits) contents], (size_t)(batch_n * s->vocab * sizeof(float)));
        for (uint64_t b = 0u; b < batch_n; ++b) p->h_slot_pos[slots[b]] += 1u;
        return 0;
    }
}

int32_t marrow_metal_kv_forward_hidden(
    uint64_t handle, const uint32_t *tokens, uint64_t seq_q, float *hidden_out
) {
    @autoreleasepool {
        MetalKvSession *s = mt_kv_get(handle);
        if (!s || !s->finalized || !tokens || !hidden_out || seq_q == 0u || seq_q > s->max_seq) return -1;
        uint64_t tmp_pool = 0u;
        int32_t rc = marrow_metal_kv_batch_create(handle, 1u, seq_q + 1u, (seq_q + METAL_KV_PAGE_TOKENS) / METAL_KV_PAGE_TOKENS + 1u, &tmp_pool);
        if (rc != 0) return rc;
        MetalKvPagedPool *p = mp_get_pool(tmp_pool);
        for (uint64_t t = 0u; t < seq_q; ++t) {
            uint64_t lblk = t / METAL_KV_PAGE_TOKENS;
            if (p->h_block_table[lblk] < 0) {
                int32_t np = mp_alloc_page(p);
                if (np < 0) { rc = -6; break; }
                p->h_block_table[lblk] = np;
            }
            uint32_t pos = (uint32_t)t;
            memcpy([mt_buf(p->d_block_table) contents], p->h_block_table, (size_t)(p->max_blocks_per_seq * sizeof(int32_t)));
            memcpy([mt_buf(p->d_slot_pos) contents], &pos, sizeof(uint32_t));
            memcpy([mt_buf(p->d_tokens) contents], &tokens[t], sizeof(uint32_t));
            id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            mp_encode_batch_body(e, p, s, 1u, 1);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { rc = -5; break; }
            p->h_slot_pos[0] = (uint32_t)(t + 1u);
        }
        if (rc == 0) {
            memcpy(hidden_out, [mt_buf(p->d_h) contents], (size_t)(s->dim * sizeof(float)));
            double norm_sq = 0.0;
            for (uint64_t i = 0u; i < s->dim; ++i) norm_sq += (double)hidden_out[i] * (double)hidden_out[i];
            if (norm_sq > 1e-18) {
                float inv = (float)(1.0 / sqrt(norm_sq));
                for (uint64_t i = 0u; i < s->dim; ++i) hidden_out[i] *= inv;
            }
        }
        marrow_metal_kv_batch_close(tmp_pool);
        return rc;
    }
}

/* Single-sequence arch-override forward path on Metal (GeGLU, unit-offset RMSNorm, softcap, SWA). */
static int32_t mp_run_arch_single(MetalKvSession *s, const uint32_t *tokens, uint64_t seq_q, int32_t do_argmax) {
    @autoreleasepool {
        if (!s || !s->finalized || !tokens || seq_q == 0u || s->pos + seq_q > s->max_seq) return -1;
        if (mp_ensure_init() != 0) return -2;
        uint64_t arch_pool = 0u;
        int32_t rc = 0;
        /* Reuse a temporary paged pool sized for s->pos + seq_q, populated from scratch?
         * For multi-step decode with arch flags, keep a persistent pool per session in g_mt_arch_pools[32]. */
        static uint64_t g_mt_arch_pools[METAL_KV_MAX_SESSIONS];
        uint64_t sidx = (uint64_t)(s - g_mt_kv_sessions);
        if (sidx >= (uint64_t)METAL_KV_MAX_SESSIONS) return -3;
        arch_pool = g_mt_arch_pools[sidx];
        if (arch_pool) {
            MetalKvPagedPool *existing = mp_get_pool(arch_pool);
            if (!existing || existing->session_handle != (sidx + 1u) || existing->max_seq < s->max_seq) {
                marrow_metal_kv_batch_close(arch_pool);
                arch_pool = 0u;
                g_mt_arch_pools[sidx] = 0u;
            }
        }
        if (!arch_pool) {
            uint64_t nblocks = (s->max_seq + METAL_KV_PAGE_TOKENS - 1u) / METAL_KV_PAGE_TOKENS;
            rc = marrow_metal_kv_batch_create(sidx + 1u, 1u, s->max_seq, nblocks + 1u, &arch_pool);
            if (rc != 0) return rc;
            g_mt_arch_pools[sidx] = arch_pool;
        }
        if (s->pos == 0u) {
            marrow_metal_kv_batch_reset_slot(arch_pool, 0u);
        }
        /* Sync truncation if caller truncated session pos below pool pos. */
        MetalKvPagedPool *p = mp_get_pool(arch_pool);
        if (p && p->h_slot_pos[0] > (uint32_t)s->pos) {
            p->h_slot_pos[0] = (uint32_t)s->pos;
        }
        uint64_t slot0 = 0u;
        float *logits_tmp = (float *)malloc((size_t)s->vocab * sizeof(float));
        if (!logits_tmp) return -4;
        for (uint64_t t = 0u; t < seq_q; ++t) {
            rc = marrow_metal_kv_batch_decode_step(arch_pool, &tokens[t], &slot0, 1u, logits_tmp);
            if (rc != 0) break;
        }
        if (rc == 0) {
            memcpy([mt_buf(s->d_logits) contents], logits_tmp, (size_t)s->vocab * sizeof(float));
            if (do_argmax) {
                uint32_t best = 0u;
                float best_v = -1.0e38f;
                for (uint64_t i = 0u; i < s->vocab; ++i) {
                    if (logits_tmp[i] > best_v) { best_v = logits_tmp[i]; best = (uint32_t)i; }
                }
                memcpy([mt_buf(s->d_argmax) contents], &best, sizeof(uint32_t));
            }
            s->pos += seq_q;
        }
        free(logits_tmp);
        return rc;
    }
}

/* Runs embedding + layers 0..s->depth-1 (NO final RMSNorm, NO LM head, NO L2-norm)
 * for tokens[0..seq_q-1], writing [seq_q, dim] raw hidden states into hidden_out. */
int32_t marrow_metal_kv_e4_forward_raw_hidden(
    uint64_t handle, const uint32_t *tokens, uint64_t seq_q, float *hidden_out
) {
    @autoreleasepool {
        MetalKvSession *s = mt_kv_get(handle);
        if (!s || !s->finalized || !tokens || !hidden_out || seq_q == 0u || s->pos + seq_q > s->max_seq) return -1;
        if (mp_ensure_init() != 0) return -2;
        static uint64_t g_mt_raw_pools[METAL_KV_MAX_SESSIONS];
        uint64_t sidx = (uint64_t)(s - g_mt_kv_sessions);
        if (sidx >= (uint64_t)METAL_KV_MAX_SESSIONS) return -3;
        uint64_t raw_pool = g_mt_raw_pools[sidx];
        if (raw_pool) {
            MetalKvPagedPool *existing = mp_get_pool(raw_pool);
            if (!existing || existing->session_handle != (sidx + 1u) || existing->max_seq < s->max_seq) {
                marrow_metal_kv_batch_close(raw_pool);
                raw_pool = 0u;
                g_mt_raw_pools[sidx] = 0u;
            }
        }
        int32_t rc = 0;
        if (!raw_pool) {
            uint64_t nblocks = (s->max_seq + METAL_KV_PAGE_TOKENS - 1u) / METAL_KV_PAGE_TOKENS;
            rc = marrow_metal_kv_batch_create(sidx + 1u, 1u, s->max_seq, nblocks + 2u, &raw_pool);
            if (rc != 0) return rc;
            g_mt_raw_pools[sidx] = raw_pool;
        }
        if (s->pos == 0u) marrow_metal_kv_batch_reset_slot(raw_pool, 0u);
        MetalKvPagedPool *p = mp_get_pool(raw_pool);
        if (!p) return -4;
        for (uint64_t t = 0u; t < seq_q; ++t) {
            uint32_t pos = p->h_slot_pos[0];
            if ((uint64_t)pos >= p->max_seq) return -5;
            uint64_t lblk = (uint64_t)(pos / METAL_KV_PAGE_TOKENS);
            if (p->h_block_table[lblk] < 0) {
                int32_t np = mp_alloc_page(p);
                if (np < 0) return -6;
                p->h_block_table[lblk] = np;
            }
            memcpy([mt_buf(p->d_block_table) contents], p->h_block_table, (size_t)(p->max_blocks_per_seq * sizeof(int32_t)));
            memcpy([mt_buf(p->d_slot_pos) contents], &pos, sizeof(uint32_t));
            memcpy([mt_buf(p->d_tokens) contents], &tokens[t], sizeof(uint32_t));
            id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            mp_encode_batch_body(e, p, s, 1u, 0);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -5;
            memcpy(hidden_out + t * s->dim, [mt_buf(p->d_x) contents], (size_t)(s->dim * sizeof(float)));
            p->h_slot_pos[0] = pos + 1u;
            s->pos = (uint64_t)p->h_slot_pos[0];
        }
        return 0;
    }
}

int32_t marrow_metal_kv_batch_step_no_logits(
    uint64_t pool_handle, const uint32_t *tokens, const uint64_t *slots, uint64_t batch_n
) {
    @autoreleasepool {
        MetalKvPagedPool *p = mp_get_pool(pool_handle);
        if (!p || !tokens || !slots || batch_n == 0u || batch_n > p->max_batch) return -1;
        MetalKvSession *s = mt_kv_get(p->session_handle);
        if (!s || !s->finalized) return -2;
        uint64_t eb = mp_elem_bytes(p->kv_dtype);
        for (uint64_t b = 0u; b < batch_n; ++b) {
            uint64_t sl = slots[b];
            if (sl >= p->max_batch) return -4;
            uint32_t pos = p->h_slot_pos[sl];
            if ((uint64_t)pos >= p->max_seq) return -5;
            uint64_t lblk = (uint64_t)(pos / METAL_KV_PAGE_TOKENS);
            int32_t *row = &p->h_block_table[sl * p->max_blocks_per_seq];
            if (row[lblk] < 0) {
                int32_t np = mp_alloc_page(p);
                if (np < 0) return -6;
                row[lblk] = np;
            } else if (p->h_page_refcount[row[lblk]] > 1u) {
                int32_t old_p = row[lblk];
                int32_t new_p = mp_alloc_page(p);
                if (new_p < 0) return -6;
                uint64_t page_bytes = p->kv_heads * METAL_KV_PAGE_TOKENS * p->head_dim * eb;
                uint64_t so = (uint64_t)old_p * page_bytes;
                uint64_t doff = (uint64_t)new_p * page_bytes;
                id<MTLCommandBuffer> bcb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
                id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
                for (uint64_t l = 0u; l < p->depth; ++l) {
                    [blit copyFromBuffer:mt_buf(p->k_pool[l]) sourceOffset:so toBuffer:mt_buf(p->k_pool[l]) destinationOffset:doff size:page_bytes];
                    [blit copyFromBuffer:mt_buf(p->v_pool[l]) sourceOffset:so toBuffer:mt_buf(p->v_pool[l]) destinationOffset:doff size:page_bytes];
                    if (p->kv_dtype == 2) {
                        uint64_t sbytes = p->kv_heads * METAL_KV_PAGE_TOKENS * sizeof(float);
                        uint64_t sso = (uint64_t)old_p * sbytes;
                        uint64_t sdo = (uint64_t)new_p * sbytes;
                        [blit copyFromBuffer:mt_buf(p->k_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->k_scale_pool[l]) destinationOffset:sdo size:sbytes];
                        [blit copyFromBuffer:mt_buf(p->v_scale_pool[l]) sourceOffset:sso toBuffer:mt_buf(p->v_scale_pool[l]) destinationOffset:sdo size:sbytes];
                    }
                }
                [blit endEncoding];
                [bcb commit];
                [bcb waitUntilCompleted];
                p->h_page_refcount[old_p] -= 1u;
                row[lblk] = new_p;
            }
            memcpy(&p->h_tbl_tmp[b * p->max_blocks_per_seq], row, (size_t)p->max_blocks_per_seq * sizeof(int32_t));
            p->h_pos_tmp[b] = pos;
        }
        memcpy([mt_buf(p->d_block_table) contents], p->h_tbl_tmp, (size_t)(batch_n * p->max_blocks_per_seq * sizeof(int32_t)));
        memcpy([mt_buf(p->d_slot_pos) contents], p->h_pos_tmp, (size_t)(batch_n * sizeof(uint32_t)));
        memcpy([mt_buf(p->d_tokens) contents], tokens, (size_t)(batch_n * sizeof(uint32_t)));
        id<MTLCommandBuffer> cb = [mt_kv_queue(s) commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        mp_encode_batch_body(e, p, s, batch_n, 0);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -5;
        for (uint64_t b = 0u; b < batch_n; ++b) p->h_slot_pos[slots[b]] += 1u;
        return 0;
    }
}

int32_t marrow_metal_kv_batch_prefill_slot(
    uint64_t pool_handle, uint64_t slot, const uint32_t *tokens, uint64_t seq_q
) {
    if (!tokens || seq_q == 0u) return -1;
    for (uint64_t t = 0u; t < seq_q; ++t) {
        int32_t rc = marrow_metal_kv_batch_step_no_logits(pool_handle, &tokens[t], &slot, 1u);
        if (rc != 0) return rc;
    }
    return 0;
}

#endif
