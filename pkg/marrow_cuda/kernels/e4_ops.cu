/*
 * Wave E4 CUDA kernels (compiled standalone to build/marrow_cuda_e4_ops.cubin).
 * Keeps train_ops.cu untouched for concurrent session isolation.
 */
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#define E4_PAGE_TOKENS 16u

__device__ __forceinline__ float e4_f32_from_fp8_e4m3fn(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    float val = 0.0f;
    if (exp == 0u) {
        val = ldexpf((float)mant, -9);
    } else if (exp == 15u && mant == 7u) {
        return __int_as_float(0x7FC00000);
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ float e4_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float e4_block_sum_256(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = e4_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = e4_warp_sum(t);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float e4_softcap(float x, float cap) {
    return (cap > 0.0f) ? (cap * tanhf(x / cap)) : x;
}

/* Rotate Q into q_rot for all heads (shared helper for I8 paged KV). */
extern "C" __global__ void e4_kv_paged_rope_q_f32(
    const float* q_in,
    float* q_rot,
    const uint32_t* slot_pos,
    const float* inv_freq,
    uint64_t batch_n,
    uint64_t heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = batch_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t b = tmp / heads;
    float pos = (float)slot_pos[b];
    float ang = pos * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t off = (b * heads + h) * head_dim;
    float q0 = q_in[off + j];
    float q1 = q_in[off + j + half_d];
    q_rot[off + j]          = q0 * cs - q1 * sn;
    q_rot[off + j + half_d] = q0 * sn + q1 * cs;
}

/* Paged RoPE + FP16 KV append: 1 thread per (b, h, j < head_dim/2). */
extern "C" __global__ void e4_kv_paged_rope_append_f16(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    float* q_rot,
    __half* k_pool,
    __half* v_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    const float* inv_freq,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = batch_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t b = tmp / heads;
    uint32_t pos = slot_pos[b];
    float ang = (float)pos * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t qoff = (b * heads + h) * head_dim;
    float q0 = q_in[qoff + j];
    float q1 = q_in[qoff + j + half_d];
    q_rot[qoff + j]          = q0 * cs - q1 * sn;
    q_rot[qoff + j + half_d] = q0 * sn + q1 * cs;
    if (h < kv_heads) {
        int32_t pb = block_table[b * max_blocks + (uint64_t)(pos / E4_PAGE_TOKENS)];
        if (pb < 0) return;
        uint64_t pit = (uint64_t)(pos % E4_PAGE_TOKENS);
        uint64_t koff = (b * kv_heads + h) * head_dim;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        uint64_t poff = (((uint64_t)pb * kv_heads + h) * E4_PAGE_TOKENS + pit) * head_dim;
        k_pool[poff + j]          = __float2half_rn(k0 * cs - k1 * sn);
        k_pool[poff + j + half_d] = __float2half_rn(k0 * sn + k1 * cs);
        v_pool[poff + j]          = __float2half_rn(v_in[koff + j]);
        v_pool[poff + j + half_d] = __float2half_rn(v_in[koff + j + half_d]);
    }
}

/* Paged RoPE + per-(page, kv_head, pit) symmetric INT8 KV append. Grid=(batch_n * kv_heads), Block=128. */
extern "C" __global__ void e4_kv_paged_rope_append_i8(
    const float* k_in,
    const float* v_in,
    int8_t* k_pool,
    int8_t* v_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    const float* inv_freq,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * kv_heads) return;
    uint64_t b = bid / kv_heads;
    uint64_t kh = bid % kv_heads;
    uint32_t pos = slot_pos[b];
    int32_t pb = block_table[b * max_blocks + (uint64_t)(pos / E4_PAGE_TOKENS)];
    if (pb < 0) return;
    uint64_t pit = (uint64_t)(pos % E4_PAGE_TOKENS);
    uint64_t half_d = head_dim >> 1;
    uint64_t koff = (b * kv_heads + kh) * head_dim;
    uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + pit;
    uint64_t poff = soff * head_dim;

    __shared__ float sk[256];
    __shared__ float sv[256];
    __shared__ float smem[8];
    __shared__ float s_ks;
    __shared__ float s_vs;

    float kmax = 0.0f;
    float vmax = 0.0f;
    for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
        float ang = (float)pos * inv_freq[j];
        float cs = cosf(ang) * mscale;
        float sn = sinf(ang) * mscale;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k0 * sn + k1 * cs;
        float v0 = v_in[koff + j];
        float v1 = v_in[koff + j + half_d];
        if (head_dim <= 256u) {
            sk[j] = rk0; sk[j + half_d] = rk1;
            sv[j] = v0;  sv[j + half_d] = v1;
        }
        kmax = fmaxf(kmax, fmaxf(fabsf(rk0), fabsf(rk1)));
        vmax = fmaxf(vmax, fmaxf(fabsf(v0), fabsf(v1)));
    }
    /* Block max reduction */
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kmax = fmaxf(kmax, __shfl_down_sync(0xFFFFFFFFu, kmax, off));
        vmax = fmaxf(vmax, __shfl_down_sync(0xFFFFFFFFu, vmax, off));
    }
    if (lane == 0) { smem[wid] = kmax; smem[wid + 4] = vmax; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float km = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        float vm = fmaxf(fmaxf(smem[4], smem[5]), fmaxf(smem[6], smem[7]));
        s_ks = (km > 1e-12f) ? (km / 127.0f) : 1.0f;
        s_vs = (vm > 1e-12f) ? (vm / 127.0f) : 1.0f;
        k_scale_pool[soff] = s_ks;
        v_scale_pool[soff] = s_vs;
    }
    __syncthreads();
    float ik = 1.0f / s_ks;
    float iv = 1.0f / s_vs;
    if (head_dim <= 256u) {
        for (uint64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            int qk = __float2int_rn(sk[d] * ik);
            int qv = __float2int_rn(sv[d] * iv);
            if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
            if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
            k_pool[poff + d] = (int8_t)qk;
            v_pool[poff + d] = (int8_t)qv;
        }
    } else {
        for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
            float ang = (float)pos * inv_freq[j];
            float cs = cosf(ang) * mscale;
            float sn = sinf(ang) * mscale;
            float k0 = k_in[koff + j];
            float k1 = k_in[koff + j + half_d];
            int qk0 = max(-127, min(127, __float2int_rn((k0 * cs - k1 * sn) * ik)));
            int qk1 = max(-127, min(127, __float2int_rn((k0 * sn + k1 * cs) * ik)));
            int qv0 = max(-127, min(127, __float2int_rn(v_in[koff + j] * iv)));
            int qv1 = max(-127, min(127, __float2int_rn(v_in[koff + j + half_d] * iv)));
            k_pool[poff + j] = (int8_t)qk0;
            k_pool[poff + j + half_d] = (int8_t)qk1;
            v_pool[poff + j] = (int8_t)qv0;
            v_pool[poff + j + half_d] = (int8_t)qv1;
        }
    }
}

/* Online-softmax O(kv_len * d) paged GQA SDPA (F32 KV) with softcap and sliding window. */
extern "C" __global__ void e4_kv_paged_gqa_sdpa_f32(
    const float* q_rot,
    const float* k_pool,
    const float* v_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    float* out,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * heads) return;
    uint64_t b = bid / heads;
    uint64_t h = bid % heads;
    uint64_t g = heads / kv_heads;
    uint64_t kh = h / g;
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (b * heads + h) * head_dim;
    float* o = out + (b * heads + h) * head_dim;
    const int32_t* row_tbl = block_table + b * max_blocks;

    __shared__ float smem[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    uint64_t d1 = threadIdx.x + 256u;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < head_dim) ? q[d1] : 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t poff = (((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS)) * head_dim;
        float dot = 0.0f;
        float k0 = (d0 < head_dim) ? k_pool[poff + d0] : 0.0f;
        float k1 = (d1 < head_dim) ? k_pool[poff + d1] : 0.0f;
        dot = q0 * k0 + q1 * k1;
        for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) {
            dot += q[d] * k_pool[poff + d];
        }
        float score = e4_block_sum_256(dot, smem) * scale;
        score = e4_softcap(score, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * v_pool[poff + d0];
        if (d1 < head_dim) acc1 = acc1 * alpha + p * v_pool[poff + d1];
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < head_dim) o[d0] = acc0 * inv_l;
    if (d1 < head_dim) o[d1] = acc1 * inv_l;
}

/* Online-softmax O(kv_len * d) paged GQA SDPA (FP16 KV) with softcap and sliding window. */
extern "C" __global__ void e4_kv_paged_gqa_sdpa_f16(
    const float* q_rot,
    const __half* k_pool,
    const __half* v_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    float* out,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * heads) return;
    uint64_t b = bid / heads;
    uint64_t h = bid % heads;
    uint64_t g = heads / kv_heads;
    uint64_t kh = h / g;
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (b * heads + h) * head_dim;
    float* o = out + (b * heads + h) * head_dim;
    const int32_t* row_tbl = block_table + b * max_blocks;

    __shared__ float smem[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    uint64_t d1 = threadIdx.x + 256u;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < head_dim) ? q[d1] : 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t poff = (((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS)) * head_dim;
        float k0 = (d0 < head_dim) ? __half2float(k_pool[poff + d0]) : 0.0f;
        float k1 = (d1 < head_dim) ? __half2float(k_pool[poff + d1]) : 0.0f;
        float dot = q0 * k0 + q1 * k1;
        for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) {
            dot += q[d] * __half2float(k_pool[poff + d]);
        }
        float score = e4_block_sum_256(dot, smem) * scale;
        score = e4_softcap(score, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * __half2float(v_pool[poff + d0]);
        if (d1 < head_dim) acc1 = acc1 * alpha + p * __half2float(v_pool[poff + d1]);
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < head_dim) o[d0] = acc0 * inv_l;
    if (d1 < head_dim) o[d1] = acc1 * inv_l;
}

/* Online-softmax O(kv_len * d) paged GQA SDPA (INT8 KV) with softcap and sliding window. */
extern "C" __global__ void e4_kv_paged_gqa_sdpa_i8(
    const float* q_rot,
    const int8_t* k_pool,
    const int8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* block_table,
    const uint32_t* slot_pos,
    float* out,
    uint64_t batch_n,
    uint64_t max_blocks,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= batch_n * heads) return;
    uint64_t b = bid / heads;
    uint64_t h = bid % heads;
    uint64_t g = heads / kv_heads;
    uint64_t kh = h / g;
    uint64_t kv_len = (uint64_t)slot_pos[b] + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (b * heads + h) * head_dim;
    float* o = out + (b * heads + h) * head_dim;
    const int32_t* row_tbl = block_table + b * max_blocks;

    __shared__ float smem[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    uint64_t d1 = threadIdx.x + 256u;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < head_dim) ? q[d1] : 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS);
        uint64_t poff = soff * head_dim;
        float ks = k_scale_pool[soff];
        float vs = v_scale_pool[soff];
        float k0 = (d0 < head_dim) ? ((float)k_pool[poff + d0] * ks) : 0.0f;
        float k1 = (d1 < head_dim) ? ((float)k_pool[poff + d1] * ks) : 0.0f;
        float dot = q0 * k0 + q1 * k1;
        for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) {
            dot += q[d] * ((float)k_pool[poff + d] * ks);
        }
        float score = e4_block_sum_256(dot, smem) * scale;
        score = e4_softcap(score, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * ((float)v_pool[poff + d0] * vs);
        if (d1 < head_dim) acc1 = acc1 * alpha + p * ((float)v_pool[poff + d1] * vs);
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < head_dim) o[d0] = acc0 * inv_l;
    if (d1 < head_dim) o[d1] = acc1 * inv_l;
}

/* MoE top-k softmax router: 1 block (32 threads) per token row. */
extern "C" __global__ void e4_moe_topk_router_f32(
    const float* logits,
    int32_t* topk_idx,
    float* topk_weights,
    uint64_t rows,
    uint64_t num_experts,
    uint64_t top_k,
    int32_t renorm
) {
    uint64_t r = (uint64_t)blockIdx.x;
    if (r >= rows || num_experts == 0u || top_k == 0u) return;
    if (threadIdx.x != 0) return;
    const float* row = logits + r * num_experts;
    int32_t* oi = topk_idx + r * top_k;
    float* ow = topk_weights + r * top_k;
    float mx = -1.0e30f;
    for (uint64_t e = 0u; e < num_experts; ++e) {
        if (row[e] > mx) mx = row[e];
    }
    float denom = 0.0f;
    for (uint64_t e = 0u; e < num_experts; ++e) denom += expf(row[e] - mx);
    float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    float picked_sum = 0.0f;
    for (uint64_t k = 0u; k < top_k; ++k) {
        float best_v = -1.0e30f;
        int32_t best_e = 0;
        for (uint64_t e = 0u; e < num_experts; ++e) {
            int used = 0;
            for (uint64_t p = 0u; p < k; ++p) {
                if (oi[p] == (int32_t)e) { used = 1; break; }
            }
            if (!used && row[e] > best_v) {
                best_v = row[e];
                best_e = (int32_t)e;
            }
        }
        oi[k] = best_e;
        float w = expf(best_v - mx) * inv_d;
        ow[k] = w;
        picked_sum += w;
    }
    if (renorm && picked_sum > 1e-12f) {
        float inv_p = 1.0f / picked_sum;
        for (uint64_t k = 0u; k < top_k; ++k) ow[k] *= inv_p;
    }
}

/* Native FP8 E4M3FN GEMV: 1 warp per output row, 8 warps per block. */
extern "C" __global__ void e4_fp8_e4m3_gemv_f32(
    const float* x,
    const uint8_t* w_fp8,
    float w_scale,
    float* y,
    uint64_t n,
    uint64_t k,
    int32_t add_to_out
) {
    uint64_t row = (uint64_t)blockIdx.x * 8u + (uint64_t)(threadIdx.x >> 5);
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    const uint8_t* wr = w_fp8 + row * k;
    float acc = 0.0f;
    for (uint64_t j = (uint64_t)lane; j < k; j += 32u) {
        acc += e4_f32_from_fp8_e4m3fn(wr[j]) * x[j];
    }
    acc = e4_warp_sum(acc) * w_scale;
    if (lane == 0) {
        y[row] = add_to_out ? (y[row] + acc) : acc;
    }
}

/* Recurrent DeltaNet / Linear-Attention SSM step:
 * S_t = decay * S_{t-1} + outer(k_t, v_t - S_{t-1}^T k_t)
 * y_t = S_t^T q_t
 * Grid = (batch * heads), Block = 128 threads (each handles a slice of d_v columns).
 */
extern "C" __global__ void e4_ssm_deltanet_step_f32(
    float* state,
    const float* q,
    const float* k,
    const float* v,
    float decay,
    float* out,
    uint64_t batch,
    uint64_t heads,
    uint64_t d_k,
    uint64_t d_v
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads) return;
    float* s_bh = state + bh * d_k * d_v;
    const float* q_bh = q + bh * d_k;
    const float* k_bh = k + bh * d_k;
    const float* v_bh = v + bh * d_v;
    float* o_bh = out + bh * d_v;

    for (uint64_t j = (uint64_t)threadIdx.x; j < d_v; j += blockDim.x) {
        float sk = 0.0f;
        for (uint64_t i = 0u; i < d_k; ++i) {
            sk += (decay * s_bh[i * d_v + j]) * k_bh[i];
        }
        float err = v_bh[j] - sk;
        float o = 0.0f;
        for (uint64_t i = 0u; i < d_k; ++i) {
            float ns = decay * s_bh[i * d_v + j] + k_bh[i] * err;
            s_bh[i * d_v + j] = ns;
            o += ns * q_bh[i];
        }
        o_bh[j] = o;
    }
}

/* Chunked paged RoPE for Q only (shared helper for INT8 chunk prefill). */
extern "C" __global__ void e4_kv_paged_rope_q_chunk_f32(
    const float* q_in,
    float* q_rot,
    uint64_t start_pos,
    uint64_t chunk_n,
    const float* inv_freq,
    uint64_t heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = chunk_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t t = tmp / heads;
    float ang = (float)(start_pos + t) * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t off = (t * heads + h) * head_dim;
    float q0 = q_in[off + j];
    float q1 = q_in[off + j + half_d];
    q_rot[off + j]          = q0 * cs - q1 * sn;
    q_rot[off + j + half_d] = q0 * sn + q1 * cs;
}

/* Chunked paged RoPE + F32 KV append for a single slot. */
extern "C" __global__ void e4_kv_paged_rope_chunk_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    float* q_rot,
    float* k_pool,
    float* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    uint64_t chunk_n,
    const float* inv_freq,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = chunk_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t t = tmp / heads;
    uint64_t pos = start_pos + t;
    float ang = (float)pos * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t qoff = (t * heads + h) * head_dim;
    float q0 = q_in[qoff + j];
    float q1 = q_in[qoff + j + half_d];
    q_rot[qoff + j]          = q0 * cs - q1 * sn;
    q_rot[qoff + j + half_d] = q0 * sn + q1 * cs;
    if (h < kv_heads) {
        int32_t pb = row_tbl[pos / E4_PAGE_TOKENS];
        if (pb < 0) return;
        uint64_t pit = pos % E4_PAGE_TOKENS;
        uint64_t koff = (t * kv_heads + h) * head_dim;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        uint64_t poff = (((uint64_t)pb * kv_heads + h) * E4_PAGE_TOKENS + pit) * head_dim;
        k_pool[poff + j]          = k0 * cs - k1 * sn;
        k_pool[poff + j + half_d] = k0 * sn + k1 * cs;
        v_pool[poff + j]          = v_in[koff + j];
        v_pool[poff + j + half_d] = v_in[koff + j + half_d];
    }
}

/* Chunked paged RoPE + FP16 KV append for a single slot. */
extern "C" __global__ void e4_kv_paged_rope_chunk_f16(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    float* q_rot,
    __half* k_pool,
    __half* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    uint64_t chunk_n,
    const float* inv_freq,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t half_d = head_dim >> 1;
    uint64_t total = chunk_n * heads * half_d;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t j = idx % half_d;
    uint64_t tmp = idx / half_d;
    uint64_t h = tmp % heads;
    uint64_t t = tmp / heads;
    uint64_t pos = start_pos + t;
    float ang = (float)pos * inv_freq[j];
    float cs = cosf(ang) * mscale;
    float sn = sinf(ang) * mscale;
    uint64_t qoff = (t * heads + h) * head_dim;
    float q0 = q_in[qoff + j];
    float q1 = q_in[qoff + j + half_d];
    q_rot[qoff + j]          = q0 * cs - q1 * sn;
    q_rot[qoff + j + half_d] = q0 * sn + q1 * cs;
    if (h < kv_heads) {
        int32_t pb = row_tbl[pos / E4_PAGE_TOKENS];
        if (pb < 0) return;
        uint64_t pit = pos % E4_PAGE_TOKENS;
        uint64_t koff = (t * kv_heads + h) * head_dim;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        uint64_t poff = (((uint64_t)pb * kv_heads + h) * E4_PAGE_TOKENS + pit) * head_dim;
        k_pool[poff + j]          = __float2half_rn(k0 * cs - k1 * sn);
        k_pool[poff + j + half_d] = __float2half_rn(k0 * sn + k1 * cs);
        v_pool[poff + j]          = __float2half_rn(v_in[koff + j]);
        v_pool[poff + j + half_d] = __float2half_rn(v_in[koff + j + half_d]);
    }
}

/* Chunked paged RoPE + symmetric INT8 KV append. Grid=(chunk_n * kv_heads), Block=128. */
extern "C" __global__ void e4_kv_paged_rope_chunk_i8(
    const float* k_in,
    const float* v_in,
    int8_t* k_pool,
    int8_t* v_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    uint64_t chunk_n,
    const float* inv_freq,
    uint64_t kv_heads,
    uint64_t head_dim,
    float mscale
) {
    uint64_t bid = (uint64_t)blockIdx.x;
    if (bid >= chunk_n * kv_heads) return;
    uint64_t t = bid / kv_heads;
    uint64_t kh = bid % kv_heads;
    uint64_t pos = start_pos + t;
    int32_t pb = row_tbl[pos / E4_PAGE_TOKENS];
    if (pb < 0) return;
    uint64_t pit = pos % E4_PAGE_TOKENS;
    uint64_t half_d = head_dim >> 1;
    uint64_t koff = (t * kv_heads + kh) * head_dim;
    uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + pit;
    uint64_t poff = soff * head_dim;

    __shared__ float sk[256];
    __shared__ float sv[256];
    __shared__ float smem[8];
    __shared__ float s_ks;
    __shared__ float s_vs;

    float kmax = 0.0f;
    float vmax = 0.0f;
    for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
        float ang = (float)pos * inv_freq[j];
        float cs = cosf(ang) * mscale;
        float sn = sinf(ang) * mscale;
        float k0 = k_in[koff + j];
        float k1 = k_in[koff + j + half_d];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k0 * sn + k1 * cs;
        float v0 = v_in[koff + j];
        float v1 = v_in[koff + j + half_d];
        if (head_dim <= 256u) {
            sk[j] = rk0; sk[j + half_d] = rk1;
            sv[j] = v0;  sv[j + half_d] = v1;
        }
        kmax = fmaxf(kmax, fmaxf(fabsf(rk0), fabsf(rk1)));
        vmax = fmaxf(vmax, fmaxf(fabsf(v0), fabsf(v1)));
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kmax = fmaxf(kmax, __shfl_down_sync(0xFFFFFFFFu, kmax, off));
        vmax = fmaxf(vmax, __shfl_down_sync(0xFFFFFFFFu, vmax, off));
    }
    if (lane == 0) { smem[wid] = kmax; smem[wid + 4] = vmax; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float km = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        float vm = fmaxf(fmaxf(smem[4], smem[5]), fmaxf(smem[6], smem[7]));
        s_ks = (km > 1e-12f) ? (km / 127.0f) : 1.0f;
        s_vs = (vm > 1e-12f) ? (vm / 127.0f) : 1.0f;
        k_scale_pool[soff] = s_ks;
        v_scale_pool[soff] = s_vs;
    }
    __syncthreads();
    float ik = 1.0f / s_ks;
    float iv = 1.0f / s_vs;
    if (head_dim <= 256u) {
        for (uint64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            int qk = __float2int_rn(sk[d] * ik);
            int qv = __float2int_rn(sv[d] * iv);
            if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
            if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
            k_pool[poff + d] = (int8_t)qk;
            v_pool[poff + d] = (int8_t)qv;
        }
    } else {
        for (uint64_t j = threadIdx.x; j < half_d; j += blockDim.x) {
            float ang = (float)pos * inv_freq[j];
            float cs = cosf(ang) * mscale;
            float sn = sinf(ang) * mscale;
            float k0 = k_in[koff + j];
            float k1 = k_in[koff + j + half_d];
            int qk0 = max(-127, min(127, __float2int_rn((k0 * cs - k1 * sn) * ik)));
            int qk1 = max(-127, min(127, __float2int_rn((k0 * sn + k1 * cs) * ik)));
            int qv0 = max(-127, min(127, __float2int_rn(v_in[koff + j] * iv)));
            int qv1 = max(-127, min(127, __float2int_rn(v_in[koff + j + half_d] * iv)));
            k_pool[poff + j] = (int8_t)qk0;
            k_pool[poff + j + half_d] = (int8_t)qk1;
            v_pool[poff + j] = (int8_t)qv0;
            v_pool[poff + j + half_d] = (int8_t)qv1;
        }
    }
}

/* Chunked causal paged GQA SDPA (F32 KV). Grid=(chunk_n, heads), Block=256. */
extern "C" __global__ void e4_kv_paged_causal_sdpa_f32(
    const float* q_rot,
    const float* k_pool,
    const float* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_idx = (uint64_t)blockIdx.x;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_idx >= chunk_n || h >= heads) return;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t kv_len = start_pos + q_idx + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (q_idx * heads + h) * head_dim;
    float* o = out + (q_idx * heads + h) * head_dim;

    __shared__ float smem[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    uint64_t d1 = threadIdx.x + 256u;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < head_dim) ? q[d1] : 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t poff = (((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS)) * head_dim;
        float k0 = (d0 < head_dim) ? k_pool[poff + d0] : 0.0f;
        float k1 = (d1 < head_dim) ? k_pool[poff + d1] : 0.0f;
        float dot = q0 * k0 + q1 * k1;
        for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) {
            dot += q[d] * k_pool[poff + d];
        }
        float score = e4_softcap(e4_block_sum_256(dot, smem) * scale, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * v_pool[poff + d0];
        if (d1 < head_dim) acc1 = acc1 * alpha + p * v_pool[poff + d1];
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < head_dim) o[d0] = acc0 * inv_l;
    if (d1 < head_dim) o[d1] = acc1 * inv_l;
}

/* Chunked causal paged GQA SDPA (FP16 KV). Grid=(chunk_n, heads), Block=256. */
extern "C" __global__ void e4_kv_paged_causal_sdpa_f16(
    const float* q_rot,
    const __half* k_pool,
    const __half* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_idx = (uint64_t)blockIdx.x;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_idx >= chunk_n || h >= heads) return;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t kv_len = start_pos + q_idx + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (q_idx * heads + h) * head_dim;
    float* o = out + (q_idx * heads + h) * head_dim;

    __shared__ float smem[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    uint64_t d1 = threadIdx.x + 256u;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < head_dim) ? q[d1] : 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t poff = (((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS)) * head_dim;
        float k0 = (d0 < head_dim) ? __half2float(k_pool[poff + d0]) : 0.0f;
        float k1 = (d1 < head_dim) ? __half2float(k_pool[poff + d1]) : 0.0f;
        float dot = q0 * k0 + q1 * k1;
        for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) {
            dot += q[d] * __half2float(k_pool[poff + d]);
        }
        float score = e4_softcap(e4_block_sum_256(dot, smem) * scale, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * __half2float(v_pool[poff + d0]);
        if (d1 < head_dim) acc1 = acc1 * alpha + p * __half2float(v_pool[poff + d1]);
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < head_dim) o[d0] = acc0 * inv_l;
    if (d1 < head_dim) o[d1] = acc1 * inv_l;
}

/* Chunked causal paged GQA SDPA (INT8 KV). Grid=(chunk_n, heads), Block=256. */
extern "C" __global__ void e4_kv_paged_causal_sdpa_i8(
    const float* q_rot,
    const int8_t* k_pool,
    const int8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_idx = (uint64_t)blockIdx.x;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_idx >= chunk_n || h >= heads) return;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t kv_len = start_pos + q_idx + 1u;
    uint64_t start = (sliding_window > 0u && kv_len > sliding_window) ? (kv_len - sliding_window) : 0u;
    const float* q = q_rot + (q_idx * heads + h) * head_dim;
    float* o = out + (q_idx * heads + h) * head_dim;

    __shared__ float smem[8];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    uint64_t d0 = threadIdx.x;
    uint64_t d1 = threadIdx.x + 256u;
    float q0 = (d0 < head_dim) ? q[d0] : 0.0f;
    float q1 = (d1 < head_dim) ? q[d1] : 0.0f;

    for (uint64_t t = start; t < kv_len; ++t) {
        int32_t pb = row_tbl[t / E4_PAGE_TOKENS];
        if (pb < 0) continue;
        uint64_t soff = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS + (t % E4_PAGE_TOKENS);
        uint64_t poff = soff * head_dim;
        float ks = k_scale_pool[soff];
        float vs = v_scale_pool[soff];
        float k0 = (d0 < head_dim) ? ((float)k_pool[poff + d0] * ks) : 0.0f;
        float k1 = (d1 < head_dim) ? ((float)k_pool[poff + d1] * ks) : 0.0f;
        float dot = q0 * k0 + q1 * k1;
        for (uint64_t d = threadIdx.x + 512u; d < head_dim; d += 256u) {
            dot += q[d] * ((float)k_pool[poff + d] * ks);
        }
        float score = e4_softcap(e4_block_sum_256(dot, smem) * scale, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        if (d0 < head_dim) acc0 = acc0 * alpha + p * ((float)v_pool[poff + d0] * vs);
        if (d1 < head_dim) acc1 = acc1 * alpha + p * ((float)v_pool[poff + d1] * vs);
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (d0 < head_dim) o[d0] = acc0 * inv_l;
    if (d1 < head_dim) o[d1] = acc1 * inv_l;
}

/* On-GPU batched greedy argmax. Grid=(batch_n), Block=256. Ties break to lowest index. */
extern "C" __global__ void e4_batched_argmax_f32(
    const float* logits,
    uint32_t* out_tokens,
    uint64_t batch_n,
    uint64_t vocab
) {
    uint64_t b = (uint64_t)blockIdx.x;
    if (b >= batch_n || vocab == 0u) return;
    const float* row = logits + b * vocab;
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0u;
    for (uint64_t v = (uint64_t)threadIdx.x; v < vocab; v += 256u) {
        float val = row[v];
        if (val > best_v || (val == best_v && (uint32_t)v < best_i)) {
            best_v = val;
            best_i = (uint32_t)v;
        }
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 8) ? sv[lane] : -3.402823466e+38f;
        best_i = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_tokens[b] = best_i;
    }
}

/* Tiled paged flash prefill: BR=16 queries share each 16-token KV page in smem.
 * Block=512 (16 warps, 1 warp per query row). Warp-shuffle dot products eliminate
 * per-token block barriers. Requires head_dim <= 256.
 */
template <int DMAX>
__device__ __forceinline__ void e4_paged_flash_warp_step(
    uint32_t lane,
    uint32_t hd,
    uint64_t q_abs,
    uint64_t q_start,
    uint64_t page_base_t,
    const float* __restrict__ sk,
    const float* __restrict__ sv,
    const float q_reg[DMAX],
    float acc[DMAX],
    float& m,
    float& l,
    float scale,
    float softcap,
    int valid_q
) {
    if (!valid_q) return;
    #pragma unroll
    for (uint32_t pt = 0u; pt < E4_PAGE_TOKENS; ++pt) {
        uint64_t t_abs = page_base_t + pt;
        if (t_abs < q_start || t_abs > q_abs) continue;
        const float* krow = sk + (uint64_t)pt * hd;
        const float* vrow = sv + (uint64_t)pt * hd;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < DMAX; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) dot = fmaf(q_reg[c], krow[d], dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
        score = e4_softcap(score, softcap);
        float m_new = fmaxf(m, score);
        float alpha = (m > -1.0e29f) ? __expf(m - m_new) : 0.0f;
        float p = __expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        #pragma unroll
        for (int c = 0; c < DMAX; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) acc[c] = fmaf(p, vrow[d], acc[c] * alpha);
        }
    }
}

extern "C" __global__ void e4_kv_paged_flash_prefill_f32(
    const float* q_rot,
    const float* k_pool,
    const float* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_block = (uint64_t)blockIdx.x * E4_PAGE_TOKENS;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_block >= chunk_n || h >= heads || head_dim > 256u) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hd = (uint32_t)head_dim;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t q_idx = q_block + (uint64_t)wid;
    int valid_q = (q_idx < chunk_n);
    uint64_t q_abs = start_pos + q_idx;
    uint64_t q_start = (sliding_window > 0u && (q_abs + 1u) > sliding_window) ? (q_abs + 1u - sliding_window) : 0u;
    uint64_t block_end_q = q_block + E4_PAGE_TOKENS - 1u;
    if (block_end_q >= chunk_n) block_end_q = chunk_n - 1u;
    uint64_t block_max_abs = start_pos + block_end_q;
    uint64_t block_min_abs = start_pos + q_block;
    uint64_t block_min_start = (sliding_window > 0u && (block_min_abs + 1u) > sliding_window) ? (block_min_abs + 1u - sliding_window) : 0u;
    uint64_t first_blk = block_min_start / E4_PAGE_TOKENS;
    uint64_t last_blk = block_max_abs / E4_PAGE_TOKENS;

    __shared__ float sk[E4_PAGE_TOKENS * 256];
    __shared__ float sv[E4_PAGE_TOKENS * 256];

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (valid_q && d < hd) ? q_rot[(q_idx * heads + h) * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m = -1.0e30f;
    float l = 0.0f;
    uint32_t total_kv = E4_PAGE_TOKENS * hd;

    for (uint64_t blk = first_blk; blk <= last_blk; ++blk) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t pbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS * head_dim;
        for (uint32_t idx = threadIdx.x; idx < total_kv; idx += 512u) {
            sk[idx] = k_pool[pbase + idx];
            sv[idx] = v_pool[pbase + idx];
        }
        __syncthreads();
        if (hd <= 128u) {
            e4_paged_flash_warp_step<4>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        } else {
            e4_paged_flash_warp_step<8>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        }
        __syncthreads();
    }
    if (valid_q) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* o = out + (q_idx * heads + h) * head_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) o[d] = acc[c] * inv_l;
        }
    }
}

extern "C" __global__ void e4_kv_paged_flash_prefill_f16(
    const float* q_rot,
    const __half* k_pool,
    const __half* v_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_block = (uint64_t)blockIdx.x * E4_PAGE_TOKENS;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_block >= chunk_n || h >= heads || head_dim > 256u) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hd = (uint32_t)head_dim;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t q_idx = q_block + (uint64_t)wid;
    int valid_q = (q_idx < chunk_n);
    uint64_t q_abs = start_pos + q_idx;
    uint64_t q_start = (sliding_window > 0u && (q_abs + 1u) > sliding_window) ? (q_abs + 1u - sliding_window) : 0u;
    uint64_t block_end_q = q_block + E4_PAGE_TOKENS - 1u;
    if (block_end_q >= chunk_n) block_end_q = chunk_n - 1u;
    uint64_t block_max_abs = start_pos + block_end_q;
    uint64_t block_min_abs = start_pos + q_block;
    uint64_t block_min_start = (sliding_window > 0u && (block_min_abs + 1u) > sliding_window) ? (block_min_abs + 1u - sliding_window) : 0u;
    uint64_t first_blk = block_min_start / E4_PAGE_TOKENS;
    uint64_t last_blk = block_max_abs / E4_PAGE_TOKENS;

    __shared__ float sk[E4_PAGE_TOKENS * 256];
    __shared__ float sv[E4_PAGE_TOKENS * 256];

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (valid_q && d < hd) ? q_rot[(q_idx * heads + h) * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m = -1.0e30f;
    float l = 0.0f;
    uint32_t total_kv = E4_PAGE_TOKENS * hd;

    for (uint64_t blk = first_blk; blk <= last_blk; ++blk) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t pbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS * head_dim;
        for (uint32_t idx = threadIdx.x; idx < total_kv; idx += 512u) {
            sk[idx] = __half2float(k_pool[pbase + idx]);
            sv[idx] = __half2float(v_pool[pbase + idx]);
        }
        __syncthreads();
        if (hd <= 128u) {
            e4_paged_flash_warp_step<4>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        } else {
            e4_paged_flash_warp_step<8>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        }
        __syncthreads();
    }
    if (valid_q) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* o = out + (q_idx * heads + h) * head_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) o[d] = acc[c] * inv_l;
        }
    }
}

extern "C" __global__ void e4_kv_paged_flash_prefill_i8(
    const float* q_rot,
    const int8_t* k_pool,
    const int8_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* row_tbl,
    uint64_t start_pos,
    float* out,
    uint64_t chunk_n,
    uint64_t heads,
    uint64_t kv_heads,
    uint64_t head_dim,
    float scale,
    float softcap,
    uint64_t sliding_window
) {
    uint64_t q_block = (uint64_t)blockIdx.x * E4_PAGE_TOKENS;
    uint64_t h = (uint64_t)blockIdx.y;
    if (q_block >= chunk_n || h >= heads || head_dim > 256u) return;
    uint32_t wid = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t hd = (uint32_t)head_dim;
    uint64_t kh = h / (heads / kv_heads);
    uint64_t q_idx = q_block + (uint64_t)wid;
    int valid_q = (q_idx < chunk_n);
    uint64_t q_abs = start_pos + q_idx;
    uint64_t q_start = (sliding_window > 0u && (q_abs + 1u) > sliding_window) ? (q_abs + 1u - sliding_window) : 0u;
    uint64_t block_end_q = q_block + E4_PAGE_TOKENS - 1u;
    if (block_end_q >= chunk_n) block_end_q = chunk_n - 1u;
    uint64_t block_max_abs = start_pos + block_end_q;
    uint64_t block_min_abs = start_pos + q_block;
    uint64_t block_min_start = (sliding_window > 0u && (block_min_abs + 1u) > sliding_window) ? (block_min_abs + 1u - sliding_window) : 0u;
    uint64_t first_blk = block_min_start / E4_PAGE_TOKENS;
    uint64_t last_blk = block_max_abs / E4_PAGE_TOKENS;

    __shared__ float sk[E4_PAGE_TOKENS * 256];
    __shared__ float sv[E4_PAGE_TOKENS * 256];
    __shared__ float s_ks[E4_PAGE_TOKENS];
    __shared__ float s_vs[E4_PAGE_TOKENS];

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        uint32_t d = lane + (uint32_t)(c * 32);
        q_reg[c] = (valid_q && d < hd) ? q_rot[(q_idx * heads + h) * head_dim + d] : 0.0f;
        acc[c] = 0.0f;
    }
    float m = -1.0e30f;
    float l = 0.0f;
    uint32_t total_kv = E4_PAGE_TOKENS * hd;

    for (uint64_t blk = first_blk; blk <= last_blk; ++blk) {
        int32_t pb = row_tbl[blk];
        if (pb < 0) continue;
        uint64_t sbase = ((uint64_t)pb * kv_heads + kh) * E4_PAGE_TOKENS;
        uint64_t pbase = sbase * head_dim;
        if (threadIdx.x < E4_PAGE_TOKENS) {
            s_ks[threadIdx.x] = k_scale_pool[sbase + threadIdx.x];
            s_vs[threadIdx.x] = v_scale_pool[sbase + threadIdx.x];
        }
        __syncthreads();
        for (uint32_t idx = threadIdx.x; idx < total_kv; idx += 512u) {
            uint32_t pt = idx / hd;
            sk[idx] = (float)k_pool[pbase + idx] * s_ks[pt];
            sv[idx] = (float)v_pool[pbase + idx] * s_vs[pt];
        }
        __syncthreads();
        if (hd <= 128u) {
            e4_paged_flash_warp_step<4>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        } else {
            e4_paged_flash_warp_step<8>(lane, hd, q_abs, q_start, blk * E4_PAGE_TOKENS, sk, sv, q_reg, acc, m, l, scale, softcap, valid_q);
        }
        __syncthreads();
    }
    if (valid_q) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* o = out + (q_idx * heads + h) * head_dim;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t d = lane + (uint32_t)(c * 32);
            if (d < hd) o[d] = acc[c] * inv_l;
        }
    }
}
