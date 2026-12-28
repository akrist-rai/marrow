// Self-contained CUDA C kernels for marrow device-resident CUDAGraph execution (SM 8.6+).
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, val, offset);
        val = other > val ? other : val;
    }
    return val;
}

extern "C" __global__ void k_f32_to_f16(const float* src, __half* dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

extern "C" __global__ void k_f16_to_f32(const __half* src, float* dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

extern "C" __global__ void k_f32_to_bf16(const float* src, __nv_bfloat16* dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

extern "C" __global__ void k_bf16_to_f32(const __nv_bfloat16* src, float* dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

extern "C" __global__ void k_copy_f32(const float* src, float* dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

extern "C" __global__ void k_embedding_f32(
    const float* weight,
    const int64_t* indices,
    float* out,
    uint64_t num_idx,
    uint64_t dim
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = num_idx * dim;
    if (idx < total) {
        uint64_t row = idx / dim;
        uint64_t col = idx - row * dim;
        int64_t tok = indices[row];
        out[idx] = weight[(uint64_t)tok * dim + col];
    }
}

extern "C" __global__ void k_embedding_f16(
    const __half* weight,
    const int64_t* indices,
    float* out,
    uint64_t num_idx,
    uint64_t dim
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = num_idx * dim;
    if (idx < total) {
        uint64_t row = idx / dim;
        uint64_t col = idx - row * dim;
        int64_t tok = indices[row];
        out[idx] = __half2float(weight[(uint64_t)tok * dim + col]);
    }
}

extern "C" __global__ void k_embedding_bf16(
    const __nv_bfloat16* weight,
    const int64_t* indices,
    float* out,
    uint64_t num_idx,
    uint64_t dim
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = num_idx * dim;
    if (idx < total) {
        uint64_t row = idx / dim;
        uint64_t col = idx - row * dim;
        int64_t tok = indices[row];
        out[idx] = __bfloat162float(weight[(uint64_t)tok * dim + col]);
    }
}

extern "C" __global__ void k_add_f32(const float* a, const float* b, float* out, uint64_t n, uint64_t b_len) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[b_len == n ? i : (i % b_len)];
}

extern "C" __global__ void k_sub_f32(const float* a, const float* b, float* out, uint64_t n, uint64_t b_len) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[b_len == n ? i : (i % b_len)];
}

extern "C" __global__ void k_mul_f32(const float* a, const float* b, float* out, uint64_t n, uint64_t b_len) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[b_len == n ? i : (i % b_len)];
}

extern "C" __global__ void k_div_f32(const float* a, const float* b, float* out, uint64_t n, uint64_t b_len) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] / b[b_len == n ? i : (i % b_len)];
}

extern "C" __global__ void k_broadcast_bin_f32(
    const float* a, const float* b, float* out,
    uint64_t n,
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t op_kind
) {
    uint64_t linear = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= n) return;
    uint32_t rem = (uint32_t)linear;
    uint32_t i3 = rem % d3; rem /= d3;
    uint32_t i2 = rem % d2; rem /= d2;
    uint32_t i1 = rem % d1; rem /= d1;
    uint32_t i0 = rem;
    uint64_t ai = (uint64_t)i0 * a0 + (uint64_t)i1 * a1 + (uint64_t)i2 * a2 + (uint64_t)i3 * a3;
    uint64_t bi = (uint64_t)i0 * b0 + (uint64_t)i1 * b1 + (uint64_t)i2 * b2 + (uint64_t)i3 * b3;
    float av = a[ai];
    float bv = b[bi];
    if (op_kind == 0u) out[linear] = av + bv;
    else if (op_kind == 1u) out[linear] = av - bv;
    else if (op_kind == 2u) out[linear] = av * bv;
    else out[linear] = av / bv;
}

extern "C" __global__ void k_scalar_f32(const float* a, float* out, uint64_t n, float s, uint32_t op_kind) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    if (op_kind == 0u) out[i] = v + s;
    else if (op_kind == 1u) out[i] = v - s;
    else if (op_kind == 2u) out[i] = v * s;
    else out[i] = v / s;
}

extern "C" __global__ void k_add_bias_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) out[i] += bias[i % cols];
}

extern "C" __global__ void k_add_bias_relu_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) {
        float v = out[i] + bias[i % cols];
        out[i] = v > 0.0f ? v : 0.0f;
    }
}

extern "C" __global__ void k_add_bias_gelu_erf_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) {
        float v = out[i] + bias[i % cols];
        out[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

extern "C" __global__ void k_add_bias_gelu_tanh_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) {
        float v = out[i] + bias[i % cols];
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

extern "C" __global__ void k_silu_mul_f32(const float* gate, const float* up, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" __global__ void k_add_row_bias_f32(float* out, const float* bias, uint64_t rows, uint64_t cols) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * cols;
    if (i < total) out[i] += bias[i / cols];
}

extern "C" __global__ void k_relu_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = inp[i]; out[i] = v > 0.0f ? v : 0.0f; }
}

extern "C" __global__ void k_silu_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = inp[i]; out[i] = v / (1.0f + expf(-v)); }
}

extern "C" __global__ void k_gelu_erf_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = inp[i];
        out[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

extern "C" __global__ void k_gelu_tanh_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = inp[i];
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        out[i] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

extern "C" __global__ void k_neg_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = -inp[i];
}

extern "C" __global__ void k_sqrt_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sqrtf(inp[i]);
}

extern "C" __global__ void k_rmsnorm_f32(
    const float* inp, const float* w, float* out,
    uint32_t rows, uint32_t cols, float eps, uint32_t has_w
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const float* x = inp + (uint64_t)row * cols;
    float* y = out + (uint64_t)row * cols;
    float sum_sq = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = x[c];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = sum_sq;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = rsqrtf(val / (float)cols + eps);
    }
    __syncthreads();
    float inv = shared[0];
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        y[c] = has_w ? (x[c] * inv * w[c]) : (x[c] * inv);
    }
}

extern "C" __global__ void k_layernorm_f32(
    const float* inp, const float* w, const float* b, float* out,
    uint32_t rows, uint32_t cols, float eps, uint32_t has_w, uint32_t has_b
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const float* x = inp + (uint64_t)row * cols;
    float* y = out + (uint64_t)row * cols;
    float s = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) s += x[c];
    s = warp_reduce_sum(s);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = val / (float)cols;
    }
    __syncthreads();
    float mean = shared[0];
    __syncthreads();
    float vs = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = x[c] - mean;
        vs += d * d;
    }
    vs = warp_reduce_sum(vs);
    if (lane == 0u) shared[wid] = vs;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = rsqrtf(val / (float)cols + eps);
    }
    __syncthreads();
    float rstd = shared[0];
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float nv = (x[c] - mean) * rstd;
        if (has_w) nv *= w[c];
        if (has_b) nv += b[c];
        y[c] = nv;
    }
}

extern "C" __global__ void k_batchnorm_eval_f32(
    const float* inp, const float* scale, const float* shift, float* out,
    uint64_t total, uint64_t channels, uint64_t spatial
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        uint64_t c = (i / spatial) % channels;
        out[i] = fmaf(inp[i], scale[c], shift[c]);
    }
}

extern "C" __global__ void k_softmax_causal_f32(
    float* data, uint32_t rows, uint32_t cols, uint32_t seq_q, uint32_t is_causal
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    float* r = data + (uint64_t)row * cols;
    uint32_t sq = row % seq_q;
    uint32_t limit = (is_causal && (sq + 1u) < cols) ? (sq + 1u) : cols;
    // A short row fits in four registers per lane. Keep the exponentials
    // in the warp until the final store, including the causal zero suffix.
    if (cols <= 128u && blockDim.x >= 32u) {
        if (threadIdx.x >= 32u) return;
        float values[4];
        float hi = -3.402823466e+38f;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned c = threadIdx.x + 32u * i;
            values[i] = c < limit ? r[c] : -3.402823466e+38f;
            hi = fmaxf(hi, values[i]);
        }
        hi = warp_reduce_max(hi);
        float sum = 0.0f;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned c = threadIdx.x + 32u * i;
            values[i] = c < limit ? expf(values[i] - hi) : 0.0f;
            sum += values[i];
        }
        float inv_sum = 1.0f / warp_reduce_sum(sum);
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            unsigned c = threadIdx.x + 32u * i;
            if (c < cols) r[c] = values[i] * inv_sum;
        }
        return;
    }
    float rmax = -3.402823466e+38f;
    for (uint32_t c = threadIdx.x; c < limit; c += blockDim.x) {
        float v = r[c];
        if (v > rmax) rmax = v;
    }
    rmax = warp_reduce_max(rmax);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = rmax;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : -3.402823466e+38f;
        val = warp_reduce_max(val);
        if (lane == 0u) shared[0] = val;
    }
    __syncthreads();
    float gmax = shared[0];
    __syncthreads();
    float denom = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = (c < limit) ? expf(r[c] - gmax) : 0.0f;
        r[c] = e;
        denom += e;
    }
    denom = warp_reduce_sum(denom);
    if (lane == 0u) shared[wid] = denom;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = 1.0f / val;
    }
    __syncthreads();
    float inv = shared[0];
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        r[c] *= inv;
    }
}

extern "C" __global__ void k_im2col_f32(
    const float* inp, float* col,
    uint32_t c_in, uint32_t h_in, uint32_t w_in,
    uint32_t kh, uint32_t kw,
    int32_t sh, int32_t sw, int32_t ph, int32_t pw, int32_t dh, int32_t dw,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t hw_out = (uint64_t)h_out * w_out;
    uint64_t k_dim = (uint64_t)c_in * kh * kw;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k_dim * hw_out) return;
    uint64_t kr = idx / hw_out;
    uint64_t hw = idx - kr * hw_out;
    uint32_t oh = (uint32_t)(hw / w_out);
    uint32_t ow = (uint32_t)(hw - (uint64_t)oh * w_out);
    uint32_t kx = (uint32_t)(kr % kw);
    uint64_t tmp = kr / kw;
    uint32_t ky = (uint32_t)(tmp % kh);
    uint32_t ic = (uint32_t)(tmp / kh);
    int32_t ih = (int32_t)oh * sh - ph + (int32_t)ky * dh;
    int32_t iw = (int32_t)ow * sw - pw + (int32_t)kx * dw;
    if (ih >= 0 && ih < (int32_t)h_in && iw >= 0 && iw < (int32_t)w_in) {
        col[idx] = inp[((uint64_t)ic * h_in + (uint32_t)ih) * w_in + (uint32_t)iw];
    } else {
        col[idx] = 0.0f;
    }
}

extern "C" __global__ void k_max_pool2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    float best = -3.402823466e+38f;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    for (uint32_t ky = 0u; ky < kh; ++ky) {
        int32_t ih = (int32_t)(oh * sh + ky) - (int32_t)ph;
        if (ih < 0 || ih >= (int32_t)h_in) continue;
        for (uint32_t kx = 0u; kx < kw; ++kx) {
            int32_t iw = (int32_t)(ow * sw + kx) - (int32_t)pw;
            if (iw < 0 || iw >= (int32_t)w_in) continue;
            float v = inp[base + (uint64_t)ih * w_in + (uint32_t)iw];
            if (v > best) best = v;
        }
    }
    out[idx] = best;
}

extern "C" __global__ void k_mean_spatial_f32(
    const float* inp, float* out, uint32_t batch_channels, uint32_t spatial
) {
    uint32_t bc = blockIdx.x;
    if (bc >= batch_channels) return;
    const float* src = inp + (uint64_t)bc * spatial;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < spatial; i += blockDim.x) s += src[i];
    s = warp_reduce_sum(s);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) out[bc] = val / (float)spatial;
    }
}

extern "C" __global__ void k_sum_last_f32(
    const float* inp, float* out, uint32_t rows, uint32_t cols
) {
    uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const float* src = inp + (uint64_t)r * cols;
    float s = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) s += src[c];
    s = warp_reduce_sum(s);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) out[r] = val;
    }
}

extern "C" __global__ void k_permute_4d_f32(
    const float* inp, float* out,
    uint64_t total,
    uint32_t od0, uint32_t od1, uint32_t od2, uint32_t od3,
    uint32_t is0, uint32_t is1, uint32_t is2, uint32_t is3
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t t = (uint32_t)idx;
    uint32_t i3 = t % od3; t /= od3;
    uint32_t i2 = t % od2; t /= od2;
    uint32_t i1 = t % od1; t /= od1;
    uint32_t i0 = t;
    uint64_t src_idx = (uint64_t)i0 * is0 + (uint64_t)i1 * is1 + (uint64_t)i2 * is2 + (uint64_t)i3 * is3;
    out[idx] = inp[src_idx];
}

extern "C" __global__ void k_slice_last_f32(
    const float* inp, float* out, uint64_t rows, uint64_t in_cols, uint64_t start, uint64_t out_cols
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * out_cols;
    if (idx < total) {
        uint64_t r = idx / out_cols;
        uint64_t c = idx - r * out_cols;
        out[idx] = inp[r * in_cols + start + c];
    }
}

extern "C" __global__ void k_select_dim1_f32(
    const float* inp, float* out, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t sel_idx
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = d0 * d2;
    if (idx < total) {
        uint64_t i0 = idx / d2;
        uint64_t i2 = idx - i0 * d2;
        out[idx] = inp[(i0 * d1 + sel_idx) * d2 + i2];
    }
}

extern "C" __global__ void k_cat2_last_f32(
    const float* a, const float* b, float* out, uint64_t rows, uint64_t cols_a, uint64_t cols_b
) {
    uint64_t out_cols = cols_a + cols_b;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = rows * out_cols;
    if (idx < total) {
        uint64_t r = idx / out_cols;
        uint64_t c = idx - r * out_cols;
        out[idx] = (c < cols_a) ? a[r * cols_a + c] : b[r * cols_b + (c - cols_a)];
    }
}

extern "C" __global__ void k_expand_kv_gqa_f32(
    const float* inp, float* out, uint32_t batch, uint32_t kv_heads, uint32_t rep, uint32_t seq, uint32_t dim
) {
    uint64_t total = (uint64_t)batch * kv_heads * rep * seq * dim;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t d = (uint32_t)(t % dim); t /= dim;
    uint32_t s = (uint32_t)(t % seq); t /= seq;
    t /= rep;
    uint32_t kh = (uint32_t)(t % kv_heads); t /= kv_heads;
    uint32_t b = (uint32_t)t;
    uint64_t src_idx = (((uint64_t)b * kv_heads + kh) * seq + s) * dim + d;
    out[idx] = inp[src_idx];
}

extern "C" __global__ void k_sigmoid_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f / (1.0f + expf(-inp[i]));
}

extern "C" __global__ void k_tanh_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tanhf(inp[i]);
}

extern "C" __global__ void k_rsqrt_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = rsqrtf(inp[i]);
}

extern "C" __global__ void k_exp_f32(const float* inp, float* out, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = expf(inp[i]);
}

extern "C" __global__ void k_pow_scalar_f32(const float* inp, float* out, uint64_t n, float exponent) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = powf(inp[i], exponent);
}

extern "C" __global__ void k_permute5d_f32(
    const float* inp, float* out,
    uint64_t total,
    uint32_t od0, uint32_t od1, uint32_t od2, uint32_t od3, uint32_t od4,
    uint32_t is0, uint32_t is1, uint32_t is2, uint32_t is3, uint32_t is4
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t t = (uint32_t)idx;
    uint32_t i4 = t % od4; t /= od4;
    uint32_t i3 = t % od3; t /= od3;
    uint32_t i2 = t % od2; t /= od2;
    uint32_t i1 = t % od1; t /= od1;
    uint32_t i0 = t;
    uint64_t src_idx = (uint64_t)i0 * is0 + (uint64_t)i1 * is1 + (uint64_t)i2 * is2 + (uint64_t)i3 * is3 + (uint64_t)i4 * is4;
    out[idx] = inp[src_idx];
}

extern "C" __global__ void k_slice_3d_f32(
    const float* inp, float* out,
    uint64_t outer, uint64_t in_dim, uint64_t inner,
    uint64_t start, uint64_t step, uint64_t out_dim
) {
    uint64_t total = outer * out_dim * inner;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t in_off = idx % inner;
    uint64_t tmp = idx / inner;
    uint64_t od = tmp % out_dim;
    uint64_t o_idx = tmp / out_dim;
    uint64_t src_d = start + od * step;
    out[idx] = inp[(o_idx * in_dim + src_d) * inner + in_off];
}

extern "C" __global__ void k_copy_strided_3d_f32(
    const float* src, float* dst,
    uint64_t outer, uint64_t src_dim, uint64_t dst_dim, uint64_t dst_offset, uint64_t inner
) {
    uint64_t total = outer * src_dim * inner;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t in_off = idx % inner;
    uint64_t tmp = idx / inner;
    uint64_t sd = tmp % src_dim;
    uint64_t o_idx = tmp / src_dim;
    dst[(o_idx * dst_dim + dst_offset + sd) * inner + in_off] = src[idx];
}

extern "C" __global__ void k_reduce_axis_f32(
    const float* inp, float* out,
    uint64_t outer, uint64_t axis_len, uint64_t inner, uint32_t is_mean
) {
    uint64_t total = outer * inner;
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t o_idx = idx / inner;
    uint64_t in_off = idx - o_idx * inner;
    uint64_t base = o_idx * axis_len * inner + in_off;
    float acc = 0.0f;
    for (uint64_t a = 0u; a < axis_len; ++a) {
        acc += inp[base + a * inner];
    }
    out[idx] = is_mean ? (acc / (float)axis_len) : acc;
}

extern "C" __global__ void k_softmax_masked_f32(
    float* data,
    const float* mask_f,
    const uint8_t* mask_b,
    uint32_t rows, uint32_t cols, uint32_t is_causal,
    uint32_t has_mask, uint32_t mask_is_bool,
    uint32_t batch_idx, uint32_t head_idx,
    uint32_t ms0, uint32_t ms1, uint32_t ms2, uint32_t ms3
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    float* row_ptr = data + (uint64_t)row * cols;
    uint32_t limit = (is_causal && (row + 1u) < cols) ? (row + 1u) : cols;
    uint64_t mask_row_base = (uint64_t)batch_idx * ms0 + (uint64_t)head_idx * ms1 + (uint64_t)row * ms2;
    float rmax = -3.402823466e+38f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float val = -3.402823466e+38f;
        if (c < limit) {
            val = row_ptr[c];
            if (has_mask) {
                uint64_t m_idx = mask_row_base + (uint64_t)c * ms3;
                if (mask_is_bool) {
                    if (mask_b[m_idx] == 0u) val = -3.402823466e+38f;
                } else {
                    val += mask_f[m_idx];
                }
            }
        }
        row_ptr[c] = val;
        if (val > rmax) rmax = val;
    }
    rmax = warp_reduce_max(rmax);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = rmax;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : -3.402823466e+38f;
        val = warp_reduce_max(val);
        if (lane == 0u) shared[0] = val;
    }
    __syncthreads();
    float gmax = shared[0];
    __syncthreads();
    float denom = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float cur = row_ptr[c];
        float e = (cur < -1.0e30f) ? 0.0f : expf(cur - gmax);
        row_ptr[c] = e;
        denom += e;
    }
    denom = warp_reduce_sum(denom);
    if (lane == 0u) shared[wid] = denom;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = (val > 0.0f) ? (1.0f / val) : 0.0f;
    }
    __syncthreads();
    float inv = shared[0];
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        row_ptr[c] *= inv;
    }
}

extern "C" __global__ void k_avg_pool2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, uint32_t ph, uint32_t pw,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    float sum = 0.0f;
    uint32_t count = 0u;
    for (uint32_t ky = 0u; ky < kh; ++ky) {
        int32_t ih = (int32_t)(oh * sh + ky) - (int32_t)ph;
        for (uint32_t kx = 0u; kx < kw; ++kx) {
            int32_t iw = (int32_t)(ow * sw + kx) - (int32_t)pw;
            if (ih >= 0 && ih < (int32_t)h_in && iw >= 0 && iw < (int32_t)w_in) {
                sum += inp[base + (uint64_t)ih * w_in + (uint32_t)iw];
            }
            count += 1u;
        }
    }
    out[idx] = count > 0u ? (sum / (float)count) : 0.0f;
}

extern "C" __global__ void k_adaptive_avg_pool2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    uint32_t ih0 = (oh * h_in) / h_out;
    uint32_t ih1 = ((oh + 1u) * h_in + h_out - 1u) / h_out;
    uint32_t iw0 = (ow * w_in) / w_out;
    uint32_t iw1 = ((ow + 1u) * w_in + w_out - 1u) / w_out;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    float sum = 0.0f;
    uint32_t count = 0u;
    for (uint32_t ih = ih0; ih < ih1; ++ih) {
        for (uint32_t iw = iw0; iw < iw1; ++iw) {
            sum += inp[base + (uint64_t)ih * w_in + iw];
            count += 1u;
        }
    }
    out[idx] = count > 0u ? (sum / (float)count) : 0.0f;
}

extern "C" __global__ void k_upsample_nearest2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t h_out, uint32_t w_out
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    uint32_t ih = (uint32_t)((uint64_t)oh * h_in / h_out);
    uint32_t iw = (uint32_t)((uint64_t)ow * w_in / w_out);
    if (ih >= h_in) ih = h_in - 1u;
    if (iw >= w_in) iw = w_in - 1u;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    out[idx] = inp[base + (uint64_t)ih * w_in + iw];
}

extern "C" __global__ void k_upsample_bilinear2d_f32(
    const float* inp, float* out,
    uint32_t batch, uint32_t channels, uint32_t h_in, uint32_t w_in,
    uint32_t h_out, uint32_t w_out, uint32_t align_corners
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)batch * channels * h_out * w_out;
    if (idx >= total) return;
    uint64_t t = idx;
    uint32_t ow = (uint32_t)(t % w_out); t /= w_out;
    uint32_t oh = (uint32_t)(t % h_out); t /= h_out;
    uint32_t c = (uint32_t)(t % channels); t /= channels;
    uint32_t n = (uint32_t)t;
    float h_real, w_real;
    if (align_corners) {
        h_real = (h_out > 1u) ? ((float)oh * (float)(h_in - 1u) / (float)(h_out - 1u)) : 0.0f;
        w_real = (w_out > 1u) ? ((float)ow * (float)(w_in - 1u) / (float)(w_out - 1u)) : 0.0f;
    } else {
        float h_scale = (float)h_in / (float)h_out;
        float w_scale = (float)w_in / (float)w_out;
        h_real = fmaxf(0.0f, h_scale * ((float)oh + 0.5f) - 0.5f);
        w_real = fmaxf(0.0f, w_scale * ((float)ow + 0.5f) - 0.5f);
    }
    int32_t h0 = (int32_t)floorf(h_real);
    int32_t w0 = (int32_t)floorf(w_real);
    if (h0 < 0) h0 = 0;
    if (w0 < 0) w0 = 0;
    int32_t h1 = (h0 + 1 < (int32_t)h_in) ? (h0 + 1) : ((int32_t)h_in - 1);
    int32_t w1 = (w0 + 1 < (int32_t)w_in) ? (w0 + 1) : ((int32_t)w_in - 1);
    float lh = h_real - (float)h0;
    float lw = w_real - (float)w0;
    if (lh < 0.0f) lh = 0.0f;
    if (lw < 0.0f) lw = 0.0f;
    uint64_t base = ((uint64_t)n * channels + c) * h_in * w_in;
    float v00 = inp[base + (uint64_t)h0 * w_in + (uint32_t)w0];
    float v01 = inp[base + (uint64_t)h0 * w_in + (uint32_t)w1];
    float v10 = inp[base + (uint64_t)h1 * w_in + (uint32_t)w0];
    float v11 = inp[base + (uint64_t)h1 * w_in + (uint32_t)w1];
    float top = v00 + lw * (v01 - v00);
    float bot = v10 + lw * (v11 - v10);
    out[idx] = top + lh * (bot - top);
}

extern "C" __global__ void k_group_norm_f32(
    const float* inp, const float* w, const float* b, float* out,
    uint32_t batch, uint32_t channels, uint32_t spatial, uint32_t groups,
    float eps, uint32_t has_w, uint32_t has_b
) {
    uint32_t bg = blockIdx.x;
    if (bg >= batch * groups) return;
    uint32_t n = bg / groups;
    uint32_t g = bg - n * groups;
    uint32_t c_per_g = channels / groups;
    uint32_t group_elems = c_per_g * spatial;
    const float* x = inp + ((uint64_t)n * channels + (uint64_t)g * c_per_g) * spatial;
    float* y = out + ((uint64_t)n * channels + (uint64_t)g * c_per_g) * spatial;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_elems; i += blockDim.x) s += x[i];
    s = warp_reduce_sum(s);
    __shared__ float shared[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid = threadIdx.x >> 5;
    if (lane == 0u) shared[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = val / (float)group_elems;
    }
    __syncthreads();
    float mean = shared[0];
    __syncthreads();
    float vs = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        float diff = x[i] - mean;
        vs += diff * diff;
    }
    vs = warp_reduce_sum(vs);
    if (lane == 0u) shared[wid] = vs;
    __syncthreads();
    if (wid == 0u) {
        float val = (lane < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0u) shared[0] = rsqrtf(val / (float)group_elems + eps);
    }
    __syncthreads();
    float rstd = shared[0];
    for (uint32_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
        uint32_t c = g * c_per_g + (i / spatial);
        float nv = (x[i] - mean) * rstd;
        if (has_w) nv *= w[c];
        if (has_b) nv += b[c];
        y[i] = nv;
    }
}

extern "C" __global__ void k_where_f32(
    const uint8_t* cond, const float* a, const float* b, float* out,
    uint64_t n, uint64_t c_len, uint64_t a_len, uint64_t b_len
) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint8_t flag = cond[c_len == n ? i : (i % c_len)];
        out[i] = flag ? a[a_len == n ? i : (i % a_len)] : b[b_len == n ? i : (i % b_len)];
    }
}

extern "C" __global__ void k_sdpa_flash_f32(
    const float* q, const float* k, const float* v, float* out,
    uint64_t batch, uint64_t heads, uint64_t kv_heads,
    uint64_t seq_q, uint64_t seq_k, uint64_t head_dim,
    uint32_t is_causal, float scale
) {
    // 1 block of 64 threads (2 warps) per (b, h, sq) row with online softmax + warp shuffle.
    uint64_t gid = (uint64_t)blockIdx.x;
    uint64_t total = batch * heads * seq_q;
    if (gid >= total || kv_heads == 0 || head_dim == 0 || head_dim > 128) return;
    __shared__ float warp_sums[2];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint64_t sq = gid % seq_q;
    uint64_t bh = gid / seq_q;
    uint64_t h = bh % heads;
    uint64_t b = bh / heads;
    uint64_t group = heads / kv_heads;
    uint64_t kv_h = h / group;
    uint64_t q_base = gid * head_dim;
    uint64_t kv_base = (b * kv_heads + kv_h) * seq_k * head_dim;
    uint64_t max_sk = (is_causal != 0u && (sq + 1) < seq_k) ? (sq + 1) : seq_k;

    float q0 = (tid < head_dim) ? q[q_base + tid] : 0.0f;
    float q1 = (tid + 64u < head_dim) ? q[q_base + tid + 64u] : 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float row_max = -3.402823466e+38f;
    float denom = 0.0f;

    for (uint64_t sk = 0; sk < max_sk; ++sk) {
        uint64_t k_row = kv_base + sk * head_dim;
        float dot = 0.0f;
        if (tid < head_dim) dot += q0 * k[k_row + tid];
        if (tid + 64u < head_dim) dot += q1 * k[k_row + tid + 64u];
        dot = warp_reduce_sum(dot);
        if (lane == 0u) warp_sums[wid] = dot;
        __syncthreads();
        float total_dot = warp_sums[0] + warp_sums[1];
        __syncthreads();
        float score = total_dot * scale;
        float new_max = (score > row_max) ? score : row_max;
        float corr = expf(row_max - new_max);
        float p = expf(score - new_max);
        denom = denom * corr + p;
        if (tid < head_dim) o0 = o0 * corr + p * v[k_row + tid];
        if (tid + 64u < head_dim) o1 = o1 * corr + p * v[k_row + tid + 64u];
        row_max = new_max;
    }
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    if (tid < head_dim) out[q_base + tid] = o0 * inv;
    if (tid + 64u < head_dim) out[q_base + tid + 64u] = o1 * inv;
}

// Split-half rotary embeddings. Preserve the original two rounded products
// per element, including in F32 where contraction would change the result.
extern "C" __global__ void k_rotary_f32(
    const float* x, const float* cosine, const float* sine, float* out,
    uint32_t pairs, uint32_t span, uint32_t half_width
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    uint32_t lo = i + (i / half_width) * half_width;
    uint32_t hi = lo + half_width;
    float a = x[lo], b = x[hi], c = cosine[i % span], s = sine[i % span];
    out[lo] = __fmul_rn(a, c) - __fmul_rn(b, s);
    out[hi] = __fmul_rn(a, s) + __fmul_rn(b, c);
}

// Ampere and later. Older images omit this optional entry point.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned int att_pack(float x, float y) {
    unsigned bits;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    return bits;
}
__device__ __forceinline__ unsigned int att_load(const float *p) {
    float2 v = *reinterpret_cast<const float2 *>(p);
    return att_pack(v.x, v.y);
}
__device__ __forceinline__ void att_tile(float4 &o, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e,
                                         unsigned f) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(e), "r"(f));
}
__device__ __forceinline__ unsigned int att_load(const __half *p) {
    return *reinterpret_cast<const unsigned *>(p);
}

__device__ __forceinline__ unsigned att_column(const __half *p, unsigned stride) {
    return unsigned(__half_as_ushort(p[0])) | (unsigned(__half_as_ushort(p[stride])) << 16);
}
__device__ __forceinline__ unsigned att_column(const float *p, unsigned stride) {
    return att_pack(p[0], p[stride]);
}

// One warp owns sixteen query rows. Each four-lane group holds two
// rows of the m16n8k16 accumulator, eight rows apart. Keep QK, max,
// and sum in F32, then round normalized probabilities to FP16 for PV.
// No score matrix is written to global memory.
template <int D, int S, typename Input>
__device__ __forceinline__ void short_sdpa(const Input *q, const Input *k, const Input *v, float *out,
                                           unsigned rows, unsigned group, unsigned causal, float scale,
                                           unsigned heads, __half *cast) {
    constexpr bool packed = sizeof(Input) == 2;
    // Flatten batch and query head. Consecutive query heads share a KV head.
    int head = blockIdx.x / (rows / 16), tile = (blockIdx.x % (rows / 16)) * 16;
    int lane = threadIdx.x, r = lane / 4, a = (lane % 4) * 2;
    unsigned qo = head * rows * D, kv = (head / group) * S * D;
    unsigned stride = D, output_stride = D;
    if (packed) {
        // Read [batch, position, Q/K/V, head, channel] and write
        // [batch, position, head, channel] for the output projection.
        unsigned batch = head / heads, channel = (head % heads) * D;
        output_stride = heads * D;
        unsigned kv_width = output_stride / group;
        stride = output_stride + 2 * kv_width;
        unsigned base = batch * S * stride;
        unsigned kv_channel = ((head % heads) / group) * D;
        unsigned dst = (batch * S + tile + r) * output_stride + channel + a;
        q += base + channel + (tile + r) * stride + a;
        k += base + kv_channel + output_stride + r * stride + a;
        v += base + kv_channel + output_stride + kv_width + a * stride + r;
        out += dst;
        cast += dst;
    } else {
        q += qo + (tile + r) * D + a;
        k += kv + r * D + a;
        v += kv + a * D + r;
        out += qo + (tile + r) * D + a;
    }
    unsigned queries[D / 8][2];
#pragma unroll
    for (int i = 0; i < D / 8; i++) {
        queries[i][0] = att_load(q + i * 8);
        queries[i][1] = att_load(q + i * 8 + 8 * stride);
    }
    float4 logits[S / 8];
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < S / 8; j++) {
        float4 z = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int t = 0; t < D / 8; t += 2) {
            const Input *b = k + j * 8 * stride + t * 8;
            att_tile(z, queries[t][0], queries[t][1], queries[t + 1][0], queries[t + 1][1], att_load(b),
                     att_load(b + 8));
        }
        int offset = j * 8 + a - (tile + r);
        z.x = causal && offset > 0 ? -INFINITY : z.x * scale;
        z.y = causal && offset >= 0 ? -INFINITY : z.y * scale;
        z.z = causal && offset > 8 ? -INFINITY : z.z * scale;
        z.w = causal && offset >= 8 ? -INFINITY : z.w * scale;
        m0 = fmaxf(m0, fmaxf(z.x, z.y));
        m1 = fmaxf(m1, fmaxf(z.z, z.w));
        logits[j] = z;
    }
#pragma unroll
    for (int i = 1; i <= 2; i *= 2) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, i));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, i));
    }
    float sum0 = 0, sum1 = 0;
#pragma unroll
    for (int j = 0; j < S / 8; j++) {
        float4 z = logits[j];
        z.x = __expf(z.x - m0);
        z.y = __expf(z.y - m0);
        z.z = __expf(z.z - m1);
        z.w = __expf(z.w - m1);
        sum0 += z.x + z.y;
        sum1 += z.z + z.w;
        logits[j] = z;
    }
#pragma unroll
    for (int i = 1; i <= 2; i *= 2) {
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, i);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, i);
    }
    float f0 = 1.f / sum0, f1 = 1.f / sum1;
    unsigned p[S / 8][2];
#pragma unroll
    for (int j = 0; j < S / 8; j++) {
        float4 z = logits[j];
        p[j][0] = att_pack(z.x * f0, z.y * f0);
        p[j][1] = att_pack(z.z * f1, z.w * f1);
    }
#pragma unroll
    for (int j = 0; j < D / 8; j++) {
        float4 o = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < S / 8; i += 2) {
            const Input *b = v + i * 8 * stride + j * 8;
            att_tile(o, p[i][0], p[i][1], p[i + 1][0], p[i + 1][1], att_column(b, stride),
                     att_column(b + 8 * stride, stride));
        }
        *reinterpret_cast<float2 *>(out + j * 8) = make_float2(o.x, o.y);
        *reinterpret_cast<float2 *>(out + j * 8 + 8 * output_stride) = make_float2(o.z, o.w);
        if (packed) {
            *reinterpret_cast<unsigned *>(cast + j * 8) = att_pack(o.x, o.y);
            *reinterpret_cast<unsigned *>(cast + j * 8 + 8 * output_stride) = att_pack(o.z, o.w);
        }
    }
}
template <int D, typename Input>
__device__ __forceinline__ void dispatch_short_sdpa(const Input *q, const Input *k, const Input *v, float *out,
                                                    unsigned rows, unsigned group, unsigned causal, float scale,
                                                    unsigned cols, unsigned heads=0, __half *cast=nullptr) {
    switch (cols) {
    case 32:
        short_sdpa<D, 32>(q, k, v, out, rows, group, causal, scale, heads, cast);
        break;
    case 64:
        short_sdpa<D, 64>(q, k, v, out, rows, group, causal, scale, heads, cast);
        break;
    case 96:
        short_sdpa<D, 96>(q, k, v, out, rows, group, causal, scale, heads, cast);
        break;
    case 128:
        short_sdpa<D, 128>(q, k, v, out, rows, group, causal, scale, heads, cast);
        break;
    }
}
extern "C" __global__ void k_short_sdpa(const float *q, const float *k, const float *v, float *out,
                                        unsigned rows, unsigned group, unsigned causal, float scale,
                                        unsigned dim, unsigned cols) {
    if (dim == 32)
        dispatch_short_sdpa<32>(q, k, v, out, rows, group, causal, scale, cols);
    else
        dispatch_short_sdpa<64>(q, k, v, out, rows, group, causal, scale, cols);
}

extern "C" __global__ void k_packed_sdpa(const __half *qkv, float *out, __half *cast, unsigned seq,
                                         unsigned heads, unsigned width, unsigned causal, float scale) {
    if (width == 32)
        dispatch_short_sdpa<32>(qkv, qkv, qkv, out, seq, 1, causal, scale, seq, heads, cast);
    else
        dispatch_short_sdpa<64>(qkv, qkv, qkv, out, seq, 1, causal, scale, seq, heads, cast);
}

// Rotary pairs belong to one thread. Round Q and K just before MMA,
// as in the ungrouped F32-to-FP16 attention load. V stays in place.
extern "C" __global__ void k_rotate_packed(__half *qkv, const float *cosine, const float *sine,
                                           unsigned seq, unsigned heads, unsigned kv_heads,
                                           unsigned half_width, unsigned pairs) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    unsigned h = i / half_width;
    unsigned row = h / (heads + kv_heads);
    unsigned j = i % half_width;
    unsigned t = (row % seq) * half_width + j;
    unsigned lo = (h + row * kv_heads) * (2 * half_width) + j;
    float a = __half2float(qkv[lo]), b = __half2float(qkv[lo + half_width]);
    float c = cosine[t], s = sine[t];
    qkv[lo] = __float2half_rn(__fmul_rn(a, c) - __fmul_rn(b, s));
    qkv[lo + half_width] = __float2half_rn(__fmul_rn(a, s) + __fmul_rn(b, c));
}

extern "C" __global__ void k_packed_gqa(const __half *qkv, float *out, __half *cast, unsigned seq,
                                         unsigned heads, unsigned width, unsigned group, unsigned causal, float scale) {
    if (width == 32)
        dispatch_short_sdpa<32>(qkv, qkv, qkv, out, seq, group, causal, scale, seq, heads, cast);
    else
        dispatch_short_sdpa<64>(qkv, qkv, qkv, out, seq, group, causal, scale, seq, heads, cast);
}
#endif

extern "C" __global__ void k_silu_mul_cast(const float* gate, const float* up, float* out, __half* cast, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float value = (g / (1.0f + expf(-g))) * up[i];
        out[i] = value;
        cast[i] = __float2half_rn(value);
    }
}

extern "C" __global__ void k_gelu_erf_cast(float* data, __half* cast, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = data[i];
        float value = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        data[i] = value;
        cast[i] = __float2half_rn(value);
    }
}

// One warp reduces one complete row. Keep the residual and normalized
// outputs in F32 for other consumers, and feed the next GEMM directly.
extern "C" __global__ void k_add_norm_cast(
    const float4* x, const float4* y, const float4* gamma, const float4* beta,
    float4* sum, float4* out, __half2* cast, uint32_t rows, uint32_t cols, float eps
) {
    uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t start = row * (cols / 4u) + lane;
    float4 values[8];
    float mean = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (128u*i >= cols) break;
        uint32_t index = start + i*32u;
        float4 a = x[index], b = y[index];
        float4 v = make_float4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w);
        values[i] = v;
        sum[index] = v;
        if (beta) mean += (v.x+v.y) + (v.z+v.w);
    }
    if (beta) mean = warp_reduce_sum(mean) / (float)cols;
    float variance = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (128u*i >= cols) break;
        float4 v = values[i];
        v.x -= mean;
        v.y -= mean;
        v.z -= mean;
        v.w -= mean;
        variance += (v.x*v.x + v.y*v.y) + (v.z*v.z + v.w*v.w);
        values[i] = v;
    }
    float inv = rsqrtf(warp_reduce_sum(variance) / (float)cols + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (128u*i >= cols) break;
        uint32_t index = start + i*32u;
        uint32_t column = lane + i*32u;
        float4 v = values[i], w = gamma[column];
        float4 b = beta ? beta[column] : make_float4(0, 0, 0, 0);
        float4 z = make_float4(v.x*inv*w.x + b.x, v.y*inv*w.y + b.y,
                               v.z*inv*w.z + b.z, v.w*inv*w.w + b.w);
        out[index] = z;
        if (!cast) continue;
        cast[2*index] = __floats2half2_rn(z.x, z.y);
        cast[2*index+1] = __floats2half2_rn(z.z, z.w);
    }
}

// Write the GEMM operand directly. A thread covers one horizontal
// filter row at one output position. Adjacent lanes store adjacent halves.
template <unsigned W, typename D>
__device__ __forceinline__ void im2col_row(
    const float *x, D *col, unsigned hi, unsigned wi, unsigned ho, unsigned wo,
    unsigned kh, unsigned kw, int sh, int sw, int ph, int pw, int dh, int dw, unsigned i) {
    unsigned area = ho * wo, row = i / area, off = i % area;
    unsigned channel = row / kh;
    int y = int(off / wo) * sh - ph + int(row % kh) * dh;
    int x0 = int(off % wo) * sw - pw;
    unsigned base = row * kw * area + off;
    unsigned src = (channel * hi + unsigned(y)) * wi;
    for (unsigned j = 0; j < (W ? W : kw); ++j) {
        int xx = x0 + int(j) * dw;
        float v = unsigned(y) < hi && unsigned(xx) < wi ? x[src + unsigned(xx)] : 0.0f;
        col[base + j * area] = D(v);
    }
}

template <typename D>
__device__ __forceinline__ void im2col_patches(
    const float *x, D *col, unsigned ci, unsigned hi, unsigned wi, unsigned kh, unsigned kw,
    int sh, int sw, int ph, int pw, int dh, int dw, unsigned ho, unsigned wo) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (kw == 3 && kh == 3) {
        unsigned area = ho*wo;
        if (i >= ci*area) return;
        unsigned channel = i/area, off = i%area;
        int y0 = int(off/wo)*sh - ph, x0 = int(off%wo)*sw - pw;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            int y = y0 + r*dh;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                int xx = x0 + c*dw;
                float v = unsigned(y) < hi && unsigned(xx) < wi ?
                    x[(channel * hi + unsigned(y))*wi + unsigned(xx)] : 0.0f;
                col[(channel*9 + r*3 + c)*area + off] = D(v);
            }
        }
        return;
    }
    if (i >= ci * kh * ho * wo) return;
    if (kw == 3)
        im2col_row<3>(x, col, hi, wi, ho, wo, kh, kw, sh, sw, ph, pw, dh, dw, i);
    else if (kw == 7)
        im2col_row<7>(x, col, hi, wi, ho, wo, kh, kw, sh, sw, ph, pw, dh, dw, i);
    else
        im2col_row<0>(x, col, hi, wi, ho, wo, kh, kw, sh, sw, ph, pw, dh, dw, i);
}

extern "C" __global__ void k_im2col_half(const float *x, __half *col,
    unsigned ci, unsigned hi, unsigned wi, unsigned kh, unsigned kw,
    int sh, int sw, int ph, int pw, int dh, int dw, unsigned ho, unsigned wo) {
    im2col_patches(x, col, ci, hi, wi, kh, kw, sh, sw, ph, pw, dh, dw, ho, wo);
}

extern "C" __global__ void k_im2col_float(const float *x, float *col,
    unsigned ci, unsigned hi, unsigned wi, unsigned kh, unsigned kw,
    int sh, int sw, int ph, int pw, int dh, int dw, unsigned ho, unsigned wo) {
    im2col_patches(x, col, ci, hi, wi, kh, kw, sh, sw, ph, pw, dh, dw, ho, wo);
}

extern "C" __global__ void k_conv_relu(const float *x, const float *bias, const float *residual,
                                        float *dst, unsigned cols, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] + bias[i / cols];
    if (residual) v += residual[i];
    dst[i] = v > 0.0f ? v : 0.0f;
}

extern "C" __global__ void k_packed_gate(const __half *pair, float *dst, __half *cast, uint32_t width, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t j = i + i/width*width;
    float g = __half2float(pair[j]);
    float value = (g / (1.0f + expf(-g))) * __half2float(pair[j + width]);
    dst[i] = value;
    cast[i] = __float2half_rn(value);
}

// Reorder a batch of packed Q/K/V in a single pass and apply split-half
// rotation while both values are live in the same thread.
extern "C" __global__ void k_float_heads(const float *src, float *dst, const float *cosine, const float *sine,
                                         uint32_t seq, uint32_t heads, uint32_t kv, uint32_t half_width) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t qkv = heads + 2 * kv;
    if (i >= seq * qkv * half_width) return;
    uint32_t row = i / half_width;
    uint32_t token = row / qkv, head = row % qkv, j = i % half_width;
    uint32_t in = row * (half_width * 2u) + j;
    uint32_t out = (head * seq + token) * (half_width * 2u) + j;
    float a = src[in], b = src[in + half_width];
    if (head < heads + kv) {
        uint32_t t = token * half_width + j;
        float c = cosine[t], s = sine[t];
        dst[out] = __fmul_rn(a, c) - __fmul_rn(b, s);
        dst[out + half_width] = __fmul_rn(a, s) + __fmul_rn(b, c);
    } else {
        dst[out] = a;
        dst[out + half_width] = b;
    }
}

// Batch-one self attention in token order. Each warp owns two
// query rows and one complete 32-channel value head.
extern "C" __global__ void k_float_value(const float *prob, const float *value,
                                         float *out, unsigned seq, unsigned heads) {
    unsigned warp = blockIdx.x * 4u + threadIdx.x / 32u;
    unsigned head = warp / (seq / 2u);
    unsigned row = warp * 2u % seq;
    unsigned channel = head * 32u + threadIdx.x % 32u;
    const float *p = prob + warp * 2u * seq;
    float2 acc = make_float2(0, 0);
    #pragma unroll 16
    for (unsigned i = 0; i < seq; ++i) {
        float v = value[i * heads * 96u + channel];
        acc.x += v * p[i];
        acc.y += v * p[i + seq];
    }
    float *dst = out + row * heads * 32u + channel;
    dst[0] = acc.x;
    dst[heads * 32u] = acc.y;
}

// ---------- BF16 elementwise & fused cast kernels ----------

extern "C" __global__ void k_silu_mul_cast_bf16(const float* gate, const float* up, float* out, __nv_bfloat16* cast, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float value = (g / (1.0f + expf(-g))) * up[i];
        out[i] = value;
        cast[i] = __float2bfloat16_rn(value);
    }
}

extern "C" __global__ void k_gelu_erf_cast_bf16(float* data, __nv_bfloat16* cast, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = data[i];
        float value = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        data[i] = value;
        cast[i] = __float2bfloat16_rn(value);
    }
}

extern "C" __global__ void k_packed_gate_bf16(const __nv_bfloat16 *pair, float *dst, __nv_bfloat16 *cast, uint32_t width, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t j = i + (i / width) * width;
    float g = __bfloat162float(pair[j]);
    float value = (g / (1.0f + expf(-g))) * __bfloat162float(pair[j + width]);
    dst[i] = value;
    cast[i] = __float2bfloat16_rn(value);
}

extern "C" __global__ void k_im2col_bf16(const float *x, __nv_bfloat16 *col,
    unsigned ci, unsigned hi, unsigned wi, unsigned kh, unsigned kw,
    int sh, int sw, int ph, int pw, int dh, int dw, unsigned ho, unsigned wo) {
    im2col_patches(x, col, ci, hi, wi, kh, kw, sh, sw, ph, pw, dh, dw, ho, wo);
}

extern "C" __global__ void k_rotate_packed_bf16(__nv_bfloat16 *qkv, const float *cosine, const float *sine,
                                                unsigned seq, unsigned heads, unsigned kv_heads,
                                                unsigned half_width, unsigned pairs) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    unsigned h = i / half_width;
    unsigned row = h / (heads + kv_heads);
    unsigned j = i % half_width;
    unsigned t = (row % seq) * half_width + j;
    unsigned lo = (h + row * kv_heads) * (2u * half_width) + j;
    float a = __bfloat162float(qkv[lo]), b = __bfloat162float(qkv[lo + half_width]);
    float c = cosine[t], s = sine[t];
    qkv[lo] = __float2bfloat16_rn(__fmul_rn(a, c) - __fmul_rn(b, s));
    qkv[lo + half_width] = __float2bfloat16_rn(__fmul_rn(a, s) + __fmul_rn(b, c));
}

extern "C" __global__ void k_add_norm_cast_bf16(
    const float4* x, const float4* y, const float4* gamma, const float4* beta,
    float4* sum, float4* out, __nv_bfloat162* cast, uint32_t rows, uint32_t cols, float eps
) {
    uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t start = row * (cols / 4u) + lane;
    float4 values[8];
    float mean = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (128u * i >= cols) break;
        uint32_t index = start + i * 32u;
        float4 a = x[index], b = y[index];
        float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        values[i] = v;
        sum[index] = v;
        if (beta) mean += (v.x + v.y) + (v.z + v.w);
    }
    if (beta) mean = warp_reduce_sum(mean) / (float)cols;
    float variance = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (128u * i >= cols) break;
        float4 v = values[i];
        v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
        variance += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        values[i] = v;
    }
    float inv = rsqrtf(warp_reduce_sum(variance) / (float)cols + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (128u * i >= cols) break;
        uint32_t index = start + i * 32u;
        uint32_t column = lane + i * 32u;
        float4 v = values[i], w = gamma[column];
        float4 b = beta ? beta[column] : make_float4(0, 0, 0, 0);
        float4 z = make_float4(v.x * inv * w.x + b.x, v.y * inv * w.y + b.y,
                               v.z * inv * w.z + b.z, v.w * inv * w.w + b.w);
        out[index] = z;
        if (!cast) continue;
        cast[2 * index] = __floats2bfloat162_rn(z.x, z.y);
        cast[2 * index + 1] = __floats2bfloat162_rn(z.z, z.w);
    }
}

// Multi-pass residual add + RMSNorm/LayerNorm + optional FP16/BF16 cast.
// Handles arbitrary cols > 0 and arbitrary pointer alignment (cast_mode: 0=none, 1=fp16, 2=bf16).
extern "C" __global__ void k_add_norm_cast_mp(
    const float* x, const float* y, const float* gamma, const float* beta,
    float* sum, float* out, void* cast, uint32_t rows, uint32_t cols, float eps, uint32_t cast_mode
) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t nwarps = blockDim.x >> 5;
    uint64_t base = (uint64_t)row * (uint64_t)cols;
    __shared__ float s_mean[8];
    __shared__ float s_var[8];

    float local_sum = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        float v = x[base + c] + y[base + c];
        sum[base + c] = v;
        if (beta) local_sum += v;
    }
    float mean = 0.0f;
    if (beta) {
        local_sum = warp_reduce_sum(local_sum);
        if (lane == 0u) s_mean[wid] = local_sum;
        __syncthreads();
        if (wid == 0u) {
            float acc = (lane < nwarps) ? s_mean[lane] : 0.0f;
            acc = warp_reduce_sum(acc);
            if (lane == 0u) s_mean[0] = acc / (float)cols;
        }
        __syncthreads();
        mean = s_mean[0];
        __syncthreads();
    }
    float local_var = 0.0f;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        float d = sum[base + c] - mean;
        local_var += d * d;
    }
    local_var = warp_reduce_sum(local_var);
    if (lane == 0u) s_var[wid] = local_var;
    __syncthreads();
    if (wid == 0u) {
        float acc = (lane < nwarps) ? s_var[lane] : 0.0f;
        acc = warp_reduce_sum(acc);
        if (lane == 0u) s_var[0] = rsqrtf(acc / (float)cols + eps);
    }
    __syncthreads();
    float inv = s_var[0];
    __syncthreads();

    __half* cast_f16 = (cast_mode == 1u) ? (__half*)cast : nullptr;
    __nv_bfloat16* cast_bf16 = (cast_mode == 2u) ? (__nv_bfloat16*)cast : nullptr;
    for (uint32_t c = tid; c < cols; c += blockDim.x) {
        float v = (sum[base + c] - mean) * inv * gamma[c] + (beta ? beta[c] : 0.0f);
        out[base + c] = v;
        if (cast_f16) cast_f16[base + c] = __float2half_rn(v);
        else if (cast_bf16) cast_bf16[base + c] = __float2bfloat16_rn(v);
    }
}

// ---------- General Tiled FlashAttention-2 (Tensor Core, SM 8.0+) ----------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool BF16>
__device__ __forceinline__ unsigned fa2_pack(float x, float y) {
    unsigned bits;
    if constexpr (BF16) {
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    } else {
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    }
    return bits;
}

template <bool BF16>
__device__ __forceinline__ uint16_t fa2_cast_scalar(float x) {
    if constexpr (BF16) {
        return __bfloat16_as_ushort(__float2bfloat16_rn(x));
    } else {
        return __half_as_ushort(__float2half_rn(x));
    }
}

template <bool BF16>
__device__ __forceinline__ void fa2_mma(float4 &o, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
    if constexpr (BF16) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(o.x), "+f"(o.y), "+f"(o.z), "+f"(o.w)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ unsigned fa2_load_pair_u16(const uint16_t *p) {
    return *reinterpret_cast<const unsigned *>(p);
}

__device__ __forceinline__ unsigned fa2_col_pair_u16(const uint16_t *p, unsigned stride) {
    return unsigned(p[0]) | (unsigned(p[stride]) << 16);
}

template <bool BF16>
__device__ __forceinline__ unsigned fa2_load_q_pair(const float *p, bool valid) {
    if (!valid) return 0u;
    return fa2_pack<BF16>(p[0], p[1]);
}

template <bool BF16>
__device__ __forceinline__ unsigned fa2_load_q_pair(const uint16_t *p, bool valid) {
    if (!valid) return 0u;
    return *reinterpret_cast<const unsigned *>(p);
}

template <bool BF16>
__device__ __forceinline__ uint16_t fa2_load_kv_elem(const float *p) {
    return fa2_cast_scalar<BF16>(*p);
}

template <bool BF16>
__device__ __forceinline__ uint16_t fa2_load_kv_elem(const uint16_t *p) {
    return *p;
}

// 4 warps (128 threads) per block, Br = 64 query rows (16 per warp), Bc = 32 (D<=128) or 16 (D==256).
// Padded shared memory stride (D + 8) keeps 16-byte uint4 alignment while avoiding bank conflicts.
template <int D, int BC, bool BF16, bool PACKED, typename InT>
__device__ __forceinline__ void flash_attn2_tc_body(
    const InT * __restrict__ q_ptr,
    const InT * __restrict__ k_ptr,
    const InT * __restrict__ v_ptr,
    float * __restrict__ out_ptr,
    uint16_t * __restrict__ cast_ptr,
    uint16_t * __restrict__ k_smem,
    uint16_t * __restrict__ v_smem,
    uint32_t batch, uint32_t heads, uint32_t kv_heads,
    uint32_t seq_q, uint32_t seq_k, uint32_t pos_offset,
    uint32_t causal, float scale
) {
    constexpr int NUM_WARPS = 4;
    constexpr int BR = 64;
    constexpr int SMS = D + 8;

    uint32_t q_tiles = (seq_q + BR - 1u) / BR;
    uint32_t gid = blockIdx.x;
    uint32_t q_tile = gid % q_tiles;
    uint32_t bh = gid / q_tiles;
    if (bh >= batch * heads) return;
    uint32_t b = bh / heads;
    uint32_t h = bh - b * heads;
    uint32_t group = heads / kv_heads;
    uint32_t kv_h = h / group;

    uint32_t tid = threadIdx.x;
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r = lane >> 2;        // 0..7
    uint32_t a = (lane & 3u) << 1; // 0,2,4,6

    uint32_t sq_base = q_tile * BR + wid * 16u;
    uint32_t sq0 = sq_base + r;
    uint32_t sq1 = sq_base + r + 8u;
    bool vq0 = (sq0 < seq_q);
    bool vq1 = (sq1 < seq_q);

    uint64_t q_stride = PACKED ? (uint64_t)(heads + 2u * kv_heads) * D : (uint64_t)D;
    uint64_t kv_stride = PACKED ? (uint64_t)(heads + 2u * kv_heads) * D : (uint64_t)D;
    uint64_t out_stride = PACKED ? (uint64_t)heads * D : (uint64_t)D;

    const InT *q_head = PACKED
        ? (q_ptr + (uint64_t)b * seq_q * q_stride + (uint64_t)h * D)
        : (q_ptr + (uint64_t)bh * seq_q * D);
    const InT *k_head = PACKED
        ? (k_ptr + (uint64_t)b * seq_k * kv_stride + (uint64_t)(heads + kv_h) * D)
        : (k_ptr + (uint64_t)(b * kv_heads + kv_h) * seq_k * D);
    const InT *v_head = PACKED
        ? (v_ptr + (uint64_t)b * seq_k * kv_stride + (uint64_t)(heads + kv_heads + kv_h) * D)
        : (v_ptr + (uint64_t)(b * kv_heads + kv_h) * seq_k * D);
    float *o_head = PACKED
        ? (out_ptr + (uint64_t)b * seq_q * out_stride + (uint64_t)h * D)
        : (out_ptr + (uint64_t)bh * seq_q * D);
    uint16_t *c_head = (PACKED && cast_ptr)
        ? (cast_ptr + (uint64_t)b * seq_q * out_stride + (uint64_t)h * D)
        : nullptr;

    // Cache Q in registers for D <= 128; reload from L1 for D == 256 to avoid register spills.
    constexpr int Q_CACHE = (D <= 128) ? (D / 8) : 1;
    unsigned q_reg[Q_CACHE][2];
    if constexpr (D <= 128) {
        #pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            q_reg[i][0] = fa2_load_q_pair<BF16>(q_head + (uint64_t)sq0 * q_stride + i * 8 + a, vq0);
            q_reg[i][1] = fa2_load_q_pair<BF16>(q_head + (uint64_t)sq1 * q_stride + i * 8 + a, vq1);
        }
    }

    float4 o_acc[D / 8];
    #pragma unroll
    for (int j = 0; j < D / 8; ++j) o_acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    float m0 = -INFINITY, m1 = -INFINITY;
    float s0 = 0.f, s1 = 0.f;

    uint32_t block_q_end = min(seq_q, (q_tile + 1u) * BR);
    uint32_t max_sk = causal ? min(seq_k, block_q_end + pos_offset) : seq_k;

    for (uint32_t k0 = 0u; k0 < max_sk; k0 += BC) {
        // Cooperatively load K and V tile [BC, D] using vectorized 8-element chunks.
        constexpr int VEC_PER_ROW = D / 8;
        constexpr int TOTAL_VECS = BC * VEC_PER_ROW;
        for (uint32_t vidx = tid; vidx < (uint32_t)TOTAL_VECS; vidx += NUM_WARPS * 32u) {
            uint32_t row = vidx / VEC_PER_ROW;
            uint32_t col8 = (vidx - row * VEC_PER_ROW) * 8u;
            uint32_t sk = k0 + row;
            uint16_t *kd = k_smem + row * SMS + col8;
            uint16_t *vd = v_smem + row * SMS + col8;
            if (sk < seq_k) {
                if constexpr (PACKED) {
                    *reinterpret_cast<uint4 *>(kd) = *reinterpret_cast<const uint4 *>(k_head + (uint64_t)sk * kv_stride + col8);
                    *reinterpret_cast<uint4 *>(vd) = *reinterpret_cast<const uint4 *>(v_head + (uint64_t)sk * kv_stride + col8);
                } else {
                    const float4 *kf = reinterpret_cast<const float4 *>(k_head + (uint64_t)sk * kv_stride + col8);
                    const float4 *vf = reinterpret_cast<const float4 *>(v_head + (uint64_t)sk * kv_stride + col8);
                    float4 k0v = kf[0], k1v = kf[1];
                    float4 v0v = vf[0], v1v = vf[1];
                    uint4 kp = make_uint4(
                        fa2_pack<BF16>(k0v.x, k0v.y), fa2_pack<BF16>(k0v.z, k0v.w),
                        fa2_pack<BF16>(k1v.x, k1v.y), fa2_pack<BF16>(k1v.z, k1v.w));
                    uint4 vp = make_uint4(
                        fa2_pack<BF16>(v0v.x, v0v.y), fa2_pack<BF16>(v0v.z, v0v.w),
                        fa2_pack<BF16>(v1v.x, v1v.y), fa2_pack<BF16>(v1v.z, v1v.w));
                    *reinterpret_cast<uint4 *>(kd) = kp;
                    *reinterpret_cast<uint4 *>(vd) = vp;
                }
            } else {
                *reinterpret_cast<uint4 *>(kd) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(vd) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Compute S = Q @ K^T tile [16, BC] for this warp.
        float4 logits[BC / 8];
        float mt0 = -INFINITY, mt1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < BC / 8; ++j) {
            float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int t = 0; t < D / 8; t += 2) {
                unsigned a0, a1, a2, a3;
                if constexpr (D <= 128) {
                    a0 = q_reg[t][0];
                    a1 = q_reg[t][1];
                    a2 = q_reg[t + 1][0];
                    a3 = q_reg[t + 1][1];
                } else {
                    a0 = fa2_load_q_pair<BF16>(q_head + (uint64_t)sq0 * q_stride + t * 8 + a, vq0);
                    a1 = fa2_load_q_pair<BF16>(q_head + (uint64_t)sq1 * q_stride + t * 8 + a, vq1);
                    a2 = fa2_load_q_pair<BF16>(q_head + (uint64_t)sq0 * q_stride + (t + 1) * 8 + a, vq0);
                    a3 = fa2_load_q_pair<BF16>(q_head + (uint64_t)sq1 * q_stride + (t + 1) * 8 + a, vq1);
                }
                const uint16_t *kb = k_smem + (j * 8 + r) * SMS + t * 8 + a;
                fa2_mma<BF16>(z, a0, a1, a2, a3, fa2_load_pair_u16(kb), fa2_load_pair_u16(kb + 8));
            }
            uint32_t sk_x = k0 + j * 8u + a;
            uint32_t sk_y = sk_x + 1u;
            bool m_x = (!vq0) || (sk_x >= seq_k) || (causal && sk_x > sq0 + pos_offset);
            bool m_y = (!vq0) || (sk_y >= seq_k) || (causal && sk_y > sq0 + pos_offset);
            bool m_z = (!vq1) || (sk_x >= seq_k) || (causal && sk_x > sq1 + pos_offset);
            bool m_w = (!vq1) || (sk_y >= seq_k) || (causal && sk_y > sq1 + pos_offset);
            z.x = m_x ? -INFINITY : z.x * scale;
            z.y = m_y ? -INFINITY : z.y * scale;
            z.z = m_z ? -INFINITY : z.z * scale;
            z.w = m_w ? -INFINITY : z.w * scale;
            mt0 = fmaxf(mt0, fmaxf(z.x, z.y));
            mt1 = fmaxf(mt1, fmaxf(z.z, z.w));
            logits[j] = z;
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
        }

        float new_m0 = fmaxf(m0, mt0);
        float new_m1 = fmaxf(m1, mt1);
        float alpha0 = (m0 == -INFINITY) ? 0.f : ((new_m0 == -INFINITY) ? 1.f : __expf(m0 - new_m0));
        float alpha1 = (m1 == -INFINITY) ? 0.f : ((new_m1 == -INFINITY) ? 1.f : __expf(m1 - new_m1));
        s0 *= alpha0;
        s1 *= alpha1;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            o_acc[j].x *= alpha0;
            o_acc[j].y *= alpha0;
            o_acc[j].z *= alpha1;
            o_acc[j].w *= alpha1;
        }

        float st0 = 0.f, st1 = 0.f;
        unsigned p_frag[BC / 8][2];
        #pragma unroll
        for (int j = 0; j < BC / 8; ++j) {
            float4 z = logits[j];
            float px = (z.x == -INFINITY || new_m0 == -INFINITY) ? 0.f : __expf(z.x - new_m0);
            float py = (z.y == -INFINITY || new_m0 == -INFINITY) ? 0.f : __expf(z.y - new_m0);
            float pz = (z.z == -INFINITY || new_m1 == -INFINITY) ? 0.f : __expf(z.z - new_m1);
            float pw = (z.w == -INFINITY || new_m1 == -INFINITY) ? 0.f : __expf(z.w - new_m1);
            st0 += px + py;
            st1 += pz + pw;
            p_frag[j][0] = fa2_pack<BF16>(px, py);
            p_frag[j][1] = fa2_pack<BF16>(pz, pw);
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            st0 += __shfl_xor_sync(0xffffffffu, st0, off);
            st1 += __shfl_xor_sync(0xffffffffu, st1, off);
        }
        s0 += st0;
        s1 += st1;
        m0 = new_m0;
        m1 = new_m1;

        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            #pragma unroll
            for (int i = 0; i < BC / 8; i += 2) {
                const uint16_t *vb = v_smem + (i * 8 + a) * SMS + j * 8 + r;
                fa2_mma<BF16>(o_acc[j], p_frag[i][0], p_frag[i][1], p_frag[i + 1][0], p_frag[i + 1][1],
                              fa2_col_pair_u16(vb, SMS), fa2_col_pair_u16(vb + 8 * SMS, SMS));
            }
        }
        __syncthreads();
    }

    float inv0 = (s0 > 0.f) ? (1.f / s0) : 0.f;
    float inv1 = (s1 > 0.f) ? (1.f / s1) : 0.f;
    if (vq0) {
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            float ox = o_acc[j].x * inv0, oy = o_acc[j].y * inv0;
            *reinterpret_cast<float2 *>(o_head + (uint64_t)sq0 * out_stride + j * 8 + a) = make_float2(ox, oy);
            if (c_head) *reinterpret_cast<unsigned *>(c_head + (uint64_t)sq0 * out_stride + j * 8 + a) = fa2_pack<BF16>(ox, oy);
        }
    }
    if (vq1) {
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            float oz = o_acc[j].z * inv1, ow = o_acc[j].w * inv1;
            *reinterpret_cast<float2 *>(o_head + (uint64_t)sq1 * out_stride + j * 8 + a) = make_float2(oz, ow);
            if (c_head) *reinterpret_cast<unsigned *>(c_head + (uint64_t)sq1 * out_stride + j * 8 + a) = fa2_pack<BF16>(oz, ow);
        }
    }
}

extern "C" __global__ void k_flash_attn2_f32_io(
    const float *q, const float *k, const float *v, float *out,
    uint32_t batch, uint32_t heads, uint32_t kv_heads,
    uint32_t seq_q, uint32_t seq_k, uint32_t head_dim,
    uint32_t causal, float scale, uint32_t use_bf16
) {
    __shared__ __align__(16) uint16_t smem[2 * 4352];
    uint16_t *ks = smem;
    uint16_t *vs = smem + 4352;
    if (use_bf16) {
        switch (head_dim) {
        case 32: flash_attn2_tc_body<32, 32, true, false>(q, k, v, out, nullptr, ks, vs, batch, heads, kv_heads, seq_q, seq_k, 0u, causal, scale); break;
        case 64: flash_attn2_tc_body<64, 32, true, false>(q, k, v, out, nullptr, ks, vs, batch, heads, kv_heads, seq_q, seq_k, 0u, causal, scale); break;
        case 128: flash_attn2_tc_body<128, 32, true, false>(q, k, v, out, nullptr, ks, vs, batch, heads, kv_heads, seq_q, seq_k, 0u, causal, scale); break;
        case 256: flash_attn2_tc_body<256, 16, true, false>(q, k, v, out, nullptr, ks, vs, batch, heads, kv_heads, seq_q, seq_k, 0u, causal, scale); break;
        }
    } else {
        switch (head_dim) {
        case 32: flash_attn2_tc_body<32, 32, false, false>(q, k, v, out, nullptr, ks, vs, batch, heads, kv_heads, seq_q, seq_k, 0u, causal, scale); break;
        case 64: flash_attn2_tc_body<64, 32, false, false>(q, k, v, out, nullptr, ks, vs, batch, heads, kv_heads, seq_q, seq_k, 0u, causal, scale); break;
        case 128: flash_attn2_tc_body<128, 32, false, false>(q, k, v, out, nullptr, ks, vs, batch, heads, kv_heads, seq_q, seq_k, 0u, causal, scale); break;
        case 256: flash_attn2_tc_body<256, 16, false, false>(q, k, v, out, nullptr, ks, vs, batch, heads, kv_heads, seq_q, seq_k, 0u, causal, scale); break;
        }
    }
}

extern "C" __global__ void k_flash_attn2_packed_f16(
    const __half *qkv, float *out, __half *cast,
    uint32_t batch, uint32_t heads, uint32_t kv_heads,
    uint32_t seq, uint32_t head_dim, uint32_t causal, float scale
) {
    __shared__ __align__(16) uint16_t smem[2 * 4352];
    uint16_t *ks = smem;
    uint16_t *vs = smem + 4352;
    const uint16_t *p = reinterpret_cast<const uint16_t *>(qkv);
    uint16_t *c = reinterpret_cast<uint16_t *>(cast);
    switch (head_dim) {
    case 32: flash_attn2_tc_body<32, 32, false, true>(p, p, p, out, c, ks, vs, batch, heads, kv_heads, seq, seq, 0u, causal, scale); break;
    case 64: flash_attn2_tc_body<64, 32, false, true>(p, p, p, out, c, ks, vs, batch, heads, kv_heads, seq, seq, 0u, causal, scale); break;
    case 128: flash_attn2_tc_body<128, 32, false, true>(p, p, p, out, c, ks, vs, batch, heads, kv_heads, seq, seq, 0u, causal, scale); break;
    case 256: flash_attn2_tc_body<256, 16, false, true>(p, p, p, out, c, ks, vs, batch, heads, kv_heads, seq, seq, 0u, causal, scale); break;
    }
}

extern "C" __global__ void k_flash_attn2_packed_bf16(
    const __nv_bfloat16 *qkv, float *out, __nv_bfloat16 *cast,
    uint32_t batch, uint32_t heads, uint32_t kv_heads,
    uint32_t seq, uint32_t head_dim, uint32_t causal, float scale
) {
    __shared__ __align__(16) uint16_t smem[2 * 4352];
    uint16_t *ks = smem;
    uint16_t *vs = smem + 4352;
    const uint16_t *p = reinterpret_cast<const uint16_t *>(qkv);
    uint16_t *c = reinterpret_cast<uint16_t *>(cast);
    switch (head_dim) {
    case 32: flash_attn2_tc_body<32, 32, true, true>(p, p, p, out, c, ks, vs, batch, heads, kv_heads, seq, seq, 0u, causal, scale); break;
    case 64: flash_attn2_tc_body<64, 32, true, true>(p, p, p, out, c, ks, vs, batch, heads, kv_heads, seq, seq, 0u, causal, scale); break;
    case 128: flash_attn2_tc_body<128, 32, true, true>(p, p, p, out, c, ks, vs, batch, heads, kv_heads, seq, seq, 0u, causal, scale); break;
    case 256: flash_attn2_tc_body<256, 16, true, true>(p, p, p, out, c, ks, vs, batch, heads, kv_heads, seq, seq, 0u, causal, scale); break;
    }
}
#endif
