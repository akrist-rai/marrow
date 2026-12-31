// Included inside extern "C" in train_ops.cu.
// Fused depthwise CausalConv1D (K in 1..=8) and Gated Delta Rule / Fast-Weight Attention (optional shift_key).

__device__ __forceinline__ float la_silu_fwd(float x) {
    float s = 1.0f / (1.0f + expf(-x));
    return x * s;
}

__device__ __forceinline__ float la_silu_bwd(float dy, float x) {
    float s = 1.0f / (1.0f + expf(-x));
    return dy * s * (1.0f + x * (1.0f - s));
}

__device__ __forceinline__ float la_bounded_decay(float lg_t) {
    if (lg_t <= -88.0f) return 0.0f;
    return expf(lg_t < 0.0f ? lg_t : 0.0f);
}

__global__ void d_causal_conv1d_fwd_f32(
    const float* x, const float* w, const float* bias, float* y,
    uint64_t batch, uint64_t seq, uint64_t ch, uint64_t ksize,
    int32_t has_bias, int32_t use_silu
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * seq * ch;
    if (idx >= total || ch == 0u || ksize == 0u) return;
    uint64_t c = idx % ch;
    uint64_t bt = idx / ch;
    uint64_t t = bt % seq;
    uint64_t b = bt / seq;
    float acc = has_bias ? bias[c] : 0.0f;
    uint64_t w_base = c * ksize;
    uint64_t x_b = b * seq;
    for (uint64_t j = 0; j < ksize; ++j) {
        int64_t src_t = (int64_t)t - (int64_t)(ksize - 1u - j);
        if (src_t >= 0) {
            acc += w[w_base + j] * x[(x_b + (uint64_t)src_t) * ch + c];
        }
    }
    y[idx] = use_silu ? la_silu_fwd(acc) : acc;
}

__global__ void d_causal_conv1d_bwd_dx_f32(
    const float* dy, const float* x, const float* w, const float* bias, float* dx,
    uint64_t batch, uint64_t seq, uint64_t ch, uint64_t ksize,
    int32_t has_bias, int32_t use_silu
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = batch * seq * ch;
    if (idx >= total || ch == 0u || ksize == 0u) return;
    uint64_t c = idx % ch;
    uint64_t bt = idx / ch;
    uint64_t t = bt % seq;
    uint64_t b = bt / seq;
    uint64_t w_base = c * ksize;
    uint64_t x_b = b * seq;
    float acc = 0.0f;
    for (uint64_t j = 0; j < ksize; ++j) {
        uint64_t out_t = t + (ksize - 1u - j);
        if (out_t < seq) {
            uint64_t oidx = (x_b + out_t) * ch + c;
            float dpre = dy[oidx];
            if (use_silu) {
                float pre = has_bias ? bias[c] : 0.0f;
                for (uint64_t m = 0; m < ksize; ++m) {
                    int64_t mt = (int64_t)out_t - (int64_t)(ksize - 1u - m);
                    if (mt >= 0) {
                        pre += w[w_base + m] * x[(x_b + (uint64_t)mt) * ch + c];
                    }
                }
                dpre = la_silu_bwd(dpre, pre);
            }
            acc += w[w_base + j] * dpre;
        }
    }
    dx[idx] = acc;
}

__global__ void d_causal_conv1d_bwd_dw_f32(
    const float* dy, const float* x, const float* w, const float* bias,
    float* dw, float* db,
    uint64_t batch, uint64_t seq, uint64_t ch, uint64_t ksize,
    int32_t has_bias, int32_t use_silu, int32_t need_dw, int32_t need_db
) {
    uint64_t c = (uint64_t)blockIdx.x;
    if (c >= ch || ksize == 0u || ksize > 8u) return;
    __shared__ float smem[9][128];
    uint32_t tid = threadIdx.x;
    uint64_t n_bt = batch * seq;
    uint64_t w_base = c * ksize;
    float acc_w[8];
    for (int j = 0; j < 8; ++j) acc_w[j] = 0.0f;
    float acc_b = 0.0f;
    for (uint64_t bt = tid; bt < n_bt; bt += blockDim.x) {
        uint64_t b = bt / seq;
        uint64_t t = bt % seq;
        uint64_t x_b = b * seq;
        uint64_t oidx = bt * ch + c;
        float dpre = dy[oidx];
        if (use_silu) {
            float pre = has_bias ? bias[c] : 0.0f;
            for (uint64_t m = 0; m < ksize; ++m) {
                int64_t mt = (int64_t)t - (int64_t)(ksize - 1u - m);
                if (mt >= 0) {
                    pre += w[w_base + m] * x[(x_b + (uint64_t)mt) * ch + c];
                }
            }
            dpre = la_silu_bwd(dpre, pre);
        }
        if (need_db) acc_b += dpre;
        if (need_dw) {
            for (uint64_t j = 0; j < ksize; ++j) {
                int64_t src_t = (int64_t)t - (int64_t)(ksize - 1u - j);
                if (src_t >= 0) {
                    acc_w[j] += dpre * x[(x_b + (uint64_t)src_t) * ch + c];
                }
            }
        }
    }
    for (uint64_t j = 0; j < ksize; ++j) smem[j][tid] = acc_w[j];
    smem[8][tid] = acc_b;
    __syncthreads();
    for (uint32_t s = 64u; s > 0u; s >>= 1) {
        if (tid < s) {
            for (uint64_t j = 0; j < ksize; ++j) smem[j][tid] += smem[j][tid + s];
            smem[8][tid] += smem[8][tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (need_dw) {
            for (uint64_t j = 0; j < ksize; ++j) dw[w_base + j] = smem[j][0];
        }
        if (need_db && has_bias) db[c] = smem[8][0];
    }
}

// Persistent per-(b, h) Gated Delta Rule forward kernel (D <= 64, state S in registers).
// Matrix orientation matches affine_scan.blood: S[r, c] with r = value dim, c = key dim.
// Checkpoints S_before_chunk every 16 timesteps when save_ckpts != 0.
__global__ void d_gdn_chunk_fwd_d64_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* init_state,
    float* out, float* final_state, float* s_ckpts,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    int32_t has_init, int32_t shift_key, int32_t save_ckpts
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads || d == 0u || d > 64u) return;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    __shared__ float s_q[64];
    __shared__ float s_k[64];
    float s_row[64];
    uint64_t dd = d * d;
    uint64_t num_chunks = (seq + 15u) / 16u;
    if (active) {
        if (has_init) {
            uint64_t base = bh * dd + r * d;
            for (uint64_t c = 0; c < d; ++c) s_row[c] = init_state[base + c];
        } else {
            for (uint64_t c = 0; c < d; ++c) s_row[c] = 0.0f;
        }
    }
    for (uint64_t t = 0; t < seq; ++t) {
        if (save_ckpts && (t & 15u) == 0u && active) {
            uint64_t cid = t >> 4;
            uint64_t cbase = (bh * num_chunks + cid) * dd + r * d;
            for (uint64_t c = 0; c < d; ++c) s_ckpts[cbase + c] = s_row[c];
        }
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        uint64_t gb_idx = (b * seq + t) * heads + h;
        if (active) {
            s_q[r] = q[qkv_base + r];
            if (shift_key) {
                if (t == 0u) s_k[r] = 0.0f;
                else s_k[r] = k[((b * seq + (t - 1u)) * heads + h) * d + r];
            } else {
                s_k[r] = k[qkv_base + r];
            }
        }
        __syncthreads();
        if (active) {
            float g_t = la_bounded_decay(log_g[gb_idx]);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
            float kv_mem = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                float sd = g_t * s_row[c];
                s_row[c] = sd;
                kv_mem += sd * s_k[c];
            }
            float delta = eff_beta * (v[qkv_base + r] - kv_mem);
            float o_val = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                float sn = s_row[c] + delta * s_k[c];
                s_row[c] = sn;
                o_val += sn * s_q[c];
            }
            out[qkv_base + r] = o_val;
        }
        __syncthreads();
    }
    if (active) {
        uint64_t fbase = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) final_state[fbase + c] = s_row[c];
    }
}

// General HBM-backed GDN forward kernel for D > 64 (zero register spill risk).
__global__ void d_gdn_chunk_fwd_gen_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* init_state,
    float* out, float* final_state, float* s_ckpts,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    int32_t has_init, int32_t shift_key, int32_t save_ckpts
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads || d == 0u) return;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t tid = (uint64_t)threadIdx.x;
    uint64_t dd = d * d;
    uint64_t num_chunks = (seq + 15u) / 16u;
    float* s_mat = final_state + bh * dd;
    if (has_init) {
        uint64_t base = bh * dd;
        for (uint64_t i = tid; i < dd; i += blockDim.x) s_mat[i] = init_state[base + i];
    } else {
        for (uint64_t i = tid; i < dd; i += blockDim.x) s_mat[i] = 0.0f;
    }
    __syncthreads();
    for (uint64_t t = 0; t < seq; ++t) {
        if (save_ckpts && (t & 15u) == 0u) {
            uint64_t cid = t >> 4;
            float* ck = s_ckpts + (bh * num_chunks + cid) * dd;
            for (uint64_t i = tid; i < dd; i += blockDim.x) ck[i] = s_mat[i];
        }
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        uint64_t gb_idx = (b * seq + t) * heads + h;
        float g_t = la_bounded_decay(log_g[gb_idx]);
        float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
        const float* qt = q + qkv_base;
        const float* kt = (shift_key && t > 0u) ? (k + ((b * seq + (t - 1u)) * heads + h) * d) : (k + qkv_base);
        int zero_k = (shift_key && t == 0u);
        for (uint64_t r = tid; r < d; r += blockDim.x) {
            float kv_mem = 0.0f;
            float* row = s_mat + r * d;
            for (uint64_t c = 0; c < d; ++c) {
                float sd = g_t * row[c];
                row[c] = sd;
                if (!zero_k) kv_mem += sd * kt[c];
            }
            float delta = eff_beta * (v[qkv_base + r] - kv_mem);
            float o_val = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                float sn = row[c] + (zero_k ? 0.0f : (delta * kt[c]));
                row[c] = sn;
                o_val += sn * qt[c];
            }
            out[qkv_base + r] = o_val;
        }
        __syncthreads();
    }
}

// Checkpointed GDN backward kernel (D <= 64).
// Uses chunk_scratch [B*H, 16, D, D] to hold exact S_{t-1} (ZERO division by g_t!).
__global__ void d_gdn_chunk_bwd_d64_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* s_ckpts,
    const float* dout, const float* dfinal,
    float* dq, float* dk, float* dv, float* dlog_g, float* dbeta, float* dinit,
    float* s_chunk_scratch,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    int32_t has_dout, int32_t has_dfinal, int32_t has_dinit, int32_t shift_key
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads || d == 0u || d > 64u || seq == 0u) return;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t tid = (uint64_t)threadIdx.x;
    bool active = (tid < d);
    uint64_t dd = d * d;
    uint64_t num_chunks = (seq + 15u) / 16u;

    __shared__ float s_S[4096];
    __shared__ float s_dS[4096];
    __shared__ float s_q[64];
    __shared__ float s_x[64];
    __shared__ float s_v[64];
    __shared__ float s_do[64];
    __shared__ float s_delta[64];
    __shared__ float s_dkv[64];
    __shared__ float s_err[64];
    __shared__ float s_red[64];

    if (active) {
        if (has_dfinal) {
            uint64_t fbase = bh * dd + tid * d;
            for (uint64_t c = 0; c < d; ++c) s_dS[tid * d + c] = dfinal[fbase + c];
        } else {
            for (uint64_t c = 0; c < d; ++c) s_dS[tid * d + c] = 0.0f;
        }
        if (shift_key) {
            dk[((b * seq + (seq - 1u)) * heads + h) * d + tid] = 0.0f;
        }
    }
    __syncthreads();

    float* my_chunk = s_chunk_scratch + bh * 16u * dd;

    for (int64_t cid = (int64_t)num_chunks - 1; cid >= 0; --cid) {
        uint64_t t0 = (uint64_t)cid * 16u;
        uint64_t t1 = (t0 + 16u < seq) ? (t0 + 16u) : seq;
        uint64_t clen = t1 - t0;

        // Forward replay within chunk saving exact S_{t-1} into my_chunk[tc].
        if (active) {
            uint64_t cbase = (bh * num_chunks + (uint64_t)cid) * dd + tid * d;
            for (uint64_t c = 0; c < d; ++c) s_S[tid * d + c] = s_ckpts[cbase + c];
        }
        __syncthreads();

        for (uint64_t tc = 0; tc < clen; ++tc) {
            uint64_t t = t0 + tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb_idx = (b * seq + t) * heads + h;
            if (active) {
                float* sp_dst = my_chunk + tc * dd + tid * d;
                for (uint64_t c = 0; c < d; ++c) sp_dst[c] = s_S[tid * d + c];
                if (shift_key) {
                    s_x[tid] = (t == 0u) ? 0.0f : k[((b * seq + (t - 1u)) * heads + h) * d + tid];
                } else {
                    s_x[tid] = k[qkv_base + tid];
                }
            }
            __syncthreads();
            if (active) {
                float g_t = la_bounded_decay(log_g[gb_idx]);
                float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
                float kv_mem = 0.0f;
                for (uint64_t c = 0; c < d; ++c) {
                    float sd = g_t * s_S[tid * d + c];
                    s_S[tid * d + c] = sd;
                    kv_mem += sd * s_x[c];
                }
                float delta = eff_beta * (v[qkv_base + tid] - kv_mem);
                for (uint64_t c = 0; c < d; ++c) {
                    s_S[tid * d + c] += delta * s_x[c];
                }
            }
            __syncthreads();
        }

        // Reverse replay within chunk (s_S currently holds S_t after step t1-1).
        for (int64_t tc = (int64_t)clen - 1; tc >= 0; --tc) {
            uint64_t t = t0 + (uint64_t)tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb_idx = (b * seq + t) * heads + h;
            float lg_t = log_g[gb_idx];
            float g_t = la_bounded_decay(lg_t);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
            const float* sp_src = my_chunk + (uint64_t)tc * dd;

            if (active) {
                s_q[tid] = q[qkv_base + tid];
                s_v[tid] = v[qkv_base + tid];
                s_do[tid] = has_dout ? dout[qkv_base + tid] : 0.0f;
                if (shift_key) {
                    s_x[tid] = (t == 0u) ? 0.0f : k[((b * seq + (t - 1u)) * heads + h) * d + tid];
                } else {
                    s_x[tid] = k[qkv_base + tid];
                }
            }
            __syncthreads();

            // Step 1: recompute kv_mem, err, delta for row tid AND accumulate dS += outer(do, q).
            // Also compute dq[tid] = sum_r S_t[r, tid] * do[r] in parallel using s_S before overwriting s_S!
            if (active) {
                float kv_mem = 0.0f;
                for (uint64_t c = 0; c < d; ++c) {
                    kv_mem += (g_t * sp_src[tid * d + c]) * s_x[c];
                }
                float err_val = s_v[tid] - kv_mem;
                s_err[tid] = err_val;
                s_delta[tid] = eff_beta * err_val;
                float do_r = s_do[tid];
                for (uint64_t c = 0; c < d; ++c) {
                    s_dS[tid * d + c] += do_r * s_q[c];
                }
                float dq_val = 0.0f;
                for (uint64_t r = 0; r < d; ++r) {
                    dq_val += s_S[r * d + tid] * s_do[r];
                }
                dq[qkv_base + tid] = dq_val;
            }
            __syncthreads();

            // Step 2: per-row d_delta = dS @ x, dv = eff_beta * d_delta, d_kv_mem = -eff_beta * d_delta, dbeta reduction.
            if (active) {
                float d_delta = 0.0f;
                for (uint64_t c = 0; c < d; ++c) {
                    d_delta += s_dS[tid * d + c] * s_x[c];
                }
                dv[qkv_base + tid] = eff_beta * d_delta;
                s_dkv[tid] = -eff_beta * d_delta;
                s_red[tid] = d_delta * s_err[tid];
            }
            __syncthreads();
            if (tid == 0u) {
                float db_sum = 0.0f;
                for (uint64_t r = 0; r < d; ++r) db_sum += s_red[r];
                dbeta[gb_idx] = (shift_key && t == 0u) ? 0.0f : db_sum;
            }

            // Step 3: dx_t = dS^T @ delta + (g_t * S_prev)^T @ d_kv_mem (read old s_dS before modifying it!).
            if (active) {
                float dx_val = 0.0f;
                for (uint64_t r = 0; r < d; ++r) {
                    dx_val += s_dS[r * d + tid] * s_delta[r] + (g_t * sp_src[r * d + tid]) * s_dkv[r];
                }
                if (shift_key) {
                    if (t > 0u) dk[((b * seq + (t - 1u)) * heads + h) * d + tid] = dx_val;
                } else {
                    dk[qkv_base + tid] = dx_val;
                }
            }
            __syncthreads();

            // Step 4: dS_dec = dS + outer(d_kv_mem, x), dlog_g = g_t * sum(dS_dec * S_prev), dS = g_t * dS_dec, restore s_S = S_prev.
            if (active) {
                float dlg_row = 0.0f;
                float dkv_r = s_dkv[tid];
                for (uint64_t c = 0; c < d; ++c) {
                    float dsd = s_dS[tid * d + c] + dkv_r * s_x[c];
                    float spv = sp_src[tid * d + c];
                    dlg_row += dsd * spv;
                    s_dS[tid * d + c] = g_t * dsd;
                    s_S[tid * d + c] = spv;
                }
                s_red[tid] = dlg_row;
            }
            __syncthreads();
            if (tid == 0u) {
                float dlg_sum = 0.0f;
                for (uint64_t r = 0; r < d; ++r) dlg_sum += s_red[r];
                dlog_g[gb_idx] = (g_t > 0.0f && lg_t <= 0.0f) ? (g_t * dlg_sum) : 0.0f;
            }
            __syncthreads();
        }
    }

    if (has_dinit && active) {
        uint64_t ibase = bh * dd + tid * d;
        for (uint64_t c = 0; c < d; ++c) dinit[ibase + c] = s_dS[tid * d + c];
    }
}

// General HBM-backed GDN backward kernel for D > 64.
// Uses s_chunk_scratch [B*H, 18, D, D] (slots 0..15 = S_prev, slot 16 = S_cur, slot 17 = dS).
__global__ void d_gdn_chunk_bwd_gen_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* s_ckpts,
    const float* dout, const float* dfinal,
    float* dq, float* dk, float* dv, float* dlog_g, float* dbeta, float* dinit,
    float* s_chunk_scratch,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    int32_t has_dout, int32_t has_dfinal, int32_t has_dinit, int32_t shift_key
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads || d == 0u || seq == 0u) return;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t tid = (uint64_t)threadIdx.x;
    uint64_t dd = d * d;
    uint64_t num_chunks = (seq + 15u) / 16u;
    __shared__ float s_db[128];
    __shared__ float s_dlg[128];
    __shared__ float s_delta[512];
    __shared__ float s_dkv[512];

    float* my_base = s_chunk_scratch + bh * 18u * dd;
    float* s_cur = my_base + 16u * dd;
    float* s_ds = my_base + 17u * dd;

    if (has_dfinal) {
        uint64_t fbase = bh * dd;
        for (uint64_t i = tid; i < dd; i += blockDim.x) s_ds[i] = dfinal[fbase + i];
    } else {
        for (uint64_t i = tid; i < dd; i += blockDim.x) s_ds[i] = 0.0f;
    }
    if (shift_key) {
        for (uint64_t r = tid; r < d; r += blockDim.x) {
            dk[((b * seq + (seq - 1u)) * heads + h) * d + r] = 0.0f;
        }
    }
    __syncthreads();

    for (int64_t cid = (int64_t)num_chunks - 1; cid >= 0; --cid) {
        uint64_t t0 = (uint64_t)cid * 16u;
        uint64_t t1 = (t0 + 16u < seq) ? (t0 + 16u) : seq;
        uint64_t clen = t1 - t0;

        uint64_t cbase = (bh * num_chunks + (uint64_t)cid) * dd;
        for (uint64_t i = tid; i < dd; i += blockDim.x) s_cur[i] = s_ckpts[cbase + i];
        __syncthreads();

        for (uint64_t tc = 0; tc < clen; ++tc) {
            uint64_t t = t0 + tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb_idx = (b * seq + t) * heads + h;
            float* sp = my_base + tc * dd;
            for (uint64_t i = tid; i < dd; i += blockDim.x) sp[i] = s_cur[i];
            __syncthreads();
            float g_t = la_bounded_decay(log_g[gb_idx]);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
            const float* kt = (shift_key && t > 0u) ? (k + ((b * seq + (t - 1u)) * heads + h) * d) : (k + qkv_base);
            int zero_k = (shift_key && t == 0u);
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float kv_mem = 0.0f;
                float* row = s_cur + r * d;
                for (uint64_t c = 0; c < d; ++c) {
                    float sd = g_t * row[c];
                    row[c] = sd;
                    if (!zero_k) kv_mem += sd * kt[c];
                }
                float delta = eff_beta * (v[qkv_base + r] - kv_mem);
                for (uint64_t c = 0; c < d; ++c) {
                    row[c] += zero_k ? 0.0f : (delta * kt[c]);
                }
            }
            __syncthreads();
        }

        for (int64_t tc = (int64_t)clen - 1; tc >= 0; --tc) {
            uint64_t t = t0 + (uint64_t)tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb_idx = (b * seq + t) * heads + h;
            float lg_t = log_g[gb_idx];
            float g_t = la_bounded_decay(lg_t);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
            const float* sp = my_base + (uint64_t)tc * dd;
            const float* qt = q + qkv_base;
            const float* vt = v + qkv_base;
            const float* kt = (shift_key && t > 0u) ? (k + ((b * seq + (t - 1u)) * heads + h) * d) : (k + qkv_base);
            int zero_k = (shift_key && t == 0u);

            for (uint64_t c = tid; c < d; c += blockDim.x) {
                float dq_val = 0.0f;
                for (uint64_t r = 0; r < d; ++r) {
                    float do_r = has_dout ? dout[qkv_base + r] : 0.0f;
                    dq_val += s_cur[r * d + c] * do_r;
                }
                dq[qkv_base + c] = dq_val;
            }
            __syncthreads();
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float do_r = has_dout ? dout[qkv_base + r] : 0.0f;
                float* dsr = s_ds + r * d;
                for (uint64_t c = 0; c < d; ++c) dsr[c] += do_r * qt[c];
            }
            __syncthreads();

            float db_acc = 0.0f;
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float kv_mem = 0.0f;
                float d_delta = 0.0f;
                const float* spr = sp + r * d;
                const float* dsr = s_ds + r * d;
                for (uint64_t c = 0; c < d; ++c) {
                    float xc = zero_k ? 0.0f : kt[c];
                    kv_mem += (g_t * spr[c]) * xc;
                    d_delta += dsr[c] * xc;
                }
                float err = vt[r] - kv_mem;
                dv[qkv_base + r] = eff_beta * d_delta;
                db_acc += d_delta * err;
                if (d <= 512u) {
                    s_delta[r] = eff_beta * err;
                    s_dkv[r] = -eff_beta * d_delta;
                }
            }
            s_db[tid] = db_acc;
            __syncthreads();
            if (tid == 0u) {
                float sum = 0.0f;
                for (uint32_t j = 0; j < blockDim.x; ++j) sum += s_db[j];
                dbeta[gb_idx] = (shift_key && t == 0u) ? 0.0f : sum;
            }

            // Compute dx_t in parallel over column c using cached per-row delta & dkv_r (O(D^2) for D<=512).
            for (uint64_t c = tid; c < d; c += blockDim.x) {
                float dx_val = 0.0f;
                if (!zero_k) {
                    if (d <= 512u) {
                        for (uint64_t r = 0; r < d; ++r) {
                            dx_val += s_ds[r * d + c] * s_delta[r] + (g_t * sp[r * d + c]) * s_dkv[r];
                        }
                    } else {
                        for (uint64_t r = 0; r < d; ++r) {
                            float kv_mem = 0.0f;
                            float d_delta = 0.0f;
                            const float* spr = sp + r * d;
                            const float* dsr = s_ds + r * d;
                            for (uint64_t j = 0; j < d; ++j) {
                                float xj = kt[j];
                                kv_mem += (g_t * spr[j]) * xj;
                                d_delta += dsr[j] * xj;
                            }
                            float delta_r = eff_beta * (vt[r] - kv_mem);
                            float dkv_r = -eff_beta * d_delta;
                            dx_val += dsr[c] * delta_r + (g_t * spr[c]) * dkv_r;
                        }
                    }
                }
                if (shift_key) {
                    if (t > 0u) dk[((b * seq + (t - 1u)) * heads + h) * d + c] = dx_val;
                } else {
                    dk[qkv_base + c] = dx_val;
                }
            }
            __syncthreads();

            float dlg_acc = 0.0f;
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                const float* spr = sp + r * d;
                float* dsr = s_ds + r * d;
                float dkv_r = 0.0f;
                if (d <= 512u) {
                    dkv_r = s_dkv[r];
                } else {
                    float d_delta = 0.0f;
                    if (!zero_k) {
                        for (uint64_t c = 0; c < d; ++c) d_delta += dsr[c] * kt[c];
                    }
                    dkv_r = -eff_beta * d_delta;
                }
                for (uint64_t c = 0; c < d; ++c) {
                    float xc = zero_k ? 0.0f : kt[c];
                    float dsd = dsr[c] + dkv_r * xc;
                    float spv = spr[c];
                    dlg_acc += dsd * spv;
                    dsr[c] = g_t * dsd;
                    s_cur[r * d + c] = spv;
                }
            }
            s_dlg[tid] = dlg_acc;
            __syncthreads();
            if (tid == 0u) {
                float sum = 0.0f;
                for (uint32_t j = 0; j < blockDim.x; ++j) sum += s_dlg[j];
                dlog_g[gb_idx] = (g_t > 0.0f && lg_t <= 0.0f) ? (g_t * sum) : 0.0f;
            }
            __syncthreads();
        }
    }

    if (has_dinit) {
        uint64_t ibase = bh * dd;
        for (uint64_t i = tid; i < dd; i += blockDim.x) dinit[ibase + i] = s_ds[i];
    }
}

// =====================================================================
// 2-state Momentum Delta-Rule (Salmon-Core):
//   r_t = v_t - S_{t-1} x_t
//   M_t = eff_theta * M_{t-1} + eff_beta * outer(r_t, x_t)
//   S_t = g_t * S_{t-1} + M_t
//   o_t = S_t q_t
// Checkpoints (S_{t0}, M_{t0}) every 16 timesteps; zero division in bwd.
// =====================================================================

__global__ void d_mom_gdn_chunk_fwd_d32_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* theta,
    const float* init_s, const float* init_m,
    float* out, float* final_s, float* final_m,
    float* s_ckpts, float* m_ckpts, float* r_norm,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    int32_t has_init_s, int32_t has_init_m, int32_t shift_key,
    int32_t save_ckpts, int32_t save_rnorm
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads || d == 0u || d > 32u) return;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    __shared__ float s_q[32];
    __shared__ float s_k[32];
    __shared__ float s_red[32];
    float s_row[32];
    float m_row[32];
    uint64_t dd = d * d;
    uint64_t num_chunks = (seq + 15u) / 16u;
    if (active) {
        uint64_t base = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) {
            s_row[c] = has_init_s ? init_s[base + c] : 0.0f;
            m_row[c] = has_init_m ? init_m[base + c] : 0.0f;
        }
    }
    for (uint64_t t = 0; t < seq; ++t) {
        if (save_ckpts && (t & 15u) == 0u && active) {
            uint64_t cid = t >> 4;
            uint64_t cbase = (bh * num_chunks + cid) * dd + r * d;
            for (uint64_t c = 0; c < d; ++c) {
                s_ckpts[cbase + c] = s_row[c];
                m_ckpts[cbase + c] = m_row[c];
            }
        }
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        uint64_t gb_idx = (b * seq + t) * heads + h;
        if (active) {
            s_q[r] = q[qkv_base + r];
            if (shift_key) {
                s_k[r] = (t == 0u) ? 0.0f : k[((b * seq + (t - 1u)) * heads + h) * d + r];
            } else {
                s_k[r] = k[qkv_base + r];
            }
        }
        __syncthreads();
        if (active) {
            float g_t = la_bounded_decay(log_g[gb_idx]);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
            float eff_theta = (shift_key && t == 0u) ? 0.0f : theta[gb_idx];
            float kv_mem = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                kv_mem += s_row[c] * s_k[c];
            }
            float err = v[qkv_base + r] - kv_mem;
            if (save_rnorm) s_red[r] = err * err;
            float delta = eff_beta * err;
            float o_val = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                float mn = eff_theta * m_row[c] + delta * s_k[c];
                float sn = g_t * s_row[c] + mn;
                m_row[c] = mn;
                s_row[c] = sn;
                o_val += sn * s_q[c];
            }
            out[qkv_base + r] = o_val;
        }
        if (save_rnorm) {
            __syncthreads();
            if (r == 0u) {
                float sum_sq = 0.0f;
                for (uint64_t i = 0; i < d; ++i) sum_sq += s_red[i];
                r_norm[gb_idx] = sqrtf(sum_sq + 1.0e-12f);
            }
        }
        __syncthreads();
    }
    if (active) {
        uint64_t fbase = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) {
            final_s[fbase + c] = s_row[c];
            final_m[fbase + c] = m_row[c];
        }
    }
}

__global__ void d_mom_gdn_chunk_fwd_gen_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* theta,
    const float* init_s, const float* init_m,
    float* out, float* final_s, float* final_m,
    float* s_ckpts, float* m_ckpts, float* r_norm,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    int32_t has_init_s, int32_t has_init_m, int32_t shift_key,
    int32_t save_ckpts, int32_t save_rnorm
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads || d == 0u) return;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t tid = (uint64_t)threadIdx.x;
    uint64_t dd = d * d;
    uint64_t num_chunks = (seq + 15u) / 16u;
    __shared__ float s_red[128];
    float* s_mat = final_s + bh * dd;
    float* m_mat = final_m + bh * dd;
    for (uint64_t i = tid; i < dd; i += blockDim.x) {
        s_mat[i] = has_init_s ? init_s[bh * dd + i] : 0.0f;
        m_mat[i] = has_init_m ? init_m[bh * dd + i] : 0.0f;
    }
    __syncthreads();
    for (uint64_t t = 0; t < seq; ++t) {
        if (save_ckpts && (t & 15u) == 0u) {
            uint64_t cid = t >> 4;
            uint64_t cbase = (bh * num_chunks + cid) * dd;
            for (uint64_t i = tid; i < dd; i += blockDim.x) {
                s_ckpts[cbase + i] = s_mat[i];
                m_ckpts[cbase + i] = m_mat[i];
            }
        }
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        uint64_t gb_idx = (b * seq + t) * heads + h;
        float g_t = la_bounded_decay(log_g[gb_idx]);
        float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
        float eff_theta = (shift_key && t == 0u) ? 0.0f : theta[gb_idx];
        const float* qt = q + qkv_base;
        const float* kt = (shift_key && t > 0u) ? (k + ((b * seq + (t - 1u)) * heads + h) * d) : (k + qkv_base);
        int zero_k = (shift_key && t == 0u);
        float rn_acc = 0.0f;
        for (uint64_t r = tid; r < d; r += blockDim.x) {
            float kv_mem = 0.0f;
            float* srow = s_mat + r * d;
            float* mrow = m_mat + r * d;
            if (!zero_k) {
                for (uint64_t c = 0; c < d; ++c) kv_mem += srow[c] * kt[c];
            }
            float err = v[qkv_base + r] - kv_mem;
            if (save_rnorm) rn_acc += err * err;
            float delta = eff_beta * err;
            float o_val = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                float xc = zero_k ? 0.0f : kt[c];
                float mn = eff_theta * mrow[c] + delta * xc;
                float sn = g_t * srow[c] + mn;
                mrow[c] = mn;
                srow[c] = sn;
                o_val += sn * qt[c];
            }
            out[qkv_base + r] = o_val;
        }
        if (save_rnorm) {
            s_red[tid] = rn_acc;
            __syncthreads();
            if (tid == 0u) {
                float sum_sq = 0.0f;
                for (uint32_t j = 0; j < blockDim.x; ++j) sum_sq += s_red[j];
                r_norm[gb_idx] = sqrtf(sum_sq + 1.0e-12f);
            }
        }
        __syncthreads();
    }
}

// Checkpointed 2-state Momentum GDN backward (D <= 32).
// chunk_scratch layout: [B*H, 32, D, D] (slots 0..15 = S_prev, slots 16..31 = M_prev).
__global__ void d_mom_gdn_chunk_bwd_d32_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* theta,
    const float* s_ckpts, const float* m_ckpts,
    const float* dout, const float* dfinal_s, const float* dfinal_m,
    float* dq, float* dk, float* dv,
    float* dlog_g, float* dbeta, float* dtheta,
    float* dinit_s, float* dinit_m,
    float* chunk_scratch,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    int32_t has_dout, int32_t has_dfinal_s, int32_t has_dfinal_m,
    int32_t has_dinit_s, int32_t has_dinit_m, int32_t shift_key
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads || d == 0u || d > 32u || seq == 0u) return;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t tid = (uint64_t)threadIdx.x;
    bool active = (tid < d);
    uint64_t dd = d * d;
    uint64_t num_chunks = (seq + 15u) / 16u;

    __shared__ float s_S[1024];
    __shared__ float s_dS[1024];
    __shared__ float s_dM[1024];
    __shared__ float s_q[32];
    __shared__ float s_x[32];
    __shared__ float s_v[32];
    __shared__ float s_do[32];
    __shared__ float s_delta[32];
    __shared__ float s_dkv[32];
    __shared__ float s_err[32];
    __shared__ float s_red[32];

    if (active) {
        uint64_t fbase = bh * dd + tid * d;
        for (uint64_t c = 0; c < d; ++c) {
            s_dS[tid * d + c] = has_dfinal_s ? dfinal_s[fbase + c] : 0.0f;
            s_dM[tid * d + c] = has_dfinal_m ? dfinal_m[fbase + c] : 0.0f;
        }
        if (shift_key) {
            dk[((b * seq + (seq - 1u)) * heads + h) * d + tid] = 0.0f;
        }
    }
    __syncthreads();

    float* my_s = chunk_scratch + bh * 32u * dd;
    float* my_m = my_s + 16u * dd;
    float m_cur[32];

    for (int64_t cid = (int64_t)num_chunks - 1; cid >= 0; --cid) {
        uint64_t t0 = (uint64_t)cid * 16u;
        uint64_t t1 = (t0 + 16u < seq) ? (t0 + 16u) : seq;
        uint64_t clen = t1 - t0;

        if (active) {
            uint64_t cbase = (bh * num_chunks + (uint64_t)cid) * dd + tid * d;
            for (uint64_t c = 0; c < d; ++c) {
                s_S[tid * d + c] = s_ckpts[cbase + c];
                m_cur[c] = m_ckpts[cbase + c];
            }
        }
        __syncthreads();

        for (uint64_t tc = 0; tc < clen; ++tc) {
            uint64_t t = t0 + tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb_idx = (b * seq + t) * heads + h;
            if (active) {
                float* sp_dst = my_s + tc * dd + tid * d;
                float* mp_dst = my_m + tc * dd + tid * d;
                for (uint64_t c = 0; c < d; ++c) {
                    sp_dst[c] = s_S[tid * d + c];
                    mp_dst[c] = m_cur[c];
                }
                if (shift_key) {
                    s_x[tid] = (t == 0u) ? 0.0f : k[((b * seq + (t - 1u)) * heads + h) * d + tid];
                } else {
                    s_x[tid] = k[qkv_base + tid];
                }
            }
            __syncthreads();
            if (active) {
                float g_t = la_bounded_decay(log_g[gb_idx]);
                float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
                float eff_theta = (shift_key && t == 0u) ? 0.0f : theta[gb_idx];
                float kv_mem = 0.0f;
                for (uint64_t c = 0; c < d; ++c) kv_mem += s_S[tid * d + c] * s_x[c];
                float delta = eff_beta * (v[qkv_base + tid] - kv_mem);
                for (uint64_t c = 0; c < d; ++c) {
                    float mn = eff_theta * m_cur[c] + delta * s_x[c];
                    m_cur[c] = mn;
                    s_S[tid * d + c] = g_t * s_S[tid * d + c] + mn;
                }
            }
            __syncthreads();
        }

        for (int64_t tc = (int64_t)clen - 1; tc >= 0; --tc) {
            uint64_t t = t0 + (uint64_t)tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb_idx = (b * seq + t) * heads + h;
            float lg_t = log_g[gb_idx];
            float g_t = la_bounded_decay(lg_t);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
            float eff_theta = (shift_key && t == 0u) ? 0.0f : theta[gb_idx];
            const float* sp_src = my_s + (uint64_t)tc * dd;
            const float* mp_src = my_m + (uint64_t)tc * dd;

            if (active) {
                s_q[tid] = q[qkv_base + tid];
                s_v[tid] = v[qkv_base + tid];
                s_do[tid] = has_dout ? dout[qkv_base + tid] : 0.0f;
                if (shift_key) {
                    s_x[tid] = (t == 0u) ? 0.0f : k[((b * seq + (t - 1u)) * heads + h) * d + tid];
                } else {
                    s_x[tid] = k[qkv_base + tid];
                }
            }
            __syncthreads();

            // 1. dq from S_t, dS += outer(do, q), recompute err & delta from S_prev.
            if (active) {
                float kv_mem = 0.0f;
                float do_r = s_do[tid];
                for (uint64_t c = 0; c < d; ++c) {
                    kv_mem += sp_src[tid * d + c] * s_x[c];
                    s_dS[tid * d + c] += do_r * s_q[c];
                }
                float err_val = s_v[tid] - kv_mem;
                s_err[tid] = err_val;
                s_delta[tid] = eff_beta * err_val;
                float dq_val = 0.0f;
                for (uint64_t r = 0; r < d; ++r) dq_val += s_S[r * d + tid] * s_do[r];
                dq[qkv_base + tid] = dq_val;
            }
            __syncthreads();

            // 2. dlog_g, dM_tot = dM + dS, dS = g_t * dS, dtheta.
            if (active) {
                float dlg_row = 0.0f;
                float dth_row = 0.0f;
                for (uint64_t c = 0; c < d; ++c) {
                    float dsv = s_dS[tid * d + c];
                    dlg_row += dsv * sp_src[tid * d + c];
                    float dmt = s_dM[tid * d + c] + dsv;
                    s_dM[tid * d + c] = dmt;
                    s_dS[tid * d + c] = g_t * dsv;
                    dth_row += dmt * mp_src[tid * d + c];
                }
                s_red[tid] = dlg_row;
                m_cur[0] = dth_row; // temp stash per-thread scalar
            }
            __syncthreads();
            if (tid == 0u) {
                float dlg_sum = 0.0f;
                for (uint64_t r = 0; r < d; ++r) dlg_sum += s_red[r];
                dlog_g[gb_idx] = (g_t > 0.0f && lg_t <= 0.0f) ? (g_t * dlg_sum) : 0.0f;
            }
            __syncthreads();
            if (active) s_red[tid] = m_cur[0];
            __syncthreads();
            if (tid == 0u) {
                float dth_sum = 0.0f;
                for (uint64_t r = 0; r < d; ++r) dth_sum += s_red[r];
                dtheta[gb_idx] = (shift_key && t == 0u) ? 0.0f : dth_sum;
            }
            __syncthreads();

            // 3. d_delta = dM_tot @ x, dv, dbeta, d_kv.
            if (active) {
                float d_delta = 0.0f;
                for (uint64_t c = 0; c < d; ++c) d_delta += s_dM[tid * d + c] * s_x[c];
                dv[qkv_base + tid] = eff_beta * d_delta;
                s_dkv[tid] = -eff_beta * d_delta;
                s_red[tid] = d_delta * s_err[tid];
            }
            __syncthreads();
            if (tid == 0u) {
                float db_sum = 0.0f;
                for (uint64_t r = 0; r < d; ++r) db_sum += s_red[r];
                dbeta[gb_idx] = (shift_key && t == 0u) ? 0.0f : db_sum;
            }

            // 4. dx = dM_tot^T @ delta + S_prev^T @ d_kv (read s_dM before scaling by eff_theta).
            if (active) {
                float dx_val = 0.0f;
                for (uint64_t r = 0; r < d; ++r) {
                    dx_val += s_dM[r * d + tid] * s_delta[r] + sp_src[r * d + tid] * s_dkv[r];
                }
                if (shift_key) {
                    if (t > 0u) dk[((b * seq + (t - 1u)) * heads + h) * d + tid] = dx_val;
                } else {
                    dk[qkv_base + tid] = dx_val;
                }
            }
            __syncthreads();

            // 5. Finalize dS += outer(d_kv, x), dM = eff_theta * dM_tot, restore s_S = S_prev.
            if (active) {
                float dkv_r = s_dkv[tid];
                for (uint64_t c = 0; c < d; ++c) {
                    s_dS[tid * d + c] += dkv_r * s_x[c];
                    s_dM[tid * d + c] *= eff_theta;
                    s_S[tid * d + c] = sp_src[tid * d + c];
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        uint64_t ibase = bh * dd + tid * d;
        for (uint64_t c = 0; c < d; ++c) {
            if (has_dinit_s) dinit_s[ibase + c] = s_dS[tid * d + c];
            if (has_dinit_m) dinit_m[ibase + c] = s_dM[tid * d + c];
        }
    }
}

// General HBM-backed 2-state Momentum GDN backward (D > 32).
// chunk_scratch layout: [B*H, 36, D, D] (0..15=S_prev, 16..31=M_prev, 32=S_cur, 33=M_cur, 34=dS, 35=dM).
__global__ void d_mom_gdn_chunk_bwd_gen_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* theta,
    const float* s_ckpts, const float* m_ckpts,
    const float* dout, const float* dfinal_s, const float* dfinal_m,
    float* dq, float* dk, float* dv,
    float* dlog_g, float* dbeta, float* dtheta,
    float* dinit_s, float* dinit_m,
    float* chunk_scratch,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    int32_t has_dout, int32_t has_dfinal_s, int32_t has_dfinal_m,
    int32_t has_dinit_s, int32_t has_dinit_m, int32_t shift_key
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= batch * heads || d == 0u || seq == 0u) return;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t tid = (uint64_t)threadIdx.x;
    uint64_t dd = d * d;
    uint64_t num_chunks = (seq + 15u) / 16u;
    __shared__ float s_r1[128];
    __shared__ float s_r2[128];
    __shared__ float s_delta[512];
    __shared__ float s_dkv[512];

    float* my_base = chunk_scratch + bh * 36u * dd;
    float* my_s = my_base;
    float* my_m = my_base + 16u * dd;
    float* s_cur = my_base + 32u * dd;
    float* m_cur = my_base + 33u * dd;
    float* s_ds = my_base + 34u * dd;
    float* s_dm = my_base + 35u * dd;

    for (uint64_t i = tid; i < dd; i += blockDim.x) {
        s_ds[i] = has_dfinal_s ? dfinal_s[bh * dd + i] : 0.0f;
        s_dm[i] = has_dfinal_m ? dfinal_m[bh * dd + i] : 0.0f;
    }
    if (shift_key) {
        for (uint64_t r = tid; r < d; r += blockDim.x) {
            dk[((b * seq + (seq - 1u)) * heads + h) * d + r] = 0.0f;
        }
    }
    __syncthreads();

    for (int64_t cid = (int64_t)num_chunks - 1; cid >= 0; --cid) {
        uint64_t t0 = (uint64_t)cid * 16u;
        uint64_t t1 = (t0 + 16u < seq) ? (t0 + 16u) : seq;
        uint64_t clen = t1 - t0;
        uint64_t cbase = (bh * num_chunks + (uint64_t)cid) * dd;
        for (uint64_t i = tid; i < dd; i += blockDim.x) {
            s_cur[i] = s_ckpts[cbase + i];
            m_cur[i] = m_ckpts[cbase + i];
        }
        __syncthreads();

        for (uint64_t tc = 0; tc < clen; ++tc) {
            uint64_t t = t0 + tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb_idx = (b * seq + t) * heads + h;
            float* sp = my_s + tc * dd;
            float* mp = my_m + tc * dd;
            for (uint64_t i = tid; i < dd; i += blockDim.x) {
                sp[i] = s_cur[i];
                mp[i] = m_cur[i];
            }
            __syncthreads();
            float g_t = la_bounded_decay(log_g[gb_idx]);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
            float eff_theta = (shift_key && t == 0u) ? 0.0f : theta[gb_idx];
            const float* kt = (shift_key && t > 0u) ? (k + ((b * seq + (t - 1u)) * heads + h) * d) : (k + qkv_base);
            int zero_k = (shift_key && t == 0u);
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float kv_mem = 0.0f;
                float* srow = s_cur + r * d;
                float* mrow = m_cur + r * d;
                if (!zero_k) {
                    for (uint64_t c = 0; c < d; ++c) kv_mem += srow[c] * kt[c];
                }
                float delta = eff_beta * (v[qkv_base + r] - kv_mem);
                for (uint64_t c = 0; c < d; ++c) {
                    float xc = zero_k ? 0.0f : kt[c];
                    float mn = eff_theta * mrow[c] + delta * xc;
                    mrow[c] = mn;
                    srow[c] = g_t * srow[c] + mn;
                }
            }
            __syncthreads();
        }

        for (int64_t tc = (int64_t)clen - 1; tc >= 0; --tc) {
            uint64_t t = t0 + (uint64_t)tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb_idx = (b * seq + t) * heads + h;
            float lg_t = log_g[gb_idx];
            float g_t = la_bounded_decay(lg_t);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb_idx];
            float eff_theta = (shift_key && t == 0u) ? 0.0f : theta[gb_idx];
            const float* sp = my_s + (uint64_t)tc * dd;
            const float* mp = my_m + (uint64_t)tc * dd;
            const float* qt = q + qkv_base;
            const float* vt = v + qkv_base;
            const float* kt = (shift_key && t > 0u) ? (k + ((b * seq + (t - 1u)) * heads + h) * d) : (k + qkv_base);
            int zero_k = (shift_key && t == 0u);

            for (uint64_t c = tid; c < d; c += blockDim.x) {
                float dq_val = 0.0f;
                for (uint64_t r = 0; r < d; ++r) {
                    float do_r = has_dout ? dout[qkv_base + r] : 0.0f;
                    dq_val += s_cur[r * d + c] * do_r;
                }
                dq[qkv_base + c] = dq_val;
            }
            __syncthreads();
            float dlg_acc = 0.0f, dth_acc = 0.0f;
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float do_r = has_dout ? dout[qkv_base + r] : 0.0f;
                float* dsr = s_ds + r * d;
                float* dmr = s_dm + r * d;
                const float* spr = sp + r * d;
                const float* mpr = mp + r * d;
                for (uint64_t c = 0; c < d; ++c) {
                    float dsv = dsr[c] + do_r * qt[c];
                    dlg_acc += dsv * spr[c];
                    float dmt = dmr[c] + dsv;
                    dmr[c] = dmt;
                    dsr[c] = g_t * dsv;
                    dth_acc += dmt * mpr[c];
                }
            }
            s_r1[tid] = dlg_acc;
            s_r2[tid] = dth_acc;
            __syncthreads();
            if (tid == 0u) {
                float s1 = 0.0f, s2 = 0.0f;
                for (uint32_t j = 0; j < blockDim.x; ++j) { s1 += s_r1[j]; s2 += s_r2[j]; }
                dlog_g[gb_idx] = (g_t > 0.0f && lg_t <= 0.0f) ? (g_t * s1) : 0.0f;
                dtheta[gb_idx] = (shift_key && t == 0u) ? 0.0f : s2;
            }
            __syncthreads();

            float db_acc = 0.0f;
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float kv_mem = 0.0f, d_delta = 0.0f;
                const float* spr = sp + r * d;
                const float* dmr = s_dm + r * d;
                if (!zero_k) {
                    for (uint64_t c = 0; c < d; ++c) {
                        float xc = kt[c];
                        kv_mem += spr[c] * xc;
                        d_delta += dmr[c] * xc;
                    }
                }
                dv[qkv_base + r] = eff_beta * d_delta;
                db_acc += d_delta * (vt[r] - kv_mem);
                if (d <= 512u) {
                    s_delta[r] = eff_beta * (vt[r] - kv_mem);
                    s_dkv[r] = -eff_beta * d_delta;
                }
            }
            s_r1[tid] = db_acc;
            __syncthreads();
            if (tid == 0u) {
                float sum = 0.0f;
                for (uint32_t j = 0; j < blockDim.x; ++j) sum += s_r1[j];
                dbeta[gb_idx] = (shift_key && t == 0u) ? 0.0f : sum;
            }

            for (uint64_t c = tid; c < d; c += blockDim.x) {
                float dx_val = 0.0f;
                if (!zero_k) {
                    if (d <= 512u) {
                        for (uint64_t r = 0; r < d; ++r) {
                            dx_val += s_dm[r * d + c] * s_delta[r] + sp[r * d + c] * s_dkv[r];
                        }
                    } else {
                        for (uint64_t r = 0; r < d; ++r) {
                            float kv_mem = 0.0f, d_delta = 0.0f;
                            const float* spr = sp + r * d;
                            const float* dmr = s_dm + r * d;
                            for (uint64_t j = 0; j < d; ++j) {
                                float xj = kt[j];
                                kv_mem += spr[j] * xj;
                                d_delta += dmr[j] * xj;
                            }
                            float delta_r = eff_beta * (vt[r] - kv_mem);
                            float dkv_r = -eff_beta * d_delta;
                            dx_val += dmr[c] * delta_r + spr[c] * dkv_r;
                        }
                    }
                }
                if (shift_key) {
                    if (t > 0u) dk[((b * seq + (t - 1u)) * heads + h) * d + c] = dx_val;
                } else {
                    dk[qkv_base + c] = dx_val;
                }
            }
            __syncthreads();

            for (uint64_t r = tid; r < d; r += blockDim.x) {
                const float* spr = sp + r * d;
                float* dsr = s_ds + r * d;
                float* dmr = s_dm + r * d;
                float dkv_r = 0.0f;
                if (d <= 512u) {
                    dkv_r = s_dkv[r];
                } else {
                    float d_delta = 0.0f;
                    if (!zero_k) {
                        for (uint64_t c = 0; c < d; ++c) d_delta += dmr[c] * kt[c];
                    }
                    dkv_r = -eff_beta * d_delta;
                }
                for (uint64_t c = 0; c < d; ++c) {
                    float xc = zero_k ? 0.0f : kt[c];
                    dsr[c] += dkv_r * xc;
                    dmr[c] *= eff_theta;
                    s_cur[r * d + c] = spr[c];
                }
            }
            __syncthreads();
        }
    }

    for (uint64_t i = tid; i < dd; i += blockDim.x) {
        if (has_dinit_s) dinit_s[bh * dd + i] = s_ds[i];
        if (has_dinit_m) dinit_m[bh * dd + i] = s_dm[i];
    }
}

// =====================================================================
// Phase 1: Chunk-Parallel WY Kernels (C=16, D<=32, seq>=32)
// Grid-parallel across all B*H*N_c chunks; zero division in backward.
// =====================================================================

__device__ __forceinline__ float wy_warp_sum_f32(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// ---- 1A. GDN WY Forward (3 passes) ----
__global__ void d_gdn_wy_prep_d32_f32(
    const float* k, const float* v, const float* log_g, const float* beta,
    float* u_buf, float* w_buf, float* xd_buf, float* g_chunk_buf,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    uint64_t n_chunks, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bh = blk / n_chunks;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);

    __shared__ float s_x[16][32];
    __shared__ float s_v[16][32];
    __shared__ float s_g[16];
    __shared__ float s_gp[16];
    __shared__ float s_beta[16];
    __shared__ float s_G[16][16];
    __shared__ float s_L[16][16];

    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            if (shift_key) {
                s_x[i][r] = (t == 0u) ? 0.0f : k[((b * seq + (t - 1u)) * heads + h) * d + r];
            } else {
                s_x[i][r] = k[qkv_base + r];
            }
            s_v[i][r] = v[qkv_base + r];
        }
        if (r == 0u) {
            uint64_t gb = (b * seq + t) * heads + h;
            s_g[i] = la_bounded_decay(log_g[gb]);
            s_beta[i] = (shift_key && t == 0u) ? 0.0f : beta[gb];
        }
    }
    __syncthreads();

    if (r == 0u) {
        float acc = 1.0f;
        for (uint64_t i = 0; i < clen; ++i) {
            acc *= s_g[i];
            s_gp[i] = acc;
            s_G[i][i] = 1.0f;
            for (int j = (int)i - 1; j >= 0; --j) {
                s_G[i][j] = s_G[i][j + 1] * s_g[j + 1];
            }
        }
        g_chunk_buf[bh * n_chunks + cid] = s_gp[clen - 1u];
    }
    __syncthreads();

    // Parallel dot products for strictly lower L[i][j] = beta[i] * G[i][j] * dot(x[i], x[j]).
    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r < i) {
                float dot = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot += s_x[i][c] * s_x[r][c];
                s_L[i][r] = s_beta[i] * s_G[i][r] * dot;
            }
        }
    }
    __syncthreads();

    if (active) {
        float u_col[16];
        float w_col[16];
        uint64_t base = ((bh * n_chunks + cid) * 16u) * d;
        for (uint64_t i = 0; i < clen; ++i) {
            float su = s_beta[i] * s_v[i][r];
            float sw = s_beta[i] * s_gp[i] * s_x[i][r];
            for (uint64_t j = 0; j < i; ++j) {
                float lij = s_L[i][j];
                su -= lij * u_col[j];
                sw -= lij * w_col[j];
            }
            u_col[i] = su;
            w_col[i] = sw;
            u_buf[base + i * d + r] = su;
            w_buf[base + i * d + r] = sw;
            xd_buf[base + i * d + r] = s_G[clen - 1u][i] * s_x[i][r];
        }
        for (uint64_t i = clen; i < 16u; ++i) {
            u_buf[base + i * d + r] = 0.0f;
            w_buf[base + i * d + r] = 0.0f;
            xd_buf[base + i * d + r] = 0.0f;
        }
    }
}

__global__ void d_gdn_wy_recur_d32_f32(
    const float* u_buf, const float* w_buf, const float* xd_buf, const float* g_chunk_buf,
    const float* init_state, float* ue_buf, float* final_state, float* s_ckpts,
    uint64_t bh_total, uint64_t d, uint64_t n_chunks, int32_t has_init
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= bh_total) return;
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;
    __shared__ float s_W[16][32];
    __shared__ float s_Xd[16][32];

    float s_row[32];
    if (active) {
        uint64_t base = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) s_row[c] = has_init ? init_state[base + c] : 0.0f;
    }

    for (uint64_t cid = 0; cid < n_chunks; ++cid) {
        uint64_t cbase = (bh * n_chunks + cid) * dd + r * d;
        uint64_t xbase = (bh * n_chunks + cid) * 16u * d;
        if (active) {
            for (uint64_t c = 0; c < d; ++c) s_ckpts[cbase + c] = s_row[c];
            for (uint64_t i = 0; i < 16u; ++i) {
                s_W[i][r] = w_buf[xbase + i * d + r];
                s_Xd[i][r] = xd_buf[xbase + i * d + r];
            }
        }
        __syncthreads();
        if (active) {
            float g_c = g_chunk_buf[bh * n_chunks + cid];
            float ue[16];
            for (uint64_t i = 0; i < 16u; ++i) {
                float dot = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot += s_row[c] * s_W[i][c];
                float val = u_buf[xbase + i * d + r] - dot;
                ue[i] = val;
                ue_buf[xbase + i * d + r] = val;
            }
            for (uint64_t c = 0; c < d; ++c) {
                float acc = g_c * s_row[c];
                for (uint64_t i = 0; i < 16u; ++i) acc += ue[i] * s_Xd[i][c];
                s_row[c] = acc;
            }
        }
        __syncthreads();
    }

    if (active) {
        uint64_t fbase = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) final_state[fbase + c] = s_row[c];
    }
}

__global__ void d_gdn_wy_out_d32_f32(
    const float* q, const float* k, const float* log_g,
    const float* s_ckpts, const float* ue_buf, float* out,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    uint64_t n_chunks, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bh = blk / n_chunks;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;

    __shared__ float s_q[16][32];
    __shared__ float s_x[16][32];
    __shared__ float s_ue[16][32];
    __shared__ float s_g[16];
    __shared__ float s_gp[16];
    __shared__ float s_G[16][16];
    __shared__ float s_P[16][16];

    uint64_t xbase = (bh * n_chunks + cid) * 16u * d;
    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_q[i][r] = q[qkv_base + r];
            if (shift_key) {
                s_x[i][r] = (t == 0u) ? 0.0f : k[((b * seq + (t - 1u)) * heads + h) * d + r];
            } else {
                s_x[i][r] = k[qkv_base + r];
            }
            s_ue[i][r] = ue_buf[xbase + i * d + r];
        }
        if (r == 0u) {
            s_g[i] = la_bounded_decay(log_g[(b * seq + t) * heads + h]);
        }
    }
    __syncthreads();

    if (r == 0u) {
        float acc = 1.0f;
        for (uint64_t i = 0; i < clen; ++i) {
            acc *= s_g[i];
            s_gp[i] = acc;
            s_G[i][i] = 1.0f;
            for (int j = (int)i - 1; j >= 0; --j) s_G[i][j] = s_G[i][j + 1] * s_g[j + 1];
        }
    }
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r <= i) {
                float dot = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot += s_q[i][c] * s_x[r][c];
                s_P[i][r] = s_G[i][r] * dot;
            }
        }
    }
    __syncthreads();

    if (active) {
        const float* s0_row = s_ckpts + (bh * n_chunks + cid) * dd + r * d;
        float sr[32];
        for (uint64_t c = 0; c < d; ++c) sr[c] = s0_row[c];
        for (uint64_t i = 0; i < clen; ++i) {
            float o_hist = 0.0f;
            for (uint64_t c = 0; c < d; ++c) o_hist += sr[c] * s_q[i][c];
            float o_intra = 0.0f;
            for (uint64_t j = 0; j <= i; ++j) o_intra += s_P[i][j] * s_ue[j][r];
            uint64_t qkv_base = ((b * seq + (t0 + i)) * heads + h) * d;
            out[qkv_base + r] = s_gp[i] * o_hist + o_intra;
        }
    }
}

// ---- 1B. GDN WY Backward (3 passes, zero S_prev HBM scratch) ----
__global__ void d_gdn_wy_bwd_prep_d32_f32(
    const float* q, const float* k, const float* log_g, const float* beta, const float* dout,
    float* w_buf, float* xd_buf, float* g_chunk_buf, float* dsl_buf,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    uint64_t n_chunks, int32_t has_dout, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bh = blk / n_chunks;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;

    __shared__ float s_q[16][32];
    __shared__ float s_x[16][32];
    __shared__ float s_do[16][32];
    __shared__ float s_W[16][32];
    __shared__ float s_g[16];
    __shared__ float s_gp[16];
    __shared__ float s_beta[16];
    __shared__ float s_G[16][16];
    __shared__ float s_L[16][16];
    __shared__ float s_P[16][16];

    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_q[i][r] = q[qkv_base + r];
            if (shift_key) {
                s_x[i][r] = (t == 0u) ? 0.0f : k[((b * seq + (t - 1u)) * heads + h) * d + r];
            } else {
                s_x[i][r] = k[qkv_base + r];
            }
            s_do[i][r] = has_dout ? dout[qkv_base + r] : 0.0f;
        }
        if (r == 0u) {
            uint64_t gb = (b * seq + t) * heads + h;
            s_g[i] = la_bounded_decay(log_g[gb]);
            s_beta[i] = (shift_key && t == 0u) ? 0.0f : beta[gb];
        }
    }
    __syncthreads();

    if (r == 0u) {
        float acc = 1.0f;
        for (uint64_t i = 0; i < clen; ++i) {
            acc *= s_g[i];
            s_gp[i] = acc;
            s_G[i][i] = 1.0f;
            for (int j = (int)i - 1; j >= 0; --j) s_G[i][j] = s_G[i][j + 1] * s_g[j + 1];
        }
        g_chunk_buf[bh * n_chunks + cid] = s_gp[clen - 1u];
    }
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r < i) {
                float dot_xx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot_xx += s_x[i][c] * s_x[r][c];
                s_L[i][r] = s_beta[i] * s_G[i][r] * dot_xx;
            }
            if (r <= i) {
                float dot_qx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot_qx += s_q[i][c] * s_x[r][c];
                s_P[i][r] = s_G[i][r] * dot_qx;
            }
        }
    }
    __syncthreads();

    uint64_t xbase = (bh * n_chunks + cid) * 16u * d;
    if (active) {
        float w_col[16];
        for (uint64_t i = 0; i < clen; ++i) {
            float sw = s_beta[i] * s_gp[i] * s_x[i][r];
            for (uint64_t j = 0; j < i; ++j) sw -= s_L[i][j] * w_col[j];
            w_col[i] = sw;
            s_W[i][r] = sw;
            w_buf[xbase + i * d + r] = sw;
            xd_buf[xbase + i * d + r] = s_G[clen - 1u][i] * s_x[i][r];
        }
        for (uint64_t i = clen; i < 16u; ++i) {
            w_buf[xbase + i * d + r] = 0.0f;
            xd_buf[xbase + i * d + r] = 0.0f;
        }
    }
    __syncthreads();

    if (active) {
        float du_intra[16];
        for (uint64_t j = 0; j < clen; ++j) {
            float acc = 0.0f;
            for (uint64_t i = j; i < clen; ++i) acc += s_P[i][j] * s_do[i][r];
            du_intra[j] = acc;
        }
        float* dsl_row = dsl_buf + (bh * n_chunks + cid) * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) {
            float acc = 0.0f;
            for (uint64_t i = 0; i < clen; ++i) {
                acc += s_gp[i] * s_do[i][r] * s_q[i][c] - du_intra[i] * s_W[i][c];
            }
            dsl_row[c] = acc;
        }
    }
}

__global__ void d_gdn_wy_bwd_recur_d32_f32(
    const float* w_buf, const float* xd_buf, const float* g_chunk_buf, const float* dsl_buf,
    const float* dfinal, float* dso_buf, float* dinit,
    uint64_t bh_total, uint64_t d, uint64_t n_chunks, int32_t has_dfinal, int32_t has_dinit
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= bh_total) return;
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;
    __shared__ float s_W[16][32];
    __shared__ float s_Xd[16][32];

    float ds_row[32];
    if (active) {
        uint64_t base = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) ds_row[c] = has_dfinal ? dfinal[base + c] : 0.0f;
    }

    for (int64_t cid = (int64_t)n_chunks - 1; cid >= 0; --cid) {
        uint64_t ucid = (uint64_t)cid;
        uint64_t cbase = (bh * n_chunks + ucid) * dd + r * d;
        uint64_t xbase = (bh * n_chunks + ucid) * 16u * d;
        if (active) {
            for (uint64_t c = 0; c < d; ++c) dso_buf[cbase + c] = ds_row[c];
            for (uint64_t i = 0; i < 16u; ++i) {
                s_W[i][r] = w_buf[xbase + i * d + r];
                s_Xd[i][r] = xd_buf[xbase + i * d + r];
            }
        }
        __syncthreads();
        if (active) {
            float g_c = g_chunk_buf[bh * n_chunks + ucid];
            float du_st[16];
            for (uint64_t i = 0; i < 16u; ++i) {
                float dot = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot += ds_row[c] * s_Xd[i][c];
                du_st[i] = dot;
            }
            for (uint64_t c = 0; c < d; ++c) {
                float acc = dsl_buf[cbase + c] + g_c * ds_row[c];
                for (uint64_t i = 0; i < 16u; ++i) acc -= du_st[i] * s_W[i][c];
                ds_row[c] = acc;
            }
        }
        __syncthreads();
    }

    if (has_dinit && active) {
        uint64_t ibase = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) dinit[ibase + c] = ds_row[c];
    }
}

__global__ void d_gdn_wy_bwd_chunk_d32_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta,
    const float* s_ckpts, const float* dso_buf, const float* dout,
    float* dq, float* dk, float* dv, float* dlog_g, float* dbeta,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    uint64_t n_chunks, int32_t has_dout, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bh = blk / n_chunks;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;

    __shared__ float s_S0[32][32];
    __shared__ float s_dSe[32][32];
    __shared__ float s_Q[16][32];
    __shared__ float s_X[16][32];
    __shared__ float s_dO[16][32];
    __shared__ float s_U[16][32];
    __shared__ float s_Z[16][32];
    __shared__ float s_G[16][16];
    __shared__ float s_L[16][16];
    __shared__ float s_P[16][16];
    __shared__ float s_dP[16][16];
    __shared__ float s_dL[16][16];
    __shared__ float s_lg[16];
    __shared__ float s_g[16];
    __shared__ float s_gp[16];
    __shared__ float s_beta[16];
    __shared__ float s_dgp[16];
    __shared__ float s_dG[16][16];
    __shared__ float s_dot_qx[16][16];
    __shared__ float s_dot_xx[16][16];
    __shared__ float s_red[32];

    uint64_t cbase = (bh * n_chunks + cid) * dd;
    if (active) {
        for (uint64_t c = 0; c < d; ++c) {
            s_S0[r][c] = s_ckpts[cbase + r * d + c];
            s_dSe[r][c] = dso_buf[cbase + r * d + c];
        }
    }
    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_Q[i][r] = q[qkv_base + r];
            if (shift_key) {
                s_X[i][r] = (t == 0u) ? 0.0f : k[((b * seq + (t - 1u)) * heads + h) * d + r];
            } else {
                s_X[i][r] = k[qkv_base + r];
            }
            s_dO[i][r] = has_dout ? dout[qkv_base + r] : 0.0f;
        }
        if (r == 0u) {
            uint64_t gb = (b * seq + t) * heads + h;
            float lgt = log_g[gb];
            s_lg[i] = lgt;
            s_g[i] = la_bounded_decay(lgt);
            s_beta[i] = (shift_key && t == 0u) ? 0.0f : beta[gb];
        }
    }
    __syncthreads();

    if (r == 0u) {
        float acc = 1.0f;
        for (uint64_t i = 0; i < clen; ++i) {
            acc *= s_g[i];
            s_gp[i] = acc;
            s_G[i][i] = 1.0f;
            for (int j = (int)i - 1; j >= 0; --j) s_G[i][j] = s_G[i][j + 1] * s_g[j + 1];
        }
    }
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r <= i) {
                float dqx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dqx += s_Q[i][c] * s_X[r][c];
                s_dot_qx[i][r] = dqx;
                s_P[i][r] = s_G[i][r] * dqx;
            }
            if (r < i) {
                float dxx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dxx += s_X[i][c] * s_X[r][c];
                s_dot_xx[i][r] = dxx;
                s_L[i][r] = s_beta[i] * s_G[i][r] * dxx;
            }
        }
    }
    __syncthreads();

    // Forward solve U_eff and backward solve Z in registers per column r.
    float err_col[16];
    float ue_col[16];
    float ds0_sum = 0.0f;
    if (active) {
        for (uint64_t i = 0; i < clen; ++i) {
            float sx = 0.0f;
            for (uint64_t c = 0; c < d; ++c) sx += s_S0[r][c] * s_X[i][c];
            float v_val = v[((b * seq + (t0 + i)) * heads + h) * d + r];
            float ev = v_val - s_gp[i] * sx;
            err_col[i] = ev;
            float rhs = s_beta[i] * ev;
            for (uint64_t j = 0; j < i; ++j) rhs -= s_L[i][j] * ue_col[j];
            ue_col[i] = rhs;
            s_U[i][r] = rhs;
        }
        float du_col[16];
        for (uint64_t j = 0; j < clen; ++j) {
            float acc = 0.0f;
            for (uint64_t i = j; i < clen; ++i) acc += s_P[i][j] * s_dO[i][r];
            float dsx = 0.0f;
            for (uint64_t c = 0; c < d; ++c) dsx += s_dSe[r][c] * s_X[j][c];
            du_col[j] = acc + s_G[clen - 1u][j] * dsx;
        }
        float z_col[16];
        for (int i = (int)clen - 1; i >= 0; --i) {
            float val = du_col[i];
            for (uint64_t m = (uint64_t)i + 1u; m < clen; ++m) val -= s_L[m][i] * z_col[m];
            z_col[i] = val;
            s_Z[i][r] = val;
            uint64_t qkv_base = ((b * seq + (t0 + (uint64_t)i)) * heads + h) * d;
            dv[qkv_base + r] = s_beta[i] * val;
        }
        // Accumulate d_gp[i] per row via uniform block reductions below.
        for (uint64_t i = 0; i < clen; ++i) {
            float sq = 0.0f;
            float sx = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                sq += s_S0[r][c] * s_Q[i][c];
                sx += s_S0[r][c] * s_X[i][c];
            }
            err_col[i] = z_col[i] * err_col[i];
            ue_col[i] = s_dO[i][r] * sq - s_beta[i] * z_col[i] * sx;
        }
        for (uint64_t c = 0; c < d; ++c) ds0_sum += s_dSe[r][c] * s_S0[r][c];
    }
    __syncthreads();
    for (uint64_t i = 0; i < clen; ++i) {
        s_red[r] = active ? ue_col[i] : 0.0f;
        __syncthreads();
        if (r == 0u) {
            float sum = 0.0f;
            for (uint64_t rr = 0; rr < d; ++rr) sum += s_red[rr];
            s_dgp[i] = sum;
        }
        __syncthreads();
        s_red[r] = active ? err_col[i] : 0.0f;
        __syncthreads();
        if (r == 0u) {
            float sum = 0.0f;
            for (uint64_t rr = 0; rr < d; ++rr) sum += s_red[rr];
            dbeta[(b * seq + (t0 + i)) * heads + h] = sum; // add dbeta_L below
        }
        __syncthreads();
    }
    // Add S_end = gp[clen-1] * S_0 term to d_gp[clen-1]
    s_red[r] = active ? ds0_sum : 0.0f;
    __syncthreads();
    if (r == 0u) {
        float sum = 0.0f;
        for (uint64_t rr = 0; rr < d; ++rr) sum += s_red[rr];
        s_dgp[clen - 1u] += sum;
    }
    __syncthreads();

    // Compute dP[i][j] (j <= i) and dL[i][j] (j < i) in parallel across r < 16.
    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r <= i) {
                float dp = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) dp += s_dO[i][rr] * s_U[r][rr];
                s_dP[i][r] = dp;
            }
            if (r < i) {
                float dl = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) dl -= s_Z[i][rr] * s_U[r][rr];
                s_dL[i][r] = dl;
                float dg = s_dP[i][r] * s_dot_qx[i][r] + dl * s_beta[i] * s_dot_xx[i][r];
                if (i == clen - 1u) {
                    float term = 0.0f;
                    for (uint64_t c = 0; c < d; ++c) {
                        float ds_u = 0.0f;
                        for (uint64_t rr = 0; rr < d; ++rr) ds_u += s_dSe[rr][c] * s_U[r][rr];
                        term += ds_u * s_X[r][c];
                    }
                    dg += term;
                }
                s_dG[i][r] = dg;
            }
        }
    }
    __syncthreads();

    if (r == 0u) {
        for (uint64_t i = 0; i < clen; ++i) {
            uint64_t gb = (b * seq + (t0 + i)) * heads + h;
            if (shift_key && t0 + i == 0u) {
                dbeta[gb] = 0.0f;
            } else {
                float db_l = 0.0f;
                for (uint64_t j = 0; j < i; ++j) db_l += s_dL[i][j] * s_G[i][j] * s_dot_xx[i][j];
                dbeta[gb] += db_l;
            }
            float g_m = s_g[i];
            if (g_m > 0.0f && s_lg[i] <= 0.0f) {
                float dlg = 0.0f;
                for (uint64_t ii = i; ii < clen; ++ii) {
                    dlg += s_dgp[ii] * s_gp[ii];
                    for (uint64_t j = 0; j < i; ++j) dlg += s_dG[ii][j] * s_G[ii][j];
                }
                dlog_g[gb] = dlg;
            } else {
                dlog_g[gb] = 0.0f;
            }
        }
    }

    if (active) {
        for (uint64_t i = 0; i < clen; ++i) {
            float dq_val = 0.0f;
            for (uint64_t rr = 0; rr < d; ++rr) dq_val += s_dO[i][rr] * s_S0[rr][r];
            dq_val *= s_gp[i];
            for (uint64_t j = 0; j <= i; ++j) dq_val += (s_dP[i][j] * s_G[i][j]) * s_X[j][r];
            uint64_t t = t0 + i;
            dq[((b * seq + t) * heads + h) * d + r] = dq_val;

            float dx_val = 0.0f;
            for (uint64_t ii = i; ii < clen; ++ii) dx_val += (s_dP[ii][i] * s_G[ii][i]) * s_Q[ii][r];
            float dse_u = 0.0f;
            float sz_val = 0.0f;
            for (uint64_t rr = 0; rr < d; ++rr) {
                dse_u += s_dSe[rr][r] * s_U[i][rr];
                sz_val += s_Z[i][rr] * s_S0[rr][r];
            }
            dx_val += s_G[clen - 1u][i] * dse_u - s_gp[i] * s_beta[i] * sz_val;
            for (uint64_t j = 0; j < i; ++j) dx_val += (s_dL[i][j] * s_beta[i] * s_G[i][j]) * s_X[j][r];
            for (uint64_t ii = i + 1u; ii < clen; ++ii) dx_val += (s_dL[ii][i] * s_beta[ii] * s_G[ii][i]) * s_X[ii][r];
            if (shift_key) {
                if (t > 0u) dk[((b * seq + (t - 1u)) * heads + h) * d + r] = dx_val;
            } else {
                dk[((b * seq + t) * heads + h) * d + r] = dx_val;
            }
        }
        if (shift_key && cid == n_chunks - 1u) {
            dk[((b * seq + (seq - 1u)) * heads + h) * d + r] = 0.0f;
        }
    }
}


// ---- 2A. 2-State MOM_GDN WY Forward (3 passes, C=16, D<=32, seq>=32) ----
__device__ __forceinline__ void mom_wy_build_coeffs(
    uint64_t clen, const float* g, const float* th,
    float* gp, float* thp, float* hp, float H[16][16], float Th[16][16]
) {
    float gacc = 1.0f, tacc = 1.0f;
    for (uint64_t i = 0; i < clen; ++i) {
        gacc *= g[i]; gp[i] = gacc;
        tacc *= th[i]; thp[i] = tacc;
        Th[i][i] = 1.0f;
        for (int j = (int)i - 1; j >= 0; --j) Th[i][j] = Th[i][j + 1] * th[j + 1];
        H[i][i] = 1.0f;
        if (i == 0u) {
            hp[0] = tacc;
        } else {
            hp[i] = g[i] * hp[i - 1] + tacc;
            for (int j = (int)i - 1; j >= 0; --j) H[i][j] = g[i] * H[i - 1][j] + Th[i][j];
        }
    }
}

__global__ void d_mom_wy_prep_d32_f32(
    const float* k, const float* v, const float* log_g, const float* beta, const float* theta,
    float* u_buf, float* ws_buf, float* wm_buf, float* xh_buf, float* xth_buf, float* coeff_buf,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    uint64_t n_chunks, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bh = blk / n_chunks;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);

    __shared__ float s_x[16][32];
    __shared__ float s_v[16][32];
    __shared__ float s_g[16], s_th[16], s_beta[16];
    __shared__ float s_gp[16], s_thp[16], s_hp[16];
    __shared__ float s_H[16][16], s_Th[16][16], s_L[16][16];

    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_x[i][r] = (shift_key && t == 0u) ? 0.0f : (shift_key ? k[((b * seq + (t - 1u)) * heads + h) * d + r] : k[qkv_base + r]);
            s_v[i][r] = v[qkv_base + r];
        }
        if (r == 0u) {
            uint64_t gb = (b * seq + t) * heads + h;
            s_g[i] = la_bounded_decay(log_g[gb]);
            s_beta[i] = (shift_key && t == 0u) ? 0.0f : beta[gb];
            s_th[i] = (shift_key && t == 0u) ? 0.0f : theta[gb];
        }
    }
    __syncthreads();

    if (r == 0u) {
        mom_wy_build_coeffs(clen, s_g, s_th, s_gp, s_thp, s_hp, s_H, s_Th);
        uint64_t cb = (bh * n_chunks + cid) * 3u;
        coeff_buf[cb] = s_gp[clen - 1u];
        coeff_buf[cb + 1u] = s_thp[clen - 1u];
        coeff_buf[cb + 2u] = s_hp[clen - 1u];
    }
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 1u; i < clen; ++i) {
            if (r < i) {
                float dot = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot += s_x[i][c] * s_x[r][c];
                s_L[i][r] = s_beta[i] * s_H[i - 1u][r] * dot;
            }
        }
    }
    __syncthreads();

    if (active) {
        float u_col[16], ws_col[16], wm_col[16];
        uint64_t base = (bh * n_chunks + cid) * 16u * d;
        for (uint64_t i = 0; i < clen; ++i) {
            float gpp = (i == 0u) ? 1.0f : s_gp[i - 1u];
            float hpp = (i == 0u) ? 0.0f : s_hp[i - 1u];
            float su = s_beta[i] * s_v[i][r];
            float sws = s_beta[i] * gpp * s_x[i][r];
            float swm = s_beta[i] * hpp * s_x[i][r];
            for (uint64_t j = 0; j < i; ++j) {
                float lij = s_L[i][j];
                su -= lij * u_col[j];
                sws -= lij * ws_col[j];
                swm -= lij * wm_col[j];
            }
            u_col[i] = su; ws_col[i] = sws; wm_col[i] = swm;
            u_buf[base + i * d + r] = su;
            ws_buf[base + i * d + r] = sws;
            wm_buf[base + i * d + r] = swm;
            xh_buf[base + i * d + r] = s_H[clen - 1u][i] * s_x[i][r];
            xth_buf[base + i * d + r] = s_Th[clen - 1u][i] * s_x[i][r];
        }
        for (uint64_t i = clen; i < 16u; ++i) {
            u_buf[base + i * d + r] = 0.0f;
            ws_buf[base + i * d + r] = 0.0f;
            wm_buf[base + i * d + r] = 0.0f;
            xh_buf[base + i * d + r] = 0.0f;
            xth_buf[base + i * d + r] = 0.0f;
        }
    }
}

__global__ void d_mom_wy_recur_d32_f32(
    const float* u_buf, const float* ws_buf, const float* wm_buf,
    const float* xh_buf, const float* xth_buf, const float* coeff_buf,
    const float* init_s, const float* init_m,
    float* ue_buf, float* final_s, float* final_m, float* s_ckpts, float* m_ckpts,
    uint64_t bh_total, uint64_t d, uint64_t n_chunks, int32_t has_is, int32_t has_im
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= bh_total) return;
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;
    __shared__ float s_WS[16][32];
    __shared__ float s_WM[16][32];
    __shared__ float s_Xh[16][32];
    __shared__ float s_Xth[16][32];

    float s_row[32], m_row[32];
    if (active) {
        uint64_t base = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) {
            s_row[c] = has_is ? init_s[base + c] : 0.0f;
            m_row[c] = has_im ? init_m[base + c] : 0.0f;
        }
    }

    for (uint64_t cid = 0; cid < n_chunks; ++cid) {
        uint64_t cbase = (bh * n_chunks + cid) * dd + r * d;
        uint64_t xbase = (bh * n_chunks + cid) * 16u * d;
        if (active) {
            for (uint64_t c = 0; c < d; ++c) {
                s_ckpts[cbase + c] = s_row[c];
                m_ckpts[cbase + c] = m_row[c];
            }
            for (uint64_t i = 0; i < 16u; ++i) {
                s_WS[i][r] = ws_buf[xbase + i * d + r];
                s_WM[i][r] = wm_buf[xbase + i * d + r];
                s_Xh[i][r] = xh_buf[xbase + i * d + r];
                s_Xth[i][r] = xth_buf[xbase + i * d + r];
            }
        }
        __syncthreads();
        if (active) {
            uint64_t cb = (bh * n_chunks + cid) * 3u;
            float g_c = coeff_buf[cb], th_c = coeff_buf[cb + 1u], h_c = coeff_buf[cb + 2u];
            float ue[16];
            for (uint64_t i = 0; i < 16u; ++i) {
                float ds = 0.0f, dm = 0.0f;
                for (uint64_t c = 0; c < d; ++c) {
                    ds += s_row[c] * s_WS[i][c];
                    dm += m_row[c] * s_WM[i][c];
                }
                float val = u_buf[xbase + i * d + r] - ds - dm;
                ue[i] = val;
                ue_buf[xbase + i * d + r] = val;
            }
            for (uint64_t c = 0; c < d; ++c) {
                float ns = g_c * s_row[c] + h_c * m_row[c];
                float nm = th_c * m_row[c];
                for (uint64_t i = 0; i < 16u; ++i) {
                    ns += ue[i] * s_Xh[i][c];
                    nm += ue[i] * s_Xth[i][c];
                }
                s_row[c] = ns;
                m_row[c] = nm;
            }
        }
        __syncthreads();
    }

    if (active) {
        uint64_t fbase = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) {
            final_s[fbase + c] = s_row[c];
            final_m[fbase + c] = m_row[c];
        }
    }
}

__global__ void d_mom_wy_out_d32_f32(
    const float* q, const float* k, const float* v, const float* log_g, const float* theta,
    const float* s_ckpts, const float* m_ckpts, const float* ue_buf,
    float* out, float* r_norm,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    uint64_t n_chunks, int32_t shift_key, int32_t save_rn
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bh = blk / n_chunks;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;

    __shared__ float s_q[16][32];
    __shared__ float s_x[16][32];
    __shared__ float s_ue[16][32];
    __shared__ float s_g[16], s_th[16], s_gp[16], s_thp[16], s_hp[16];
    __shared__ float s_H[16][16], s_Th[16][16], s_P[16][16];

    uint64_t xbase = (bh * n_chunks + cid) * 16u * d;
    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_q[i][r] = q[qkv_base + r];
            s_x[i][r] = (shift_key && t == 0u) ? 0.0f : (shift_key ? k[((b * seq + (t - 1u)) * heads + h) * d + r] : k[qkv_base + r]);
            s_ue[i][r] = ue_buf[xbase + i * d + r];
        }
        if (r == 0u) {
            uint64_t gb = (b * seq + t) * heads + h;
            s_g[i] = la_bounded_decay(log_g[gb]);
            s_th[i] = (shift_key && t == 0u) ? 0.0f : theta[gb];
        }
    }
    __syncthreads();

    if (r == 0u) mom_wy_build_coeffs(clen, s_g, s_th, s_gp, s_thp, s_hp, s_H, s_Th);
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r <= i) {
                float dqx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dqx += s_q[i][c] * s_x[r][c];
                s_P[i][r] = s_H[i][r] * dqx;
            }
            if (save_rn && r < i) {
                float dxx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dxx += s_x[i][c] * s_x[r][c];
                s_Th[i][r] = s_H[i - 1u][r] * dxx;
            }
        }
    }
    __syncthreads();

    uint64_t cbase = (bh * n_chunks + cid) * dd + r * d;
    float sr[32], mr[32];
    if (active) {
        for (uint64_t c = 0; c < d; ++c) {
            sr[c] = s_ckpts[cbase + c];
            mr[c] = m_ckpts[cbase + c];
        }
        for (uint64_t i = 0; i < clen; ++i) {
            float o_s = 0.0f, o_m = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                o_s += sr[c] * s_q[i][c];
                o_m += mr[c] * s_q[i][c];
            }
            float o_i = 0.0f;
            for (uint64_t j = 0; j <= i; ++j) o_i += s_P[i][j] * s_ue[j][r];
            uint64_t qkv_base = ((b * seq + (t0 + i)) * heads + h) * d;
            out[qkv_base + r] = s_gp[i] * o_s + s_hp[i] * o_m + o_i;
        }
    }
    if (save_rn) {
        for (uint64_t i = 0; i < clen; ++i) {
            float e2 = 0.0f;
            if (active) {
                float gpp = (i == 0u) ? 1.0f : s_gp[i - 1u];
                float hpp = (i == 0u) ? 0.0f : s_hp[i - 1u];
                float ps = 0.0f, pm = 0.0f;
                for (uint64_t c = 0; c < d; ++c) {
                    ps += sr[c] * s_x[i][c];
                    pm += mr[c] * s_x[i][c];
                }
                float pi = 0.0f;
                for (uint64_t j = 0; j < i; ++j) pi += s_Th[i][j] * s_ue[j][r];
                float err = v[((b * seq + (t0 + i)) * heads + h) * d + r] - (gpp * ps + hpp * pm + pi);
                e2 = err * err;
            }
            float sum = wy_warp_sum_f32(e2);
            if (r == 0u) r_norm[(b * seq + (t0 + i)) * heads + h] = sqrtf(sum + 1.0e-12f);
        }
    }
}

// ---- 2B. 2-State MOM_GDN WY Backward (3 passes, zero S_prev/M_prev HBM scratch) ----
__global__ void d_mom_wy_bwd_prep_d32_f32(
    const float* q, const float* k, const float* log_g, const float* beta, const float* theta, const float* dout,
    float* ws_buf, float* wm_buf, float* xh_buf, float* xth_buf, float* coeff_buf, float* dsl_buf, float* dml_buf,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    uint64_t n_chunks, int32_t has_dout, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bh = blk / n_chunks;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;

    __shared__ float s_q[16][32];
    __shared__ float s_x[16][32];
    __shared__ float s_do[16][32];
    __shared__ float s_WS[16][32];
    __shared__ float s_WM[16][32];
    __shared__ float s_g[16], s_th[16], s_beta[16], s_gp[16], s_thp[16], s_hp[16];
    __shared__ float s_H[16][16], s_Th[16][16], s_L[16][16], s_P[16][16];

    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_q[i][r] = q[qkv_base + r];
            s_x[i][r] = (shift_key && t == 0u) ? 0.0f : (shift_key ? k[((b * seq + (t - 1u)) * heads + h) * d + r] : k[qkv_base + r]);
            s_do[i][r] = has_dout ? dout[qkv_base + r] : 0.0f;
        }
        if (r == 0u) {
            uint64_t gb = (b * seq + t) * heads + h;
            s_g[i] = la_bounded_decay(log_g[gb]);
            s_beta[i] = (shift_key && t == 0u) ? 0.0f : beta[gb];
            s_th[i] = (shift_key && t == 0u) ? 0.0f : theta[gb];
        }
    }
    __syncthreads();

    if (r == 0u) {
        mom_wy_build_coeffs(clen, s_g, s_th, s_gp, s_thp, s_hp, s_H, s_Th);
        uint64_t cb = (bh * n_chunks + cid) * 3u;
        coeff_buf[cb] = s_gp[clen - 1u];
        coeff_buf[cb + 1u] = s_thp[clen - 1u];
        coeff_buf[cb + 2u] = s_hp[clen - 1u];
    }
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r < i) {
                float dxx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dxx += s_x[i][c] * s_x[r][c];
                s_L[i][r] = s_beta[i] * s_H[i - 1u][r] * dxx;
            }
            if (r <= i) {
                float dqx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dqx += s_q[i][c] * s_x[r][c];
                s_P[i][r] = s_H[i][r] * dqx;
            }
        }
    }
    __syncthreads();

    uint64_t xbase = (bh * n_chunks + cid) * 16u * d;
    if (active) {
        float ws_col[16], wm_col[16];
        for (uint64_t i = 0; i < clen; ++i) {
            float gpp = (i == 0u) ? 1.0f : s_gp[i - 1u];
            float hpp = (i == 0u) ? 0.0f : s_hp[i - 1u];
            float sws = s_beta[i] * gpp * s_x[i][r];
            float swm = s_beta[i] * hpp * s_x[i][r];
            for (uint64_t j = 0; j < i; ++j) {
                float lij = s_L[i][j];
                sws -= lij * ws_col[j];
                swm -= lij * wm_col[j];
            }
            ws_col[i] = sws; wm_col[i] = swm;
            s_WS[i][r] = sws; s_WM[i][r] = swm;
            ws_buf[xbase + i * d + r] = sws;
            wm_buf[xbase + i * d + r] = swm;
            xh_buf[xbase + i * d + r] = s_H[clen - 1u][i] * s_x[i][r];
            xth_buf[xbase + i * d + r] = s_Th[clen - 1u][i] * s_x[i][r];
        }
        for (uint64_t i = clen; i < 16u; ++i) {
            ws_buf[xbase + i * d + r] = 0.0f;
            wm_buf[xbase + i * d + r] = 0.0f;
            xh_buf[xbase + i * d + r] = 0.0f;
            xth_buf[xbase + i * d + r] = 0.0f;
        }
    }
    __syncthreads();

    if (active) {
        float du_intra[16];
        for (uint64_t j = 0; j < clen; ++j) {
            float acc = 0.0f;
            for (uint64_t i = j; i < clen; ++i) acc += s_P[i][j] * s_do[i][r];
            du_intra[j] = acc;
        }
        float* dsl = dsl_buf + (bh * n_chunks + cid) * dd + r * d;
        float* dml = dml_buf + (bh * n_chunks + cid) * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) {
            float as = 0.0f, am = 0.0f;
            for (uint64_t i = 0; i < clen; ++i) {
                float doq = s_do[i][r] * s_q[i][c];
                as += s_gp[i] * doq - du_intra[i] * s_WS[i][c];
                am += s_hp[i] * doq - du_intra[i] * s_WM[i][c];
            }
            dsl[c] = as;
            dml[c] = am;
        }
    }
}

__global__ void d_mom_wy_bwd_recur_d32_f32(
    const float* ws_buf, const float* wm_buf, const float* xh_buf, const float* xth_buf,
    const float* coeff_buf, const float* dsl_buf, const float* dml_buf,
    const float* dfinal_s, const float* dfinal_m,
    float* dso_buf, float* dmo_buf, float* dinit_s, float* dinit_m,
    uint64_t bh_total, uint64_t d, uint64_t n_chunks,
    int32_t has_dfs, int32_t has_dfm, int32_t has_dis, int32_t has_dim
) {
    uint64_t bh = (uint64_t)blockIdx.x;
    if (bh >= bh_total) return;
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;
    __shared__ float s_WS[16][32];
    __shared__ float s_WM[16][32];
    __shared__ float s_Xh[16][32];
    __shared__ float s_Xth[16][32];

    float ds_row[32], dm_row[32];
    if (active) {
        uint64_t base = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) {
            ds_row[c] = has_dfs ? dfinal_s[base + c] : 0.0f;
            dm_row[c] = has_dfm ? dfinal_m[base + c] : 0.0f;
        }
    }

    for (int64_t cid = (int64_t)n_chunks - 1; cid >= 0; --cid) {
        uint64_t ucid = (uint64_t)cid;
        uint64_t cbase = (bh * n_chunks + ucid) * dd + r * d;
        uint64_t xbase = (bh * n_chunks + ucid) * 16u * d;
        if (active) {
            for (uint64_t c = 0; c < d; ++c) {
                dso_buf[cbase + c] = ds_row[c];
                dmo_buf[cbase + c] = dm_row[c];
            }
            for (uint64_t i = 0; i < 16u; ++i) {
                s_WS[i][r] = ws_buf[xbase + i * d + r];
                s_WM[i][r] = wm_buf[xbase + i * d + r];
                s_Xh[i][r] = xh_buf[xbase + i * d + r];
                s_Xth[i][r] = xth_buf[xbase + i * d + r];
            }
        }
        __syncthreads();
        if (active) {
            uint64_t cb = (bh * n_chunks + ucid) * 3u;
            float g_c = coeff_buf[cb], th_c = coeff_buf[cb + 1u], h_c = coeff_buf[cb + 2u];
            float du_st[16];
            for (uint64_t i = 0; i < 16u; ++i) {
                float dot = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot += ds_row[c] * s_Xh[i][c] + dm_row[c] * s_Xth[i][c];
                du_st[i] = dot;
            }
            for (uint64_t c = 0; c < d; ++c) {
                float ns = dsl_buf[cbase + c] + g_c * ds_row[c];
                float nm = dml_buf[cbase + c] + h_c * ds_row[c] + th_c * dm_row[c];
                for (uint64_t i = 0; i < 16u; ++i) {
                    ns -= du_st[i] * s_WS[i][c];
                    nm -= du_st[i] * s_WM[i][c];
                }
                ds_row[c] = ns;
                dm_row[c] = nm;
            }
        }
        __syncthreads();
    }

    if (active) {
        uint64_t ibase = bh * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) {
            if (has_dis) dinit_s[ibase + c] = ds_row[c];
            if (has_dim) dinit_m[ibase + c] = dm_row[c];
        }
    }
}

__global__ void d_mom_wy_bwd_chunk_d32_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* theta,
    const float* s_ckpts, const float* m_ckpts,
    const float* dso_buf, const float* dmo_buf, const float* dout,
    float* dq, float* dk, float* dv,
    float* dlog_g, float* dbeta, float* dtheta,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t d,
    uint64_t n_chunks, int32_t has_dout, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bh = blk / n_chunks;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;

    __shared__ float s_S0[32][32];
    __shared__ float s_M0[32][32];
    __shared__ float s_dSe[32][32];
    __shared__ float s_dMe[32][32];
    __shared__ float s_Q[16][32];
    __shared__ float s_X[16][32];
    __shared__ float s_dO[16][32];
    __shared__ float s_U[16][32];
    __shared__ float s_Z[16][32];
    __shared__ float s_H[16][16], s_Th[16][16], s_dH[16][16], s_dTh[16][16];
    __shared__ float s_L[16][16], s_dL[16][16], s_P[16][16];
    __shared__ float s_lg[16], s_g[16], s_th[16], s_beta[16];
    __shared__ float s_gp[16], s_thp[16], s_hp[16];
    __shared__ float s_dg[16], s_dgp[16], s_dthp[16], s_dhp[16];
    __shared__ float s_red[32];

    uint64_t cbase = (bh * n_chunks + cid) * dd;
    if (active) {
        for (uint64_t c = 0; c < d; ++c) {
            s_S0[r][c] = s_ckpts[cbase + r * d + c];
            s_M0[r][c] = m_ckpts[cbase + r * d + c];
            s_dSe[r][c] = dso_buf[cbase + r * d + c];
            s_dMe[r][c] = dmo_buf[cbase + r * d + c];
        }
    }
    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_Q[i][r] = q[qkv_base + r];
            s_X[i][r] = (shift_key && t == 0u) ? 0.0f : (shift_key ? k[((b * seq + (t - 1u)) * heads + h) * d + r] : k[qkv_base + r]);
            s_dO[i][r] = has_dout ? dout[qkv_base + r] : 0.0f;
        }
        if (r == 0u) {
            uint64_t gb = (b * seq + t) * heads + h;
            float lgt = log_g[gb];
            s_lg[i] = lgt;
            s_g[i] = la_bounded_decay(lgt);
            s_beta[i] = (shift_key && t == 0u) ? 0.0f : beta[gb];
            s_th[i] = (shift_key && t == 0u) ? 0.0f : theta[gb];
            s_dg[i] = 0.0f; s_dgp[i] = 0.0f; s_dthp[i] = 0.0f; s_dhp[i] = 0.0f;
        }
    }
    if (r < 16u) {
        for (uint64_t i = 0; i < 16u; ++i) { s_dH[i][r] = 0.0f; s_dTh[i][r] = 0.0f; s_dL[i][r] = 0.0f; }
    }
    __syncthreads();

    if (r == 0u) mom_wy_build_coeffs(clen, s_g, s_th, s_gp, s_thp, s_hp, s_H, s_Th);
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r <= i) {
                float dqx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dqx += s_Q[i][c] * s_X[r][c];
                s_P[i][r] = s_H[i][r] * dqx;
            }
            if (r < i) {
                float dxx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dxx += s_X[i][c] * s_X[r][c];
                s_L[i][r] = s_beta[i] * s_H[i - 1u][r] * dxx;
            }
        }
    }
    __syncthreads();

    float err_col[16], ue_col[16], z_col[16];
    if (active) {
        for (uint64_t i = 0; i < clen; ++i) {
            float gpp = (i == 0u) ? 1.0f : s_gp[i - 1u];
            float hpp = (i == 0u) ? 0.0f : s_hp[i - 1u];
            float sx = 0.0f, mx = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                sx += s_S0[r][c] * s_X[i][c];
                mx += s_M0[r][c] * s_X[i][c];
            }
            float ev = v[((b * seq + (t0 + i)) * heads + h) * d + r] - (gpp * sx + hpp * mx);
            err_col[i] = ev;
            float rhs = s_beta[i] * ev;
            for (uint64_t j = 0; j < i; ++j) rhs -= s_L[i][j] * ue_col[j];
            ue_col[i] = rhs;
            s_U[i][r] = rhs;
        }
        float du_col[16];
        for (uint64_t j = 0; j < clen; ++j) {
            float acc = 0.0f;
            for (uint64_t i = j; i < clen; ++i) acc += s_P[i][j] * s_dO[i][r];
            float dsx = 0.0f, dmx = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                dsx += s_dSe[r][c] * s_X[j][c];
                dmx += s_dMe[r][c] * s_X[j][c];
            }
            du_col[j] = acc + s_H[clen - 1u][j] * dsx + s_Th[clen - 1u][j] * dmx;
        }
        for (int i = (int)clen - 1; i >= 0; --i) {
            float val = du_col[i];
            for (uint64_t m = (uint64_t)i + 1u; m < clen; ++m) val -= s_L[m][i] * z_col[m];
            z_col[i] = val;
            s_Z[i][r] = val;
            dv[((b * seq + (t0 + (uint64_t)i)) * heads + h) * d + r] = s_beta[i] * val;
        }
    }
    __syncthreads();

    // Per-i reductions for dgp, dhp, dbeta_rhs (all threads sync uniformly).
    for (uint64_t i = 0; i < clen; ++i) {
        float rs = 0.0f, rm = 0.0f, rb = 0.0f;
        if (active) {
            float sq = 0.0f, mq = 0.0f;
            for (uint64_t c = 0; c < d; ++c) { sq += s_S0[r][c] * s_Q[i][c]; mq += s_M0[r][c] * s_Q[i][c]; }
            rs = s_dO[i][r] * sq;
            rm = s_dO[i][r] * mq;
            rb = z_col[i] * err_col[i];
        }
        s_red[r] = rs; __syncthreads();
        if (r == 0u) { float s = 0.0f; for (uint64_t rr = 0; rr < d; ++rr) s += s_red[rr]; s_dgp[i] += s; }
        __syncthreads();
        s_red[r] = rm; __syncthreads();
        if (r == 0u) { float s = 0.0f; for (uint64_t rr = 0; rr < d; ++rr) s += s_red[rr]; s_dhp[i] += s; }
        __syncthreads();
        s_red[r] = rb; __syncthreads();
        if (r == 0u) { float s = 0.0f; for (uint64_t rr = 0; rr < d; ++rr) s += s_red[rr]; dbeta[(b * seq + (t0 + i)) * heads + h] = s; }
        __syncthreads();
        if (i > 0u) {
            float ps = 0.0f, pm = 0.0f;
            if (active) {
                float sx = 0.0f, mx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) { sx += s_S0[r][c] * s_X[i][c]; mx += s_M0[r][c] * s_X[i][c]; }
                ps = -s_beta[i] * z_col[i] * sx;
                pm = -s_beta[i] * z_col[i] * mx;
            }
            s_red[r] = ps; __syncthreads();
            if (r == 0u) { float s = 0.0f; for (uint64_t rr = 0; rr < d; ++rr) s += s_red[rr]; s_dgp[i - 1u] += s; }
            __syncthreads();
            s_red[r] = pm; __syncthreads();
            if (r == 0u) { float s = 0.0f; for (uint64_t rr = 0; rr < d; ++rr) s += s_red[rr]; s_dhp[i - 1u] += s; }
            __syncthreads();
        }
    }

    // S_end / M_end initial state terms into dgp/dhp/dthp[clen-1].
    float ds0 = 0.0f, dm0 = 0.0f, dmm = 0.0f;
    if (active) {
        for (uint64_t c = 0; c < d; ++c) {
            ds0 += s_dSe[r][c] * s_S0[r][c];
            dm0 += s_dSe[r][c] * s_M0[r][c];
            dmm += s_dMe[r][c] * s_M0[r][c];
        }
    }
    s_red[r] = ds0; __syncthreads();
    if (r == 0u) { float s = 0.0f; for (uint64_t rr = 0; rr < d; ++rr) s += s_red[rr]; s_dgp[clen - 1u] += s; }
    __syncthreads();
    s_red[r] = dm0; __syncthreads();
    if (r == 0u) { float s = 0.0f; for (uint64_t rr = 0; rr < d; ++rr) s += s_red[rr]; s_dhp[clen - 1u] += s; }
    __syncthreads();
    s_red[r] = dmm; __syncthreads();
    if (r == 0u) { float s = 0.0f; for (uint64_t rr = 0; rr < d; ++rr) s += s_red[rr]; s_dthp[clen - 1u] += s; }
    __syncthreads();

    // Compute dL[i][j], dH[i][j], dTh[clen-1][j], and write dQ / dX.
    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r < i) {
                float dl = 0.0f, dp = 0.0f, dxx = 0.0f, dqx = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) {
                    dl -= s_Z[i][rr] * s_U[r][rr];
                    dp += s_dO[i][rr] * s_U[r][rr];
                }
                for (uint64_t c = 0; c < d; ++c) { dxx += s_X[i][c] * s_X[r][c]; dqx += s_Q[i][c] * s_X[r][c]; }
                s_dL[i][r] = dl;
                s_dH[i - 1u][r] += dl * s_beta[i] * dxx;
                s_dH[i][r] += dp * dqx;
            }
        }
        if (r < clen - 1u) {
            float dh_end = 0.0f, dth_end = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                float dsu = 0.0f, dmu = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) {
                    dsu += s_dSe[rr][c] * s_U[r][rr];
                    dmu += s_dMe[rr][c] * s_U[r][rr];
                }
                dh_end += dsu * s_X[r][c];
                dth_end += dmu * s_X[r][c];
            }
            s_dH[clen - 1u][r] += dh_end;
            s_dTh[clen - 1u][r] += dth_end;
        }
    }
    __syncthreads();

    if (r == 0u) {
        // Complete dbeta_L
        for (uint64_t i = 0; i < clen; ++i) {
            uint64_t gb = (b * seq + (t0 + i)) * heads + h;
            if (shift_key && t0 + i == 0u) {
                dbeta[gb] = 0.0f;
            } else {
                float dbl = 0.0f;
                for (uint64_t j = 0; j < i; ++j) {
                    float dxx = 0.0f;
                    for (uint64_t c = 0; c < d; ++c) dxx += s_X[i][c] * s_X[j][c];
                    dbl += s_dL[i][j] * s_H[i - 1u][j] * dxx;
                }
                dbeta[gb] += dbl;
            }
        }
        // Reverse-mode adjoint of H and hp -> d_g, d_thp, dTh
        for (int i = (int)clen - 1; i >= 1; --i) {
            float gi = s_g[i];
            float dhp_i = s_dhp[i];
            s_dg[i] += dhp_i * s_hp[i - 1];
            s_dhp[i - 1] += dhp_i * gi;
            s_dthp[i] += dhp_i;
            for (int j = 0; j < i; ++j) {
                float dh = s_dH[i][j];
                s_dg[i] += dh * s_H[i - 1][j];
                s_dH[i - 1][j] += dh * gi;
                s_dTh[i][j] += dh;
            }
        }
        s_dthp[0] += s_dhp[0];

        // Division-free dlog_g and dtheta (exact even at log_g=-100 and theta=0.0!)
        for (uint64_t p = 0; p < clen; ++p) {
            uint64_t gb = (b * seq + (t0 + p)) * heads + h;
            float gp_m = s_g[p];
            if (gp_m > 0.0f && s_lg[p] <= 0.0f) {
                float dlg = gp_m * s_dg[p];
                for (uint64_t ii = p; ii < clen; ++ii) dlg += s_dgp[ii] * s_gp[ii];
                dlog_g[gb] = dlg;
            } else {
                dlog_g[gb] = 0.0f;
            }
            if (shift_key && t0 + p == 0u) {
                dtheta[gb] = 0.0f;
            } else {
                float thp_prev = (p == 0u) ? 1.0f : s_thp[p - 1u];
                float dth = 0.0f;
                for (uint64_t a = p; a < clen; ++a) {
                    dth += s_dthp[a] * s_Th[a][p] * thp_prev;
                    for (uint64_t bb = 0; bb < p; ++bb) {
                        dth += s_dTh[a][bb] * s_Th[a][p] * s_Th[p - 1u][bb];
                    }
                }
                dtheta[gb] = dth;
            }
        }
    }

    if (active) {
        for (uint64_t i = 0; i < clen; ++i) {
            float dq_s = 0.0f, dq_m = 0.0f;
            for (uint64_t rr = 0; rr < d; ++rr) {
                dq_s += s_dO[i][rr] * s_S0[rr][r];
                dq_m += s_dO[i][rr] * s_M0[rr][r];
            }
            float dq_val = s_gp[i] * dq_s + s_hp[i] * dq_m;
            for (uint64_t j = 0; j <= i; ++j) {
                float dp = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) dp += s_dO[i][rr] * s_U[j][rr];
                dq_val += (dp * s_H[i][j]) * s_X[j][r];
            }
            uint64_t t = t0 + i;
            dq[((b * seq + t) * heads + h) * d + r] = dq_val;

            float dx_val = 0.0f;
            for (uint64_t ii = i; ii < clen; ++ii) {
                float dp = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) dp += s_dO[ii][rr] * s_U[i][rr];
                dx_val += (dp * s_H[ii][i]) * s_Q[ii][r];
            }
            float dsu = 0.0f, dmu = 0.0f, zs = 0.0f, zm = 0.0f;
            for (uint64_t rr = 0; rr < d; ++rr) {
                dsu += s_dSe[rr][r] * s_U[i][rr];
                dmu += s_dMe[rr][r] * s_U[i][rr];
                zs += s_Z[i][rr] * s_S0[rr][r];
                zm += s_Z[i][rr] * s_M0[rr][r];
            }
            float gpp = (i == 0u) ? 1.0f : s_gp[i - 1u];
            float hpp = (i == 0u) ? 0.0f : s_hp[i - 1u];
            dx_val += s_H[clen - 1u][i] * dsu + s_Th[clen - 1u][i] * dmu - s_beta[i] * (gpp * zs + hpp * zm);
            for (uint64_t j = 0; j < i; ++j) dx_val += (s_dL[i][j] * s_beta[i] * s_H[i - 1u][j]) * s_X[j][r];
            for (uint64_t ii = i + 1u; ii < clen; ++ii) dx_val += (s_dL[ii][i] * s_beta[ii] * s_H[ii - 1u][i]) * s_X[ii][r];
            if (shift_key) {
                if (t > 0u) dk[((b * seq + (t - 1u)) * heads + h) * d + r] = dx_val;
            } else {
                dk[((b * seq + t) * heads + h) * d + r] = dx_val;
            }
        }
        if (shift_key && cid == n_chunks - 1u) {
            dk[((b * seq + (seq - 1u)) * heads + h) * d + r] = 0.0f;
        }
    }
}

// =====================================================================
// Phase 2: Zero-Expansion Multi-Bank Sparse GDN WY Kernels (ops 72/73)
// Inputs q/k/v: [B,T,H,D], log_g/beta/r_weights: [B,T,H,E]
// Outputs out: [B,T,H,D] (reduced via atomicAdd), final_state: [B,H,E,D,D]
// =====================================================================

__global__ void d_sp_wy_prep_d32_f32(
    const float* k, const float* v, const float* log_g, const float* beta,
    float* u_buf, float* w_buf, float* xd_buf, float* g_chunk_buf, int32_t* write_flags,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t eb, uint64_t d,
    uint64_t n_chunks, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    uint64_t bhe_tot = batch * heads * eb;
    if (blk >= bhe_tot * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bhe = blk / n_chunks;
    uint64_t e = bhe % eb;
    uint64_t bh = bhe / eb;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);

    __shared__ float s_x[16][32];
    __shared__ float s_v[16][32];
    __shared__ float s_g[16], s_gp[16], s_beta[16];
    __shared__ float s_G[16][16], s_L[16][16];
    __shared__ int32_t s_hw;

    if (r == 0u) {
        int32_t hw = 0;
        for (uint64_t i = 0; i < clen; ++i) {
            uint64_t t = t0 + i;
            uint64_t gb = ((b * seq + t) * heads + h) * eb + e;
            float gv = la_bounded_decay(log_g[gb]);
            float bv = (shift_key && t == 0u) ? 0.0f : beta[gb];
            s_g[i] = gv;
            s_beta[i] = bv;
            if (bv != 0.0f || gv != 1.0f) hw = 1;
        }
        s_hw = hw;
        write_flags[bhe * n_chunks + cid] = hw;
        if (!hw) g_chunk_buf[bhe * n_chunks + cid] = 1.0f;
    }
    __syncthreads();
    if (!s_hw) return;

    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_x[i][r] = (shift_key && t == 0u) ? 0.0f : (shift_key ? k[((b * seq + (t - 1u)) * heads + h) * d + r] : k[qkv_base + r]);
            s_v[i][r] = v[qkv_base + r];
        }
    }
    __syncthreads();

    if (r == 0u) {
        float acc = 1.0f;
        for (uint64_t i = 0; i < clen; ++i) {
            acc *= s_g[i];
            s_gp[i] = acc;
            s_G[i][i] = 1.0f;
            for (int j = (int)i - 1; j >= 0; --j) s_G[i][j] = s_G[i][j + 1] * s_g[j + 1];
        }
        g_chunk_buf[bhe * n_chunks + cid] = s_gp[clen - 1u];
    }
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r < i) {
                float dot = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot += s_x[i][c] * s_x[r][c];
                s_L[i][r] = s_beta[i] * s_G[i][r] * dot;
            }
        }
    }
    __syncthreads();

    if (active) {
        float u_col[16], w_col[16];
        uint64_t base = (bhe * n_chunks + cid) * 16u * d;
        for (uint64_t i = 0; i < clen; ++i) {
            float su = s_beta[i] * s_v[i][r];
            float sw = s_beta[i] * s_gp[i] * s_x[i][r];
            for (uint64_t j = 0; j < i; ++j) {
                float lij = s_L[i][j];
                su -= lij * u_col[j];
                sw -= lij * w_col[j];
            }
            u_col[i] = su; w_col[i] = sw;
            u_buf[base + i * d + r] = su;
            w_buf[base + i * d + r] = sw;
            xd_buf[base + i * d + r] = s_G[clen - 1u][i] * s_x[i][r];
        }
        for (uint64_t i = clen; i < 16u; ++i) {
            u_buf[base + i * d + r] = 0.0f;
            w_buf[base + i * d + r] = 0.0f;
            xd_buf[base + i * d + r] = 0.0f;
        }
    }
}

__global__ void d_sp_wy_recur_d32_f32(
    const float* u_buf, const float* w_buf, const float* xd_buf, const float* g_chunk_buf,
    const int32_t* write_flags, const float* init_state,
    float* ue_buf, float* final_state, float* s_ckpts,
    uint64_t bhe_total, uint64_t d, uint64_t n_chunks, int32_t has_init
) {
    uint64_t bhe = (uint64_t)blockIdx.x;
    if (bhe >= bhe_total) return;
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;
    __shared__ float s_W[16][32];
    __shared__ float s_Xd[16][32];

    float s_row[32];
    if (active) {
        uint64_t base = bhe * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) s_row[c] = has_init ? init_state[base + c] : 0.0f;
    }

    for (uint64_t cid = 0; cid < n_chunks; ++cid) {
        uint64_t cbase = (bhe * n_chunks + cid) * dd + r * d;
        if (active) {
            for (uint64_t c = 0; c < d; ++c) s_ckpts[cbase + c] = s_row[c];
        }
        if (!write_flags[bhe * n_chunks + cid]) continue;
        uint64_t xbase = (bhe * n_chunks + cid) * 16u * d;
        if (active) {
            for (uint64_t i = 0; i < 16u; ++i) {
                s_W[i][r] = w_buf[xbase + i * d + r];
                s_Xd[i][r] = xd_buf[xbase + i * d + r];
            }
        }
        __syncthreads();
        if (active) {
            float g_c = g_chunk_buf[bhe * n_chunks + cid];
            float ue[16];
            for (uint64_t i = 0; i < 16u; ++i) {
                float dot = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot += s_row[c] * s_W[i][c];
                float val = u_buf[xbase + i * d + r] - dot;
                ue[i] = val;
                ue_buf[xbase + i * d + r] = val;
            }
            for (uint64_t c = 0; c < d; ++c) {
                float acc = g_c * s_row[c];
                for (uint64_t i = 0; i < 16u; ++i) acc += ue[i] * s_Xd[i][c];
                s_row[c] = acc;
            }
        }
        __syncthreads();
    }

    if (active) {
        uint64_t fbase = bhe * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) final_state[fbase + c] = s_row[c];
    }
}

__global__ void d_sp_wy_out_d32_f32(
    const float* q, const float* k, const float* log_g, const float* r_weights,
    const float* s_ckpts, const float* ue_buf, const int32_t* write_flags, float* out,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t eb, uint64_t d,
    uint64_t n_chunks, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * eb * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bhe = blk / n_chunks;
    uint64_t e = bhe % eb;
    uint64_t bh = bhe / eb;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;

    __shared__ float s_rw[16];
    __shared__ int32_t s_hr;
    if (r == 0u) {
        int32_t hr = 0;
        for (uint64_t i = 0; i < clen; ++i) {
            float rwv = r_weights[((b * seq + (t0 + i)) * heads + h) * eb + e];
            s_rw[i] = rwv;
            if (rwv != 0.0f) hr = 1;
        }
        s_hr = hr;
    }
    __syncthreads();
    if (!s_hr) return;

    __shared__ float s_q[16][32];
    __shared__ float s_x[16][32];
    __shared__ float s_ue[16][32];
    __shared__ float s_g[16], s_gp[16];
    __shared__ float s_G[16][16], s_P[16][16];
    int32_t hw = write_flags[bhe * n_chunks + cid];

    uint64_t xbase = (bhe * n_chunks + cid) * 16u * d;
    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_q[i][r] = q[qkv_base + r];
            if (hw) {
                s_x[i][r] = (shift_key && t == 0u) ? 0.0f : (shift_key ? k[((b * seq + (t - 1u)) * heads + h) * d + r] : k[qkv_base + r]);
                s_ue[i][r] = ue_buf[xbase + i * d + r];
            }
        }
        if (hw && r == 0u) {
            s_g[i] = la_bounded_decay(log_g[((b * seq + t) * heads + h) * eb + e]);
        }
    }
    __syncthreads();

    if (hw) {
        if (r == 0u) {
            float acc = 1.0f;
            for (uint64_t i = 0; i < clen; ++i) {
                acc *= s_g[i]; s_gp[i] = acc; s_G[i][i] = 1.0f;
                for (int j = (int)i - 1; j >= 0; --j) s_G[i][j] = s_G[i][j + 1] * s_g[j + 1];
            }
        }
        __syncthreads();
        if (r < 16u) {
            for (uint64_t i = 0; i < clen; ++i) {
                if (r <= i) {
                    float dqx = 0.0f;
                    for (uint64_t c = 0; c < d; ++c) dqx += s_q[i][c] * s_x[r][c];
                    s_P[i][r] = s_G[i][r] * dqx;
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        const float* s0_row = s_ckpts + (bhe * n_chunks + cid) * dd + r * d;
        float sr[32];
        for (uint64_t c = 0; c < d; ++c) sr[c] = s0_row[c];
        for (uint64_t i = 0; i < clen; ++i) {
            float rwv = s_rw[i];
            if (rwv == 0.0f) continue;
            float o_hist = 0.0f;
            for (uint64_t c = 0; c < d; ++c) o_hist += sr[c] * s_q[i][c];
            float o_val = o_hist;
            if (hw) {
                float o_intra = 0.0f;
                for (uint64_t j = 0; j <= i; ++j) o_intra += s_P[i][j] * s_ue[j][r];
                o_val = s_gp[i] * o_hist + o_intra;
            }
            atomicAdd(&out[((b * seq + (t0 + i)) * heads + h) * d + r], rwv * o_val);
        }
    }
}

__global__ void d_sp_wy_bwd_prep_d32_f32(
    const float* q, const float* k, const float* log_g, const float* beta, const float* r_weights, const float* dout,
    float* w_buf, float* xd_buf, float* g_chunk_buf, float* dsl_buf, int32_t* flags_buf,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t eb, uint64_t d,
    uint64_t n_chunks, int32_t has_dout, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * eb * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bhe = blk / n_chunks;
    uint64_t e = bhe % eb;
    uint64_t bh = bhe / eb;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;

    __shared__ float s_q[16][32];
    __shared__ float s_x[16][32];
    __shared__ float s_do[16][32];
    __shared__ float s_W[16][32];
    __shared__ float s_g[16], s_gp[16], s_beta[16], s_rw[16];
    __shared__ float s_G[16][16], s_L[16][16], s_P[16][16];
    __shared__ int32_t s_fl;

    if (r == 0u) {
        int32_t hw = 0, hr = 0;
        for (uint64_t i = 0; i < clen; ++i) {
            uint64_t t = t0 + i;
            uint64_t gb = ((b * seq + t) * heads + h) * eb + e;
            float gv = la_bounded_decay(log_g[gb]);
            float bv = (shift_key && t == 0u) ? 0.0f : beta[gb];
            float rwv = has_dout ? r_weights[gb] : 0.0f;
            s_g[i] = gv; s_beta[i] = bv; s_rw[i] = rwv;
            if (bv != 0.0f || gv != 1.0f) hw = 1;
            if (rwv != 0.0f) hr = 1;
        }
        int32_t fl = (hw ? 1 : 0) | (hr ? 2 : 0);
        s_fl = fl;
        flags_buf[bhe * n_chunks + cid] = fl;
        if (!hw) g_chunk_buf[bhe * n_chunks + cid] = 1.0f;
    }
    __syncthreads();
    int32_t fl = s_fl;
    if (fl == 0) return;

    int32_t hw = fl & 1;
    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        if (active) {
            s_q[i][r] = q[qkv_base + r];
            s_do[i][r] = (has_dout && s_rw[i] != 0.0f) ? (s_rw[i] * dout[qkv_base + r]) : 0.0f;
            if (hw) {
                s_x[i][r] = (shift_key && t == 0u) ? 0.0f : (shift_key ? k[((b * seq + (t - 1u)) * heads + h) * d + r] : k[qkv_base + r]);
            }
        }
    }
    __syncthreads();

    if (!hw) {
        // Read-only chunk: dS_local = sum_i dO_e[i] Q[i]^T
        if (active) {
            float* dsl = dsl_buf + (bhe * n_chunks + cid) * dd + r * d;
            for (uint64_t c = 0; c < d; ++c) {
                float acc = 0.0f;
                for (uint64_t i = 0; i < clen; ++i) acc += s_do[i][r] * s_q[i][c];
                dsl[c] = acc;
            }
        }
        return;
    }

    if (r == 0u) {
        float acc = 1.0f;
        for (uint64_t i = 0; i < clen; ++i) {
            acc *= s_g[i]; s_gp[i] = acc; s_G[i][i] = 1.0f;
            for (int j = (int)i - 1; j >= 0; --j) s_G[i][j] = s_G[i][j + 1] * s_g[j + 1];
        }
        g_chunk_buf[bhe * n_chunks + cid] = s_gp[clen - 1u];
    }
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r < i) {
                float dxx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dxx += s_x[i][c] * s_x[r][c];
                s_L[i][r] = s_beta[i] * s_G[i][r] * dxx;
            }
            if (r <= i) {
                float dqx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dqx += s_q[i][c] * s_x[r][c];
                s_P[i][r] = s_G[i][r] * dqx;
            }
        }
    }
    __syncthreads();

    uint64_t xbase = (bhe * n_chunks + cid) * 16u * d;
    if (active) {
        float w_col[16];
        for (uint64_t i = 0; i < clen; ++i) {
            float sw = s_beta[i] * s_gp[i] * s_x[i][r];
            for (uint64_t j = 0; j < i; ++j) sw -= s_L[i][j] * w_col[j];
            w_col[i] = sw; s_W[i][r] = sw;
            w_buf[xbase + i * d + r] = sw;
            xd_buf[xbase + i * d + r] = s_G[clen - 1u][i] * s_x[i][r];
        }
        for (uint64_t i = clen; i < 16u; ++i) {
            w_buf[xbase + i * d + r] = 0.0f;
            xd_buf[xbase + i * d + r] = 0.0f;
        }
    }
    __syncthreads();

    if (active) {
        float du_intra[16];
        for (uint64_t j = 0; j < clen; ++j) {
            float acc = 0.0f;
            for (uint64_t i = j; i < clen; ++i) acc += s_P[i][j] * s_do[i][r];
            du_intra[j] = acc;
        }
        float* dsl = dsl_buf + (bhe * n_chunks + cid) * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) {
            float acc = 0.0f;
            for (uint64_t i = 0; i < clen; ++i) acc += s_gp[i] * s_do[i][r] * s_q[i][c] - du_intra[i] * s_W[i][c];
            dsl[c] = acc;
        }
    }
}

__global__ void d_sp_wy_bwd_recur_d32_f32(
    const float* w_buf, const float* xd_buf, const float* g_chunk_buf, const float* dsl_buf,
    const int32_t* flags_buf, const float* dfinal,
    float* dso_buf, float* dinit,
    uint64_t bhe_total, uint64_t d, uint64_t n_chunks, int32_t has_dfinal, int32_t has_dinit
) {
    uint64_t bhe = (uint64_t)blockIdx.x;
    if (bhe >= bhe_total) return;
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;
    __shared__ float s_W[16][32];
    __shared__ float s_Xd[16][32];

    float ds_row[32];
    if (active) {
        uint64_t base = bhe * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) ds_row[c] = has_dfinal ? dfinal[base + c] : 0.0f;
    }

    for (int64_t cid = (int64_t)n_chunks - 1; cid >= 0; --cid) {
        uint64_t ucid = (uint64_t)cid;
        uint64_t cbase = (bhe * n_chunks + ucid) * dd + r * d;
        if (active) {
            for (uint64_t c = 0; c < d; ++c) dso_buf[cbase + c] = ds_row[c];
        }
        int32_t fl = flags_buf[bhe * n_chunks + ucid];
        if (fl == 0) continue;
        if (!(fl & 1)) {
            if (active) {
                for (uint64_t c = 0; c < d; ++c) ds_row[c] += dsl_buf[cbase + c];
            }
            continue;
        }
        uint64_t xbase = (bhe * n_chunks + ucid) * 16u * d;
        if (active) {
            for (uint64_t i = 0; i < 16u; ++i) {
                s_W[i][r] = w_buf[xbase + i * d + r];
                s_Xd[i][r] = xd_buf[xbase + i * d + r];
            }
        }
        __syncthreads();
        if (active) {
            float g_c = g_chunk_buf[bhe * n_chunks + ucid];
            float du_st[16];
            for (uint64_t i = 0; i < 16u; ++i) {
                float dot = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dot += ds_row[c] * s_Xd[i][c];
                du_st[i] = dot;
            }
            for (uint64_t c = 0; c < d; ++c) {
                float acc = dsl_buf[cbase + c] + g_c * ds_row[c];
                for (uint64_t i = 0; i < 16u; ++i) acc -= du_st[i] * s_W[i][c];
                ds_row[c] = acc;
            }
        }
        __syncthreads();
    }

    if (has_dinit && active) {
        uint64_t ibase = bhe * dd + r * d;
        for (uint64_t c = 0; c < d; ++c) dinit[ibase + c] = ds_row[c];
    }
}

__global__ void d_sp_wy_bwd_chunk_d32_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* r_weights,
    const float* s_ckpts, const float* dso_buf, const float* dout,
    const int32_t* flags_buf,
    float* dq, float* dk, float* dv, float* dlog_g, float* dbeta, float* drw,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t eb, uint64_t d,
    uint64_t n_chunks, int32_t has_dout, int32_t shift_key
) {
    uint64_t blk = (uint64_t)blockIdx.x;
    if (blk >= batch * heads * eb * n_chunks) return;
    uint64_t cid = blk % n_chunks;
    uint64_t bhe = blk / n_chunks;
    uint64_t e = bhe % eb;
    uint64_t bh = bhe / eb;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t t0 = cid * 16u;
    uint64_t clen = (t0 + 16u < seq) ? 16u : (seq - t0);
    uint64_t r = (uint64_t)threadIdx.x;
    bool active = (r < d);
    uint64_t dd = d * d;

    int32_t fl = flags_buf[bhe * n_chunks + cid];
    int32_t hw = fl & 1;

    __shared__ float s_S0[32][32];
    __shared__ float s_dSe[32][32];
    __shared__ float s_Q[16][32];
    __shared__ float s_X[16][32];
    __shared__ float s_dO[16][32];
    __shared__ float s_U[16][32];
    __shared__ float s_Z[16][32];
    __shared__ float s_dsx[16][32];
    __shared__ float s_G[16][16], s_L[16][16], s_P[16][16];
    __shared__ float s_dP[16][16], s_dL[16][16], s_dG[16][16];
    __shared__ float s_dot_qx[16][16], s_dot_xx[16][16];
    __shared__ float s_lg[16], s_g[16], s_gp[16], s_beta[16], s_rw[16], s_dgp[16];

    uint64_t cbase = (bhe * n_chunks + cid) * dd;
    if (active) {
        for (uint64_t c = 0; c < d; ++c) {
            s_S0[r][c] = s_ckpts[cbase + r * d + c];
            s_dSe[r][c] = dso_buf[cbase + r * d + c];
        }
    }
    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        uint64_t gb = ((b * seq + t) * heads + h) * eb + e;
        if (active) {
            s_Q[i][r] = q[qkv_base + r];
            s_X[i][r] = (shift_key && t == 0u) ? 0.0f : (shift_key ? k[((b * seq + (t - 1u)) * heads + h) * d + r] : k[qkv_base + r]);
            float rwv = has_dout ? r_weights[gb] : 0.0f;
            s_dO[i][r] = (has_dout && rwv != 0.0f) ? (rwv * dout[qkv_base + r]) : 0.0f;
        }
        if (r == 0u) {
            float lgt = log_g[gb];
            s_lg[i] = lgt;
            s_g[i] = la_bounded_decay(lgt);
            s_beta[i] = (shift_key && t == 0u) ? 0.0f : beta[gb];
            s_rw[i] = has_dout ? r_weights[gb] : 0.0f;
        }
    }
    __syncthreads();

    if (!hw) {
        // Fast path: no writes or decay in this chunk (beta==0, g==1), but partial derivatives
        // wrt log_g, beta, and r_weights are still nonzero! Keep thread r's row in registers
        // and reduce across the single warp with shuffle (0 barriers inside loop).
        float ds_r[32];
        if (active) {
            for (uint64_t c = 0; c < d; ++c) ds_r[c] = s_dSe[r][c];
        }
        for (int ii = (int)clen - 1; ii >= 0; --ii) {
            uint64_t i = (uint64_t)ii;
            uint64_t t = t0 + i;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb = ((b * seq + t) * heads + h) * eb + e;
            float rw_dot = 0.0f;
            float dlg_row = 0.0f;
            float db_row = 0.0f;
            if (active) {
                if (s_rw[i] != 0.0f) {
                    float dor = s_dO[i][r];
                    for (uint64_t c = 0; c < d; ++c) ds_r[c] += dor * s_Q[i][c];
                }
                float oe = 0.0f, sx = 0.0f, dsx = 0.0f, ds_s = 0.0f;
                for (uint64_t c = 0; c < d; ++c) {
                    float s0v = s_S0[r][c];
                    float dsv = ds_r[c];
                    oe += s0v * s_Q[i][c];
                    sx += s0v * s_X[i][c];
                    dsx += dsv * s_X[i][c];
                    ds_s += dsv * s0v;
                }
                if (has_dout) rw_dot = dout[qkv_base + r] * oe;
                dlg_row = ds_s;
                db_row = dsx * (v[qkv_base + r] - sx);
            }
            float rw_sum = wy_warp_sum_f32(rw_dot);
            float dlg_sum = wy_warp_sum_f32(dlg_row);
            float db_sum = wy_warp_sum_f32(db_row);
            if (r == 0u) {
                drw[gb] = has_dout ? rw_sum : 0.0f;
                dlog_g[gb] = (s_g[i] > 0.0f && s_lg[i] <= 0.0f) ? (s_g[i] * dlg_sum) : 0.0f;
                dbeta[gb] = (shift_key && t == 0u) ? 0.0f : db_sum;
            }
            if (active && s_rw[i] != 0.0f) {
                float dqv = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) dqv += s_dO[i][rr] * s_S0[rr][r];
                atomicAdd(&dq[qkv_base + r], dqv);
            }
        }
        return;
    }

    if (r == 0u) {
        float acc = 1.0f;
        for (uint64_t i = 0; i < clen; ++i) {
            acc *= s_g[i]; s_gp[i] = acc; s_G[i][i] = 1.0f;
            for (int j = (int)i - 1; j >= 0; --j) s_G[i][j] = s_G[i][j + 1] * s_g[j + 1];
        }
    }
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r <= i) {
                float dqx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dqx += s_Q[i][c] * s_X[r][c];
                s_dot_qx[i][r] = dqx;
                s_P[i][r] = s_G[i][r] * dqx;
            }
            if (r < i) {
                float dxx = 0.0f;
                for (uint64_t c = 0; c < d; ++c) dxx += s_X[i][c] * s_X[r][c];
                s_dot_xx[i][r] = dxx;
                s_L[i][r] = s_beta[i] * s_G[i][r] * dxx;
            }
        }
    }
    __syncthreads();

    float err_col[16], ue_col[16], z_col[16];
    if (active) {
        for (uint64_t i = 0; i < clen; ++i) {
            float sx = 0.0f;
            for (uint64_t c = 0; c < d; ++c) sx += s_S0[r][c] * s_X[i][c];
            float v_val = v[((b * seq + (t0 + i)) * heads + h) * d + r];
            float ev = v_val - s_gp[i] * sx;
            err_col[i] = ev;
            float rhs = s_beta[i] * ev;
            for (uint64_t j = 0; j < i; ++j) rhs -= s_L[i][j] * ue_col[j];
            ue_col[i] = rhs;
            s_U[i][r] = rhs;
        }
        float du_col[16];
        for (uint64_t j = 0; j < clen; ++j) {
            float acc = 0.0f;
            for (uint64_t i = j; i < clen; ++i) acc += s_P[i][j] * s_dO[i][r];
            float dsx = 0.0f;
            for (uint64_t c = 0; c < d; ++c) dsx += s_dSe[r][c] * s_X[j][c];
            s_dsx[j][r] = dsx;
            du_col[j] = acc + s_G[clen - 1u][j] * dsx;
        }
        for (int i = (int)clen - 1; i >= 0; --i) {
            float val = du_col[i];
            for (uint64_t m = (uint64_t)i + 1u; m < clen; ++m) val -= s_L[m][i] * z_col[m];
            z_col[i] = val;
            s_Z[i][r] = val;
            float dv_val = s_beta[i] * val;
            if (dv_val != 0.0f) {
                atomicAdd(&dv[((b * seq + (t0 + (uint64_t)i)) * heads + h) * d + r], dv_val);
            }
        }
        for (uint64_t i = 0; i < clen; ++i) {
            float sq = 0.0f, sx = 0.0f;
            for (uint64_t c = 0; c < d; ++c) { sq += s_S0[r][c] * s_Q[i][c]; sx += s_S0[r][c] * s_X[i][c]; }
            err_col[i] = z_col[i] * err_col[i];
            ue_col[i] = s_dO[i][r] * sq - s_beta[i] * z_col[i] * sx;
        }
    }
    __syncthreads();

    // Compute exact drw[i] = dot(dout[i], o_e[i]) + warp-shuffle reductions for d_gp[i], dbeta_rhs[i].
    for (uint64_t i = 0; i < clen; ++i) {
        uint64_t t = t0 + i;
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        uint64_t gb = ((b * seq + t) * heads + h) * eb + e;
        float rw_part = 0.0f;
        if (active && has_dout) {
            float oh = 0.0f, oi = 0.0f;
            for (uint64_t c = 0; c < d; ++c) oh += s_S0[r][c] * s_Q[i][c];
            for (uint64_t j = 0; j <= i; ++j) oi += s_P[i][j] * s_U[j][r];
            rw_part = dout[qkv_base + r] * (s_gp[i] * oh + oi);
        }
        float rw_sum = wy_warp_sum_f32(rw_part);
        float dgp_sum = wy_warp_sum_f32(active ? ue_col[i] : 0.0f);
        float db_sum = wy_warp_sum_f32(active ? err_col[i] : 0.0f);
        if (r == 0u) {
            drw[gb] = has_dout ? rw_sum : 0.0f;
            s_dgp[i] = dgp_sum;
            dbeta[gb] = db_sum;
        }
    }

    float ds0 = 0.0f;
    if (active) { for (uint64_t c = 0; c < d; ++c) ds0 += s_dSe[r][c] * s_S0[r][c]; }
    float ds0_sum = wy_warp_sum_f32(ds0);
    if (r == 0u) s_dgp[clen - 1u] += ds0_sum;
    __syncthreads();

    if (r < 16u) {
        for (uint64_t i = 0; i < clen; ++i) {
            if (r <= i) {
                float dp = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) dp += s_dO[i][rr] * s_U[r][rr];
                s_dP[i][r] = dp;
            }
            if (r < i) {
                float dl = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) dl -= s_Z[i][rr] * s_U[r][rr];
                s_dL[i][r] = dl;
                float dg = s_dP[i][r] * s_dot_qx[i][r] + dl * s_beta[i] * s_dot_xx[i][r];
                if (i == clen - 1u) {
                    float term = 0.0f;
                    for (uint64_t rr = 0; rr < d; ++rr) term += s_dsx[r][rr] * s_U[r][rr];
                    dg += term;
                }
                s_dG[i][r] = dg;
            }
        }
    }
    __syncthreads();

    if (r == 0u) {
        for (uint64_t i = 0; i < clen; ++i) {
            uint64_t gb = ((b * seq + (t0 + i)) * heads + h) * eb + e;
            if (shift_key && t0 + i == 0u) {
                dbeta[gb] = 0.0f;
            } else {
                float db_l = 0.0f;
                for (uint64_t j = 0; j < i; ++j) db_l += s_dL[i][j] * s_G[i][j] * s_dot_xx[i][j];
                dbeta[gb] += db_l;
            }
            float g_m = s_g[i];
            if (g_m > 0.0f && s_lg[i] <= 0.0f) {
                float dlg = 0.0f;
                for (uint64_t ii = i; ii < clen; ++ii) {
                    dlg += s_dgp[ii] * s_gp[ii];
                    for (uint64_t j = 0; j < i; ++j) dlg += s_dG[ii][j] * s_G[ii][j];
                }
                dlog_g[gb] = dlg;
            } else {
                dlog_g[gb] = 0.0f;
            }
        }
    }

    if (active) {
        for (uint64_t i = 0; i < clen; ++i) {
            uint64_t t = t0 + i;
            if (s_rw[i] != 0.0f) {
                float dq_val = 0.0f;
                for (uint64_t rr = 0; rr < d; ++rr) dq_val += s_dO[i][rr] * s_S0[rr][r];
                dq_val *= s_gp[i];
                for (uint64_t j = 0; j <= i; ++j) dq_val += (s_dP[i][j] * s_G[i][j]) * s_X[j][r];
                atomicAdd(&dq[((b * seq + t) * heads + h) * d + r], dq_val);
            }
            float dx_val = 0.0f;
            for (uint64_t ii = i; ii < clen; ++ii) dx_val += (s_dP[ii][i] * s_G[ii][i]) * s_Q[ii][r];
            float dse_u = 0.0f, sz_val = 0.0f;
            for (uint64_t rr = 0; rr < d; ++rr) {
                dse_u += s_dSe[rr][r] * s_U[i][rr];
                sz_val += s_Z[i][rr] * s_S0[rr][r];
            }
            dx_val += s_G[clen - 1u][i] * dse_u - s_gp[i] * s_beta[i] * sz_val;
            for (uint64_t j = 0; j < i; ++j) dx_val += (s_dL[i][j] * s_beta[i] * s_G[i][j]) * s_X[j][r];
            for (uint64_t ii = i + 1u; ii < clen; ++ii) dx_val += (s_dL[ii][i] * s_beta[ii] * s_G[ii][i]) * s_X[ii][r];
            if (dx_val != 0.0f) {
                if (shift_key) {
                    if (t > 0u) atomicAdd(&dk[((b * seq + (t - 1u)) * heads + h) * d + r], dx_val);
                } else {
                    atomicAdd(&dk[((b * seq + t) * heads + h) * d + r], dx_val);
                }
            }
        }
    }
}

// General HBM-backed sparse-bank fallback for D > 32 (one block per (b, h, e)).
__global__ void d_sp_gdn_seq_fwd_gen_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* r_weights, const float* init_state,
    float* out, float* final_state, float* s_ckpts,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t eb, uint64_t d,
    int32_t has_init, int32_t shift_key, int32_t save_ckpts
) {
    uint64_t bhe = (uint64_t)blockIdx.x;
    if (bhe >= batch * heads * eb || d == 0u) return;
    uint64_t e = bhe % eb;
    uint64_t bh = bhe / eb;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t tid = (uint64_t)threadIdx.x;
    uint64_t dd = d * d;
    uint64_t n_ck = (seq + 15u) / 16u;
    float* s_mat = final_state + bhe * dd;
    for (uint64_t i = tid; i < dd; i += blockDim.x) s_mat[i] = has_init ? init_state[bhe * dd + i] : 0.0f;
    __syncthreads();
    for (uint64_t t = 0; t < seq; ++t) {
        if (save_ckpts && (t & 15u) == 0u) {
            float* ck = s_ckpts + (bhe * n_ck + (t >> 4)) * dd;
            for (uint64_t i = tid; i < dd; i += blockDim.x) ck[i] = s_mat[i];
        }
        uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
        uint64_t gb = ((b * seq + t) * heads + h) * eb + e;
        float g_t = la_bounded_decay(log_g[gb]);
        float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb];
        float rwv = r_weights[gb];
        int zero_k = (shift_key && t == 0u);
        const float* kt = (shift_key && t > 0u) ? (k + ((b * seq + (t - 1u)) * heads + h) * d) : (k + qkv_base);
        const float* qt = q + qkv_base;
        for (uint64_t r = tid; r < d; r += blockDim.x) {
            float* row = s_mat + r * d;
            float kv_mem = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                float sd = g_t * row[c];
                row[c] = sd;
                if (!zero_k) kv_mem += sd * kt[c];
            }
            float delta = eff_beta * (v[qkv_base + r] - kv_mem);
            float o_val = 0.0f;
            for (uint64_t c = 0; c < d; ++c) {
                float sn = row[c] + (zero_k ? 0.0f : (delta * kt[c]));
                row[c] = sn;
                o_val += sn * qt[c];
            }
            if (rwv != 0.0f) atomicAdd(&out[qkv_base + r], rwv * o_val);
        }
        __syncthreads();
    }
}

__global__ void d_sp_gdn_seq_bwd_gen_f32(
    const float* q, const float* k, const float* v,
    const float* log_g, const float* beta, const float* r_weights, const float* s_ckpts,
    const float* dout, const float* dfinal,
    float* dq, float* dk, float* dv, float* dlog_g, float* dbeta, float* drw, float* dinit,
    float* s_chunk_scratch,
    uint64_t batch, uint64_t seq, uint64_t heads, uint64_t eb, uint64_t d,
    int32_t has_dout, int32_t has_dfinal, int32_t has_dinit, int32_t shift_key
) {
    uint64_t bhe = (uint64_t)blockIdx.x;
    if (bhe >= batch * heads * eb || d == 0u || seq == 0u) return;
    uint64_t e = bhe % eb;
    uint64_t bh = bhe / eb;
    uint64_t b = bh / heads;
    uint64_t h = bh % heads;
    uint64_t tid = (uint64_t)threadIdx.x;
    uint64_t dd = d * d;
    uint64_t n_ck = (seq + 15u) / 16u;
    __shared__ float s_db[128], s_dlg[128], s_drw[128];
    __shared__ float s_delta[512], s_dkv[512];

    float* my_base = s_chunk_scratch + bhe * 18u * dd;
    float* s_cur = my_base + 16u * dd;
    float* s_ds = my_base + 17u * dd;
    for (uint64_t i = tid; i < dd; i += blockDim.x) s_ds[i] = has_dfinal ? dfinal[bhe * dd + i] : 0.0f;
    __syncthreads();

    for (int64_t cid = (int64_t)n_ck - 1; cid >= 0; --cid) {
        uint64_t t0 = (uint64_t)cid * 16u;
        uint64_t t1 = (t0 + 16u < seq) ? (t0 + 16u) : seq;
        uint64_t clen = t1 - t0;
        for (uint64_t i = tid; i < dd; i += blockDim.x) s_cur[i] = s_ckpts[(bhe * n_ck + (uint64_t)cid) * dd + i];
        __syncthreads();
        for (uint64_t tc = 0; tc < clen; ++tc) {
            uint64_t t = t0 + tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb = ((b * seq + t) * heads + h) * eb + e;
            float* sp = my_base + tc * dd;
            for (uint64_t i = tid; i < dd; i += blockDim.x) sp[i] = s_cur[i];
            __syncthreads();
            float g_t = la_bounded_decay(log_g[gb]);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb];
            const float* kt = (shift_key && t > 0u) ? (k + ((b * seq + (t - 1u)) * heads + h) * d) : (k + qkv_base);
            int zero_k = (shift_key && t == 0u);
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float* row = s_cur + r * d;
                float kv_mem = 0.0f;
                for (uint64_t c = 0; c < d; ++c) {
                    float sd = g_t * row[c]; row[c] = sd;
                    if (!zero_k) kv_mem += sd * kt[c];
                }
                float delta = eff_beta * (v[qkv_base + r] - kv_mem);
                for (uint64_t c = 0; c < d; ++c) row[c] += zero_k ? 0.0f : (delta * kt[c]);
            }
            __syncthreads();
        }
        for (int64_t tc = (int64_t)clen - 1; tc >= 0; --tc) {
            uint64_t t = t0 + (uint64_t)tc;
            uint64_t qkv_base = ((b * seq + t) * heads + h) * d;
            uint64_t gb = ((b * seq + t) * heads + h) * eb + e;
            float lg_t = log_g[gb], g_t = la_bounded_decay(lg_t);
            float eff_beta = (shift_key && t == 0u) ? 0.0f : beta[gb];
            float rwv = has_dout ? r_weights[gb] : 0.0f;
            const float* sp = my_base + (uint64_t)tc * dd;
            const float* qt = q + qkv_base;
            const float* kt = (shift_key && t > 0u) ? (k + ((b * seq + (t - 1u)) * heads + h) * d) : (k + qkv_base);
            const float* vt = v + qkv_base;
            int zero_k = (shift_key && t == 0u);
            float drw_a = 0.0f, db_a = 0.0f, dlg_a = 0.0f;
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                if (has_dout) {
                    float oe = 0.0f;
                    for (uint64_t c = 0; c < d; ++c) oe += s_cur[r * d + c] * qt[c];
                    drw_a += dout[qkv_base + r] * oe;
                }
                float dor = has_dout ? (rwv * dout[qkv_base + r]) : 0.0f;
                for (uint64_t c = 0; c < d; ++c) s_ds[r * d + c] += dor * qt[c];
            }
            s_drw[tid] = drw_a; __syncthreads();
            if (tid == 0u) { float s = 0.0f; for (uint32_t j = 0; j < blockDim.x; ++j) s += s_drw[j]; drw[gb] = has_dout ? s : 0.0f; }
            __syncthreads();
            for (uint64_t c = tid; c < d; c += blockDim.x) {
                if (rwv != 0.0f) {
                    float dqv = 0.0f;
                    for (uint64_t r = 0; r < d; ++r) dqv += s_cur[r * d + c] * (has_dout ? (rwv * dout[qkv_base + r]) : 0.0f);
                    atomicAdd(&dq[qkv_base + c], dqv);
                }
            }
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float kv_mem = 0.0f, d_delta = 0.0f;
                if (!zero_k) {
                    for (uint64_t c = 0; c < d; ++c) { kv_mem += (g_t * sp[r * d + c]) * kt[c]; d_delta += s_ds[r * d + c] * kt[c]; }
                }
                float err_v = vt[r] - kv_mem;
                float dvv = eff_beta * d_delta;
                if (dvv != 0.0f) atomicAdd(&dv[qkv_base + r], dvv);
                db_a += d_delta * err_v;
                if (d <= 512u) {
                    s_delta[r] = eff_beta * err_v;
                    s_dkv[r] = -eff_beta * d_delta;
                }
            }
            s_db[tid] = db_a; __syncthreads();
            if (tid == 0u) { float s = 0.0f; for (uint32_t j = 0; j < blockDim.x; ++j) s += s_db[j]; dbeta[gb] = (shift_key && t == 0u) ? 0.0f : s; }
            for (uint64_t c = tid; c < d; c += blockDim.x) {
                float dxv = 0.0f;
                if (!zero_k) {
                    if (d <= 512u) {
                        for (uint64_t r = 0; r < d; ++r) {
                            dxv += s_ds[r * d + c] * s_delta[r] + (g_t * sp[r * d + c]) * s_dkv[r];
                        }
                    } else {
                        for (uint64_t r = 0; r < d; ++r) {
                            float kv_mem = 0.0f, d_delta = 0.0f;
                            for (uint64_t j = 0; j < d; ++j) { kv_mem += (g_t * sp[r * d + j]) * kt[j]; d_delta += s_ds[r * d + j] * kt[j]; }
                            dxv += s_ds[r * d + c] * (eff_beta * (vt[r] - kv_mem)) + (g_t * sp[r * d + c]) * (-eff_beta * d_delta);
                        }
                    }
                }
                if (dxv != 0.0f) {
                    if (shift_key) { if (t > 0u) atomicAdd(&dk[((b * seq + (t - 1u)) * heads + h) * d + c], dxv); }
                    else atomicAdd(&dk[qkv_base + c], dxv);
                }
            }
            __syncthreads();
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float dkv_r = 0.0f;
                if (d <= 512u) {
                    dkv_r = s_dkv[r];
                } else {
                    float d_delta = 0.0f;
                    if (!zero_k) { for (uint64_t c = 0; c < d; ++c) d_delta += s_ds[r * d + c] * kt[c]; }
                    dkv_r = -eff_beta * d_delta;
                }
                for (uint64_t c = 0; c < d; ++c) {
                    float dsd = s_ds[r * d + c] + dkv_r * (zero_k ? 0.0f : kt[c]);
                    float spv = sp[r * d + c];
                    dlg_a += dsd * spv;
                    s_ds[r * d + c] = g_t * dsd;
                    s_cur[r * d + c] = spv;
                }
            }
            s_dlg[tid] = dlg_a; __syncthreads();
            if (tid == 0u) { float s = 0.0f; for (uint32_t j = 0; j < blockDim.x; ++j) s += s_dlg[j]; dlog_g[gb] = (g_t > 0.0f && lg_t <= 0.0f) ? (g_t * s) : 0.0f; }
            __syncthreads();
        }
    }
    if (has_dinit) { for (uint64_t i = tid; i < dd; i += blockDim.x) dinit[bhe * dd + i] = s_ds[i]; }
}
