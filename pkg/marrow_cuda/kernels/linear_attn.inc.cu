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
            }
            s_db[tid] = db_acc;
            __syncthreads();
            if (tid == 0u) {
                float sum = 0.0f;
                for (uint32_t j = 0; j < blockDim.x; ++j) sum += s_db[j];
                dbeta[gb_idx] = (shift_key && t == 0u) ? 0.0f : sum;
            }

            // Compute dx_t in parallel over column c (recomputing per-row delta & d_kv_mem on the fly from sp/s_ds).
            for (uint64_t c = tid; c < d; c += blockDim.x) {
                float dx_val = 0.0f;
                if (!zero_k) {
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
                if (shift_key) {
                    if (t > 0u) dk[((b * seq + (t - 1u)) * heads + h) * d + c] = dx_val;
                } else {
                    dk[qkv_base + c] = dx_val;
                }
            }
            __syncthreads();

            float dlg_acc = 0.0f;
            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float d_delta = 0.0f;
                const float* spr = sp + r * d;
                float* dsr = s_ds + r * d;
                if (!zero_k) {
                    for (uint64_t c = 0; c < d; ++c) d_delta += dsr[c] * kt[c];
                }
                float dkv_r = -eff_beta * d_delta;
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
                if (shift_key) {
                    if (t > 0u) dk[((b * seq + (t - 1u)) * heads + h) * d + c] = dx_val;
                } else {
                    dk[qkv_base + c] = dx_val;
                }
            }
            __syncthreads();

            for (uint64_t r = tid; r < d; r += blockDim.x) {
                float d_delta = 0.0f;
                const float* spr = sp + r * d;
                float* dsr = s_ds + r * d;
                float* dmr = s_dm + r * d;
                if (!zero_k) {
                    for (uint64_t c = 0; c < d; ++c) d_delta += dmr[c] * kt[c];
                }
                float dkv_r = -eff_beta * d_delta;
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
