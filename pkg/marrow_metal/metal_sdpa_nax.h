/*
 * Register-resident Apple10 (Metal 4) NAX 16x16 SDPA forward kernels.
 * Zero threadgroup memory and zero barriers inside the KV loop.
 */
#ifndef MARROW_METAL_SDPA_NAX_H
#define MARROW_METAL_SDPA_NAX_H

static int g_mdev_nax_sdpa_tried = 0;
static id<MTLLibrary> g_mdev_nax_sdpa_lib = nil;
static MarrowBinArchive g_mm_sdpa_nax_archive = {0};
static id<MTLComputePipelineState> g_nax_sdpa_hd32_f16 = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd64_f16 = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd96_f16 = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd128_f16 = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd64_f32 = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd128_f32 = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd64_bf16 = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd128_bf16 = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd64_f16_a = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd128_f16_a = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd64_f32_a = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd128_f32_a = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd64_bf16_a = nil;
static id<MTLComputePipelineState> g_nax_sdpa_hd128_bf16_a = nil;

static NSString *const kMarrowSdpaNaxMsl = @R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct NaxSdpaP {
    ulong batch, heads, kvh, sq, sk, hd;
    int causal, has_mask, write_lse, dt;
    float scale;
    int mask_dt;
    ulong sb, sh, si, sj;
};

struct MarrowNaxFrag {
    static constant constexpr short kRows = 16;
    static constant constexpr short kCols = 16;
    static constant constexpr short kElems = 8;
    static constant constexpr short kElemRows = 2;
    static constant constexpr short kElemCols = 4;
    static constant constexpr short kRowJump = 8;

    static inline short2 coord() {
        const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
        const short qid = lane >> 2;
        const short fm = (qid & 4) | ((lane >> 1) & 3);
        const short fn = ((qid & 2) | (lane & 1)) * 4;
        return short2(fn, fm);
    }

    template <typename T>
    static inline void load(thread vec<T, 8>& dst, device const T* src, int ld) {
        const short2 sc = coord();
        src += sc.y * ld + sc.x;
        const vec<T, 4> v0 = *reinterpret_cast<device const vec<T, 4>*>(src);
        const vec<T, 4> v1 = *reinterpret_cast<device const vec<T, 4>*>(src + 8 * ld);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            dst[j] = v0[j];
            dst[4 + j] = v1[j];
        }
    }

    template <typename T>
    static inline void load_rows(thread vec<T, 8>& dst, device const T* src, int ld, int n_rows) {
        const short2 sc = coord();
        src += sc.y * ld + sc.x;
        const int lim = n_rows - sc.y;
        const vec<T, 4> v0 = (0 < lim) ? *reinterpret_cast<device const vec<T, 4>*>(src) : vec<T, 4>(T(0));
        const vec<T, 4> v1 = (8 < lim) ? *reinterpret_cast<device const vec<T, 4>*>(src + 8 * ld) : vec<T, 4>(T(0));
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            dst[j] = v0[j];
            dst[4 + j] = v1[j];
        }
    }

    template <typename T>
    static inline void store(const thread vec<float, 8>& src, device T* dst, int ld) {
        const short2 sc = coord();
        dst += sc.y * ld + sc.x;
        vec<T, 4> v0, v1;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            v0[j] = static_cast<T>(src[j]);
            v1[j] = static_cast<T>(src[4 + j]);
        }
        *reinterpret_cast<device vec<T, 4>*>(dst) = v0;
        *reinterpret_cast<device vec<T, 4>*>(dst + 8 * ld) = v1;
    }

    template <typename T>
    static inline void store_rows(const thread vec<float, 8>& src, device T* dst, int ld, int n_rows) {
        const short2 sc = coord();
        dst += sc.y * ld + sc.x;
        const int lim = n_rows - sc.y;
        if (0 < lim) {
            vec<T, 4> v0;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) v0[j] = static_cast<T>(src[j]);
            *reinterpret_cast<device vec<T, 4>*>(dst) = v0;
        }
        if (8 < lim) {
            vec<T, 4> v1;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) v1[j] = static_cast<T>(src[4 + j]);
            *reinterpret_cast<device vec<T, 4>*>(dst + 8 * ld) = v1;
        }
    }

    static inline void row_max_acc(const thread vec<float, 8>& x, thread float* out) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float m = max(max(x[i * 4 + 0], x[i * 4 + 1]), max(x[i * 4 + 2], x[i * 4 + 3]));
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            out[i] = max(out[i], m);
        }
    }

    static inline void row_sum_acc(const thread vec<float, 8>& x, thread float* out) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            float s = (x[i * 4 + 0] + x[i * 4 + 1]) + (x[i * 4 + 2] + x[i * 4 + 3]);
            s += simd_shuffle_xor(s, ushort(1));
            s += simd_shuffle_xor(s, ushort(8));
            out[i] += s;
        }
    }

    template <typename AT, typename BT, bool TA, bool TB>
    static inline void mma_16x32x16(
        thread vec<float, 8>& c0,
        thread vec<float, 8>& c1,
        const thread vec<AT, 8>& a,
        const thread vec<BT, 8>& b0,
        const thread vec<BT, 8>& b1
    ) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, TA, TB, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
        auto cta = op.template get_left_input_cooperative_tensor<AT, BT, float>();
        auto ctb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
        auto ctc = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(cta)>,
            metal::remove_addrspace_t<decltype(ctb)>,
            float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            cta[i] = a[i];
            ctb[i] = b0[i];
            ctb[8 + i] = b1[i];
            ctc[i] = c0[i];
            ctc[8 + i] = c1[i];
        }
        op.run(cta, ctb, ctc);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            c0[i] = ctc[i];
            c1[i] = ctc[8 + i];
        }
    }
};

template <typename T, int HD, int BQ = 64, int BK = 32, bool HOIST_Q = false, bool ALIGNED = false, bool PRE_Q = false, bool V_BAR = true>
inline void md_nax_sdpa_fwd_impl(
    device const T* Q,
    device const T* K,
    device const T* V,
    device T* O,
    device float* lse,
    constant NaxSdpaP& p,
    uint2 bid,
    uint sg
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    constexpr float NEG_INF = -3.4028235e38f;
    constexpr int TD = HD / 16;
    constexpr int TK = BK / 16;

    const ulong bh = ulong(bid.y);
    if (bh >= p.batch * p.heads) return;
    const ulong q_start = ulong(bid.x) * BQ;
    if (q_start >= p.sq) return;

    const ulong b = bh / p.heads;
    const ulong h = bh % p.heads;
    const ulong kvh = h / (p.heads / p.kvh);
    const ulong q_hb = bh * p.sq * HD;
    const ulong kv_hb = (b * p.kvh + kvh) * p.sk * HD;

    const int tm = int(sg) * 16;
    const int q_base_row = int(q_start) + tm;
    if (!ALIGNED && q_base_row >= int(p.sq)) return;

    const int lim_rows_q = int(p.sq) - q_base_row;
    const bool partial_q = !ALIGNED && (lim_rows_q < 16);

    device const T* q_ptr = Q + q_hb + ulong(q_base_row) * HD;
    device const T* k_ptr = K + kv_hb;
    device const T* v_ptr = V + kv_hb;
    device T* o_ptr = O + q_hb + ulong(q_base_row) * HD;

    const short2 sc = MarrowNaxFrag::coord();
    const metal::uniform<float> scale2 = make_uniform(p.scale) * make_uniform(LOG2E);

    const int nk = (int(p.sk) + BK - 1) / BK;
    const int kb_lim = p.causal ? min(nk, (q_base_row + 16 + BK - 1) / BK) : nk;
    const int kb_full_end = p.causal ? min(nk, q_base_row / BK) : nk;

    vec<T, 8> q_reg[HOIST_Q ? TD : 1];
    if constexpr (HOIST_Q) {
        #pragma clang loop unroll(full)
        for (int id = 0; id < TD; ++id) {
            if constexpr (ALIGNED) {
                MarrowNaxFrag::load(q_reg[id], q_ptr + id * 16, HD);
            } else if (partial_q) {
                MarrowNaxFrag::load_rows(q_reg[id], q_ptr + id * 16, HD, lim_rows_q);
            } else {
                MarrowNaxFrag::load(q_reg[id], q_ptr + id * 16, HD);
            }
            if constexpr (PRE_Q) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; ++i) q_reg[id][i] = static_cast<T>(float(q_reg[id][i]) * float(scale2));
            }
        }
    }

    vec<float, 8> o_acc[TD];
    #pragma clang loop unroll(full)
    for (int id = 0; id < TD; ++id) o_acc[id] = vec<float, 8>(0.0f);

    float max_score[2] = { NEG_INF, NEG_INF };
    float sum_score[2] = { 0.0f, 0.0f };

    auto step_kb = [&](int kb, bool do_causal, bool skip_hi) {
        const int k_base = kb * BK;
        const int lim_rows_k = int(p.sk) - k_base;
        const bool partial_k = !ALIGNED && (lim_rows_k < BK);

        vec<float, 8> s0(0.0f);
        vec<float, 8> s1(0.0f);

        #pragma clang loop unroll_count(4)
        for (int id = 0; id < TD; ++id) {
            vec<T, 8> qf_loc;
            if constexpr (!HOIST_Q) {
                if constexpr (ALIGNED) {
                    MarrowNaxFrag::load(qf_loc, q_ptr + id * 16, HD);
                } else if (partial_q) {
                    MarrowNaxFrag::load_rows(qf_loc, q_ptr + id * 16, HD, lim_rows_q);
                } else {
                    MarrowNaxFrag::load(qf_loc, q_ptr + id * 16, HD);
                }
            }
            const thread vec<T, 8>& qf = HOIST_Q ? q_reg[id] : qf_loc;
            vec<T, 8> k0, k1;
            if constexpr (ALIGNED) {
                MarrowNaxFrag::load(k0, k_ptr + id * 16, HD);
                MarrowNaxFrag::load(k1, k_ptr + 16 * HD + id * 16, HD);
            } else if (partial_k) {
                MarrowNaxFrag::load_rows(k0, k_ptr + id * 16, HD, lim_rows_k);
                MarrowNaxFrag::load_rows(k1, k_ptr + 16 * HD + id * 16, HD, lim_rows_k - 16);
            } else {
                MarrowNaxFrag::load(k0, k_ptr + id * 16, HD);
                MarrowNaxFrag::load(k1, k_ptr + 16 * HD + id * 16, HD);
            }
            MarrowNaxFrag::mma_16x32x16<T, T, false, true>(s0, s1, qf, k0, k1);
        }

        if constexpr (!PRE_Q) {
            s0 *= float(scale2);
            if constexpr (BK > 16) s1 *= float(scale2);
        }

        if constexpr (!ALIGNED) {
            if (partial_k) {
                #pragma clang loop unroll(full)
                for (short ii = 0; ii < 2; ++ii) {
                    #pragma clang loop unroll(full)
                    for (short jj = 0; jj < 4; ++jj) {
                        const short loc = ii * 4 + jj;
                        if (int(sc.x) + jj >= lim_rows_k) s0[loc] = NEG_INF;
                        if constexpr (BK > 16) {
                            if (16 + int(sc.x) + jj >= lim_rows_k) s1[loc] = NEG_INF;
                        }
                    }
                }
            }
        }
        if (do_causal) {
            #pragma clang loop unroll(full)
            for (short ii = 0; ii < 2; ++ii) {
                const int r = q_base_row + ii * 8 + sc.y;
                #pragma clang loop unroll(full)
                for (short jj = 0; jj < 4; ++jj) {
                    const short loc = ii * 4 + jj;
                    if (k_base + sc.x + jj > r) s0[loc] = NEG_INF;
                    if constexpr (BK > 16) {
                        if (!skip_hi && (k_base + 16 + sc.x + jj > r)) s1[loc] = NEG_INF;
                    }
                }
            }
        }

        float new_max[2] = { max_score[0], max_score[1] };
        MarrowNaxFrag::row_max_acc(s0, new_max);
        if constexpr (BK > 16) {
            if (!skip_hi) MarrowNaxFrag::row_max_acc(s1, new_max);
        }

        float factor[2];
        #pragma clang loop unroll(full)
        for (short ii = 0; ii < 2; ++ii) {
            const float nm = new_max[ii];
            const float nm_safe = (nm > -3.0e38f) ? nm : 0.0f;
            factor[ii] = (nm > -3.0e38f && max_score[ii] > -3.0e38f) ? fast::exp2(max_score[ii] - nm) : 0.0f;
            max_score[ii] = nm;
            sum_score[ii] *= factor[ii];
            #pragma clang loop unroll(full)
            for (short jj = 0; jj < 4; ++jj) {
                const short loc = ii * 4 + jj;
                s0[loc] = fast::exp2(s0[loc] - nm_safe);
                if constexpr (BK > 16) {
                    s1[loc] = skip_hi ? 0.0f : fast::exp2(s1[loc] - nm_safe);
                }
            }
        }

        MarrowNaxFrag::row_sum_acc(s0, sum_score);
        if constexpr (BK > 16) {
            if (!skip_hi) MarrowNaxFrag::row_sum_acc(s1, sum_score);
        }

        #pragma clang loop unroll(full)
        for (int id = 0; id < TD; ++id) {
            #pragma clang loop unroll(full)
            for (short ii = 0; ii < 2; ++ii) {
                const float fc = factor[ii];
                #pragma clang loop unroll(full)
                for (short jj = 0; jj < 4; ++jj) {
                    o_acc[id][ii * 4 + jj] *= fc;
                }
            }
        }

        simdgroup_barrier(mem_flags::mem_none);

        if constexpr (is_same_v<T, float>) {
            #pragma clang loop unroll(full)
            for (int id = 0; id < TD; id += 2) {
                if constexpr (V_BAR && HD == 128) {
                    if (id == 4) {
                        threadgroup_barrier(mem_flags::mem_none);
                    }
                }
                #pragma clang loop unroll(full)
                for (int ik = 0; ik < TK; ++ik) {
                    if (skip_hi && ik == TK - 1) continue;
                    vec<float, 8> v0, v1;
                    device const float* vp = v_ptr + ik * 16 * HD + id * 16;
                    if constexpr (ALIGNED) {
                        MarrowNaxFrag::load(v0, vp, HD);
                        MarrowNaxFrag::load(v1, vp + 16, HD);
                    } else if (partial_k) {
                        const int vlim = lim_rows_k - ik * 16;
                        MarrowNaxFrag::load_rows(v0, vp, HD, vlim);
                        MarrowNaxFrag::load_rows(v1, vp + 16, HD, vlim);
                    } else {
                        MarrowNaxFrag::load(v0, vp, HD);
                        MarrowNaxFrag::load(v1, vp + 16, HD);
                    }
                    const thread vec<float, 8>& pf = (ik == 0) ? s0 : s1;
                    MarrowNaxFrag::mma_16x32x16<float, float, false, false>(o_acc[id], o_acc[id + 1], pf, v0, v1);
                }
            }
        } else {
            vec<T, 8> p0, p1;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) {
                p0[i] = static_cast<T>(s0[i]);
                if constexpr (BK > 16) p1[i] = static_cast<T>(s1[i]);
            }
            #pragma clang loop unroll(full)
            for (int id = 0; id < TD; id += 2) {
                if constexpr (V_BAR && HD == 128) {
                    if (id == 4) {
                        threadgroup_barrier(mem_flags::mem_none);
                    }
                }
                #pragma clang loop unroll(full)
                for (int ik = 0; ik < TK; ++ik) {
                    if (skip_hi && ik == TK - 1) continue;
                    vec<T, 8> v0, v1;
                    device const T* vp = v_ptr + ik * 16 * HD + id * 16;
                    if constexpr (ALIGNED) {
                        MarrowNaxFrag::load(v0, vp, HD);
                        MarrowNaxFrag::load(v1, vp + 16, HD);
                    } else if (partial_k) {
                        const int vlim = lim_rows_k - ik * 16;
                        MarrowNaxFrag::load_rows(v0, vp, HD, vlim);
                        MarrowNaxFrag::load_rows(v1, vp + 16, HD, vlim);
                    } else {
                        MarrowNaxFrag::load(v0, vp, HD);
                        MarrowNaxFrag::load(v1, vp + 16, HD);
                    }
                    const thread vec<T, 8>& pf = (ik == 0) ? p0 : p1;
                    MarrowNaxFrag::mma_16x32x16<T, T, false, false>(o_acc[id], o_acc[id + 1], pf, v0, v1);
                }
            }
        }

        k_ptr += BK * HD;
        v_ptr += BK * HD;
    };

    if constexpr (ALIGNED) {
        if (p.causal != 0) {
            for (int kb = 0; kb < kb_full_end; ++kb) step_kb(kb, false, false);
            for (int kb = kb_full_end; kb < kb_lim; ++kb) {
                const bool skip_hi = (BK == 32) && ((q_base_row & 31) == 0);
                step_kb(kb, true, skip_hi);
            }
        } else {
            for (int kb = 0; kb < nk; ++kb) step_kb(kb, false, false);
        }
    } else {
        for (int kb = 0; kb < kb_lim; ++kb) {
            step_kb(kb, (p.causal != 0 && kb >= kb_full_end), false);
        }
    }

    if constexpr (!ALIGNED) {
        threadgroup_barrier(mem_flags::mem_none);
    }

    float inv[2];
    #pragma clang loop unroll(full)
    for (short ii = 0; ii < 2; ++ii) {
        inv[ii] = (sum_score[ii] > 0.0f) ? (1.0f / sum_score[ii]) : 0.0f;
    }
    #pragma clang loop unroll(full)
    for (int id = 0; id < TD; ++id) {
        #pragma clang loop unroll(full)
        for (short ii = 0; ii < 2; ++ii) {
            const float iv = inv[ii];
            #pragma clang loop unroll(full)
            for (short jj = 0; jj < 4; ++jj) {
                o_acc[id][ii * 4 + jj] *= iv;
            }
        }
    }

    if (p.write_lse != 0 && sc.x == 0) {
        device float* lrow = lse + bh * p.sq;
        #pragma clang loop unroll(full)
        for (short ii = 0; ii < 2; ++ii) {
            const int r = q_base_row + ii * 8 + sc.y;
            if (ALIGNED || r < int(p.sq)) {
                lrow[r] = (sum_score[ii] > 0.0f) ? (max_score[ii] * LN2 + metal::log(sum_score[ii])) : NEG_INF;
            }
        }
    }

    if constexpr (ALIGNED) {
        #pragma clang loop unroll(full)
        for (int id = 0; id < TD; ++id) {
            MarrowNaxFrag::store(o_acc[id], o_ptr + id * 16, HD);
        }
    } else if (partial_q) {
        #pragma clang loop unroll(full)
        for (int id = 0; id < TD; ++id) {
            MarrowNaxFrag::store_rows(o_acc[id], o_ptr + id * 16, HD, lim_rows_q);
        }
    } else {
        #pragma clang loop unroll(full)
        for (int id = 0; id < TD; ++id) {
            MarrowNaxFrag::store(o_acc[id], o_ptr + id * 16, HD);
        }
    }
}

#define DEFINE_NAX_SDPA_FWD(NAME, T, HD, BQ, BK, HOIST_Q, ALIGNED, PRE_Q, V_BAR) \
[[kernel, max_total_threads_per_threadgroup((BQ / 16) * 32)]] void NAME( \
    device const T* Q [[buffer(0)]], \
    device const T* K [[buffer(1)]], \
    device const T* V [[buffer(2)]], \
    device T* O [[buffer(3)]], \
    device float* lse [[buffer(4)]], \
    constant NaxSdpaP& p [[buffer(5)]], \
    uint2 bid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]] \
) { \
    md_nax_sdpa_fwd_impl<T, HD, BQ, BK, HOIST_Q, ALIGNED, PRE_Q, V_BAR>(Q, K, V, O, lse, p, bid, sg); \
}

DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd32_f16, half, 32, 64, 32, true, false, false, false)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd64_f16, half, 64, 64, 32, true, false, false, false)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd96_f16, half, 96, 64, 32, true, false, false, false)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd128_f16, half, 128, 64, 32, true, false, false, true)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd64_f32, float, 64, 64, 32, true, false, false, false)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd128_f32, float, 128, 64, 32, false, false, false, true)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd64_bf16, bfloat, 64, 64, 32, true, false, false, false)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd128_bf16, bfloat, 128, 64, 32, true, false, false, true)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd64_f16_a, half, 64, 32, 32, false, true, false, false)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd128_f16_a, half, 128, 32, 32, false, true, false, false)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd64_f32_a, float, 64, 32, 32, true, true, true, false)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd128_f32_a, float, 128, 32, 32, false, true, false, true)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd64_bf16_a, bfloat, 64, 32, 32, false, true, false, false)
DEFINE_NAX_SDPA_FWD(md_nax_sdpa_fwd_hd128_bf16_a, bfloat, 128, 32, 32, false, true, false, false)
)MSL";

static void mdev_ensure_nax_sdpa(void) {
    if (g_mdev_nax_sdpa_tried) return;
    g_mdev_nax_sdpa_tried = 1;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        const char *force_m3 = getenv("MARROW_METAL_FORCE_M3");
        const char *mpp_env = getenv("MARROW_METAL_MPP");
        int allow = !(force_m3 && force_m3[0] == '1') && !(mpp_env && strcmp(mpp_env, "0") == 0);
        if (allow && g_device && [g_device supportsFamily:MTLGPUFamilyApple10]) {
            NSError *err = nil;
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion4_0;
            g_mdev_nax_sdpa_lib = [g_device newLibraryWithSource:kMarrowSdpaNaxMsl options:opts error:&err];
            if (g_mdev_nax_sdpa_lib) {
                mm_archive_open(&g_mm_sdpa_nax_archive, @"sdpa_nax", kMarrowSdpaNaxMsl, @"msl4");
            } else if (err) {
                fprintf(stderr, "marrow_metal: NAX SDPA compile error: %s\n", [[err localizedDescription] UTF8String]);
            }
        }
    }
#endif
}

static inline id<MTLComputePipelineState> mdev_nax_lazy(__strong id<MTLComputePipelineState> *slot, NSString *name) {
    if (!g_mdev_nax_sdpa_lib) return nil;
    if (!*slot) {
        *slot = mm_archive_pso(g_mdev_nax_sdpa_lib, &g_mm_sdpa_nax_archive, name);
        mm_archive_flush_one(&g_mm_sdpa_nax_archive);
    }
    return *slot;
}

static id<MTLComputePipelineState> mdev_pick_nax_sdpa_fwd(int32_t dt, uint64_t hd, uint64_t sq, uint64_t sk, uint64_t *out_bq) {
    mdev_ensure_nax_sdpa();
    if (!g_mdev_nax_sdpa_lib) return nil;
    int aligned = ((sq & 31u) == 0u && (sk & 31u) == 0u);
    if (out_bq) *out_bq = 64u;
    if (dt == 1) {
        if (hd == 32u) return mdev_nax_lazy(&g_nax_sdpa_hd32_f16, @"md_nax_sdpa_fwd_hd32_f16");
        if (hd == 64u) {
            if (aligned) { if (out_bq) *out_bq = 32u; return mdev_nax_lazy(&g_nax_sdpa_hd64_f16_a, @"md_nax_sdpa_fwd_hd64_f16_a"); }
            return mdev_nax_lazy(&g_nax_sdpa_hd64_f16, @"md_nax_sdpa_fwd_hd64_f16");
        }
        if (hd == 96u) return mdev_nax_lazy(&g_nax_sdpa_hd96_f16, @"md_nax_sdpa_fwd_hd96_f16");
        if (hd == 128u) {
            if (aligned) { if (out_bq) *out_bq = 32u; return mdev_nax_lazy(&g_nax_sdpa_hd128_f16_a, @"md_nax_sdpa_fwd_hd128_f16_a"); }
            return mdev_nax_lazy(&g_nax_sdpa_hd128_f16, @"md_nax_sdpa_fwd_hd128_f16");
        }
    } else if (dt == 0) {
        if (hd == 64u) {
            if (aligned) { if (out_bq) *out_bq = 32u; return mdev_nax_lazy(&g_nax_sdpa_hd64_f32_a, @"md_nax_sdpa_fwd_hd64_f32_a"); }
            return mdev_nax_lazy(&g_nax_sdpa_hd64_f32, @"md_nax_sdpa_fwd_hd64_f32");
        }
        if (hd == 128u) {
            if (aligned) { if (out_bq) *out_bq = 32u; return mdev_nax_lazy(&g_nax_sdpa_hd128_f32_a, @"md_nax_sdpa_fwd_hd128_f32_a"); }
            return mdev_nax_lazy(&g_nax_sdpa_hd128_f32, @"md_nax_sdpa_fwd_hd128_f32");
        }
    } else if (dt == 2) {
        if (hd == 64u) {
            if (aligned) { if (out_bq) *out_bq = 32u; return mdev_nax_lazy(&g_nax_sdpa_hd64_bf16_a, @"md_nax_sdpa_fwd_hd64_bf16_a"); }
            return mdev_nax_lazy(&g_nax_sdpa_hd64_bf16, @"md_nax_sdpa_fwd_hd64_bf16");
        }
        if (hd == 128u) {
            if (aligned) { if (out_bq) *out_bq = 32u; return mdev_nax_lazy(&g_nax_sdpa_hd128_bf16_a, @"md_nax_sdpa_fwd_hd128_bf16_a"); }
            return mdev_nax_lazy(&g_nax_sdpa_hd128_bf16, @"md_nax_sdpa_fwd_hd128_bf16");
        }
    }
    return nil;
}

#endif
