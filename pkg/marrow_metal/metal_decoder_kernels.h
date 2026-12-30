// Embed the shader in the Blood executable. No metallib or checkout is required at runtime.
// Keep includes on their own lines. Macro stringification leaves a single MSL translation unit.
#define MD_SHADER(...) #__VA_ARGS__
static NSString *const md_source = @"#include <metal_stdlib>\n"
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "#if MD_MIXED\nusing Scalar = half; using Vec = half4; constexpr constant bool kRelaxed = true;\n"
    "#else\nusing Scalar = float; using Vec = float4; constexpr constant bool kRelaxed = false;\n#endif\n"
    MD_SHADER(
using namespace metal;
using namespace mpp::tensor_ops;

// Row-major batches. args.w shares K and V across query heads without copies.
template <bool TA, bool TB, int TM, int TN, int SG, typename D, bool Direct = false, bool Relaxed = false>
inline void product(device Scalar *a, device Scalar *b, device D *c, uint4 args, uint3 idx) {
    int m = args.x, n = args.y, k = args.z;
    int batch = idx.z;
    a += batch * m * k;
    b += (batch / int(args.w)) * k * n;
    c += batch * m * n;
    int y = idx.y * TM, x = idx.x * TN;
    using H = tensor<device Scalar, dextents<int, 2>, tensor_inline>;
    H aa(a, dextents<int, 2>(TA ? m : k, TA ? k : m));
    H bb(b, dextents<int, 2>(TB ? k : n, TB ? n : k));
    tensor<device D, dextents<int, 2>, tensor_inline> cc(c, dextents<int, 2>(n, m));
    auto left = aa.slice(TA ? y : 0, TA ? 0 : y);
    auto right = bb.slice(TB ? 0 : x, TB ? x : 0);
    auto dst = cc.slice(x, y);
    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), TA, TB, Relaxed);
    matmul2d<desc, execution_simdgroups<SG>> mm;
    if constexpr (Direct) {
        mm.run(left, right, dst);
        return;
    }
    auto vals = mm.template get_destination_cooperative_tensor<decltype(left), decltype(right), D>();
    for (ushort j = 0; j < vals.get_capacity(); ++j)
        if (vals.is_valid_element(j)) vals[j] = D(0);
    mm.run(left, right, vals);
    vals.store(dst);
}
kernel void proj(device Scalar *a [[buffer(0)]], device Scalar *b [[buffer(1)]], device Scalar *c [[buffer(2)]],
                 constant uint4 &args [[buffer(3)]], uint3 idx [[threadgroup_position_in_grid]]) {
    product<false, true, 32, 64, 4, Scalar>(a, b, c, args, idx);
}
kernel void dx(device Scalar *a [[buffer(0)]], device Scalar *b [[buffer(1)]], device Scalar *c [[buffer(2)]],
               constant uint4 &args [[buffer(3)]], uint3 idx [[threadgroup_position_in_grid]]) {
    product<false, false, 32, 64, 4, Scalar>(a, b, c, args, idx);
}
kernel void dw(device Scalar *a [[buffer(0)]], device Scalar *b [[buffer(1)]], device float *c [[buffer(2)]],
               constant uint4 &args [[buffer(3)]], uint3 idx [[threadgroup_position_in_grid]]) {
    product<true, false, 32, 64, 4, float>(a, b, c, args, idx);
}
kernel void att(device Scalar *a [[buffer(0)]], device Scalar *b [[buffer(1)]], device float *c [[buffer(2)]],
                constant uint4 &args [[buffer(3)]], uint3 idx [[threadgroup_position_in_grid]]) {
    product<false, true, 32, 32, 2, float>(a, b, c, args, idx);
}
kernel void av(device Scalar *a [[buffer(0)]], device Scalar *b [[buffer(1)]], device Scalar *c [[buffer(2)]],
               constant uint4 &args [[buffer(3)]], uint3 idx [[threadgroup_position_in_grid]]) {
    product<false, false, 32, 32, 2, Scalar>(a, b, c, args, idx);
}
kernel void at(device Scalar *a [[buffer(0)]], device Scalar *b [[buffer(1)]], device Scalar *c [[buffer(2)]],
               constant uint4 &args [[buffer(3)]], uint3 idx [[threadgroup_position_in_grid]]) {
    product<true, false, 32, 32, 2, Scalar>(a, b, c, args, idx);
}

struct Shape {
    uint batch, seq, heads, kv, hd, dim, hidden, vocab;
    float eps, theta, scale, loss_scale;
};
kernel void cast_w(device const float4 *x [[buffer(0)]], device Vec *w [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    w[i] = Vec(x[i]);
}

kernel void embed(device const float4 *w [[buffer(0)]], device const uint *ids [[buffer(1)]],
                  device float4 *x [[buffer(2)]], constant Shape &s [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    uint cols = s.dim / 4;
    uint id = ids[i / cols];
    x[i] = id < s.vocab ? w[id * cols + i % cols] : float4(NAN);
}

kernel void rms(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                device Vec *y [[buffer(2)]], device float *inv [[buffer(3)]], constant Shape &s [[buffer(4)]],
                uint i [[thread_position_in_grid]]) {
    uint row = i / 32, lane = i % 32, cols = s.dim / 4;
    float acc = 0;
    for (uint d = lane; d < cols; d += 32) {
        float4 v = x[row * cols + d];
        acc += dot(v, v);
    }
    float r = rsqrt(simd_sum(acc) / s.dim + s.eps);
    if (lane == 0) inv[row] = r;
    for (uint d = lane; d < cols; d += 32) {
        uint p = row * cols + d;
        y[p] = Vec(x[p] * r * w[d]);
    }
}

kernel void residual(device const float4 *x [[buffer(0)]], device const Vec *y [[buffer(1)]],
                     device float4 *z [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    z[i] = x[i] + float4(y[i]);
}

kernel void swiglu(device const Vec *g [[buffer(0)]], device const Vec *up [[buffer(1)]],
                   device Vec *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float4 v = float4(g[i]);
    out[i] = Vec(v * float4(up[i]) / (1.f + exp(-v)));
}

kernel void swiglu_b(device const Vec *g [[buffer(0)]], device const Vec *up [[buffer(1)]],
                     device const Vec *dy [[buffer(2)]], device Vec *dg [[buffer(3)]],
                     device Vec *du [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    float4 v = float4(g[i]), z = 1.f / (1.f + exp(-v)), dz = float4(dy[i]) * z;
    dg[i] = Vec(dz * float4(up[i]) * (1.f + v * (1.f - z)));
    du[i] = Vec(dz * v);
}

// One incoming branch for final RMS, two for the FFN and three for attention.
// Only the last two cases accumulate into a live residual gradient.
kernel void rms_b(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                  device const float *inv [[buffer(2)]], device const Vec *a [[buffer(3)]],
                  device const Vec *b [[buffer(4)]], device const Vec *c [[buffer(5)]],
                  device float4 *dx [[buffer(6)]], device float4 *tmp [[buffer(7)]],
                  constant uint2 &size [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    uint row = i / 32, lane = i % 32, cols = size.x / 4;
    float acc = 0, r = inv[row];
    for (uint d = lane; d < cols; d += 32) {
        uint p = row * cols + d;
        float4 dy = float4(a[p]);
        if (size.y > 1) dy += float4(b[p]);
        if (size.y > 2) dy += float4(c[p]);
        float4 t = dy * x[p] * r;
        tmp[p] = t;
        acc += dot(t, w[d]);
    }
    float dot_mean = simd_sum(acc) / size.x;
    for (uint d = lane; d < cols; d += 32) {
        uint p = row * cols + d;
        float4 dy = float4(a[p]);
        if (size.y > 1) dy += float4(b[p]);
        if (size.y > 2) dy += float4(c[p]);
        float4 v = r * (dy * w[d] - dot_mean * x[p] * r);
        if (size.y > 1) v += dx[p];
        dx[p] = v;
    }
}

kernel void sum_gamma(device const float *tmp [[buffer(0)]], device float *dw [[buffer(1)]],
                      constant Shape &s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint d = i / 32, lane = i % 32;
    float v = 0;
    for (uint j = lane; j < s.batch * s.seq; j += 32)
        v += tmp[j * s.dim + d];
    float sum = simd_sum(v);
    if (!lane) dw[d] = sum;
}
kernel void angles(device float2 *cs [[buffer(0)]], constant Shape &s [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    uint mid = s.hd / 2;
    float angle = float(i / mid) * pow(s.theta, -float(i % mid) / mid);
    cs[i] = float2(cos(angle), sin(angle));
}

kernel void split_rope(device const Scalar *q [[buffer(0)]], device const Scalar *k [[buffer(1)]],
                       device const Scalar *v [[buffer(2)]], device const float2 *cs [[buffer(3)]],
                       device Scalar *qo [[buffer(4)]], device Scalar *ko [[buffer(5)]],
                       device Scalar *vo [[buffer(6)]], constant Shape &s [[buffer(7)]],
                       uint i [[thread_position_in_grid]]) {
    uint mid = s.hd / 2, d = i % mid, j = i / mid, pos = j % s.seq, h = j / s.seq % s.heads,
         b = j / s.seq / s.heads;
    uint p = ((b * s.seq + pos) * s.heads + h) * s.hd + d, o = j * s.hd + d;
    float2 rot = cs[pos * mid + d];
    float a = q[p], r = q[p + mid];
    qo[o] = Scalar(a * rot.x - r * rot.y);
    qo[o + mid] = Scalar(r * rot.x + a * rot.y);
    if (h >= s.kv) return;
    o = ((b * s.kv + h) * s.seq + pos) * s.hd + d;
    p = ((b * s.seq + pos) * s.kv + h) * s.hd + d;
    a = k[p];
    r = k[p + mid];
    ko[o] = Scalar(a * rot.x - r * rot.y);
    ko[o + mid] = Scalar(r * rot.x + a * rot.y);
    vo[o] = v[p];
    vo[o + mid] = v[p + mid];
}
// Reduce grouped gradients in float before rotating K back into token order.
kernel void combine_rope(device const Scalar *q [[buffer(0)]], device const Scalar *k [[buffer(1)]],
                         device const Scalar *v [[buffer(2)]], device const float2 *cs [[buffer(3)]],
                         device Scalar *qo [[buffer(4)]], device Scalar *ko [[buffer(5)]],
                         device Scalar *vo [[buffer(6)]], constant Shape &s [[buffer(7)]],
                         uint i [[thread_position_in_grid]]) {
    uint mid = s.hd / 2, d = i % mid, j = i / mid, pos = j % s.seq, h = j / s.seq % s.heads,
         b = j / s.seq / s.heads;
    uint p = j * s.hd + d, o = ((b * s.seq + pos) * s.heads + h) * s.hd + d;
    float2 rot = cs[pos * mid + d];
    float a = q[p], r = q[p + mid];
    qo[o] = Scalar(a * rot.x + r * rot.y);
    qo[o + mid] = Scalar(r * rot.x - a * rot.y);
    if (h >= s.kv) return;
    uint reps = s.heads / s.kv;
    o = ((b * s.seq + pos) * s.kv + h) * s.hd + d;
    p = ((b * s.heads + h * reps) * s.seq + pos) * s.hd + d;
    float ka = 0, kr = 0, va = 0, vr = 0;
    for (uint l = 0; l < reps; l++, p += s.seq * s.hd) {
        ka += k[p];
        kr += k[p + mid];
        va += v[p];
        vr += v[p + mid];
    }
    ko[o] = Scalar(ka * rot.x + kr * rot.y);
    ko[o + mid] = Scalar(kr * rot.x - ka * rot.y);
    vo[o] = Scalar(va);
    vo[o + mid] = Scalar(vr);
}
kernel void merge(device const Vec *x [[buffer(0)]], device Vec *y [[buffer(1)]], constant Shape &s [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    uint d = s.hd / 4, j = i / d, pos = j % s.seq, h = j / s.seq % s.heads, b = j / s.seq / s.heads;
    y[((b * s.seq + pos) * s.heads + h) * d + i % d] = x[i];
}
kernel void split(device const Vec *x [[buffer(0)]], device Vec *y [[buffer(1)]], constant Shape &s [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    uint d = s.hd / 4, j = i / d, pos = j % s.seq, h = j / s.seq % s.heads, b = j / s.seq / s.heads;
    y[i] = x[((b * s.seq + pos) * s.heads + h) * d + i % d];
}
kernel void causal(device const float *raw [[buffer(0)]], device Scalar *p [[buffer(1)]],
                   constant Shape &s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint row = i / 32, tid = i % 32, pos = row % s.seq, base = row * s.seq;
    float peak = -INFINITY;
    for (uint j = tid; j <= pos; j += 32)
        peak = max(peak, raw[base + j]);
    peak = simd_max(peak);
    float sum = 0;
    for (uint j = tid; j <= pos; j += 32)
        sum += exp((raw[base + j] - peak) * s.scale);
    float inv = 1.f / simd_sum(sum);
    for (uint j = tid; j < s.seq; j += 32)
        p[base + j] = j <= pos ? Scalar(exp((raw[base + j] - peak) * s.scale) * inv) : Scalar(0.f);
}
kernel void causal_b(device const Scalar *p [[buffer(0)]], device const float *raw [[buffer(1)]],
                     device Scalar *dp [[buffer(2)]], constant Shape &s [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    uint row = i / 32, tid = i % 32, base = row * s.seq;
    float sum = 0;
    for (uint j = tid; j < s.seq; j += 32)
        sum += float(p[base + j]) * raw[base + j];
    float dotp = simd_sum(sum);
    for (uint j = tid; j < s.seq; j += 32)
        dp[base + j] = Scalar(float(p[base + j]) * (raw[base + j] - dotp) * s.scale);
}
kernel void ce(device const Scalar *x [[buffer(0)]], device const uint *labels [[buffer(1)]],
               device Scalar *dy [[buffer(2)]], device atomic_float *loss [[buffer(3)]],
               constant Shape &s [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint row = i / 32, lane = i % 32, start = row * s.vocab;
    uint label = labels[row];
    if (label >= s.vocab) {
        if (!lane) atomic_fetch_add_explicit(loss, NAN, memory_order_relaxed);
        for (uint j = lane; j < s.vocab; j += 32)
            dy[start + j] = Scalar(NAN);
        return;
    }
    uint v4 = s.vocab >> 2;
    uint tail0 = v4 << 2;
    float mx = -INFINITY;
    float acc = 0.0f;
    device const Vec *xv = (device const Vec *)(x + start);
    for (uint j4 = lane; j4 < v4; j4 += 32) {
        float4 v = float4(xv[j4]);
        float vm = max(max(v.x, v.y), max(v.z, v.w));
        if (vm > mx) {
            acc = (mx > -3.0e38f) ? acc * fast::exp2((mx - vm) * LOG2E) : 0.0f;
            mx = vm;
        }
        float4 e = fast::exp2((v - mx) * LOG2E);
        acc += (e.x + e.y) + (e.z + e.w);
    }
    for (uint j = tail0 + lane; j < s.vocab; j += 32) {
        float v = float(x[start + j]);
        if (v > mx) {
            acc = (mx > -3.0e38f) ? acc * fast::exp2((mx - v) * LOG2E) : 0.0f;
            mx = v;
        }
        acc += fast::exp2((v - mx) * LOG2E);
    }
    float peak = simd_max(mx);
    float total = simd_sum((peak > -3.0e38f && mx > -3.0e38f) ? acc * fast::exp2((mx - peak) * LOG2E) : 0.0f);
    float inv = 1.f / (s.batch * s.seq);
    if (!lane)
        atomic_fetch_add_explicit(loss, (log(total) + peak - float(x[start + label])) * inv, memory_order_relaxed);
    float inv_tot = 1.0f / total;
    float sc = s.loss_scale * inv;
    uint l4 = label >> 2;
    uint lrem = label & 3u;
    device Vec *dyv = (device Vec *)(dy + start);
    for (uint j4 = lane; j4 < v4; j4 += 32) {
        float4 pr = fast::exp2((float4(xv[j4]) - peak) * LOG2E) * inv_tot;
        if (j4 == l4) pr[lrem] -= 1.0f;
        dyv[j4] = Vec(pr * sc);
    }
    for (uint j = tail0 + lane; j < s.vocab; j += 32) {
        float prob = fast::exp2((float(x[start + j]) - peak) * LOG2E) * inv_tot;
        dy[start + j] = Scalar((prob - float(j == label)) * sc);
    }
}
kernel void embed_b(device const float *dx [[buffer(0)]], device const uint *ids [[buffer(1)]],
                    device atomic_float *dw [[buffer(2)]], constant Shape &s [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    uint id = ids[i / s.dim];
    if (id < s.vocab) atomic_fetch_add_explicit(dw + id * s.dim + i % s.dim, dx[i], memory_order_relaxed);
}

// One grid for three projections. The z axis selects an existing weight buffer.
// One SIMD group writes a tile through threadgroup memory so the bias
// and layout change share the projection dispatch.
inline void projection_tile(device Scalar *x, device Scalar *weight, threadgroup Vec *tile,
                             uint m, uint k, uint n, uint2 idx) {
    using S = tensor<device Scalar, dextents<int, 2>, tensor_inline>;
    S a(x, dextents<int, 2>(k, m));
    S b(weight, dextents<int, 2>(k, n));
    tensor<threadgroup Scalar, dextents<int, 2>, tensor_inline> out((threadgroup Scalar*)tile, dextents<int, 2>(16, 32));
    auto left = a.slice(0, int(idx.y * 32));
    auto right = b.slice(0, int(idx.x * 16));
    constexpr auto desc = matmul2d_descriptor(32, 16, static_cast<int>(dynamic_extent), false, true, kRelaxed);
    matmul2d<desc, execution_simdgroups<1>> mm;
    mm.run(left, right, out);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}
kernel void qkv(device Scalar *x [[buffer(0)]], device Scalar *q [[buffer(1)]], device Scalar *k [[buffer(2)]],
                device Scalar *v [[buffer(3)]], device Vec *oq [[buffer(4)]], device Vec *ok [[buffer(5)]],
                device Vec *ov [[buffer(6)]], device const Vec *bq [[buffer(7)]], device const Vec *bk [[buffer(8)]],
                device const Vec *bv [[buffer(9)]], constant Shape &s [[buffer(10)]],
                uint3 idx [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint m = s.batch * s.seq;
    threadgroup Vec tile[128];
    projection_tile(x, idx.z == 0 ? q : idx.z == 1 ? k : v, tile, m, s.dim, s.dim, idx.xy);
    device Vec *out = idx.z == 0 ? oq : idx.z == 1 ? ok : ov;
    device const Vec *bias = idx.z == 0 ? bq : idx.z == 1 ? bk : bv;
    uint col = idx.x * 4 + lane % 4, hd = s.hd / 4;
    if (col >= s.dim / 4) return;
    Vec b = bias[col];
    for (uint j = lane; j < 128; j += 32) {
        uint row = idx.y * 32 + j / 4;
        if (row < m) {
            uint i = ((row/s.seq*s.heads + col/hd)*s.seq + row%s.seq)*hd + col%hd;
            out[i] = tile[j] + b;
        }
    }
}
kernel void ff(device Scalar *a [[buffer(0)]], device Scalar *b [[buffer(1)]], device Scalar *c [[buffer(2)]],
               constant uint4 &args [[buffer(3)]], uint3 idx [[threadgroup_position_in_grid]]) {
    product<false, true, 32, 32, 1, Scalar, true>(a, b, c, args, idx);
}
kernel void encoder_ff(device Scalar *a [[buffer(0)]], device Scalar *b [[buffer(1)]], device Scalar *c [[buffer(2)]],
               constant uint4 &args [[buffer(3)]], uint3 idx [[threadgroup_position_in_grid]]) {
    product<false, true, 16, 16, 1, Scalar, true, kRelaxed>(a, b, c, args, idx);
}
// One threadgroup owns 16 complete query rows for one head. Keep
// scores in FP32 and store the output directly in token-major order.
template <int N, bool Causal>
inline void tiled_attention(device Scalar *q, device Scalar *k, device Scalar *v, device Scalar *y,
                            constant Shape &s, uint3 idx, uint lane, uint group,
                            threadgroup float4 *raw, threadgroup Vec *prob) {
    constexpr int R = 16, G = 4, K = 128;
    int base = idx.z * N * K, row = idx.x * R;
    int source = (idx.z / (s.heads / s.kv)) * N * K;
    using S = tensor<device Scalar, dextents<int, 2>, tensor_inline>;
    S a(q + base, dextents<int,2>(N, K));
    S b(k + source, dextents<int,2>(N, K));
    S c(v + source, dextents<int,2>(N, K));
    S dst(y + (idx.z / s.heads)*s.dim*K, dextents<int,2>(s.dim, K));
    tensor<threadgroup float, dextents<int,2>, tensor_inline> scores((threadgroup float*)raw, dextents<int,2>(K, R));
    tensor<threadgroup Scalar, dextents<int,2>, tensor_inline> p((threadgroup Scalar*)prob, dextents<int,2>(K, R));
    constexpr auto first = matmul2d_descriptor(R, K, N, false, true, kRelaxed);
    matmul2d<first, execution_simdgroups<G>> qk;
    auto left = a.slice(0,row);
    qk.run(left, b, scores);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = group*32+lane; i < R*32; i += G*32) {
        float4 z = raw[i];
        if constexpr (Causal) {
            uint pos = row + i / 32;
            uint4 key = lane * 4 + uint4(0,1,2,3);
            z = select(float4(-INFINITY), z, key <= pos);
        }
        float peak = simd_max(max(max(z.x,z.y),max(z.z,z.w)));
        float4 t = kRelaxed ? fast::exp((z - peak) * s.scale) : exp((z - peak) * s.scale);
        prob[i] = Vec(t / simd_sum(dot(t,float4(1))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto second = matmul2d_descriptor(R, N, K, false, false, kRelaxed);
    matmul2d<second,execution_simdgroups<G>> av;
    auto out = dst.slice(int(idx.z%s.heads)*N, row);
    av.run(p,c,out);
}

kernel void encoder_sdpa(device Scalar *q [[buffer(0)]], device Scalar *k [[buffer(1)]],
                     device Scalar *v [[buffer(2)]], device Scalar *y [[buffer(3)]],
                     constant Shape &s [[buffer(4)]], uint3 idx [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 raw[16 * 32];
    threadgroup Vec prob[16 * 32];
    tiled_attention<32, false>(q, k, v, y, s, idx, lane, group, raw, prob);
}
kernel void prefill_sdpa(device Scalar *q [[buffer(0)]], device Scalar *k [[buffer(1)]],
                     device Scalar *v [[buffer(2)]], device Scalar *y [[buffer(3)]],
                     constant Shape &s [[buffer(4)]], uint3 idx [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 raw[16 * 32];
    threadgroup Vec prob[16 * 32];
    tiled_attention<64, true>(q, k, v, y, s, idx, lane, group, raw, prob);
}

template <uint chunks>
inline void norm_row(device Vec *x, device const Vec *y, device const Vec *bias, device const Vec *w,
                     device const Vec *beta, constant Shape &s, uint row, uint d) {
    constexpr uint cols = chunks * 32;
    float4 values[chunks];
    float sum = 0;
    for (uint j = 0; j < chunks; ++j) {
        uint col = d + j * 32, p = row * cols + col;
        values[j] = float4(x[p] + (y[p] + bias[col]));
        sum += dot(values[j], float4(1));
    }
    float mean = simd_sum(sum) / s.dim;
    float var = 0;
    for (uint j = 0; j < chunks; ++j) {
        values[j] -= mean;
        var += dot(values[j], values[j]);
    }
    float inv = rsqrt(simd_sum(var) / s.dim + s.eps);
    for (uint j = 0; j < chunks; ++j) {
        uint col = d + j * 32;
        x[row * cols + col] = Vec(values[j] * inv * float4(w[col]) + float4(beta[col]));
    }
}

kernel void add_norm(device Vec *x [[buffer(0)]], device const Vec *y [[buffer(1)]],
                     device const Vec *bias [[buffer(2)]], device const Vec *w [[buffer(3)]],
                     device const Vec *beta [[buffer(4)]], constant Shape &s [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    uint d = i % 32, cols = s.dim / 4, row = i / 32;
    // Specialize aligned rows so the compiler can keep every vector in registers.
    if (cols == 32) return norm_row<1>(x, y, bias, w, beta, s, row, d);
    if (cols == 64) return norm_row<2>(x, y, bias, w, beta, s, row, d);
    if (cols == 96) return norm_row<3>(x, y, bias, w, beta, s, row, d);
    if (cols == 128) return norm_row<4>(x, y, bias, w, beta, s, row, d);
    float sum = 0;
    for (uint j = d; j < cols; j += 32) {
        uint p = row * cols + j;
        float4 a = float4(x[p] + (y[p] + bias[j]));
        sum += dot(a, float4(1));
    }
    float mean = simd_sum(sum) / s.dim;
    float var = 0;
    for (uint j = d; j < cols; j += 32) {
        uint p = row * cols + j;
        float4 a = float4(x[p] + (y[p] + bias[j])) - mean;
        var += dot(a, a);
    }
    float inv = rsqrt(simd_sum(var) / s.dim + s.eps);
    for (uint j = d; j < cols; j += 32) {
        uint p = row * cols + j;
        float4 a = float4(x[p] + (y[p] + bias[j])) - mean;
        x[p] = Vec(a * inv * float4(w[j]) + float4(beta[j]));
    }
}
// Same erf approximation as the single-operation Metal GELU kernel.
kernel void add_gelu(device Scalar *x [[buffer(0)]], device Scalar *w [[buffer(1)]], device Vec *y [[buffer(2)]],
                     device const Vec *bias [[buffer(3)]], constant Shape &s [[buffer(4)]],
                     uint3 idx [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint m = s.batch * s.seq;
    threadgroup Vec tile[128];
    projection_tile(x, w, tile, m, s.dim, s.hidden, idx.xy);
    uint col = idx.x * 4 + lane % 4;
    if (col >= s.hidden / 4) return;
    Vec b = bias[col];
    for (uint j = lane; j < 128; j += 32) {
        uint row = idx.y * 32 + j / 4;
        if (row >= m) continue;
        float4 v = float4(tile[j] + b);
        float4 ax = fabs(v * 0.7071067811865475f);
        float4 t = 1.f / (1.f + 0.3275911f * ax);
        float4 z =
            1.f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) *
                      t * (kRelaxed ? fast::exp(-ax * ax) : exp(-ax * ax));
        y[row * (s.hidden / 4) + col] = Vec(0.5f * v * (1.f + copysign(z, v)));
    }
}
kernel void complete_softmax(device const float *raw [[buffer(0)]], device Scalar *p [[buffer(1)]],
                             constant Shape &s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint row = i / 32, tid = i % 32, base = row * s.seq;
    float peak = -INFINITY;
    for (uint j = tid; j < s.seq; j += 32)
        peak = max(peak, raw[base + j]);
    peak = simd_max(peak);
    float sum = 0;
    for (uint j = tid; j < s.seq; j += 32)
        sum += exp((raw[base + j] - peak) * s.scale);
    float inv = 1.f / simd_sum(sum);
    for (uint j = tid; j < s.seq; j += 32)
        p[base + j] = Scalar(exp((raw[base + j] - peak) * s.scale) * inv);
}

kernel void pred_rms(device const Vec *x [[buffer(0)]], device const Vec *w [[buffer(1)]],
                     device Vec *y [[buffer(2)]], constant Shape &s [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    uint row = i / 32, lane = i % 32, cols = s.dim / 4;
    float acc = 0;
    for (uint d = lane; d < cols; d += 32) {
        float4 v = float4(x[row * cols + d]);
        acc += dot(v, v);
    }
    float r = rsqrt(simd_sum(acc) / s.dim + s.eps);
    for (uint d = lane; d < cols; d += 32) {
        uint p = row * cols + d;
        y[p] = Vec(float4(x[p]) * r * float4(w[d]));
    }
}
kernel void pred_add(device Vec *x [[buffer(0)]], device const Vec *y [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    x[i] += y[i];
}
kernel void cs_load(device const Scalar *co [[buffer(0)]], device const Scalar *si [[buffer(1)]],
                    device float2 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = float2(float(co[i]), float(si[i]));
}
);
#undef MD_SHADER
