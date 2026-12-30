// Tier-2 deterministic CUDA device helpers: Ozaki 3-pass INT8 split and polynomial exp_det.
#pragma once
#include <stdint.h>

__device__ __forceinline__ void marrow_ozaki_split_i8(
    float x, float inv_scale, int8_t* hi_out, int8_t* lo_out
) {
    int q = __float2int_rn(x * inv_scale);
    if (q < -16256) q = -16256;
    if (q > 16256) q = 16256;
    int h = (q >= 0) ? (q + 64) / 128 : (q - 63) / 128;
    if (h < -127) h = -127;
    if (h > 127) h = 127;
    int l = q - h * 128;
    *hi_out = (int8_t)h;
    *lo_out = (int8_t)l;
}

__device__ __forceinline__ float marrow_ozaki_dot_combine(
    int64_t acc_hh, int64_t acc_hl, int64_t acc_ll, float scale_a, float scale_b
) {
    int64_t total = acc_hh * 16384LL + acc_hl * 128LL + acc_ll;
    return (float)((double)total * (double)scale_a * (double)scale_b);
}

__device__ __forceinline__ float marrow_exp_det_f32(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return 3.4028235e38f;
    const double log2e = 1.4426950408889634;
    const double ln2 = 0.6931471805599453;
    double xf = (double)x;
    double k = floor(xf * log2e + 0.5);
    double r = xf - k * ln2;
    double p = 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    int64_t ki = (int64_t)k;
    uint64_t bits = (uint64_t)(ki + 1023LL) << 52;
    double scale = __longlong_as_double((long long)bits);
    return (float)(p * scale);
}
