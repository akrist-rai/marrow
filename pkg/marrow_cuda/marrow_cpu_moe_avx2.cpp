// SPDX-License-Identifier: MIT
// Thin C++ wrapper delegating to pure-C marrow_cpu_moe.h (keeps existing extern "C" symbols intact).
#include "marrow_cpu_moe.h"

extern "C" int32_t marrow_cpu_has_avx2_fma() {
    return marrow_cpu_has_avx2_fma_c();
}

extern "C" void marrow_cpu_pause() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#endif
}

extern "C" void marrow_cpu_gemm_marlin_nf4_avx2_b1(const unsigned char* codes_ptr,
                                                   const uint16_t* scales_u16,
                                                   const float* const* x_ptrs,
                                                   float* const* y_ptrs,
                                                   int rows, int cols) {
    marrow_cpu_gemm_marlin_nf4_c(codes_ptr, scales_u16, x_ptrs, y_ptrs, 1, rows, cols);
}

extern "C" void marrow_cpu_gemm_marlin_nf4_avx2_b2(const unsigned char* codes_ptr,
                                                   const uint16_t* scales_u16,
                                                   const float* const* x_ptrs,
                                                   float* const* y_ptrs,
                                                   int rows, int cols) {
    marrow_cpu_gemm_marlin_nf4_c(codes_ptr, scales_u16, x_ptrs, y_ptrs, 2, rows, cols);
}

extern "C" void marrow_cpu_gemm_marlin_nf4_avx2_b4(const unsigned char* codes_ptr,
                                                   const uint16_t* scales_u16,
                                                   const float* const* x_ptrs,
                                                   float* const* y_ptrs,
                                                   int rows, int cols) {
    marrow_cpu_gemm_marlin_nf4_c(codes_ptr, scales_u16, x_ptrs, y_ptrs, 4, rows, cols);
}

extern "C" void marrow_cpu_gemv_bf16_avx2(const uint16_t* w_u16,
                                          const float* x_in,
                                          float* y_out,
                                          int rows, int cols) {
    marrow_cpu_gemv_bf16_c(w_u16, x_in, y_out, rows, cols);
}

extern "C" void marrow_cpu_gemv_f32_avx2(const float* w_ptr,
                                         const float* x_in,
                                         float* y_out,
                                         int rows, int cols) {
    marrow_cpu_gemv_f32_c(w_ptr, x_in, y_out, rows, cols);
}
