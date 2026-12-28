// Apple M5 Metal 4 NAX tensor-ops F16 GEMM kernel using swizzled 64x64 tiles and direct output store.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

kernel void nax_matmul_f16_64x64(
    device half* A_ptr [[buffer(0)]],
    device half* B_ptr [[buffer(1)]],
    device half* C_ptr [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 num_tg [[threadgroups_per_grid]]) {
    constexpr uint GROUP_N = 8u;
    uint bid = tgid.y * num_tg.x + tgid.x;
    uint gid_x = bid / (num_tg.y * GROUP_N);
    uint rem = bid % (num_tg.y * GROUP_N);
    uint first_bx = gid_x * GROUP_N;
    uint group_w = min(GROUP_N, num_tg.x - first_bx);
    uint bx = first_bx + (rem % group_w);
    uint by = rem / group_w;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(A_ptr, dextents<int32_t, 2>(int(K), int(M)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> B(B_ptr, dextents<int32_t, 2>(int(N), int(K)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> C(C_ptr, dextents<int32_t, 2>(int(N), int(M)));

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        static_cast<int>(dynamic_extent),
        false,
        false,
        true,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<2>> op;

    auto mA = A.slice(0, int(by * 64u));
    auto mB = B.slice(int(bx * 64u), 0);
    auto mC = C.slice(int(bx * 64u), int(by * 64u));
    op.run(mA, mB, mC);
}
