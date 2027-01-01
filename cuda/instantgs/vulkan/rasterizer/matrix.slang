// Taken as given, as Vulkan leaves it open: lane 4 n + j holds rows n and n + 8, columns 2 j and 2 j + 1 (k = 16: also
// 8 + 2 j and 9 + 2 j), of B the same of column n.
#pragma once

typealias HalfA16 = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg.CoopMatMatrixUse.MatrixA>;
typealias HalfB16 = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 8, linalg.CoopMatMatrixUse.MatrixB>;
typealias HalfA8 = linalg.CoopMat<half, MemoryScope.Subgroup, 16, 8, linalg.CoopMatMatrixUse.MatrixA>;
typealias HalfB8 = linalg.CoopMat<half, MemoryScope.Subgroup, 8, 8, linalg.CoopMatMatrixUse.MatrixB>;
typealias FloatC = linalg.CoopMat<float, MemoryScope.Subgroup, 16, 8, linalg.CoopMatMatrixUse.MatrixAccumulator>;

float4 product16(uint row0, uint row1, uint row2, uint row3, uint weights[2])
{
    const half2 a0 = bitsHalf2(row0), a1 = bitsHalf2(row1), a2 = bitsHalf2(row2), a3 = bitsHalf2(row3);
    const half2 b0 = bitsHalf2(weights[0]), b1 = bitsHalf2(weights[1]);
    HalfA16 a;
    a[0] = a0.x; a[1] = a0.y; a[2] = a2.x; a[3] = a2.y; a[4] = a1.x; a[5] = a1.y; a[6] = a3.x; a[7] = a3.y;
    HalfB16 b;
    b[0] = b0.x; b[1] = b0.y; b[2] = b1.x; b[3] = b1.y;
    const FloatC d = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 16, 8>(
        a, b, FloatC(0.0f));
    return float4(d[0], d[1], d[2], d[3]);
}
float4 product8(uint row0, uint weights)
{
    const half2 a0 = bitsHalf2(row0), zero = bitsHalf2(0u), b0 = bitsHalf2(weights);
    HalfA8 a;
    a[0] = a0.x; a[1] = a0.y; a[2] = zero.x; a[3] = zero.y;
    HalfB8 b;
    b[0] = b0.x; b[1] = b0.y;
    const FloatC d = linalg.coopMatMulAdd<float, false, half, half, float, MemoryScope.Subgroup, 16, 8, 8>(
        a, b, FloatC(0.0f));
    return float4(d[0], d[1], d[2], d[3]);
}
