#pragma once

#include <climits>
#include <cuda/annotated_ptr>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "common/cuda.cuh"

#define IGS_DEVICE __device__ __forceinline__
#define IGS_UNROLL _Pragma("unroll")
#define IGS_FORCE_UNROLL IGS_UNROLL
#define IGS_IN(T) const T&
#define IGS_INOUT(T) T&
#define IGS_GROUP_BARRIER() __syncthreads()

template <typename T>
__device__ __forceinline__ T* evictFirst(T* p)
{
	return cuda::associate_access_property(p, cuda::access_property::streaming{});
}

struct vec3
{
	float x, y, z;
	__host__ __device__ __forceinline__ vec3() {}
	__host__ __device__ __forceinline__ constexpr explicit vec3(const float s) : x(s), y(s), z(s) {}
	__host__ __device__ __forceinline__ constexpr vec3(const float x_, const float y_, const float z_)
		: x(x_), y(y_), z(z_) {}
	__host__ __device__ __forceinline__ constexpr explicit vec3(const float4 v) : x(v.x), y(v.y), z(v.z) {}
	__host__ __device__ __forceinline__ constexpr float& operator[](const int i)
	{
		switch (i)
		{
		default:
		case 0: return x;
		case 1: return y;
		case 2: return z;
		}
	}
	__host__ __device__ __forceinline__ constexpr const float& operator[](const int i) const
	{
		switch (i)
		{
		default:
		case 0: return x;
		case 1: return y;
		case 2: return z;
		}
	}
	__host__ __device__ __forceinline__ constexpr vec3& operator+=(const vec3& v)
	{
		x += v.x;
		y += v.y;
		z += v.z;
		return *this;
	}
	__host__ __device__ __forceinline__ constexpr vec3& operator+=(const float s)
	{
		x += s;
		y += s;
		z += s;
		return *this;
	}
};

__host__ __device__ __forceinline__ constexpr vec3 operator+(const vec3& a, const vec3& b)
{
	return vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ __forceinline__ constexpr vec3 operator-(const vec3& a, const vec3& b)
{
	return vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__host__ __device__ __forceinline__ constexpr vec3 operator*(const vec3& a, const vec3& b)
{
	return vec3(a.x * b.x, a.y * b.y, a.z * b.z);
}
__host__ __device__ __forceinline__ constexpr vec3 operator*(const vec3& v, const float s)
{
	return vec3(v.x * s, v.y * s, v.z * s);
}
__host__ __device__ __forceinline__ constexpr vec3 operator*(const float s, const vec3& v)
{
	return vec3(s * v.x, s * v.y, s * v.z);
}

__host__ __device__ __forceinline__ constexpr float dot(const vec3& a, const vec3& b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

struct vec4
{
	float x, y, z, w;
	__host__ __device__ __forceinline__ constexpr explicit vec4(const float s) : x(s), y(s), z(s), w(s) {}
	__host__ __device__ __forceinline__ constexpr vec4(const float x_, const float y_, const float z_, const float w_)
		: x(x_), y(y_), z(z_), w(w_) {}
};

__host__ __device__ __forceinline__ constexpr vec4 operator-(const vec4& a, const vec4& b)
{
	return vec4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}
__host__ __device__ __forceinline__ constexpr vec4 operator*(const vec4& a, const vec4& b)
{
	return vec4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
__host__ __device__ __forceinline__ constexpr vec4 operator*(const vec4& v, const float s)
{
	return vec4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__host__ __device__ __forceinline__ constexpr float dot(const vec4& a, const vec4& b)
{
	const vec4 p(a * b);
	return (p.x + p.y) + (p.z + p.w);
}

struct mat3
{
	// Indexed by column, then row.
	vec3 value[3];
	__host__ __device__ __forceinline__ mat3() {}
	__host__ __device__ __forceinline__ constexpr explicit mat3(const float s)
		: value{vec3(s, 0.0f, 0.0f), vec3(0.0f, s, 0.0f), vec3(0.0f, 0.0f, s)} {}
	__host__ __device__ __forceinline__ constexpr mat3(const float x0, const float y0, const float z0,
		const float x1, const float y1, const float z1, const float x2, const float y2, const float z2)
		: value{vec3(x0, y0, z0), vec3(x1, y1, z1), vec3(x2, y2, z2)} {}
	__host__ __device__ __forceinline__ constexpr mat3(const vec3& c0, const vec3& c1, const vec3& c2)
		: value{c0, c1, c2} {}
	__host__ __device__ __forceinline__ constexpr vec3& operator[](const int c)
	{
		return value[c];
	}
	__host__ __device__ __forceinline__ constexpr const vec3& operator[](const int c) const
	{
		return value[c];
	}
};

__host__ __device__ __forceinline__ mat3 transpose(const mat3& m)
{
	return mat3(m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]);
}

__device__ __forceinline__ uint32_t countbits(const uint32_t word) { return __popc(word); }
__device__ __forceinline__ uint32_t firstbitlow(const uint32_t word) { return __ffs(word) - 1; }

__device__ __forceinline__ __half2 bitsHalf2(const uint32_t b)
{
	return *reinterpret_cast<const __half2*>(&b);
}

__device__ __forceinline__ uint32_t half2Bits(const __half2 h)
{
	return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t packHalf2(const float lo, const float hi)
{
	return half2Bits(__floats2half2_rn(lo, hi));
}

using half = __half;
using half2 = __half2;
__device__ __forceinline__ half2 fma(const half2 a, const half2 b, const half2 c) { return __hfma2(a, b, c); }
__device__ __forceinline__ float2 unpackHalf2(const uint32_t bits) { return __half22float2(bitsHalf2(bits)); }
__device__ __forceinline__ half2 negated(const half2 pair) { return __hneg2(pair); }
__device__ __forceinline__ half toHalf(const float x) { return __float2half_rn(x); }
__device__ __forceinline__ half toHalf(const int x) { return __float2half_rn(float(x)); }
__device__ __forceinline__ __half2 toHalf2(const float x) { return __float2half2_rn(x); }
__device__ __forceinline__ float toFloat(const half x) { return __half2float(x); }
__device__ __forceinline__ half highHalf(const uint32_t bits) { return __high2half(bitsHalf2(bits)); }
__device__ __forceinline__ uint32_t halfBits(const half x) { return __half_as_ushort(x); }
__device__ __forceinline__ uint32_t opaque(const uint32_t bits) { return bits; }
__device__ __forceinline__ uint32_t mulHigh(const uint32_t a, const uint32_t b) { return __umulhi(a, b); }

template <typename T>
using Ptr = const T*;
// Buffer names that the shared texts use.
template <typename T>
using StructuredBuffer = const T*;
template <typename T>
using RWStructuredBuffer = T*;
using ViewMatrix = const float*;
__device__ __forceinline__ float at(const ViewMatrix m, const int i) { return m[i]; }
__device__ __forceinline__ float asfloat(const uint32_t bits) { return __uint_as_float(bits); }
__device__ __forceinline__ uint32_t asuint(const float x) { return __float_as_uint(x); }

__device__ __forceinline__ uint32_t bitWidth(const uint32_t x) { return 32u - (uint32_t)__clz((int)x); }

__device__ __forceinline__ void sincos(const float x, float& sine, float& cosine) { __sincosf(x, &sine, &cosine); }

__device__ __forceinline__ float rcpApprox(const float x)
{
	float y;
	asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}
__device__ __forceinline__ float rcpPositive(const float x) { return rcpApprox(x); }

__device__ __forceinline__ float sqrtApprox(const float x)
{
	float y;
	asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}

__device__ __forceinline__ float rsqrtApprox(const float x)
{
	float y;
	asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}

__device__ __forceinline__ float divApprox(const float a, const float b)
{
	float y;
	asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
	return y;
}

__device__ __forceinline__ float exp2Approx(const float x)
{
	float y;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}

__device__ __forceinline__ float log2Approx(const float x)
{
	float y;
	asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}

#include "common/math.h"

struct Bounds
{
	uint32_t lo[3] = {UINT_MAX, UINT_MAX, UINT_MAX}, hi[3] = {0u, 0u, 0u};

	__device__ __forceinline__ void add(const vec3& p)
	{
		#pragma unroll
		for (int c = 0; c < 3; ++c)
		{
			const bool nan = isnan(p[c]);
			lo[c] = min(lo[c], nan ? 0u : orderedBits(p[c]));
			hi[c] = max(hi[c], nan ? UINT_MAX : orderedBits(p[c]));
		}
	}
	__device__ __forceinline__ void reduceWarp()
	{
		#pragma unroll
		for (int c = 0; c < 3; ++c)
		{
			lo[c] = __reduce_min_sync(kFullMask, lo[c]);
			hi[c] = __reduce_max_sync(kFullMask, hi[c]);
		}
	}
	__device__ __forceinline__ void flush(Bounds& bounds) const
	{
		#pragma unroll
		for (int c = 0; c < 3; ++c)
		{
			atomicMin(&bounds.lo[c], lo[c]);
			atomicMax(&bounds.hi[c], hi[c]);
		}
	}
};

__device__ __forceinline__ __half2 h2exp2Approx(const __half2 input)
{
	uint32_t y;
	asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(half2Bits(input)));
	return bitsHalf2(y);
}
