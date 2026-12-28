// 3D vector maths shared by the CUDA kernels and ordinary C++ code.
#pragma once
#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

namespace nedo {

struct vec3 { float x, y, z; };
HD vec3 v3(float x, float y, float z) { return vec3{x, y, z}; }
HD vec3 v3(float s) { return vec3{s, s, s}; }
HD vec3 operator+(vec3 a, vec3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD vec3 operator-(vec3 a, vec3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD vec3 operator-(vec3 a) { return v3(-a.x, -a.y, -a.z); }
HD vec3 operator*(vec3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
HD vec3 operator*(float s, vec3 a) { return a * s; }
HD vec3 operator/(vec3 a, float s) { return v3(a.x / s, a.y / s, a.z / s); }
HD vec3& operator+=(vec3& a, vec3 b) { a = a + b; return a; }
HD vec3& operator-=(vec3& a, vec3 b) { a = a - b; return a; }
HD float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD vec3 cross(vec3 a, vec3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
HD float length(vec3 a) { return sqrtf(dot(a, a)); }
HD float fmin2(float a, float b) { return a < b ? a : b; }
HD float fmax2(float a, float b) { return a > b ? a : b; }
HD int imin2(int a, int b) { return a < b ? a : b; }
HD int imax2(int a, int b) { return a > b ? a : b; }
HD float clampf(float v, float lo, float hi) { return fmin2(fmax2(v, lo), hi); }
HD vec3 vmin(vec3 a, vec3 b) { return v3(fmin2(a.x, b.x), fmin2(a.y, b.y), fmin2(a.z, b.z)); }
HD vec3 vmax(vec3 a, vec3 b) { return v3(fmax2(a.x, b.x), fmax2(a.y, b.y), fmax2(a.z, b.z)); }
HD float maxAbs(vec3 a) { return fmax2(fabsf(a.x), fmax2(fabsf(a.y), fabsf(a.z))); }
HD vec3 normalizeOr(vec3 a, vec3 fallback) {
    float l = length(a);
    return l > 1e-12f ? a / l : fallback;
}

}  // namespace nedo
