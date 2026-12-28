#pragma once
#include "sim/vecmath.h"
namespace nedo {
struct mat4 {   // column-major, as OpenGL expects
    float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
};
inline mat4 operator*(const mat4& a, const mat4& b) {
    mat4 r;
    for (int c = 0; c < 4; c++) for (int i = 0; i < 4; i++) {
        r.m[c * 4 + i] = 0;
        for (int k = 0; k < 4; k++) r.m[c * 4 + i] += a.m[k * 4 + i] * b.m[c * 4 + k];
    }
    return r;
}
inline mat4 perspective(float fovY, float aspect, float zn, float zf) {
    mat4 r;
    float f = 1.0f / tanf(fovY / 2);
    r.m[0] = f / aspect; r.m[5] = f; r.m[10] = (zf + zn) / (zn - zf); r.m[11] = -1; r.m[14] = 2 * zf * zn / (zn - zf); r.m[15] = 0;
    return r;
}
inline mat4 orthographic(float half, float zn, float zf) {
    mat4 r;
    r.m[0] = r.m[5] = 1.0f / half; r.m[10] = -2.0f / (zf - zn); r.m[14] = -(zf + zn) / (zf - zn);
    return r;
}
inline mat4 lookAt(vec3 eye, vec3 at, vec3 up) {
    vec3 f = normalizeOr(at - eye, v3(0, 0, -1)), s = normalizeOr(cross(f, up), v3(1, 0, 0)), u = cross(s, f);
    mat4 r;
    r.m[0] = s.x; r.m[4] = s.y; r.m[8] = s.z;   r.m[12] = -dot(s, eye);
    r.m[1] = u.x; r.m[5] = u.y; r.m[9] = u.z;   r.m[13] = -dot(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] = dot(f, eye);
    return r;
}
inline mat4 placeAt(vec3 p, float scale) {
    mat4 r;
    r.m[0] = r.m[5] = r.m[10] = scale; r.m[12] = p.x; r.m[13] = p.y; r.m[14] = p.z;
    return r;
}
}  // namespace nedo
