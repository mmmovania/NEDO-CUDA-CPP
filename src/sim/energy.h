// Physical energy gradients. The network sees these and decides how to move each vertex.
// Ported from nedo/energy/*.py in https://github.com/zhojyu/nedo (Apache-2.0).
#pragma once
#include "platform.h"
#include "types.h"

namespace nedo {

// ---------------------------------------------------------------- analytic colliders
struct SurfaceSample { float gap; vec3 normal, motion; };
HD SurfaceSample sampleCollider(const Collider& c, vec3 p) {
    if (c.type == COLLIDER_PLANE) return {dot(p, c.a) - c.b.x, c.a, v3(0.0f)};
    vec3 centre = c.a, move = c.da;
    if (c.type == COLLIDER_CAPSULE) {
        vec3 ab = c.b - c.a;
        float t = clampf(dot(p - c.a, ab) / fmax2(dot(ab, ab), 1e-12f), 0.0f, 1.0f);
        centre = c.a + ab * t;
        move = c.da + (c.db - c.da) * t;
    }
    vec3 d = p - centre;
    vec3 n = normalizeOr(d, v3(0, 1, 0));
    return {length(d) - c.radius, n, move + cross(c.spin, n * c.radius)};
}

// ---------------------------------------------------------------- contact and friction
// Cubic barrier; a bounded tail replaces it beyond a penetration of 2r (as in NeDO-Web-Sim).
HD float contactLoad(float pen, const ContactParams& c) {
    const float r = c.radius, k = c.stiffness;
    if (pen <= 2.0f * r || !c.bounded) return k * (pen / r) * pen;
    return 4.0f * k * r + 8.0f * k * r * tanhf((pen - 2.0f * r) / (2.0f * r));
}
HD vec3 frictionGrad(vec3 rel, vec3 n, float muLoad, float eps) {
    vec3 t = rel - n * dot(rel, n);
    float d = length(t);
    if (!(d > 0.0f) || !(muLoad > 0.0f)) return v3(0.0f);
    float q = d / eps;
    return t * (muLoad * (q < 1.0f ? q * (2.0f - q) : 1.0f) / d);
}

// ---------------------------------------------------------------- kernels
struct VertexGrad {   // inertia + gravity + colliders + mouse spring. Overwrites grad.
    const vec3 *x, *prev, *inertial; const float *mass, *friction;
    const float* grabK; const vec3* grabTarget; vec3 grabMove; bool grabbing;
    const Collider* colliders; int numColliders;
    float invDt2; vec3 gravity; ContactParams body; vec3* grad;
    DEV void operator()(int i) const {
        vec3 p = x[i];
        vec3 g = (p - inertial[i]) * (mass[i] * invDt2) - gravity * mass[i];
        for (int c = 0; c < numColliders; c++) {
            SurfaceSample s = sampleCollider(colliders[c], p);
            float pen = body.radius - s.gap;
            if (!(pen > 0.0f)) continue;
            float load = contactLoad(pen, body);
            g -= s.normal * load;
            g += frictionGrad(p - prev[i] - s.motion, s.normal, fmin2(friction[i], colliders[c].friction) * load, body.frictionEps);
        }
        if (grabbing && grabK[i] > 0.0f) g += (p - grabTarget[i] - grabMove) * grabK[i];
        grad[i] = g;
    }
};

struct StretchGrad {
    const Triangle* tris; const vec3* x; vec3* grad;
    DEV void operator()(int e) const {
        const Triangle t = tris[e];
        vec3 u = x[t.b] - x[t.a], v = x[t.c] - x[t.a];
        vec3 f0 = u * t.i00 + v * t.i10, f1 = u * t.i01 + v * t.i11;
        vec3 cr = cross(f0, f1);
        float det = dot(cr, cr);
        float ratio = sqrtf(fmax2(det, 1e-20f));
        float deriv = det < 1e-20f ? t.slope : (t.bulk * (ratio - 1.0f) - t.mu) / (2.0f * ratio);
        vec3 p0 = (f0 * t.mu + cross(f1, cr) * (2.0f * deriv)) * t.area;
        vec3 p1 = (f1 * t.mu + cross(cr, f0) * (2.0f * deriv)) * t.area;
        vec3 gb = p0 * t.i00 + p1 * t.i01, gc = p0 * t.i10 + p1 * t.i11;
        atomicAdd3(&grad[t.a], -gb - gc);
        atomicAdd3(&grad[t.b], gb);
        atomicAdd3(&grad[t.c], gc);
    }
};

HD vec3 normalDerivative(vec3 n, float len, vec3 g) { return (g - n * dot(n, g)) / len; }

struct BendGrad {
    const Hinge* hinges; const vec3* x; vec3* grad;
    DEV void operator()(int e) const {
        const Hinge h = hinges[e];
        vec3 x0 = x[h.x0], x1 = x[h.x1], x2 = x[h.x2], x3 = x[h.x3];
        vec3 a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1, ed = x3 - x2;
        vec3 n1 = cross(a, b), n2 = cross(c, d);
        float l1 = length(n1), l2 = length(n2), le = length(ed);
        if (l1 < 1e-6f || l2 < 1e-6f || le < 1e-6f) return;
        n1 = n1 / l1; n2 = n2 / l2;
        vec3 t = ed / le, cr = cross(n1, n2);
        float cosA = dot(n1, n2), sinA = dot(t, cr);
        float s = h.weight * atan2f(sinA, cosA) / (cosA * cosA + sinA * sinA);
        float dc = -sinA * s, ds = cosA * s;
        vec3 g1 = normalDerivative(n1, l1, n2 * dc + cross(n2, t) * ds);
        vec3 g2 = normalDerivative(n2, l2, n1 * dc + cross(t, n1) * ds);
        vec3 ge = normalDerivative(t, le, cr * ds);
        vec3 ga = cross(b, g1), gb = cross(g1, a), gc = cross(d, g2), gd = cross(g2, c);
        atomicAdd3(&grad[h.x0], -ga - gb);
        atomicAdd3(&grad[h.x1], -gc - gd);
        atomicAdd3(&grad[h.x2], ga + gd - ge);
        atomicAdd3(&grad[h.x3], gb + gc + ge);
    }
};

struct TetGrad {   // stable Neo-Hookean (Smith et al. 2018)
    const Tet* tets; const vec3* x; vec3* grad;
    DEV void operator()(int e) const {
        const Tet t = tets[e];
        vec3 e0 = x[t.b] - x[t.a], e1 = x[t.c] - x[t.a], e2 = x[t.d] - x[t.a];
        const float* m = t.inv;
        vec3 f0 = e0 * m[0] + e1 * m[3] + e2 * m[6];
        vec3 f1 = e0 * m[1] + e1 * m[4] + e2 * m[7];
        vec3 f2 = e0 * m[2] + e1 * m[5] + e2 * m[8];
        vec3 c0 = cross(f1, f2), c1 = cross(f2, f0), c2 = cross(f0, f1);
        float pressure = t.lam * (dot(f0, c0) - 1.0f - t.mu / t.lam);
        vec3 p0 = f0 * t.mu + c0 * pressure, p1 = f1 * t.mu + c1 * pressure, p2 = f2 * t.mu + c2 * pressure;
        vec3 gb = (p0 * m[0] + p1 * m[1] + p2 * m[2]) * t.volume;
        vec3 gc = (p0 * m[3] + p1 * m[4] + p2 * m[5]) * t.volume;
        vec3 gd = (p0 * m[6] + p1 * m[7] + p2 * m[8]) * t.volume;
        atomicAdd3(&grad[t.a], -gb - gc - gd);
        atomicAdd3(&grad[t.b], gb);
        atomicAdd3(&grad[t.c], gc);
        atomicAdd3(&grad[t.d], gd);
    }
};

}  // namespace nedo
