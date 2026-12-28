// Collision with an animated triangle mesh (a character, a robot, ...).
// Once per step every vertex finds the closest point on each closed piece of the mesh and treats
// it as a plane for the rest of the step, as NeDO does (nedo/collision/body.py).
#pragma once
#include "collision.h"

namespace nedo {

struct BvhNode { vec3 lo; int left; vec3 hi; int right; };   // leaf: left = ~first triangle, right = count
struct Plane { vec3 point, motion, normal; };
constexpr int MAX_PLANES = 4;                                // pieces of the body touching one vertex
constexpr float BODY_SEARCH = 0.1f;                          // metres

// ---------------------------------------------------------------- animation
struct BlendFrames {
    const vec3 *from, *to; float t; vec3* out;
    DEV void operator()(int i) const { out[i] = from[i] * (1.0f - t) + to[i] * t; }
};
struct RefitNode {
    BvhNode* nodes; const Face* tris; const vec3* x; int first;
    DEV void operator()(int k) const {
        BvhNode& n = nodes[first + k];
        if (n.left < 0) {
            int t = ~n.left;
            n.lo = v3(1e30f); n.hi = v3(-1e30f);
            for (int i = t; i < t + n.right; i++) {
                vec3 a = x[tris[i].a], b = x[tris[i].b], c = x[tris[i].c];
                n.lo = vmin(n.lo, vmin(a, vmin(b, c)));
                n.hi = vmax(n.hi, vmax(a, vmax(b, c)));
            }
        } else {
            n.lo = vmin(nodes[n.left].lo, nodes[n.right].lo);
            n.hi = vmax(nodes[n.left].hi, nodes[n.right].hi);
        }
    }
};

HD float boxDistance2(const BvhNode& n, vec3 p) {
    vec3 d = vmax(vmax(n.lo - p, p - n.hi), v3(0.0f));
    return dot(d, d);
}
HD bool rayHitsBox(const BvhNode& n, vec3 p, vec3 inv) {     // for a ray with positive direction
    vec3 a = v3((n.lo.x - p.x) * inv.x, (n.lo.y - p.y) * inv.y, (n.lo.z - p.z) * inv.z);
    vec3 b = v3((n.hi.x - p.x) * inv.x, (n.hi.y - p.y) * inv.y, (n.hi.z - p.z) * inv.z);
    float t0 = fmax2(fmax2(a.x, a.y), fmax2(a.z, 0.0f)), t1 = fmin2(b.x, fmin2(b.y, b.z));
    return t0 <= t1 * 1.000001f + 1e-7f;
}

struct FindPlanes {
    const vec3 *points, *next, *current; const BvhNode* nodes; const Face* tris; int pieces;
    Plane* planes; int* count;

    DEV bool inside(int root, vec3 p) const {                // counts surface crossings along a ray
        const vec3 dir = v3(0.5377f, 0.6312f, 0.5590f), inv = v3(1.0f / 0.5377f, 1.0f / 0.6312f, 1.0f / 0.5590f);
        int stack[64], top = 0;
        bool odd = false;
        stack[top++] = root;
        while (top) {
            const BvhNode n = nodes[stack[--top]];
            if (!rayHitsBox(n, p, inv)) continue;
            if (n.left >= 0) { if (top < 62) { stack[top++] = n.left; stack[top++] = n.right; } continue; }
            for (int i = ~n.left; i < ~n.left + n.right; i++) {
                vec3 a = next[tris[i].a], e1 = next[tris[i].b] - a, e2 = next[tris[i].c] - a;
                vec3 q = cross(dir, e2);
                float det = dot(e1, q);
                if (det == 0.0f) continue;
                vec3 s = p - a;
                float u = dot(s, q) / det;
                if (u < 0.0f || u > 1.0f) continue;
                vec3 r = cross(s, e1);
                float v = dot(dir, r) / det;
                if (v < 0.0f || u + v > 1.0f) continue;
                if (dot(e2, r) / det > 0.0f) odd = !odd;
            }
        }
        return odd;
    }

    DEV void operator()(int i) const {
        const vec3 p = points[i];
        int found = 0;
        for (int root = 0; root < pieces && found < MAX_PLANES; root++) {
            float best = BODY_SEARCH * BODY_SEARCH;
            if (!(boxDistance2(nodes[root], p) < best)) continue;
            int stack[64], top = 0, face = -1;
            vec3 bary = v3(0.0f), point = p;
            stack[top++] = root;
            while (top) {
                const BvhNode n = nodes[stack[--top]];
                if (boxDistance2(n, p) >= best) continue;
                if (n.left >= 0) {
                    bool leftFirst = boxDistance2(nodes[n.left], p) <= boxDistance2(nodes[n.right], p);
                    if (top < 62) { stack[top++] = leftFirst ? n.right : n.left; stack[top++] = leftFirst ? n.left : n.right; }
                    continue;
                }
                for (int k = ~n.left; k < ~n.left + n.right; k++) {
                    vec3 w, q = closestOnTriangle(next[tris[k].a], next[tris[k].b], next[tris[k].c], p, w);
                    float d = dot(p - q, p - q);
                    if (d < best) { best = d; face = k; bary = w; point = q; }
                }
            }
            if (face < 0) continue;
            const Face f = tris[face];
            vec3 rel = p - point;
            float len = length(rel);
            Plane& out = planes[i * MAX_PLANES + found++];
            out.point = point;
            out.motion = (next[f.a] - current[f.a]) * bary.x + (next[f.b] - current[f.b]) * bary.y + (next[f.c] - current[f.c]) * bary.z;
            if (len > 1e-7f) out.normal = rel * ((inside(root, p) ? -1.0f : 1.0f) / len);
            else out.normal = normalizeOr(cross(next[f.b] - next[f.a], next[f.c] - next[f.a]), v3(0, 1, 0));
        }
        count[i] = found;
    }
};

struct PlaneGrad {
    const vec3 *x, *prev; const Plane* planes; const int* count; const float* friction; ContactParams c; vec3* grad;
    DEV void operator()(int i) const {
        vec3 g = v3(0.0f);
        for (int k = 0; k < count[i]; k++) {
            const Plane& p = planes[i * MAX_PLANES + k];
            float pen = c.radius - dot(x[i] - p.point, p.normal);
            if (!(pen > 0.0f)) continue;
            float load = contactLoad(pen, c);
            g += frictionGrad(x[i] - prev[i] - p.motion, p.normal, friction[i] * load, c.frictionEps) - p.normal * load;
        }
        grad[i] += g;
    }
};

// ---------------------------------------------------------------- stitches and attachments
struct StitchGrad {     // pulls x[i] towards the point at `ratio` between x[j] and x[k]
    const Stitch* stitches; float stiffness; const vec3* x; vec3* grad;
    DEV void operator()(int n) const {
        const Stitch s = stitches[n];
        vec3 f = ((x[s.i] - x[s.j]) - (x[s.k] - x[s.j]) * s.ratio) * stiffness;
        atomicAdd3(&grad[s.i], f);
        atomicAdd3(&grad[s.j], f * -(1.0f - s.ratio));
        atomicAdd3(&grad[s.k], f * -s.ratio);
    }
};
struct AttachmentTarget {   // a point that moves rigidly with a triangle of the body
    const Attachment* items; const vec3* body; vec3* target;
    DEV void operator()(int n) const {
        const Attachment& a = items[n];
        vec3 p0 = body[a.a], p1 = body[a.b], p2 = body[a.c];
        vec3 t = normalizeOr(p1 - p0, v3(1, 0, 0)), nrm = normalizeOr(cross(t, p2 - p0), v3(0, 1, 0)), b = cross(nrm, t);
        target[n] = p0 * a.weights.x + p1 * a.weights.y + p2 * a.weights.z + t * a.offset.x + b * a.offset.y + nrm * a.offset.z;
    }
};
struct AttachmentGrad {
    const Attachment* items; const vec3 *target, *x; float stiffness; vec3* grad;
    DEV void operator()(int n) const { atomicAdd3(&grad[items[n].vertex], (x[items[n].vertex] - target[n]) * stiffness); }
};

// ---------------------------------------------------------------- building the tree (CPU, once)
struct BvhBuild { std::vector<BvhNode> nodes; std::vector<Face> tris; std::vector<int> levels; int pieces = 0; };
BvhBuild buildBvh(const std::vector<Face>& faces, const vec3* x, int vertices);

}  // namespace nedo
