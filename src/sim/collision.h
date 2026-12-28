// Self/inter-body collision: spatial-hash pair search, contact gradients, and
// Divide-and-Truncate (DAT), which shortens moves that would pass through other surfaces.
// DAT and the separators are adapted from Newton via NeDO (nedo/collision/{dat,separators}.py):
//   Copyright (c) 2025-2026 The Newton Developers, SPDX-License-Identifier: Apache-2.0
#pragma once
#include "energy.h"

namespace nedo {

constexpr float SMALL_LEN = 1e-9f;
constexpr float FP32_EPS = 1.1920929e-7f;

// ---------------------------------------------------------------- closest points
HD vec3 closestOnSegment(vec3 p, vec3 a, vec3 b, float& t) {
    vec3 d = b - a;
    float dd = dot(d, d);
    t = dd > 0.0f ? clampf(dot(p - a, d) / dd, 0.0f, 1.0f) : 0.0f;
    return a + d * t;
}
// Returns the closest point; bary receives its (u, v, w) weights for (a, b, c).
HD vec3 closestOnTriangle(vec3 a, vec3 b, vec3 c, vec3 p, vec3& bary) {
    vec3 ab = b - a, ac = c - a, n = cross(ab, ac);
    float area2 = dot(n, n);
    if (area2 > 0.0f) {
        vec3 ap = p - a;
        float v = dot(cross(ap, ac), n) / area2, w = dot(cross(ab, ap), n) / area2, u = 1.0f - v - w;
        if (u >= 0.0f && v >= 0.0f && w >= 0.0f) { bary = v3(u, v, w); return a + ab * v + ac * w; }
    }
    float t;
    vec3 best = closestOnSegment(p, a, b, t);
    bary = v3(1.0f - t, t, 0.0f);
    float d2 = dot(p - best, p - best);
    vec3 q = closestOnSegment(p, b, c, t);
    float e2 = dot(p - q, p - q);
    if (e2 < d2) { d2 = e2; best = q; bary = v3(0.0f, 1.0f - t, t); }
    q = closestOnSegment(p, c, a, t);
    e2 = dot(p - q, p - q);
    if (e2 < d2) { best = q; bary = v3(t, 0.0f, 1.0f - t); }
    return best;
}
// Segments p-q and c-d. Returns (p + s(q-p)) - (c + t(d-c)).
HD vec3 closestEdgeEdge(vec3 p, vec3 q, vec3 c, vec3 d, float eps, float& s, float& t) {
    vec3 u = q - p, v = d - c, r = p - c;
    float a = dot(u, u), e = dot(v, v), f = dot(v, r), k = dot(u, r), b = dot(u, v);
    s = t = 0.0f;
    if (a <= eps && e <= eps) {
    } else if (a <= eps) { t = clampf(f / e, 0.0f, 1.0f);
    } else if (e <= eps) { s = clampf(-k / a, 0.0f, 1.0f);
    } else {
        float den = a * e - b * b;
        s = den > 0.0f ? clampf((b * f - k * e) / den, 0.0f, 1.0f) : 0.0f;
        t = (b * s + f) / e;
        if (t < 0.0f) { t = 0.0f; s = clampf(-k / a, 0.0f, 1.0f); }
        else if (t > 1.0f) { t = 1.0f; s = clampf((b - k) / a, 0.0f, 1.0f); }
    }
    return (p + u * s) - (c + v * t);
}

// ---------------------------------------------------------------- spatial hash
struct Pair { int a, b; };      // (vertex, face) or (edge, edge)
struct Cell { int x, y, z; };
struct Grid {
    float inv; int mask; const int *start, *items;
    HD Cell cell(vec3 p) const { return {(int)floorf(p.x * inv), (int)floorf(p.y * inv), (int)floorf(p.z * inv)}; }
    HD int bucket(Cell c) const {
        uint32_t h = (uint32_t)c.x * 73856093u ^ (uint32_t)c.y * 19349663u ^ (uint32_t)c.z * 83492791u;
        h ^= h >> 15;
        return (int)(h & (uint32_t)mask);
    }
};
struct VertexPoints { const vec3* x; const int* ids; HD vec3 operator()(int i) const { return x[ids[i]]; } };
struct EdgePoints { const vec3* x; const Edge* edges; HD vec3 operator()(int i) const { return (x[edges[i].a] + x[edges[i].b]) * 0.5f; } };

template <class P> struct GridCount { P point; Grid g; int* count; DEV void operator()(int i) const { atomicAddI(&count[g.bucket(g.cell(point(i)))], 1); } };
template <class P> struct GridFill {
    P point; Grid g; int *cursor, *items;
    DEV void operator()(int i) const { items[atomicAddI(&cursor[g.bucket(g.cell(point(i)))], 1)] = i; }
};
struct MaxHalfEdge { const vec3* x; const Edge* edges; float* out; DEV void operator()(int i) const { atomicMaxPosF(out, 0.5f * length(x[edges[i].b] - x[edges[i].a])); } };

struct Topology {
    const Face* faces; const Edge* edges;
    const int* body; const uint8_t* selfCollide;                 // per vertex, per body
    const int *skipVtRow, *skipVt, *skipEeRow, *skipEe;          // sorted neighbours to ignore: faces per vertex, edges per edge
    HD bool allowed(int u, int v) const { return body[u] != body[v] || selfCollide[body[u]]; }
    HD static bool contains(const int* row, const int* col, int r, int value) {
        int lo = row[r], hi = row[r + 1];
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (col[mid] == value) return true;
            if (col[mid] < value) lo = mid + 1; else hi = mid;
        }
        return false;
    }
};

DEV void appendPair(Pair* out, int cap, int* count, Pair p) {
    int slot = atomicAddI(count, 1);
    if (slot < cap) out[slot] = p;
}

struct FindVT {
    const vec3* x; Topology topo; Grid g; const int* ids; float radius; Pair* out; int cap; int* count;
    DEV void operator()(int f) const {
        Face t = topo.faces[f];
        vec3 a = x[t.a], b = x[t.b], c = x[t.c];
        vec3 r = v3(radius + 1e-6f);
        vec3 lo = vmin(a, vmin(b, c)) - r, hi = vmax(a, vmax(b, c)) + r;
        if (!(maxAbs(lo) < 1e4f && maxAbs(hi) < 1e4f)) return;
        Cell cl = g.cell(lo), ch = g.cell(hi);
        for (int cz = cl.z; cz <= ch.z; cz++) for (int cy = cl.y; cy <= ch.y; cy++) for (int cx = cl.x; cx <= ch.x; cx++) {
            int h = g.bucket({cx, cy, cz});
            for (int e = g.start[h]; e < g.start[h + 1]; e++) {
                int v = ids[g.items[e]];
                vec3 p = x[v];
                Cell q = g.cell(p);                 // other cells can share this bucket
                if (q.x != cx || q.y != cy || q.z != cz) continue;
                if (p.x < lo.x || p.y < lo.y || p.z < lo.z || p.x > hi.x || p.y > hi.y || p.z > hi.z) continue;
                if (!topo.allowed(v, t.a)) continue;
                vec3 w, d = p - closestOnTriangle(a, b, c, p, w);
                if (dot(d, d) < radius * radius && !Topology::contains(topo.skipVtRow, topo.skipVt, v, f)) appendPair(out, cap, count, {v, f});
            }
        }
    }
};
struct FindEE {
    const vec3* x; Topology topo; Grid g; float radius, maxHalf, edgeEps; Pair* out; int cap; int* count;
    DEV void operator()(int i) const {
        Edge e0 = topo.edges[i];
        vec3 a0 = x[e0.a], a1 = x[e0.b];
        vec3 r = v3(radius + 1e-6f), lo = vmin(a0, a1) - r, hi = vmax(a0, a1) + r;
        if (!(maxAbs(lo) < 1e4f && maxAbs(hi) < 1e4f)) return;
        Cell cl = g.cell(lo - v3(maxHalf)), ch = g.cell(hi + v3(maxHalf));
        for (int cz = cl.z; cz <= ch.z; cz++) for (int cy = cl.y; cy <= ch.y; cy++) for (int cx = cl.x; cx <= ch.x; cx++) {
            int h = g.bucket({cx, cy, cz});
            for (int e = g.start[h]; e < g.start[h + 1]; e++) {
                int j = g.items[e];
                if (j <= i) continue;
                Edge e1 = topo.edges[j];
                vec3 b0 = x[e1.a], b1 = x[e1.b];
                vec3 elo = vmin(b0, b1), ehi = vmax(b0, b1);
                if (ehi.x < lo.x || ehi.y < lo.y || ehi.z < lo.z || elo.x > hi.x || elo.y > hi.y || elo.z > hi.z) continue;
                Cell q = g.cell((b0 + b1) * 0.5f);
                if (q.x != cx || q.y != cy || q.z != cz) continue;
                if (!topo.allowed(e0.a, e1.a)) continue;
                float s, t;
                vec3 d = closestEdgeEdge(a0, a1, b0, b1, edgeEps, s, t);
                if (dot(d, d) < radius * radius && !Topology::contains(topo.skipEeRow, topo.skipEe, i, j)) appendPair(out, cap, count, {i, j});
            }
        }
    }
};

// ---------------------------------------------------------------- contact gradients
// Cheap test that skips most candidate pairs: are two boxes at least r apart along some axis?
HD bool boxesApart(vec3 lo0, vec3 hi0, vec3 lo1, vec3 hi1, float r) {
    return lo0.x - hi1.x >= r || lo1.x - hi0.x >= r || lo0.y - hi1.y >= r || lo1.y - hi0.y >= r || lo0.z - hi1.z >= r || lo1.z - hi0.z >= r;
}
struct ContactVT {
    const Pair* pairs; const Face* faces; const vec3 *x, *prev; const float* friction; ContactParams c; vec3* grad;
    DEV void operator()(int i) const {
        int v = pairs[i].a; Face f = faces[pairs[i].b];
        const vec3 p = x[v], a = x[f.a], b = x[f.b], q = x[f.c];
        if (boxesApart(p, p, vmin(a, vmin(b, q)), vmax(a, vmax(b, q)), c.radius)) return;
        vec3 w, d = p - closestOnTriangle(a, b, q, p, w);
        float dist = length(d);
        if (dist <= SMALL_LEN || dist >= c.radius) return;
        vec3 n = d / dist;
        float load = contactLoad(c.radius - dist, c);
        vec3 rel = (x[v] - prev[v]) - (x[f.a] - prev[f.a]) * w.x - (x[f.b] - prev[f.b]) * w.y - (x[f.c] - prev[f.c]) * w.z;
        vec3 g = frictionGrad(rel, n, fmin2(friction[v], friction[f.a]) * load, c.frictionEps) - n * load;
        atomicAdd3(&grad[v], g);
        atomicAdd3(&grad[f.a], g * -w.x);
        atomicAdd3(&grad[f.b], g * -w.y);
        atomicAdd3(&grad[f.c], g * -w.z);
    }
};
struct ContactEE {
    const Pair* pairs; const Edge* edges; const vec3 *x, *prev; const float* friction; ContactParams c; float edgeEps; vec3* grad;
    DEV void operator()(int i) const {
        Edge a = edges[pairs[i].a], b = edges[pairs[i].b];
        const vec3 a0 = x[a.a], a1 = x[a.b], b0 = x[b.a], b1 = x[b.b];
        if (boxesApart(vmin(a0, a1), vmax(a0, a1), vmin(b0, b1), vmax(b0, b1), c.radius)) return;
        float s, t;
        vec3 d = closestEdgeEdge(a0, a1, b0, b1, edgeEps, s, t);
        float dist = length(d);
        if (dist <= SMALL_LEN || dist >= c.radius) return;
        vec3 n = d / dist;
        float load = contactLoad(c.radius - dist, c);
        vec3 rel = (x[a.a] - prev[a.a]) * (1.0f - s) + (x[a.b] - prev[a.b]) * s
                 - (x[b.a] - prev[b.a]) * (1.0f - t) - (x[b.b] - prev[b.b]) * t;
        vec3 g = frictionGrad(rel, n, fmin2(friction[a.a], friction[b.a]) * load, c.frictionEps) - n * load;
        atomicAdd3(&grad[a.a], g * (1.0f - s));
        atomicAdd3(&grad[a.b], g * s);
        atomicAdd3(&grad[b.a], g * -(1.0f - t));
        atomicAdd3(&grad[b.b], g * -t);
    }
};

// ---------------------------------------------------------------- DAT: separating planes
HD float separationEps(float scale) { return fmax2(1e-6f, 4.0f * FP32_EPS * scale); }

struct Separator { vec3 n, support; float gap; };   // gap <= 0 means "not separated"

// Is there a gap between the P points and the N points along `axis`?
HD Separator certifyOriented(vec3 axis, const vec3* P, int np, const vec3* N, int nn) {
    float len = length(axis);
    if (len <= SMALL_LEN) return {v3(0.0f), N[0], 0.0f};
    vec3 n = axis / len, support = N[0];
    float lo = dot(n, P[0] - N[0]), hi = 0.0f;
    for (int i = 1; i < np; i++) lo = fmin2(lo, dot(n, P[i] - N[0]));
    for (int i = 1; i < nn; i++) { float d = dot(n, N[i] - N[0]); if (d > hi) { hi = d; support = N[i]; } }
    return {n, support, lo - hi};
}
HD Separator certify(vec3 axis, const vec3* P, int np, const vec3* N, int nn) {
    Separator s = certifyOriented(axis, P, np, N, nn);
    return s.gap > 0.0f ? s : certifyOriented(-axis, P, np, N, nn);
}
HD vec3 featureCross(vec3 u, vec3 v) {
    float uu = dot(u, u), vv = dot(v, v);
    if (uu <= SMALL_LEN * SMALL_LEN || vv <= SMALL_LEN * SMALL_LEN) return v3(0.0f);
    vec3 c = cross(u, v);
    float cc = dot(c, c);
    return cc <= 1e-8f * uu * vv ? v3(0.0f) : c / sqrtf(cc);
}
HD Separator separateVT(vec3 v, const vec3* T, float eps) {
    vec3 w;
    Separator best = certify(v - closestOnTriangle(T[0], T[1], T[2], v, w), &v, 1, T, 3);
    if (best.gap >= 2.0f * eps) return best;
    if (!(best.gap > 0.0f)) best.gap = 0.0f;
    vec3 fn = featureCross(T[1] - T[0], T[2] - T[0]);
    for (int i = 0; i < 4; i++) {
        vec3 axis = i == 0 ? fn : cross(fn, i == 1 ? T[1] - T[0] : i == 2 ? T[2] - T[0] : T[2] - T[1]);
        Separator s = certify(axis, &v, 1, T, 3);
        if (s.gap > best.gap) best = s;
    }
    return best;
}
HD vec3 segmentPoint(vec3 p, vec3 a, vec3 b) { float t; return closestOnSegment(p, a, b, t); }
HD Separator separateEE(const vec3* A, const vec3* B, float eps) {
    vec3 da = A[1] - A[0], db = B[1] - B[0];
    float s, t;
    vec3 axis0 = closestEdgeEdge(A[0], A[1], B[0], B[1], SMALL_LEN * SMALL_LEN, s, t);
    Separator best = certify(axis0, A, 2, B, 2);
    if (best.gap >= 2.0f * eps) return best;
    if (!(best.gap > 0.0f)) best.gap = 0.0f;
    float da2 = dot(da, da), db2 = dot(db, db);
    for (int i = 1; i < 8; i++) {
        vec3 axis = v3(0.0f);
        switch (i) {
            case 1: axis = featureCross(db, da); break;
            case 2: axis = A[0] - segmentPoint(A[0], B[0], B[1]); break;
            case 3: axis = A[1] - segmentPoint(A[1], B[0], B[1]); break;
            case 4: axis = segmentPoint(B[0], A[0], A[1]) - B[0]; break;
            case 5: axis = segmentPoint(B[1], A[0], A[1]) - B[1]; break;
            case 6: if (da2 > SMALL_LEN * SMALL_LEN) axis = axis0 - da * (dot(axis0, da) / da2); break;
            default: if (db2 > SMALL_LEN * SMALL_LEN) axis = axis0 - db * (dot(axis0, db) / db2); break;
        }
        Separator c = certify(axis, A, 2, B, 2);
        if (c.gap > best.gap) best = c;
    }
    return best;
}
// Put the plane between the two sides, giving more room to the side that moves more.
HD vec3 divisionPlane(const Separator& s, float posApproach, float negApproach, float eps) {
    float ratio = 0.5f;
    if (s.gap >= 2.0f * eps) {
        float total = posApproach + negApproach;
        if (total > 0.0f) ratio = negApproach / total;
        float lo = fmax2(0.05f, eps / s.gap);
        ratio = clampf(ratio, lo, 1.0f - lo);
    }
    return s.support + s.n * (ratio * s.gap);
}
// Fraction of the move dv that vertex v may make without crossing the plane.
HD float planeFraction(vec3 v, vec3 dv, vec3 n, vec3 plane, float gamma, float eps) {
    float s0 = dot(n, v - plane) - eps, s1 = s0 + dot(n, dv);
    if (s0 < 0.0f) return s1 >= s0 ? 1.0f : 0.0f;
    if (s1 >= 0.0f) return 1.0f;
    return clampf(s0 / (s0 - s1) * gamma, 0.0f, 1.0f);
}

struct DatInit {
    const vec3 *from, *to; vec3* move; float* fraction;
    DEV void operator()(int i) const { move[i] = to[i] - from[i]; fraction[i] = 1.0f; }
};

// Shared by vertex-triangle and edge-edge pairs: P is the first np points, N the rest.
HD bool canTouch(const vec3* p, const vec3* d, int np, float eps) {
    vec3 lo[2], hi[2]; float m[2] = {0.0f, 0.0f}, scale = 1.0f;
    for (int i = 0; i < 4; i++) {
        int s = i < np ? 0 : 1;
        bool first = i == 0 || i == np;
        lo[s] = first ? p[i] : vmin(lo[s], p[i]);
        hi[s] = first ? p[i] : vmax(hi[s], p[i]);
        m[s] = fmax2(m[s], length(d[i]));
        scale = fmax2(scale, maxAbs(p[i]));
    }
    if (m[0] == 0.0f && m[1] == 0.0f) return false;
    float pad = (m[0] + m[1] + 48.0f * eps) / 0.94f + 2e-5f * scale;
    return lo[0].x - hi[1].x <= pad && lo[1].x - hi[0].x <= pad && lo[0].y - hi[1].y <= pad &&
           lo[1].y - hi[0].y <= pad && lo[0].z - hi[1].z <= pad && lo[1].z - hi[0].z <= pad;
}
template <bool VT>
struct DatClip {
    const Pair* pairs; const Face* faces; const Edge* edges; const vec3 *x, *move; float gamma; float* fraction;
    DEV void operator()(int k) const {
        int id[4];
        constexpr int np = VT ? 1 : 2;
        if constexpr (VT) { Face f = faces[pairs[k].b]; id[0] = pairs[k].a; id[1] = f.a; id[2] = f.b; id[3] = f.c; }
        else { Edge a = edges[pairs[k].a], b = edges[pairs[k].b]; id[0] = a.a; id[1] = a.b; id[2] = b.a; id[3] = b.b; }
        vec3 p[4], d[4];
        float scale = 1.0f;
        for (int i = 0; i < 4; i++) { p[i] = x[id[i]]; d[i] = move[id[i]]; scale = fmax2(scale, maxAbs(p[i])); }
        float eps = separationEps(scale);
        if (!canTouch(p, d, np, eps)) return;
        Separator s;
        if constexpr (VT) s = separateVT(p[0], p + 1, eps); else s = separateEE(p, p + 2, eps);
        if (!(s.gap > 0.0f)) return;
        float pos = 0.0f, neg = 0.0f;
        for (int i = 0; i < 4; i++) { float m = dot(s.n, d[i]); if (i < np) pos = fmax2(pos, -m); else neg = fmax2(neg, m); }
        vec3 plane = divisionPlane(s, pos, neg, eps);
        for (int i = 0; i < 4; i++) {
            float f = planeFraction(p[i], d[i], i < np ? s.n : -s.n, plane, gamma, eps);
            if (f < 1.0f) atomicMinPosF(&fraction[id[i]], f);
        }
    }
};
// Apply the fractions, and keep every vertex close enough to the position where the pair
// list was built for that list to stay valid. Sets *refresh when the list must be rebuilt.
struct DatApply {
    const vec3 *from, *move, *reference; const float* fraction; float budget; vec3* out; int* refresh;
    DEV void operator()(int i) const {
        vec3 dir = move[i] * fraction[i], offset = from[i] - reference[i];
        float a = dot(dir, dir), b = 2.0f * dot(offset, dir), c = dot(offset, offset) - budget * budget;
        float t = 1.0f;
        if (length(offset + dir) > budget && a > 0.0f) {
            float disc = sqrtf(fmax2(b * b - 4.0f * a * c, 0.0f));
            float root = b >= 0.0f ? -2.0f * c / fmax2(b + disc, 1e-30f) : (-b + disc) / fmax2(2.0f * a, 1e-30f);
            t = clampf(root, 0.0f, 1.0f);
        }
        out[i] = from[i] + dir * t;
        if (t < 1.0f || length(out[i] - reference[i]) >= budget * (1.0f - 1e-6f)) atomicOrI(refresh, 1);
    }
};

}  // namespace nedo
