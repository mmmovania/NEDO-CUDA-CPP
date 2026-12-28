#include "world.h"
#include <array>
#include <map>
#include <set>

namespace nedo {
namespace {

using Key = std::pair<int, int>;
Key edgeKey(int a, int b) { return a < b ? Key{a, b} : Key{b, a}; }

std::vector<Edge> uniqueEdges(const std::vector<Key>& keys) {
    std::set<Key> s(keys.begin(), keys.end());
    std::vector<Edge> out;
    for (Key k : s) out.push_back({k.first, k.second});
    return out;
}

template <class T>
void append(std::vector<T>& to, const std::vector<T>& from) { to.insert(to.end(), from.begin(), from.end()); }

}  // namespace

int World::addCloth(const std::vector<vec3>& rest, const std::vector<Face>& tris, const ClothMaterial& m, vec3 color,
                    vec3 trim, const std::vector<vec3>* start) {
    const int base = static_cast<int>(position.size()), n = static_cast<int>(rest.size());
    const int id = static_cast<int>(bodies.size());
    bodies.push_back({base, n, static_cast<int>(faces.size()), static_cast<int>(tris.size()), true, color, trim});
    selfCollide.push_back(1);
    append(position, start ? *start : rest);
    uv.resize(2 * position.size(), 0.0f);
    mass.resize(base + n, 0.0f);
    friction.resize(base + n, m.friction);
    selfFriction.resize(base + n, m.selfFriction < 0.0f ? m.friction : m.selfFriction);
    damping.resize(base + n, m.damping);
    pinned.resize(base + n, 0);
    body.resize(base + n, id);

    const float bulk = m.area + m.stretch;
    const float slope = static_cast<float>((bulk * (1e-10 - 1.0) - m.stretch) / 2e-10);
    std::map<Key, std::vector<std::pair<int, int>>> sides;   // edge -> (face, opposite vertex)
    for (int f = 0; f < static_cast<int>(tris.size()); f++) {
        const Face t = tris[f];
        vec3 u = rest[t.b] - rest[t.a], v = rest[t.c] - rest[t.a], nrm = cross(u, v);
        float area = 0.5f * length(nrm);
        if (!(area > 1e-12f)) throw std::runtime_error("cloth triangle has zero area");
        // 2D rest coordinates: u lies along the first axis.
        vec3 e0 = u / length(u), e1 = cross(nrm / (2.0f * area), e0);
        float ux = dot(e0, u), vx = dot(e0, v), vy = dot(e1, v);
        // inverse of [[ux, vx], [0, vy]]
        triangles.push_back({base + t.a, base + t.b, base + t.c, 1.0f / ux, -vx / (ux * vy), 0.0f, 1.0f / vy, area,
                             m.stretch, bulk, slope});
        faces.push_back({base + t.a, base + t.b, base + t.c});
        for (int c : {t.a, t.b, t.c}) mass[base + c] += area * m.density / 3.0f;
        sides[edgeKey(t.a, t.b)].push_back({f, t.c});
        sides[edgeKey(t.b, t.c)].push_back({f, t.a});
        sides[edgeKey(t.c, t.a)].push_back({f, t.b});
    }
    for (auto& [k, s] : sides) {
        if (s.size() > 2) throw std::runtime_error("a cloth edge belongs to more than two triangles");
        edges.push_back({base + k.first, base + k.second});
        graphEdges.push_back(edges.back());
        if (s.size() == 2) {
            float len = length(rest[k.second] - rest[k.first]);
            hinges.push_back({base + s[0].second, base + s[1].second, base + k.first, base + k.second, m.bend * len});
        }
    }
    return id;
}

int World::addSoftBody(const std::vector<vec3>& rest, const std::vector<int>& cells, const SoftMaterial& m, vec3 color,
                       const std::vector<vec3>* start, const std::vector<float>* density, const std::vector<float>* stiffness) {
    const int base = static_cast<int>(position.size()), n = static_cast<int>(rest.size());
    const int id = static_cast<int>(bodies.size());
    append(position, start ? *start : rest);
    uv.resize(2 * position.size(), 0.0f);
    mass.resize(base + n, 0.0f);
    friction.resize(base + n, m.friction);
    selfFriction.resize(base + n, m.friction);
    damping.resize(base + n, m.damping);
    pinned.resize(base + n, 0);
    body.resize(base + n, id);

    const float mu = m.young / (2.0f * (1.0f + m.poisson));
    const float lam = m.young * m.poisson / ((1.0f + m.poisson) * (1.0f - 2.0f * m.poisson)) + (m.lameShift ? mu : 0.0f);
    std::map<std::array<int, 3>, std::pair<int, Face>> boundary;
    std::vector<Key> all, surface;
    for (size_t q = 0; q < cells.size(); q += 4) {
        const int a = cells[q], b = cells[q + 1], c = cells[q + 2], d = cells[q + 3];
        vec3 e0 = rest[b] - rest[a], e1 = rest[c] - rest[a], e2 = rest[d] - rest[a];
        float det = dot(e0, cross(e1, e2));
        if (!(det > 0.0f)) throw std::runtime_error("tetrahedron has non-positive volume");
        vec3 r0 = cross(e1, e2) / det, r1 = cross(e2, e0) / det, r2 = cross(e0, e1) / det;   // rows of the inverse
        Tet t{base + a, base + b, base + c, base + d, {r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z}, det / 6.0f, mu, lam};
        if (stiffness) { t.mu *= (*stiffness)[q / 4]; t.lam *= (*stiffness)[q / 4]; }
        const float rho = density ? (*density)[q / 4] : m.density;
        tets.push_back(t);
        const int v[4] = {a, b, c, d};
        for (int i = 0; i < 4; i++) {
            mass[base + v[i]] += t.volume * rho / 4.0f;
            for (int j = i + 1; j < 4; j++) all.push_back(edgeKey(base + v[i], base + v[j]));
        }
        for (Face f : {Face{a, c, b}, Face{a, d, c}, Face{a, b, d}, Face{b, c, d}}) {
            std::array<int, 3> k{f.a, f.b, f.c};
            std::sort(k.begin(), k.end());
            auto& e = boundary[k];
            e.first++;
            e.second = {base + f.a, base + f.b, base + f.c};
        }
    }
    const int firstFace = static_cast<int>(faces.size());
    for (auto& [k, e] : boundary) {
        if (e.first != 1) continue;
        Face f = e.second;
        faces.push_back(f);
        surface.push_back(edgeKey(f.a, f.b));
        surface.push_back(edgeKey(f.b, f.c));
        surface.push_back(edgeKey(f.c, f.a));
    }
    append(edges, uniqueEdges(surface));
    append(graphEdges, uniqueEdges(all));
    bodies.push_back({base, n, firstFace, static_cast<int>(faces.size()) - firstFace, false, color, color});
    selfCollide.push_back(0);   // compact shapes cannot reach themselves
    return id;
}

ClothGrid makeClothGrid(float width, float depth, int nx, int nz, vec3 centre, float degrees) {
    ClothGrid g;
    const float c = cosf(degrees * 0.0174532925f), s = sinf(degrees * 0.0174532925f);
    for (int i = 0; i < nx; i++)
        for (int j = 0; j < nz; j++) {
            float u = i / float(nx - 1), v = j / float(nz - 1), x = (u - 0.5f) * width, z = (v - 0.5f) * depth;
            g.vertices.push_back(centre + v3(c * x + s * z, 0.0f, -s * x + c * z));
            g.uv.push_back(u);
            g.uv.push_back(v);
        }
    for (int i = 0; i + 1 < nx; i++)
        for (int j = 0; j + 1 < nz; j++) {
            int a = i * nz + j, b = a + nz;
            if ((i + j) & 1) { g.faces.push_back({a, b + 1, b}); g.faces.push_back({a, a + 1, b + 1}); }
            else { g.faces.push_back({a, a + 1, b}); g.faces.push_back({b, a + 1, b + 1}); }
        }
    return g;
}

TetMesh makeTetGrid(int nx, int ny, int nz, float cell) {
    TetMesh m;
    auto id = [=](int x, int y, int z) { return (x * (ny + 1) + y) * (nz + 1) + z; };
    for (int x = 0; x <= nx; x++) for (int y = 0; y <= ny; y++) for (int z = 0; z <= nz; z++)
        m.vertices.push_back(v3(float(x), float(y), float(z)) * cell);
    // Six tetrahedra per cube, one per ordering of the axes (Kuhn subdivision).
    static const int order[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (int x = 0; x < nx; x++) for (int y = 0; y < ny; y++) for (int z = 0; z < nz; z++)
        for (auto& o : order) {
            int p[3] = {x, y, z}, t[4] = {id(x, y, z), 0, 0, 0};
            for (int k = 0; k < 3; k++) { p[o[k]]++; t[k + 1] = id(p[0], p[1], p[2]); }
            vec3 a = m.vertices[t[0]];
            if (dot(m.vertices[t[1]] - a, cross(m.vertices[t[2]] - a, m.vertices[t[3]] - a)) < 0.0f) std::swap(t[1], t[2]);
            m.tets.insert(m.tets.end(), t, t + 4);
        }
    return m;
}

TetMesh makeTetBox(vec3 size, int cells, vec3 centre) {
    TetMesh m = makeTetGrid(cells, cells, cells, 1.0f / cells);
    for (vec3& p : m.vertices) p = centre + v3((p.x - 0.5f) * size.x, (p.y - 0.5f) * size.y, (p.z - 0.5f) * size.z);
    return m;
}

TetMesh makeTetBall(float radius, int cells, vec3 centre) {
    TetMesh m = makeTetBox(v3(2.0f), cells, v3(0.0f));
    for (vec3& p : m.vertices) {   // smooth map from the cube [-1, 1]^3 to the unit ball
        float x = p.x * p.x, y = p.y * p.y, z = p.z * p.z;
        p = centre + v3(p.x * sqrtf(1 - y / 2 - z / 2 + y * z / 3), p.y * sqrtf(1 - z / 2 - x / 2 + z * x / 3),
                        p.z * sqrtf(1 - x / 2 - y / 2 + x * y / 3)) * radius;
    }
    for (size_t q = 0; q < m.tets.size(); q += 4) {
        vec3 a = m.vertices[m.tets[q]];
        vec3 e0 = m.vertices[m.tets[q + 1]] - a, e1 = m.vertices[m.tets[q + 2]] - a, e2 = m.vertices[m.tets[q + 3]] - a;
        if (dot(e0, cross(e1, e2)) < 0.0f) std::swap(m.tets[q + 1], m.tets[q + 2]);
    }
    return m;
}

Exclusions buildExclusions(const World& w, int rings) {
    const int n = static_cast<int>(w.position.size());
    // Vertices stitched exactly together count as one ("group"). A vertex stitched to the middle
    // of an edge is treated as lying on that edge.
    std::vector<int> group(n);
    for (int i = 0; i < n; i++) group[i] = i;
    auto root = [&](int i) { while (group[i] != i) i = group[i] = group[group[i]]; return i; };
    for (const Stitch& s : w.stitches) if (s.ratio == 0.0f || s.ratio == 1.0f) group[root(s.i)] = root(s.ratio == 0.0f ? s.j : s.k);
    for (int i = 0; i < n; i++) group[i] = root(i);
    std::map<Key, std::vector<int>> inserted;
    for (const Stitch& s : w.stitches) if (s.ratio > 0.0f && s.ratio < 1.0f) inserted[edgeKey(group[s.j], group[s.k])].push_back(group[s.i]);
    auto onEdge = [&](int a, int b, std::vector<int>& out) {
        if (inserted.empty()) return;
        auto it = inserted.find(edgeKey(a, b));
        if (it != inserted.end()) append(out, it->second);
    };
    auto unique = [](std::vector<int>& v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); };

    std::vector<std::vector<int>> edgeGroups(w.edges.size()), nearby(n), members(n), edgesAt(n);
    for (size_t e = 0; e < w.edges.size(); e++) {
        std::vector<int>& g = edgeGroups[e];
        g = {group[w.edges[e].a], group[w.edges[e].b]};
        onEdge(g[0], g[1], g);
        unique(g);
        for (int a : g) { edgesAt[a].push_back(static_cast<int>(e)); if (rings > 1) append(nearby[a], g); }
    }
    for (int i = 0; i < n; i++) { members[group[i]].push_back(i); nearby[i].push_back(i); unique(nearby[i]); }

    Exclusions out;
    std::vector<std::vector<int>> facesOf(n);
    std::vector<int> around, g;
    for (size_t f = 0; f < w.faces.size(); f++) {
        const int a = group[w.faces[f].a], b = group[w.faces[f].b], c = group[w.faces[f].c];
        g = {a, b, c};
        onEdge(a, b, g); onEdge(b, c, g); onEdge(c, a, g);
        around.clear();
        for (int k : g) append(around, nearby[k]);
        unique(around);
        for (int k : around) for (int v : members[k]) facesOf[v].push_back(static_cast<int>(f));
    }
    out.vtRow.push_back(0);
    for (auto& row : facesOf) { append(out.vt, row); out.vtRow.push_back(static_cast<int>(out.vt.size())); }
    out.eeRow.push_back(0);
    std::vector<int> row;
    for (size_t e = 0; e < w.edges.size(); e++) {
        around.clear();
        for (int k : edgeGroups[e]) append(around, nearby[k]);
        unique(around);
        row.clear();
        for (int k : around) for (int o : edgesAt[k]) if (o > static_cast<int>(e)) row.push_back(o);
        unique(row);
        append(out.ee, row);
        out.eeRow.push_back(static_cast<int>(out.ee.size()));
    }
    return out;
}

}  // namespace nedo
