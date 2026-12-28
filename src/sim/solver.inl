// Implementation of the solver. Compiled by nvcc through solver.cu, or by the host compiler
// through solver_cpu.cpp for the CPU fallback build.
#include "solver.h"
#include "collision.h"
#include "meshbody.h"
#include "network.h"

#include <fstream>
#include <set>

#if NEDO_GPU
// Declared here instead of including cuda_gl_interop.h, which drags in the system GL headers.
extern "C" cudaError_t CUDARTAPI cudaGraphicsGLRegisterBuffer(struct cudaGraphicsResource** resource, unsigned int buffer,
                                                              unsigned int flags);
#endif

namespace nedo {

// ---------------------------------------------------------------- time stepping kernels
struct Predict {
    const vec3 *x, *velocity, *previousVelocity, *pinTarget; const uint8_t* pinned; const float* damping;
    float dt; vec3 gravity; vec3 *inertial, *target;
    DEV void operator()(int i) const {
        if (pinned[i]) { inertial[i] = target[i] = pinTarget[i]; return; }
        vec3 in = x[i] + velocity[i] * (dt * expf(-damping[i] * dt));
        inertial[i] = in;
        // Start from the part of gravity that was not resisted by contact in the last step.
        float g = length(gravity);
        float share = g > 0.0f ? clampf(dot(velocity[i] - previousVelocity[i], gravity) / (g * g * dt), 0.0f, 1.0f) : 0.0f;
        target[i] = in + gravity * (share * dt * dt);
    }
};
struct Propose {
    const vec3 *x, *direction, *logScale, *pinTarget; const int* group; const uint8_t* pinned; vec3* out;
    DEV void operator()(int i) const {
        if (pinned[i]) { out[i] = pinTarget[i]; return; }
        vec3 s = logScale[group[i]], d = direction[i];
        out[i] = x[i] + v3(expf(s.x) * d.x, expf(s.y) * d.y, expf(s.z) * d.z);
    }
};
struct MovePins {
    const int* ids; const vec3 *from, *to; float t; vec3 *target, *x;      // x may be null
    DEV void operator()(int k) const {
        vec3 p = from[k] * (1.0f - t) + to[k] * t;
        target[ids[k]] = p;
        if (x) x[ids[k]] = p;
    }
};
struct SaveHistory {
    const vec3 *before, *after, *raw; vec3 *lastGrad, *lastUpdate;
    DEV void operator()(int i) const { lastUpdate[i] = after[i] - before[i]; lastGrad[i] = raw[i]; }
};
struct ClampScale {
    vec3* logScale; float limit;
    DEV void operator()(int g) const { vec3& s = logScale[g]; s = vmin(s, v3(limit)); }
};
struct Finish {
    const vec3* candidate; float dt; vec3 *x, *velocity, *previousVelocity;
    DEV void operator()(int i) const {
        previousVelocity[i] = velocity[i];
        velocity[i] = (candidate[i] - x[i]) / dt;
        x[i] = candidate[i];
    }
};
struct SpeedCheck {
    const vec3* v; float* maxSpeed; int* bad;
    DEV void operator()(int i) const {
        float s = length(v[i]);
        if (s < 1e6f) atomicMaxPosF(maxSpeed, s); else atomicOrI(bad, 1);
    }
};
// ---------------------------------------------------------------- rendering kernels
struct FaceNormals {
    const Face* faces; const vec3* x; vec3* normal;
    DEV void operator()(int f) const {
        Face t = faces[f];
        vec3 n = cross(x[t.b] - x[t.a], x[t.c] - x[t.a]);
        atomicAdd3(&normal[t.a], n); atomicAdd3(&normal[t.b], n); atomicAdd3(&normal[t.c], n);
    }
};
struct SkinVertices {
    const int* ids; const float* weights; const vec3* x; vec3* out;
    DEV void operator()(int i) const {
        vec3 p = v3(0.0f);
        for (int k = 0; k < 4; k++) p += x[ids[4 * i + k]] * weights[4 * i + k];
        out[i] = p;
    }
};
struct PackVertices {
    const vec3 *x, *normal; RenderVertex* out;
    DEV void operator()(int i) const { out[i] = {x[i], normalizeOr(normal[i], v3(0, 1, 0))}; }
};

// ================================================================ Impl
struct Solver::Impl {
    SolverConfig cfg;
    World world;
    int n = 0, groups = 1;
    Buffer<float> weights;

    // state
    Buffer<vec3> x, velocity, previousVelocity, inertial, candidate, proposal, next, grad, raw, lastGrad, lastUpdate, direction, logScale;
    // constants
    Buffer<vec3> pinTarget;
    Buffer<uint8_t> pinned, selfCollide;
    Buffer<float> mass, friction, selfFriction, damping;
    Buffer<int> body, group, graphRow, graphCol, skipVtRow, skipVt, skipEeRow, skipEe, surfaceVerts, pinIds;
    Buffer<Triangle> triangles;
    Buffer<Hinge> hinges;
    Buffer<Tet> tets;
    Buffer<Face> faces;
    Buffer<Edge> edges;
    // network
    Buffer<float> h0, h1, pool;
    Buffer<GroupStats> groupStats;
    // collisions
    Buffer<vec3> reference, move;
    Buffer<float> fraction, scalarF;
    Buffer<int> cellCount, cellStart, cellCursor, itemsV, itemsE, counters;
    Buffer<Pair> pairsVT, pairsEE;
    Buffer<char> scanScratch;
    int numVT = 0, numEE = 0, searches = 0;
    float meanEdge = 0.02f;
    bool haveReference = false;
    // interaction
    Buffer<Collider> colliderBuf;
    std::vector<Collider> colliderFrom, colliderTo;
    Buffer<vec3> pinFrom, pinTo;
    std::vector<vec3> pinStart;
    bool pinsMove = false;
    // animated body, stitches and attachments
    Buffer<vec3> bodyFrames, bodyNow, bodyBefore, attachTarget;
    Buffer<BvhNode> bvhNodes;
    Buffer<Face> bvhTris, bodyFaces;
    Buffer<Plane> planes;
    Buffer<int> planeCount;
    Buffer<Stitch> stitches;
    Buffer<Attachment> attachments;
    std::vector<int> bvhLevels;
    int bvhPieces = 0, bodyVertices = 0;
    int steps = 0;
    Buffer<float> grabK;
    Buffer<vec3> grabTarget;
    vec3 grabMove{0, 0, 0}, grabGoal{0, 0, 0};
    bool grabbing = false;
    // rendering
    Buffer<vec3> normals;
    Buffer<RenderVertex> renderBuf;
    Buffer<int> skinIds;
    Buffer<float> skinWeights;
    Buffer<Face> skinFaces;
    Buffer<vec3> skinPos;
    std::vector<RenderVertex> renderHost;
#if NEDO_GPU
    cudaGraphicsResource* glResource[2] = {nullptr, nullptr};
#endif

    static void buildCsr(int n, const std::vector<Edge>& e, bool loops, Buffer<int>& row, Buffer<int>& col) {
        std::vector<std::set<int>> nb(n);
        for (Edge k : e) { nb[k.a].insert(k.b); nb[k.b].insert(k.a); }
        std::vector<int> r{0}, c;
        for (int i = 0; i < n; i++) {
            if (loops) nb[i].insert(i);
            c.insert(c.end(), nb[i].begin(), nb[i].end());
            r.push_back(static_cast<int>(c.size()));
        }
        if (c.empty()) c.push_back(0);
        row.upload(r);
        col.upload(c);
    }

    void load(const World& w, const SolverConfig& c) {
        cfg = c;
        world = w;
        n = static_cast<int>(w.position.size());
        groups = cfg.perBodyScale ? imax2(static_cast<int>(w.bodies.size()), 1) : 1;
        pinTarget.upload(w.position);
        pinned.upload(w.pinned);
        mass.upload(w.mass);
        friction.upload(w.friction);
        selfFriction.upload(w.selfFriction);
        damping.upload(w.damping);
        body.upload(w.body);
        group.upload(cfg.perBodyScale ? w.body : std::vector<int>(n, 0));
        selfCollide.upload(w.selfCollide);
        triangles.upload(w.triangles);
        hinges.upload(w.hinges);
        tets.upload(w.tets);
        faces.upload(w.faces);
        edges.upload(w.edges);
        buildCsr(n, w.graphEdges, true, graphRow, graphCol);
        Exclusions skip = buildExclusions(w, cfg.filterRings);
        uploadExclusions(skip);
        std::vector<int> ids;
        pinStart.clear();
        for (int i = 0; i < n; i++) if (w.pinned[i]) { ids.push_back(i); pinStart.push_back(w.position[i]); }
        pinIds.upload(ids);
        stitches.upload(w.stitches);
        loadBody();
        skinIds.upload(w.skinVertices);
        skinWeights.upload(w.skinWeights);
        skinFaces.upload(w.skinFaces);
        skinPos.resize(w.renderVertexCount());
        std::set<int> sv;
        double len = 0.0;
        for (Edge e : w.edges) { sv.insert(e.a); sv.insert(e.b); len += length(w.position[e.a] - w.position[e.b]); }
        meanEdge = w.edges.empty() ? 0.02f : static_cast<float>(len / w.edges.size());
        surfaceVerts.upload(std::vector<int>(sv.begin(), sv.end()));
        for (Buffer<vec3>* b : {&x, &velocity, &previousVelocity, &inertial, &candidate, &proposal, &next, &grad, &raw, &lastGrad,
                                &lastUpdate, &direction, &reference, &move, &grabTarget}) b->resize(n);
        const int drawn = imax2(w.renderVertexCount(), bodyVertices);
        normals.resize(drawn);
        renderBuf.resize(drawn);
        fraction.resize(n);
        grabK.resize(n);
        h0.resize(size_t(n) * W);
        h1.resize(size_t(n) * W);
        pool.resize(size_t(groups) * W);
        groupStats.resize(groups);
        logScale.resize(groups);
        scalarF.resize(1);
        counters.resize(4);
        int buckets = 1024;
        while (buckets < 2 * imax2(edges.size(), surfaceVerts.size())) buckets *= 2;
        cellCount.resize(buckets + 1);
        cellCursor.resize(buckets + 1);
        itemsV.resize(surfaceVerts.size());
        itemsE.resize(edges.size());
        pairsVT.resize(size_t(imax2(8 * n, 4096)));
        pairsEE.resize(size_t(imax2(24 * n, 8192)));
        if (cfg.restExclusion > 0.0f) excludeRestContacts(skip);
        reset();
    }
    void uploadExclusions(const Exclusions& e) {
        skipVtRow.upload(e.vtRow); skipVt.upload(e.vt); skipEeRow.upload(e.eeRow); skipEe.upload(e.ee);
    }
    // Finds all pairs closer than restExclusion in the starting shape and ignores them from then on.
    void excludeRestContacts(const Exclusions& base) {
        x.upload(world.position);
        const float radius = cfg.queryRadius;
        cfg.queryRadius = cfg.restExclusion;
        search(x);
        cfg.queryRadius = radius;
        std::vector<Pair> vt(numVT), ee(numEE);
        pairsVT.read(vt.data(), vt.size());
        pairsEE.read(ee.data(), ee.size());
        auto merge = [](const std::vector<int>& row, const std::vector<int>& col, const std::vector<Pair>& extra, std::vector<int>& outRow, std::vector<int>& outCol) {
            std::vector<std::vector<int>> rows(row.size() - 1);
            for (size_t r = 0; r + 1 < row.size(); r++) rows[r].assign(col.begin() + row[r], col.begin() + row[r + 1]);
            for (Pair p : extra) rows[p.a].push_back(p.b);
            outRow = {0};
            for (auto& r : rows) {
                std::sort(r.begin(), r.end());
                outCol.insert(outCol.end(), r.begin(), r.end());
                outRow.push_back(static_cast<int>(outCol.size()));
            }
        };
        Exclusions all;
        merge(base.vtRow, base.vt, vt, all.vtRow, all.vt);
        merge(base.eeRow, base.ee, ee, all.eeRow, all.ee);
        uploadExclusions(all);
    }

    // ---------------------------------------------------------------- animated body
    void loadBody() {
        bodyVertices = bvhPieces = 0;
        bvhLevels.clear();
        attachments.upload(world.animated ? world.attachments : std::vector<Attachment>());
        attachTarget.resize(attachments.size());
        if (!world.animated) return;
        const AnimatedBody& b = *world.animated;
        bodyVertices = b.vertexCount;
        bodyFrames.upload(b.frames);
        bodyFaces.upload(b.faces);
        BvhBuild tree = buildBvh(b.collisionFaces, b.frames.data(), b.vertexCount);
        bvhNodes.upload(tree.nodes);
        bvhTris.upload(tree.tris);
        bvhLevels = tree.levels;
        bvhPieces = tree.pieces;
        bodyNow.resize(bodyVertices);
        bodyBefore.resize(bodyVertices);
        planes.resize(size_t(n) * MAX_PLANES);
        planeCount.resize(n);
    }
    void poseBody(double t, Buffer<vec3>& out) {
        const AnimatedBody& b = *world.animated;
        const int count = static_cast<int>(b.times.size());
        t += b.times[0];
        int k = static_cast<int>(std::upper_bound(b.times.begin(), b.times.end(), t) - b.times.begin()) - 1;
        k = imax2(imin2(k, count - 2), 0);
        const int next = imin2(k + 1, count - 1);
        double span = b.times[next] - b.times[k];
        float f = span > 0.0 ? clampf(static_cast<float>((t - b.times[k]) / span), 0.0f, 1.0f) : 0.0f;
        parallelFor(bodyVertices, BlendFrames{bodyFrames.ptr() + size_t(k) * bodyVertices, bodyFrames.ptr() + size_t(next) * bodyVertices, f, out.ptr()});
    }
    void advanceBody() {
        if (!bodyVertices) return;
        bodyBefore.swap(bodyNow);
        poseBody((steps + 1) * double(cfg.dt), bodyNow);
        for (size_t l = bvhLevels.size() - 1; l-- > 0;)     // children first
            parallelFor(bvhLevels[l + 1] - bvhLevels[l], RefitNode{bvhNodes.ptr(), bvhTris.ptr(), bodyNow.ptr(), bvhLevels[l]});
        parallelFor(n, FindPlanes{x.ptr(), bodyNow.ptr(), bodyBefore.ptr(), bvhNodes.ptr(), bvhTris.ptr(), bvhPieces, planes.ptr(), planeCount.ptr()});
        parallelFor(attachments.size(), AttachmentTarget{attachments.ptr(), bodyNow.ptr(), attachTarget.ptr()});
    }

    void reset() {
        x.upload(world.position);
        candidate.upload(world.position);
        for (Buffer<vec3>* b : {&velocity, &previousVelocity}) b->zero();
        resetHistory();
        haveReference = false;
        numVT = numEE = 0;
        pinTarget.upload(world.position);
        pinFrom.upload(pinStart);
        pinTo.upload(pinStart);
        pinsMove = false;
        steps = 0;
        if (bodyVertices) poseBody(0.0, bodyNow);
        grabbing = false;
        grabK.zero();
        colliderFrom = colliderTo;
    }
    void resetHistory() {
        lastGrad.zero();
        lastUpdate.zero();
        direction.zero();
        logScale.upload(std::vector<vec3>(groups, v3(logf(1e-4f))));
    }

    int readInt(const Buffer<int>& b, int count = 1, int* out = nullptr) const {
        int v[4] = {0, 0, 0, 0};
        b.read(v, count);
        if (out) std::copy(v, v + count, out);
        return v[0];
    }

    // ---------------------------------------------------------------- network
    void runNetwork(const Buffer<vec3>& gradient) {
        groupStats.zero();
        pool.zero();
        parallelFor(n, NetPeak{gradient.ptr(), pinned.ptr(), group.ptr(), raw.ptr(), groupStats.ptr()});
        parallelFor(n, NetSquares{raw.ptr(), pinned.ptr(), group.ptr(), groupStats.ptr()});
        parallelFor(groups, NetRms{groupStats.ptr()});
        const int tiles = (n + TILE - 1) / TILE;
        parallelBlocks(tiles, NetEncode{weights.ptr(), n, raw.ptr(), lastGrad.ptr(), lastUpdate.ptr(), pinned.ptr(), group.ptr(),
                                        groupStats.ptr(), logScale.ptr(), h0.ptr()});
        parallelBlocks(tiles, NetNorm{weights.ptr(), n, h0.ptr(), h1.ptr()});
        parallelBlocks(tiles, NetMessage{weights.ptr(), n, h0.ptr(), h1.ptr(), graphRow.ptr(), graphCol.ptr(), group.ptr(),
                                         pool.ptr(), direction.ptr()});
        parallelBlocks(groups, NetScale{weights.ptr(), pool.ptr(), groupStats.ptr(), logScale.ptr()});
    }

    // ---------------------------------------------------------------- physics
    void computeGradient(const Buffer<vec3>& at, float dt) {
        ContactParams bc = cfg.bodyContact, sc = cfg.selfContact;
        bc.frictionEps = sc.frictionEps = cfg.frictionSpeed * dt;
        parallelFor(n, VertexGrad{at.ptr(), x.ptr(), inertial.ptr(), mass.ptr(), friction.ptr(), grabK.ptr(), grabTarget.ptr(), grabMove,
                                  grabbing, colliderBuf.ptr(), colliderBuf.size(), 1.0f / (dt * dt), cfg.gravity, bc, grad.ptr()});
        parallelFor(triangles.size(), StretchGrad{triangles.ptr(), at.ptr(), grad.ptr()});
        parallelFor(hinges.size(), BendGrad{hinges.ptr(), at.ptr(), grad.ptr()});
        parallelFor(tets.size(), TetGrad{tets.ptr(), at.ptr(), grad.ptr()});
        if (bodyVertices)
            parallelFor(n, PlaneGrad{at.ptr(), x.ptr(), planes.ptr(), planeCount.ptr(), friction.ptr(), bc, grad.ptr()});
        parallelFor(stitches.size(), StitchGrad{stitches.ptr(), world.stitchStiffness, at.ptr(), grad.ptr()});
        parallelFor(attachments.size(), AttachmentGrad{attachments.ptr(), attachTarget.ptr(), at.ptr(), world.attachmentStiffness, grad.ptr()});
        if (cfg.collisions) {
            parallelFor(numVT, ContactVT{pairsVT.ptr(), faces.ptr(), at.ptr(), x.ptr(), selfFriction.ptr(), sc, grad.ptr()});
            parallelFor(numEE, ContactEE{pairsEE.ptr(), edges.ptr(), at.ptr(), x.ptr(), selfFriction.ptr(), sc, cfg.edgeEps, grad.ptr()});
        }
    }

    // ---------------------------------------------------------------- collision search
    template <class P>
    Grid buildGrid(int count, P points, float cell, Buffer<int>& items) {
        Grid g{1.0f / cell, cellCount.size() - 2, nullptr, items.ptr()};
        cellCount.zero();
        parallelFor(count, GridCount<P>{points, g, cellCount.ptr()});
        exclusiveScan(cellCount, cellStart, scanScratch);
        cellCursor.copyFrom(cellStart);
        g.start = cellStart.ptr();
        parallelFor(count, GridFill<P>{points, g, cellCursor.ptr(), items.ptr()});
        return g;
    }
    void search(const Buffer<vec3>& at) {
        reference.copyFrom(at);
        haveReference = true;
        searches++;
        const vec3* p = reference.ptr();
        const float r = cfg.queryRadius, cell = fmax2(r, meanEdge);
        Topology topo{faces.ptr(), edges.ptr(), body.ptr(), selfCollide.ptr(), skipVtRow.ptr(), skipVt.ptr(), skipEeRow.ptr(), skipEe.ptr()};

        Grid g = buildGrid(surfaceVerts.size(), VertexPoints{p, surfaceVerts.ptr()}, cell, itemsV);
        for (;;) {   // repeats only if the pair buffer was too small
            counters.zero();
            parallelFor(faces.size(), FindVT{p, topo, g, surfaceVerts.ptr(), r, pairsVT.ptr(), pairsVT.size(), counters.ptr()});
            numVT = readInt(counters);
            if (numVT <= pairsVT.size()) break;
            pairsVT.resize(size_t(numVT) + numVT / 2);
        }
        scalarF.zero();
        parallelFor(edges.size(), MaxHalfEdge{p, edges.ptr(), scalarF.ptr()});
        float maxHalf = 0.0f;
        scalarF.read(&maxHalf, 1);
        maxHalf = fmin2(maxHalf, 8.0f * meanEdge);
        g = buildGrid(edges.size(), EdgePoints{p, edges.ptr()}, cell, itemsE);
        for (;;) {
            counters.zero();
            parallelFor(edges.size(), FindEE{p, topo, g, r, maxHalf, cfg.edgeEps, pairsEE.ptr(), pairsEE.size(), counters.ptr()});
            numEE = readInt(counters);
            if (numEE <= pairsEE.size()) break;
            pairsEE.resize(size_t(numEE) + numEE / 2);
        }
    }

    // ---------------------------------------------------------------- DAT
    // Moves from `from` towards `to` as far as is safe. Returns true if the pair list is used up.
    bool project(const Buffer<vec3>& from, const Buffer<vec3>& to, Buffer<vec3>& out) {
        parallelFor(n, DatInit{from.ptr(), to.ptr(), move.ptr(), fraction.ptr()});
        parallelFor(numVT, DatClip<true>{pairsVT.ptr(), faces.ptr(), edges.ptr(), from.ptr(), move.ptr(), cfg.datGamma, fraction.ptr()});
        parallelFor(numEE, DatClip<false>{pairsEE.ptr(), faces.ptr(), edges.ptr(), from.ptr(), move.ptr(), cfg.datGamma, fraction.ptr()});
        counters.zero();
        parallelFor(n, DatApply{from.ptr(), move.ptr(), reference.ptr(), fraction.ptr(), datBudget(), out.ptr(), counters.ptr()});
        return readInt(counters) != 0;
    }
    float datBudget() const { return 0.5f * cfg.datGamma * cfg.queryRadius; }

    // ---------------------------------------------------------------- one time step
    void placeColliders(float t0, float t1) {
        std::vector<Collider> now = colliderTo;
        for (size_t i = 0; i < now.size(); i++) {
            const Collider &p = colliderFrom[i], &q = colliderTo[i];
            now[i].a = p.a + (q.a - p.a) * t1;
            now[i].b = p.b + (q.b - p.b) * t1;
            now[i].da = (q.a - p.a) * (t1 - t0);
            now[i].db = (q.b - p.b) * (t1 - t0);
            now[i].spin = q.spin * (t1 - t0);
        }
        colliderBuf.upload(now);
        if (pinsMove)
            parallelFor(pinIds.size(), MovePins{pinIds.ptr(), pinFrom.ptr(), pinTo.ptr(), t1, pinTarget.ptr(), cfg.movePinsFirst ? x.ptr() : nullptr});
    }

    void substep() {
        const float dt = cfg.dt;
        advanceBody();
        parallelFor(n, Predict{x.ptr(), velocity.ptr(), previousVelocity.ptr(), pinTarget.ptr(), pinned.ptr(), damping.ptr(), dt,
                               cfg.gravity, inertial.ptr(), proposal.ptr()});
        if (cfg.collisions) {
            if (!haveReference) search(x);
            candidate.copyFrom(x);
            for (int k = 0; k < 8; k++) {
                bool refresh = project(candidate, proposal, next);
                candidate.swap(next);
                if (!refresh) break;
                search(candidate);
            }
        } else {
            candidate.copyFrom(proposal);
        }
        for (int it = 0; it < cfg.iterations; it++) {
            computeGradient(candidate, dt);
            runNetwork(grad);
            parallelFor(n, Propose{candidate.ptr(), direction.ptr(), logScale.ptr(), pinTarget.ptr(), group.ptr(), pinned.ptr(),
                                   proposal.ptr()});
            bool refresh = false;
            if (cfg.collisions) refresh = project(candidate, proposal, next);
            else next.swap(proposal);
            parallelFor(n, SaveHistory{candidate.ptr(), next.ptr(), raw.ptr(), lastGrad.ptr(), lastUpdate.ptr()});
            if (cfg.collisions) parallelFor(groups, ClampScale{logScale.ptr(), logf(datBudget())});
            candidate.swap(next);
            if (refresh) search(candidate);
        }
        parallelFor(n, Finish{candidate.ptr(), dt, x.ptr(), velocity.ptr(), previousVelocity.ptr()});
        steps++;
    }

    void step(int substeps) {
        searches = 0;
        // Limit how fast the mouse can pull, so that a quick flick does not tear the mesh.
        vec3 pull = grabGoal - grabMove;
        float maxPull = 3.0f * cfg.dt * substeps, len = length(pull);
        vec3 grabStart = grabMove, grabEnd = grabMove + pull * (len > maxPull ? maxPull / len : 1.0f);
        for (int s = 0; s < substeps; s++) {
            float t0 = s / float(substeps), t1 = (s + 1) / float(substeps);
            placeColliders(t0, t1);
            grabMove = grabStart + (grabEnd - grabStart) * t1;
            substep();
        }
        colliderFrom = colliderTo;
        for (Collider& c : colliderFrom) c.spin = v3(0.0f);
        for (Collider& c : colliderTo) c.spin = v3(0.0f);
        if (pinsMove) pinFrom.copyFrom(pinTo);
    }

    int fillRender(Stream stream, RenderVertex* out) {
        const vec3* p = x.ptr();
        const Buffer<Face>* f = &faces;
        int count = n;
        if (stream == ANIMATED_BODY) {
            p = bodyNow.ptr(); f = &bodyFaces; count = bodyVertices;
        } else if (skinIds.size()) {
            count = skinIds.size() / 4;
            parallelFor(count, SkinVertices{skinIds.ptr(), skinWeights.ptr(), x.ptr(), skinPos.ptr()});
            p = skinPos.ptr(); f = &skinFaces;
        }
        normals.zero();
        parallelFor(f->size(), FaceNormals{f->ptr(), p, normals.ptr()});
        parallelFor(count, PackVertices{p, normals.ptr(), out});
        return count;
    }
};

// ================================================================ public interface
BvhBuild buildBvh(const std::vector<Face>& faces, const vec3* x, int vertices) {
    // Split into connected pieces, since inside/outside is decided for each piece separately.
    std::vector<int> parent(vertices);
    for (int i = 0; i < vertices; i++) parent[i] = i;
    auto root = [&](int i) { while (parent[i] != i) i = parent[i] = parent[parent[i]]; return i; };
    for (Face f : faces) { parent[root(f.a)] = root(f.b); parent[root(f.b)] = root(f.c); }
    std::vector<std::vector<Face>> pieces;
    std::vector<int> pieceOf(vertices, -1);
    for (Face f : faces) {
        int& p = pieceOf[root(f.a)];
        if (p < 0) { p = static_cast<int>(pieces.size()); pieces.emplace_back(); }
        pieces[p].push_back(f);
    }
    BvhBuild out;
    out.pieces = static_cast<int>(pieces.size());
    struct Range { int begin, end; };
    std::vector<Range> level, next;
    for (auto& p : pieces) {
        int b = static_cast<int>(out.tris.size());
        out.tris.insert(out.tris.end(), p.begin(), p.end());
        level.push_back({b, static_cast<int>(out.tris.size())});
    }
    out.levels.push_back(0);
    while (!level.empty()) {       // breadth first, so that each level is contiguous
        int child = static_cast<int>(out.nodes.size() + level.size());
        next.clear();
        for (Range r : level) {
            BvhNode node{};
            if (r.end - r.begin <= 2) { node.left = ~r.begin; node.right = r.end - r.begin; }
            else {
                auto centre = [&](const Face& f) { return x[f.a] + x[f.b] + x[f.c]; };
                vec3 lo = v3(1e30f), hi = v3(-1e30f);
                for (int i = r.begin; i < r.end; i++) { lo = vmin(lo, centre(out.tris[i])); hi = vmax(hi, centre(out.tris[i])); }
                vec3 d = hi - lo;
                int axis = d.x >= d.y && d.x >= d.z ? 0 : d.y >= d.z ? 1 : 2, mid = (r.begin + r.end) / 2;
                std::nth_element(out.tris.begin() + r.begin, out.tris.begin() + mid, out.tris.begin() + r.end,
                                 [&](const Face& p, const Face& q) { vec3 a = centre(p), b = centre(q); return (&a.x)[axis] < (&b.x)[axis]; });
                node.left = child++;
                node.right = child++;
                next.push_back({r.begin, mid});
                next.push_back({mid, r.end});
            }
            out.nodes.push_back(node);
        }
        out.levels.push_back(static_cast<int>(out.nodes.size()));
        level.swap(next);
    }
    return out;
}

static std::vector<float> readWeights(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open weights file: " + path);
    if (f.tellg() != std::streamoff(NUM_WEIGHTS * sizeof(float)))
        throw std::runtime_error("weights file has the wrong size (expected 113574 floats): " + path);
    std::vector<float> w(NUM_WEIGHTS);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(w.data()), std::streamsize(w.size() * sizeof(float)));
    return w;
}

Solver::Solver(const std::string& file) : impl_(new Impl) {
#if NEDO_GPU
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count == 0)
        throw std::runtime_error(std::string("no usable CUDA GPU: ") + cudaGetErrorString(e != cudaSuccess ? e : cudaErrorNoDevice));
#endif
    impl_->weights.upload(arrangeWeights(readWeights(file)));
}
Solver::~Solver() { detachGLBuffers(); }
void Solver::load(const World& w, const SolverConfig& c) { impl_->load(w, c); }
SolverConfig& Solver::config() { return impl_->cfg; }
void Solver::setColliders(const std::vector<Collider>& c, bool teleport) {
    if (teleport || c.size() != impl_->colliderTo.size()) impl_->colliderFrom = c;
    impl_->colliderTo = c;
}
void Solver::setPinTargets(const std::vector<vec3>& t) {
    if (t.size() != impl_->pinStart.size()) throw std::runtime_error("setPinTargets: wrong number of targets");
    impl_->pinTo.upload(t);
    impl_->pinsMove = true;
}
float Solver::time() const { return impl_->steps * impl_->cfg.dt; }
void Solver::step(int substeps) { impl_->step(substeps); }
void Solver::reset() { impl_->reset(); }

void Solver::grab(int vertex, float radius, float stiffnessPerKg) {
    Impl& s = *impl_;
    std::vector<vec3> p = s.x.download();
    std::vector<float> k(s.n, 0.0f);
    for (int i = 0; i < s.n; i++) {
        float d = length(p[i] - p[vertex]);
        if (s.world.body[i] == s.world.body[vertex] && d < radius) k[i] = s.world.mass[i] * stiffnessPerKg * (1.0f - d / radius);
    }
    s.grabK.upload(k);
    s.grabTarget.upload(p);
    s.grabMove = s.grabGoal = v3(0.0f);
    s.grabbing = true;
}
void Solver::moveGrab(vec3 d) { impl_->grabGoal = d; }
void Solver::release() { impl_->grabbing = false; }
std::vector<vec3> Solver::positions() const { return impl_->x.download(); }

Stats Solver::stats() {
    Impl& s = *impl_;
    Stats out;
    s.scalarF.zero();
    s.counters.zero();
    parallelFor(s.n, SpeedCheck{s.velocity.ptr(), s.scalarF.ptr(), s.counters.ptr()});
    s.scalarF.read(&out.maxSpeed, 1);
    out.finite = s.readInt(s.counters) == 0;
    out.vertices = s.n;
    out.pairsVT = s.numVT;
    out.pairsEE = s.numEE;
    out.searches = s.searches;
    return out;
}

bool Solver::attachGLBuffer(Stream stream, unsigned glBuffer) {
#if NEDO_GPU
    cudaError_t e = cudaGraphicsGLRegisterBuffer(&impl_->glResource[stream], glBuffer, cudaGraphicsRegisterFlagsWriteDiscard);
    if (e == cudaSuccess) return true;
    impl_->glResource[stream] = nullptr;
    std::fprintf(stderr, "CUDA/OpenGL interop unavailable (%s); copying vertices through the CPU instead.\n", cudaGetErrorString(e));
    cudaGetLastError();
#else
    (void)stream;
    (void)glBuffer;
#endif
    return false;
}
void Solver::detachGLBuffers() {
#if NEDO_GPU
    for (cudaGraphicsResource*& r : impl_->glResource) {
        if (r) cudaGraphicsUnregisterResource(r);
        r = nullptr;
    }
#endif
}
void Solver::writeGLBuffer(Stream stream) {
#if NEDO_GPU
    RenderVertex* out = nullptr;
    size_t bytes = 0;
    cudaGraphicsResource** r = &impl_->glResource[stream];
    CUDA_CHECK(cudaGraphicsMapResources(1, r, 0));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&out), &bytes, *r));
    impl_->fillRender(stream, out);
    CUDA_CHECK(cudaGraphicsUnmapResources(1, r, 0));
#else
    (void)stream;
#endif
}
const std::vector<RenderVertex>& Solver::renderVertices(Stream stream) {
    int count = impl_->fillRender(stream, impl_->renderBuf.ptr());
    impl_->renderHost.resize(count);
    impl_->renderBuf.read(impl_->renderHost.data(), count);
    return impl_->renderHost;
}

std::string Solver::deviceName() {
#if NEDO_GPU
    int d = 0;
    cudaDeviceProp p;
    if (cudaGetDevice(&d) == cudaSuccess && cudaGetDeviceProperties(&p, d) == cudaSuccess) return p.name;
    return "unknown CUDA device";
#else
    return "CPU (fallback build)";
#endif
}

Solver::NetResult Solver::evaluateNetwork(const std::vector<vec3>& gradient, bool resetHistory) {
    Impl& s = *impl_;
    if (resetHistory) s.resetHistory();
    s.grad.upload(gradient);
    s.x.zero();
    s.runNetwork(s.grad);
    // Compare the raw network output, including pinned vertices.
    std::vector<vec3> dir = s.direction.download();
    vec3 ls;
    s.logScale.read(&ls, 1);
    for (vec3& d : dir) d = v3(expf(ls.x) * d.x, expf(ls.y) * d.y, expf(ls.z) * d.z);
    s.next.upload(dir);
    parallelFor(s.n, SaveHistory{s.x.ptr(), s.next.ptr(), s.raw.ptr(), s.lastGrad.ptr(), s.lastUpdate.ptr()});
    return {dir, ls};
}

}  // namespace nedo
