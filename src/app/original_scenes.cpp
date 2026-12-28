// The example scenes of the NeDO repository, with the settings from its examples/configs/*.yaml.
// The recorded garments, bodies and meshes come from nedo-examples.zip, linked in NeDO's README.
#include <algorithm>
#include <numeric>
#include <random>
#include "npz.h"
#include "scenes.h"

namespace nedo {
namespace {
const char* const NAMES[NUM_ORIGINAL] = {
    "Two layers", "Basketball", "Breakdancing", "Jump", "Ballet", "Sphere", "Twist", "Franka", "Rumba", "Kick",
    "Squishy ball", "Teapot random", "Teapot flat", "Beam mass ratio", "Beam stiffness ratio"};

const vec3 PALETTE[] = {{0.72f, 0.09f, 0.07f}, {0.06f, 0.20f, 0.52f}, {0.88f, 0.52f, 0.08f}, {0.10f, 0.42f, 0.30f}, {0.42f, 0.14f, 0.46f}};

std::vector<vec3> toVec3(const NpyArray& a) {
    std::vector<float> f = a.floats();
    std::vector<vec3> v(f.size() / 3);
    for (size_t i = 0; i < v.size(); i++) v[i] = v3(f[3 * i], f[3 * i + 1], f[3 * i + 2]);
    return v;
}
std::vector<Face> toFaces(const NpyArray& a) {
    std::vector<Face> f(a.i.size() / 3);
    for (size_t i = 0; i < f.size(); i++) f[i] = {a.i[3 * i], a.i[3 * i + 1], a.i[3 * i + 2]};
    return f;
}
const NpyArray& need(const std::map<std::string, NpyArray>& m, const std::string& key) {
    auto it = m.find(key);
    if (it == m.end()) throw std::runtime_error("the example data has no array named " + key);
    return it->second;
}
void checkRange(const std::vector<int>& v, size_t limit, const char* what) {
    for (int i : v) if (i < 0 || size_t(i) >= limit) throw std::runtime_error(std::string("bad index in the example data: ") + what);
}

// Defaults of NeDO's config.yaml.
SolverConfig nedoDefaults() {
    SolverConfig c;
    c.iterations = 30;
    c.perBodyScale = false;
    c.bodyContact.bounded = c.selfContact.bounded = false;
    return c;
}
ClothMaterial nedoCloth(float density, float ke, float ka, float bend, float friction, float selfFriction) {
    ClothMaterial m;
    m.density = density; m.stretch = ke; m.area = ka; m.bend = bend;
    m.friction = friction; m.selfFriction = selfFriction; m.damping = 0.0f;
    return m;
}

struct Recording { bool body = true, handless = false; float stitch = 0, attach = 0; };

// Mirrors Scene.from_dir in nedo/scene.py.
void loadRecording(Scene& s, const std::string& dir, const ClothMaterial& m, const Recording& r) {
    auto g = loadNpz(dir + "/garment.npz", {"rest", "cloth_positions", "triangles", "component_id", "stitch_indices", "stitch_ratio",
                                            "cloth_vertex_ids", "body_vertex_ids", "barycentric", "local_offset"});
    std::vector<vec3> rest = toVec3(need(g, "rest")), start = toVec3(need(g, "cloth_positions"));
    std::vector<int> part = need(g, "component_id").i;
    const size_t n = rest.size();
    if (start.size() != n || part.size() != n) throw std::runtime_error("the garment arrays have different lengths");
    checkRange(need(g, "triangles").i, n, "triangles");
    std::vector<Face> faces = toFaces(need(g, "triangles"));
    std::stable_sort(faces.begin(), faces.end(), [&](Face a, Face b) { return part[a.a] < part[b.a]; });
    s.world.addCloth(rest, faces, m, v3(1), v3(1), &start);

    // One drawable body per garment, or a single one for garments sewn from many panels.
    World& w = s.world;
    const bool sewn = g.count("stitch_indices") && !need(g, "stitch_indices").i.empty();
    if (sewn) w.bodies[0].color = w.bodies[0].trim = PALETTE[0];
    else {
        w.bodies.clear();
        w.selfCollide.clear();
        for (size_t f = 0; f < faces.size();) {
            const int p = part[faces[f].a];
            size_t end = f;
            while (end < faces.size() && part[faces[end].a] == p) end++;
            vec3 c = PALETTE[w.bodies.size() % 5];
            w.bodies.push_back({0, int(n), int(f), int(end - f), true, c, c});
            w.selfCollide.push_back(1);
            f = end;
        }
        w.body.assign(n, 0);
    }
    if (sewn && r.stitch > 0) {
        const std::vector<int>& i = need(g, "stitch_indices").i;
        std::vector<float> ratio = need(g, "stitch_ratio").floats();
        checkRange(i, n, "stitch_indices");
        for (size_t k = 0; k < ratio.size() && 3 * k + 2 < i.size(); k++) w.stitches.push_back({i[3 * k], i[3 * k + 1], i[3 * k + 2], ratio[k]});
        w.stitchStiffness = r.stitch;
    }
    if (!r.body) return;

    auto b = loadNpz(dir + "/body.npz", {"vertices", "timestamps", "body_triangles", "body_triangles_without_hands"});
    auto a = std::make_shared<AnimatedBody>();
    const NpyArray& v = need(b, "vertices");
    a->times = need(b, "timestamps").f;
    if (v.shape.size() != 3 || a->times.empty() || v.shape[0] != a->times.size()) throw std::runtime_error("unexpected shape of the body recording");
    a->vertexCount = int(v.shape[1]);
    a->frames = toVec3(v);
    checkRange(need(b, "body_triangles").i, v.shape[1], "body_triangles");
    a->faces = toFaces(need(b, "body_triangles"));
    a->collisionFaces = a->faces;
    if (r.handless) {
        checkRange(need(b, "body_triangles_without_hands").i, v.shape[1], "body_triangles_without_hands");
        a->collisionFaces = toFaces(need(b, "body_triangles_without_hands"));
    }
    s.floorHeight = 1e9f;
    for (size_t f = 0; f < a->times.size(); f++) {
        vec3 lo = v3(1e9f), hi = v3(-1e9f);
        for (int i = 0; i < a->vertexCount; i++) { vec3 p = a->frames[f * a->vertexCount + i]; lo = vmin(lo, p); hi = vmax(hi, p); }
        s.cameraPath.push_back((lo + hi) * 0.5f);
        s.floorHeight = fmin2(s.floorHeight, lo.y);
    }
    s.duration = float(a->times.back() - a->times.front());
    s.cameraTarget = s.cameraPath[0];
    s.cameraDistance = 3.6f;
    s.cameraPitch = 0.12f;
    if (r.attach > 0 && g.count("cloth_vertex_ids")) {
        const std::vector<int>&c = need(g, "cloth_vertex_ids").i, &t = need(g, "body_vertex_ids").i;
        std::vector<vec3> bary = toVec3(need(g, "barycentric")), offset = toVec3(need(g, "local_offset"));
        checkRange(c, n, "cloth_vertex_ids");
        checkRange(t, v.shape[1], "body_vertex_ids");
        if (t.size() != 3 * c.size() || bary.size() != c.size() || offset.size() != c.size()) throw std::runtime_error("the attachment arrays have different lengths");
        for (size_t k = 0; k < c.size(); k++) w.attachments.push_back({c[k], t[3 * k], t[3 * k + 1], t[3 * k + 2], bary[k], offset[k]});
        w.attachmentStiffness = r.attach;
    }
    w.animated = a;
}
float quintic(float t) { t = clampf(t, 0, 1); return t * t * t * (t * (6 * t - 15) + 10); }
}  // namespace

const char* originalSceneName(int i) { return NAMES[i]; }

Scene makeOriginalScene(int index, const std::string& data) {
    Scene s;
    s.name = std::string("NeDO: ") + NAMES[index];
    SolverConfig& c = s.config = nedoDefaults();
    if (data.empty() && index != 5 && index < 13)
        throw std::runtime_error("this scene needs NeDO's example data.\nDownload nedo-examples.zip (link in README.md) and unpack it\nnext to the nedo-cuda-app folder, or use --data FOLDER.");
    switch (index) {
    case 0:
        c.bodyContact.radius = 0.005f; c.bodyContact.stiffness = 2000;
        c.iterations = 5; c.queryRadius = 0.008f; c.filterRings = 1;
        loadRecording(s, data + "/two-layers", nedoCloth(0.25f, 15, 25, 0.0005f, 0.7f, 0.8f), {});
        break;
    case 1:
        c.iterations = 20;
        loadRecording(s, data + "/basketball", nedoCloth(0.2f, 10, 20, 0.001f, 0.6f, 0.6f), {true, true, 0, 1000});
        break;
    case 2:
        c.bodyContact.radius = 0.003f; c.iterations = 15;
        loadRecording(s, data + "/breakdancing", nedoCloth(0.2f, 10, 20, 0.001f, 0.6f, 0.6f), {true, true, 0, 1000});
        break;
    case 3:
        c.bodyContact.radius = 0.008f; c.bodyContact.stiffness = 2000;
        c.iterations = 5; c.queryRadius = 0.01f; c.filterRings = 1;
        loadRecording(s, data + "/jump", nedoCloth(0.2f, 12, 20, 0.0003f, 0.3f, 0.5f), {});
        break;
    case 4:
        c.bodyContact.radius = 0.004f; c.iterations = 5; c.queryRadius = 0.007f;
        loadRecording(s, data + "/ballet", nedoCloth(0.25f, 12, 22, 0.0015f, 0.8f, 0.8f), {});
        break;
    case 5: {   // five sheets on a rotating sphere; generated, no data needed
        c.iterations = 15;
        const int n = 51, layers = 5;
        const float radius = 0.2f;
        for (int l = 0; l < layers; l++) {
            ClothGrid g = makeClothGrid(1.1f, 1.1f, n, n, v3(0, 2 * radius + 0.1f + l * 0.008f, 0), l * 18.0f);
            g.faces.clear();
            for (int i = 0; i + 1 < n; i++) for (int j = 0; j + 1 < n; j++) {
                int a = i * n + j, b = a + n;
                g.faces.push_back({a, b + 1, b});
                g.faces.push_back({a, a + 1, b + 1});
            }
            s.world.addCloth(g.vertices, g.faces, nedoCloth(0.4f, 20, 40, 0.003f, 0.6f, 0.6f), PALETTE[l], v3(0.92f, 0.80f, 0.58f));
            std::copy(g.uv.begin(), g.uv.end(), s.world.uv.end() - 2 * n * n);
        }
        Collider floor{}, ball{};
        floor.type = COLLIDER_PLANE; floor.friction = 10; floor.a = v3(0, 1, 0);
        ball.type = COLLIDER_SPHERE; ball.friction = 10; ball.radius = radius; ball.a = v3(0, radius, 0);
        s.colliders = {floor, ball};
        s.animate = [](float t, float frame, Motion& m) {   // one full turn between 2 s and 4 s
            m.colliders[1].spin = v3(0, 6.2831853f * (quintic((t - 2) / 2) - quintic((t - frame - 2) / 2)), 0);
        };
        s.duration = 6;
        break;
    }
    case 6: {
        c.gravity = v3(0); c.bodyContact.stiffness = 0; c.selfContact.radius = 0.0015f;
        c.iterations = 10; c.queryRadius = 0.002f; c.movePinsFirst = true;
        Recording r; r.body = false;
        loadRecording(s, data + "/twist", nedoCloth(0.4f, 50, 50, 0.005f, 0.2f, 0.2f), r);
        float lo = 1e9f, hi = -1e9f;
        for (vec3 p : s.world.position) { lo = fmin2(lo, p.y); hi = fmax2(hi, p.y); }
        std::vector<vec3> pins;
        for (size_t i = 0; i < s.world.position.size(); i++) {
            vec3 p = s.world.position[i];
            if (p.y - lo < 1e-5f || hi - p.y < 1e-5f) { s.world.pinned[i] = 1; pins.push_back(p); }
        }
        const float speed = 1.0471975512f, dt = c.dt;
        s.duration = 3 * 6.2831853f / speed;
        s.animate = [=](float t, float, Motion& m) {
            for (vec3 p : pins) {
                float a = (p.y > 0 ? 1.0f : -1.0f) * speed * clampf(t - dt, 0.0f, 3 * 6.2831853f / speed);
                m.pins.push_back(v3(p.x * cosf(a) + p.z * sinf(a), p.y, -p.x * sinf(a) + p.z * cosf(a)));
            }
        };
        s.cameraTarget = v3(0); s.cameraDistance = 2.8f; s.cameraYaw = 1.2f; s.cameraPitch = 0.1f; s.floorHeight = -0.9f;
        break;
    }
    case 7: {
        c.bodyContact.radius = 0.01f; c.bodyContact.stiffness = 650;
        c.selfContact.radius = 0.003f; c.selfContact.stiffness = 150; c.frictionSpeed = 0.02f;
        c.iterations = 5; c.queryRadius = 0.007f; c.filterRings = 1;
        ClothMaterial m = nedoCloth(0.25f, 18, 35, 0.0016f, 0.65f, 0.45f);
        m.damping = 6;
        loadRecording(s, data + "/franka", m, {});
        s.cameraPath.clear();                       // a fixed camera suits the robot
        s.duration += 2;
        s.cameraTarget = v3(-0.06f, 0.3f, 0.48f); s.cameraYaw = 3.14159f; s.cameraPitch = 0.588f; s.cameraDistance = 2.0f;
        break;
    }
    case 8:
        c.bodyContact.radius = 0.005f; c.bodyContact.stiffness = 2000; c.selfContact.radius = 0.001f;
        c.iterations = 5; c.queryRadius = 0.006f; c.filterRings = 1;
        loadRecording(s, data + "/rumba", nedoCloth(0.15f, 12, 25, 0.000004f, 0.5f, 0.6f), {true, false, 10, 0});
        break;
    case 9:
        c.iterations = 40;
        loadRecording(s, data + "/kick", nedoCloth(0.2f, 22, 41, 0.001f, 0.6f, 0.6f), {true, false, 1000, 1000});
        break;
    case 10: {
        c.iterations = 15; c.queryRadius = 0.005f; c.restExclusion = 0.0025f;
        auto z = loadNpz(data + "/squishy-ball/ball_e10.npz", {"vertices", "tets"});
        std::vector<vec3> x = toVec3(need(z, "vertices"));
        checkRange(need(z, "tets").i, x.size(), "tets");
        vec3 lo = v3(1e9f), hi = v3(-1e9f);
        for (vec3 p : x) { lo = vmin(lo, p); hi = vmax(hi, p); }
        const float scale = 0.3f / maxAbs(hi - lo), a = 20 * 0.0174532925f, b = 35 * 0.0174532925f;
        float bottom = 1e9f;
        for (vec3& p : x) {
            p = (p - (lo + hi) * 0.5f) * scale;
            p = v3(p.x, p.y * cosf(a) - p.z * sinf(a), p.y * sinf(a) + p.z * cosf(a));   // about X, then Z
            p = v3(p.x * cosf(b) - p.y * sinf(b), p.x * sinf(b) + p.y * cosf(b), p.z);
            bottom = fmin2(bottom, p.y);
        }
        for (vec3& p : x) p.y += 0.5f - bottom;
        SoftMaterial m;
        m.density = 1000; m.young = 100000; m.poisson = 0.4f; m.friction = 0.6f; m.damping = 0;
        s.world.addSoftBody(x, need(z, "tets").i, m, v3(0.85f, 0.16f, 0.34f));
        s.world.selfCollide[0] = 1;
        Collider floor{};
        floor.type = COLLIDER_PLANE; floor.friction = 10; floor.a = v3(0, 1, 0);
        s.colliders = {floor};
        s.duration = 4; s.cameraDistance = 1.7f; s.cameraPitch = 0.24f;
        break;
    }
    case 11: case 12: {
        const bool flat = index == 12;
        c.gravity = v3(0); c.collisions = false; c.bodyContact.stiffness = 0;
        c.dt = flat ? 1.0f / 120 : 1.0f / 300;
        c.iterations = flat ? 5 : 30;
        auto z = loadNpz(data + "/teapot/pot.npz", {"rest", "tets", "skin_tets", "skin_weights", "faces"});
        std::vector<vec3> rest = toVec3(need(z, "rest")), start = rest;
        checkRange(need(z, "tets").i, rest.size(), "tets");
        checkRange(need(z, "skin_tets").i, rest.size(), "skin_tets");
        if (flat) for (vec3& p : start) p.y = 0;
        else {   // the same kind of start as NeDO's, but not the same random numbers
            vec3 lo = v3(1e9f), hi = v3(-1e9f);
            for (vec3 p : rest) { lo = vmin(lo, p); hi = vmax(hi, p); }
            std::mt19937 rng(42);
            auto between = [&](float a, float b) { return a + (b - a) * float(rng() / 4294967296.0); };
            for (vec3& p : start) { p.x = between(lo.x, hi.x); p.y = between(lo.y, hi.y); p.z = between(lo.z, hi.z); }
        }
        SoftMaterial m;
        m.density = 1000; m.young = flat ? 10000.0f : 100000.0f; m.poisson = 0.3f; m.damping = flat ? 8.0f : 6.0f; m.lameShift = false;
        World& w = s.world;
        w.addSoftBody(rest, need(z, "tets").i, m, v3(0.75f, 0.42f, 0.16f), &start);
        w.skinVertices = need(z, "skin_tets").i;
        w.skinWeights = need(z, "skin_weights").floats();
        w.skinFaces = toFaces(need(z, "faces"));
        checkRange(need(z, "faces").i, w.skinVertices.size() / 4, "faces");
        w.bodies[0].firstFace = 0;
        w.bodies[0].faceCount = int(w.skinFaces.size());
        s.duration = 4; s.cameraTarget = v3(0); s.cameraDistance = 0.55f; s.cameraYaw = 0.12f; s.cameraPitch = 0.25f; s.floorHeight = -0.11f;
        break;
    }
    default: {
        const bool vertical = index == 13;
        c.dt = 1.0f / 120; c.iterations = 15; c.collisions = false; c.bodyContact.stiffness = 0;
        TetMesh t = makeTetGrid(16, 2, 2, 0.025f);
        std::vector<float> density, stiffness;
        for (size_t q = 0; q < t.tets.size(); q += 4) {
            float x = 0;
            for (int k = 0; k < 4; k++) x += t.vertices[t.tets[q + k]].x / 4;
            const bool odd = int(floorf(x / 0.05f)) % 2 != 0;
            density.push_back(vertical ? (odd ? 1000.0f : 10.0f) : 1000.0f);
            stiffness.push_back(vertical ? 1.0f : (odd ? 100.0f : 1.0f));
        }
        std::vector<uint8_t> pin;
        for (vec3& p : t.vertices) { pin.push_back(p.x < 1e-6f); if (vertical) p = v3(p.y, -p.x, p.z); }
        SoftMaterial m;
        m.young = vertical ? 100000.0f : 10000.0f; m.poisson = 0.3f; m.damping = 8; m.lameShift = false;
        s.world.addSoftBody(t.vertices, t.tets, m, v3(0.10f, 0.45f, 0.42f), nullptr, &density, &stiffness);
        s.world.pinned = pin;
        s.duration = 4; s.cameraYaw = vertical ? 0.25f : 0.15f; s.cameraPitch = 0.08f; s.cameraDistance = 1.1f; s.floorHeight = -0.55f;
        s.cameraTarget = vertical ? v3(0.025f, -0.22f, 0.025f) : v3(0.18f, -0.18f, 0.025f);
        break;
    }
    }
    return s;
}
}  // namespace nedo
