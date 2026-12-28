#include "scenes.h"
namespace nedo {
namespace {
Collider plane() { Collider c{}; c.type = COLLIDER_PLANE; c.friction = 0.6f; c.a = v3(0, 1, 0); return c; }
Collider sphere(vec3 centre, float radius, float friction = 0.6f) {
    Collider c{}; c.type = COLLIDER_SPHERE; c.friction = friction; c.radius = radius; c.a = centre; return c;
}
int addSheet(World& w, const ClothGrid& g, const ClothMaterial& m, vec3 color, vec3 trim, const std::vector<vec3>* start = nullptr) {
    int first = static_cast<int>(w.position.size()), id = w.addCloth(g.vertices, g.faces, m, color, trim, start);
    std::copy(g.uv.begin(), g.uv.end(), w.uv.begin() + 2 * first);
    return id;
}
void addTets(World& w, const TetMesh& t, const SoftMaterial& m, vec3 color) { w.addSoftBody(t.vertices, t.tets, m, color); }
float smooth(float t) { t = clampf(t, 0, 1); return t * t * (3 - 2 * t); }

const vec3 CREAM{0.92f, 0.80f, 0.58f}, RED{0.72f, 0.09f, 0.07f}, GOLD{0.88f, 0.52f, 0.08f}, BLUE{0.06f, 0.20f, 0.52f};
}  // namespace

static const char* const NAMES[NUM_BUILTIN] = {"Drape", "Three layers", "Jelly pile", "Curtain", "Trampoline"};
const char* sceneName(int i) { return i < NUM_BUILTIN ? NAMES[i] : originalSceneName(i - NUM_BUILTIN); }
int findScene(const std::string& key) {
    auto simple = [](const std::string& s) {
        std::string r;
        for (char c : s) if (c != ' ' && c != '-' && c != '_') r += static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c);
        return r;
    };
    if (!key.empty() && key.size() < 4 && key.find_first_not_of("0123456789") == std::string::npos) {
        int n = std::stoi(key);
        return n >= 1 && n <= NUM_SCENES ? n - 1 : -1;
    }
    for (int i = 0; i < NUM_SCENES; i++) if (simple(sceneName(i)) == simple(key)) return i;
    return -1;
}

Scene makeScene(int index, int res, const std::string& dataDir) {
    if (index >= NUM_BUILTIN) return makeOriginalScene(index - NUM_BUILTIN, dataDir);
    Scene s;
    s.name = NAMES[index];
    s.colliders.push_back(plane());
    ClothMaterial cloth;
    switch (index) {
    case 0: {
        const int n = res ? res : 61;
        s.colliders.push_back(sphere(v3(0, 0.28f, 0), 0.2f));
        addSheet(s.world, makeClothGrid(1.0f, 1.0f, n, n, v3(0, 0.56f, 0), 20), cloth, RED, CREAM);
        s.animate = [](float t, float, Motion& m) {
            float a = smooth((t - 2) / 2);
            m.colliders[1].a = v3(0.28f * a * sinf(1.6f * (t - 2)), 0.28f, 0.0f);
        };
        break;
    }
    case 1: {
        const int n = res ? res : 41;
        s.colliders.push_back(sphere(v3(0, 0.26f, 0), 0.2f));
        addSheet(s.world, makeClothGrid(0.94f, 0.94f, n, n, v3(0, 0.52f, 0), 0), cloth, BLUE, CREAM);
        addSheet(s.world, makeClothGrid(0.78f, 0.78f, n, n, v3(0, 0.535f, 0), 28), cloth, GOLD, RED);
        addSheet(s.world, makeClothGrid(0.60f, 0.60f, n, n, v3(0, 0.55f, 0), -15), cloth, RED, CREAM);
        s.animate = [](float t, float frame, Motion& m) {
            m.colliders[1].spin = v3(0, 2.2f * smooth((t - 2) / 1.5f) * smooth((6.5f - t) / 1.0f) * frame, 0);   // spin, then stop
        };
        break;
    }
    case 2: {
        const int n = res ? res : 6;
        SoftMaterial jelly, firm;
        firm.young = 60000;
        jelly.friction = firm.friction = 0.8f;
        s.colliders[0].friction = 0.8f;
        s.config.bodyContact.stiffness = 1e4f;   // heavier than cloth
        addTets(s.world, makeTetBox(v3(0.20f), n, v3(0, 0.13f, 0)), firm, v3(0.80f, 0.10f, 0.12f));
        addTets(s.world, makeTetBall(0.11f, n, v3(0.012f, 0.36f, 0.008f)), jelly, v3(0.95f, 0.50f, 0.06f));
        addTets(s.world, makeTetBox(v3(0.16f), n, v3(-0.01f, 0.58f, -0.01f)), jelly, v3(0.20f, 0.62f, 0.20f));
        addTets(s.world, makeTetBall(0.10f, n, v3(0.02f, 0.80f, 0.01f)), jelly, v3(0.30f, 0.16f, 0.72f));
        s.cameraTarget = v3(0, 0.22f, 0);
        s.cameraDistance = 1.7f;
        break;
    }
    case 3: {
        const int n = res ? res : 65;
        const float width = 1.1f, height = 0.7f;
        const int m = imax2(static_cast<int>(n * height / width), 2);
        ClothGrid g = makeClothGrid(width, height, n, m, v3(0));
        // Hang it upright and gathered into pleats. Walking along the curve keeps its length.
        std::vector<vec3> start;
        float x = -0.76f * width / 2, z = 0.0f, ds = width / (n - 1);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) start.push_back(v3(x, 0.80f - height * j / (m - 1), z));
            float angle = 1.0f * cosf(6.2831853f * 6 * (i + 0.5f) / (n - 1));
            x += ds * cosf(angle);
            z += ds * sinf(angle);
        }
        int first = static_cast<int>(s.world.position.size());
        addSheet(s.world, g, cloth, BLUE, GOLD, &start);
        for (size_t i = 0; i < start.size(); i++) if (start[i].y > 0.7999f) s.world.pinned[first + i] = 1;
        s.colliders.push_back(sphere(v3(0, 0.3f, -0.45f), 0.13f, 0.4f));
        s.animate = [](float t, float, Motion& m) {
            m.colliders[1].a = v3(0.18f * sinf(0.7f * t), 0.3f, -0.45f * cosf(1.1f * t));
        };
        s.cameraTarget = v3(0, 0.42f, 0);
        break;
    }
    default: {
        const int n = res ? res : 41;
        ClothMaterial strong;
        strong.density = 0.4f; strong.stretch = 400; strong.area = 400; strong.bend = 2e-3f;
        ClothGrid g = makeClothGrid(0.8f, 0.8f, n, n, v3(0, 0.35f, 0));
        addSheet(s.world, g, strong, GOLD, RED);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (i == 0 || j == 0 || i == n - 1 || j == n - 1) s.world.pinned[i * n + j] = 1;
        s.config.bodyContact.stiffness = 1e4f;
        SoftMaterial foam;
        foam.density = 250; foam.young = 15000; foam.poisson = 0.3f; foam.friction = 0.8f;
        addTets(s.world, makeTetBall(0.10f, 6, v3(-0.10f, 0.62f, 0.02f)), foam, v3(0.20f, 0.62f, 0.20f));
        addTets(s.world, makeTetBox(v3(0.14f), 5, v3(0.13f, 0.80f, -0.03f)), foam, v3(0.80f, 0.10f, 0.12f));
        s.cameraTarget = v3(0, 0.30f, 0);
        break;
    }
    }
    return s;
}
}  // namespace nedo
