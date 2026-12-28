// Compares this solver with results recorded from the original NeDO code (tools/make_reference.py).
//     nedo_selftest <weights.bin> <reference.txt>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include "sim/solver.h"
using namespace nedo;

static std::ifstream in;
static std::vector<double> get(const std::string& expected) {
    std::string name; size_t count = 0;
    in >> name >> count;
    if (!in || name != expected) { std::fprintf(stderr, "reference file: expected '%s', found '%s'\n", expected.c_str(), name.c_str()); std::exit(2); }
    std::vector<double> v(count);
    for (double& d : v) in >> d;
    return v;
}
static std::vector<vec3> getVec(const std::string& name) {
    std::vector<double> d = get(name);
    std::vector<vec3> v;
    for (size_t i = 0; i < d.size(); i += 3) v.push_back(v3(float(d[i]), float(d[i + 1]), float(d[i + 2])));
    return v;
}
static bool failed = false;
static void report(const std::string& what, double value, double limit, const char* unit) {
    bool ok = value <= limit;
    failed |= !ok;
    std::printf("%-4s %-44s %.3g %s (limit %.3g)\n", ok ? "ok" : "FAIL", what.c_str(), value, unit, limit);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s weights.bin reference.txt\n", argv[0]); return 2; }
    try {
        Solver solver(argv[1]);
        std::printf("Device: %s\n", Solver::deviceName().c_str());
        in.open(argv[2]);
        SolverConfig cfg;
        cfg.iterations = 20;
        cfg.perBodyScale = false;
        {   // 1. network
            World w;
            std::vector<vec3> rest = getVec("rest");
            std::vector<double> f = get("faces"), pin = get("pinned");
            std::vector<Face> faces;
            for (size_t i = 0; i < f.size(); i += 3) faces.push_back({int(f[i]), int(f[i + 1]), int(f[i + 2])});
            w.addCloth(rest, faces, {}, v3(1), v3(1));
            for (size_t i = 0; i < pin.size(); i++) w.pinned[i] = uint8_t(pin[i]);
            solver.load(w, cfg);
            for (int k = 0; k < 3; k++) {
                std::vector<vec3> g = getVec("gradient"), u = getVec("update"), s = getVec("log_scale");
                Solver::NetResult r = solver.evaluateNetwork(g, k == 0);
                double err = 0, norm = 0;
                for (size_t i = 0; i < u.size(); i++) { err = std::max<double>(err, length(r.update[i] - u[i])); norm = std::max<double>(norm, length(u[i])); }
                report("network evaluation " + std::to_string(k + 1) + ", relative error", err / norm, 1e-3, "");
            }
        }
        for (const char* name : {"folded cloth", "soft block"}) {   // 2. full simulations
            bool cloth = name[0] == 'f';
            World w;
            std::vector<vec3> rest = getVec("rest"), start = getVec("start");
            std::vector<double> e = get(cloth ? "faces" : "tets"), pin = get("pinned"), record = get("record");
            if (cloth) {
                ClothMaterial m; m.bend = 1e-3f; m.damping = 0.0f;
                std::vector<Face> faces;
                for (size_t i = 0; i < e.size(); i += 3) faces.push_back({int(e[i]), int(e[i + 1]), int(e[i + 2])});
                w.addCloth(rest, faces, m, v3(1), v3(1), &start);
            } else {
                SoftMaterial m; m.young = 30000; m.poisson = 0.4f; m.friction = 0.6f; m.damping = 0.0f;
                w.addSoftBody(rest, std::vector<int>(e.begin(), e.end()), m, v3(1), &start);
                w.selfCollide[0] = 1;
            }
            for (size_t i = 0; i < pin.size(); i++) w.pinned[i] = uint8_t(pin[i]);
            solver.load(w, cfg);
            int done = 0;
            for (double at : record) {
                for (; done < int(at); done++) solver.step(1);
                std::vector<vec3> want = getVec("positions"), have = solver.positions();
                double worst = 0, moved = 0;
                for (size_t i = 0; i < want.size(); i++) { worst = std::max<double>(worst, length(have[i] - want[i])); moved = std::max<double>(moved, length(want[i] - start[i])); }
                Stats s = solver.stats();
                char label[96];
                std::snprintf(label, sizeof label, "%s, step %d (moved %.1f mm)", name, done, moved * 1000);
                report(label, worst * 1000, 0.05 + 0.02 * moved * 1000, "mm");
                if (!s.finite) { std::puts("FAIL non-finite velocity"); failed = true; }
            }
            Stats s = solver.stats();
            std::printf("     contact candidates: %d vertex-triangle, %d edge-edge\n", s.pairsVT, s.pairsEE);
        }
    } catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 2; }
    std::puts(failed ? "\nSome checks FAILED." : "\nAll checks passed.");
    return failed ? 1 : 0;
}
