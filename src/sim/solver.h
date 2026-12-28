// Public interface of the simulator. Contains no CUDA types, so any C++ file can include it.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "world.h"

namespace nedo {

struct SolverConfig {
    float dt = 1.0f / 300.0f;
    int iterations = 10;                 // network evaluations per step
    vec3 gravity{0.0f, -9.81f, 0.0f};
    ContactParams bodyContact{0.002f, 1000.0f, 0.0f};    // against colliders; frictionEps is filled in by the solver
    ContactParams selfContact{0.002f, 1000.0f, 0.0f};    // between simulated surfaces
    float frictionSpeed = 0.01f;         // m/s below which friction is smoothed
    float queryRadius = 0.02f;           // collision search distance
    float datGamma = 0.85f;
    float edgeEps = 1e-5f;
    int filterRings = 2;
    bool collisions = true;              // self/inter-body contact and DAT
    bool perBodyScale = true;            // false: one global step size, as in NeDO's default
    bool movePinsFirst = false;          // place pinned vertices before predicting a step
    float restExclusion = 0.0f;          // ignore surfaces that start closer together than this
};

struct Stats {
    int vertices = 0, pairsVT = 0, pairsEE = 0, searches = 0;
    float maxSpeed = 0.0f;
    bool finite = true;
};

struct RenderVertex { vec3 position, normal; };

class Solver {
public:
    explicit Solver(const std::string& weightsFile);
    ~Solver();

    void load(const World& world, const SolverConfig& config);
    SolverConfig& config();

    // Colliders move smoothly from their previous to their new pose over the next step() call.
    void setColliders(const std::vector<Collider>& colliders, bool teleport = false);
    // New places for the pinned vertices (in vertex order), reached smoothly over the next step() call.
    void setPinTargets(const std::vector<vec3>& targets);

    void step(int substeps);
    void reset();

    // Mouse dragging: pulls the vertices around `vertex` towards a moving target.
    void grab(int vertex, float radius, float stiffnessPerKg);
    void moveGrab(vec3 displacement);    // relative to where the grab started
    void release();

    float time() const;                  // simulated seconds since the start
    std::vector<vec3> positions() const;
    Stats stats();

    // Rendering. With CUDA/OpenGL interop the vertices go straight into the GL buffer.
    // attachGLBuffer returns false when interop is unavailable; use renderVertices() then.
    enum Stream { SIMULATED = 0, ANIMATED_BODY = 1 };
    bool attachGLBuffer(Stream stream, unsigned glBuffer);
    void detachGLBuffers();
    void writeGLBuffer(Stream stream);
    const std::vector<RenderVertex>& renderVertices(Stream stream);

    static std::string deviceName();

    // For tests: one network evaluation on a given gradient.
    struct NetResult { std::vector<vec3> update; vec3 logScale; };
    NetResult evaluateNetwork(const std::vector<vec3>& gradient, bool resetHistory);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nedo
