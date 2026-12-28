#pragma once
#include <functional>
#include "sim/solver.h"
namespace nedo {
struct Motion {                           // what a scene may change every frame
    std::vector<Collider>& colliders;
    std::vector<vec3> pins;               // new places for pinned vertices; leave empty for no change
};
struct Scene {
    std::string name;
    World world;
    SolverConfig config;
    std::vector<Collider> colliders;
    vec3 cameraTarget{0, 0.3f, 0};
    float cameraDistance = 2.2f, cameraYaw = 0.55f, cameraPitch = 0.38f;
    float floorHeight = 0.0f;             // drawn only; the colliders decide where things land
    float duration = 0.0f;                // seconds until the scene starts over; 0 = never
    std::vector<vec3> cameraPath;         // centre of the animated body at each recorded time
    // Scripted motion, called once per frame with the simulated time at the end of that frame.
    std::function<void(float time, float frame, Motion&)> animate;
};
constexpr int NUM_BUILTIN = 5, NUM_ORIGINAL = 15, NUM_SCENES = NUM_BUILTIN + NUM_ORIGINAL;
const char* sceneName(int index);
int findScene(const std::string& nameOrNumber);                    // -1 if unknown
Scene makeScene(int index, int resolution, const std::string& dataDir);   // resolution 0 = default
Scene makeOriginalScene(int index, const std::string& dataDir);    // index 0 .. NUM_ORIGINAL - 1
const char* originalSceneName(int index);
}  // namespace nedo
