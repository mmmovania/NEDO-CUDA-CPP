#pragma once
#include <string>
#include <vector>
#include "mat4.h"
#include "sim/solver.h"
namespace nedo {
struct Camera {
    vec3 target{0, 0.3f, 0};
    float yaw = 0.55f, pitch = 0.38f, distance = 2.2f;
    static constexpr float FOV = 0.70f;
    vec3 eye() const { return target + v3(sinf(yaw) * cosf(pitch), sinf(pitch), cosf(yaw) * cosf(pitch)) * distance; }
    // Direction of the ray through a point given as 0..1 from the top left.
    vec3 ray(float u, float v, float aspect) const;
};
class Renderer {
public:
    explicit Renderer(const std::string& shaderDir);
    ~Renderer();
    void setWorld(const World& world);
    unsigned vertexBuffer(Solver::Stream s) const { return vbo_[s]; }
    void uploadVertices(Solver::Stream s, const std::vector<RenderVertex>& v);
    void draw(const Camera& cam, int width, int height, const std::vector<Collider>& colliders, bool wireframe, bool showBody, float floorHeight);
    void text(const std::string& s, float x, float y, int width, int height, float scale, float alpha = 1.0f);
private:
    void drawObjects(unsigned program, const std::vector<Collider>& colliders, bool shadowPass, bool wireframe, bool showBody);
    unsigned surface_ = 0, shadow_ = 0, text_ = 0;
    unsigned vao_[2] = {0, 0}, vbo_[2] = {0, 0}, ibo_[2] = {0, 0}, uvbo_ = 0;
    int animatedCount_ = 0;
    unsigned sphereVao_ = 0, sphereVbo_ = 0, sphereIbo_ = 0, floorVao_ = 0, floorVbo_ = 0;
    unsigned textVao_ = 0, textVbo_ = 0, textIbo_ = 0, shadowTex_ = 0, shadowFbo_ = 0;
    int sphereCount_ = 0;
    std::vector<BodyInfo> bodies_;
};
}  // namespace nedo
