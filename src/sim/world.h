// CPU-side description of what to simulate: meshes, materials and precomputed rest shapes.
#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "types.h"

namespace nedo {

struct ClothMaterial {
    float density = 0.2f;        // kg/m^2
    float stretch = 10.0f;       // N/m   (tri_ke)
    float area = 20.0f;          // N/m   (tri_ka)
    float bend = 3e-4f;          // N     (edge_ke)
    float friction = 0.6f;       // against colliders
    float selfFriction = -1.0f;  // between simulated surfaces; negative: same as friction
    float damping = 0.2f;        // 1/s
};
struct SoftMaterial {
    float density = 1000.0f;     // kg/m^3
    float young = 30000.0f;      // Pa
    float poisson = 0.44f;
    float friction = 0.5f;
    float damping = 0.5f;        // 1/s
    bool lameShift = true;       // Neo-Hookean parameter convention, as in NeDO
};

struct BodyInfo {
    int firstVertex, vertexCount, firstFace, faceCount;
    bool cloth;
    vec3 color, trim;
};

// A triangle mesh with recorded motion that the simulated objects collide with.
struct AnimatedBody {
    int vertexCount = 0;
    std::vector<vec3> frames;             // vertexCount positions per time
    std::vector<double> times;
    std::vector<Face> faces;              // drawn
    std::vector<Face> collisionFaces;     // closed surfaces
};

struct World {
    // per vertex
    std::vector<vec3> position;           // starting position
    std::vector<float> uv;                // 2 per vertex
    std::vector<float> mass, friction, selfFriction, damping;
    std::vector<uint8_t> pinned;
    std::vector<int> body;                // also the solver group: each body gets its own step size
    // elements
    std::vector<Triangle> triangles;
    std::vector<Hinge> hinges;
    std::vector<Tet> tets;
    std::vector<Face> faces;              // surface triangles (rendering and collision)
    std::vector<Edge> edges;              // surface edges (collision)
    std::vector<Edge> graphEdges;         // edges along which the network passes messages
    std::vector<BodyInfo> bodies;
    std::vector<uint8_t> selfCollide;     // per body
    // optional extras
    std::vector<Stitch> stitches;
    float stitchStiffness = 0.0f;
    std::shared_ptr<const AnimatedBody> animated;
    std::vector<Attachment> attachments;  // to the animated body
    float attachmentStiffness = 0.0f;
    // A finer surface to draw, whose vertices are weighted sums of 4 simulated vertices.
    std::vector<int> skinVertices;        // 4 per drawn vertex
    std::vector<float> skinWeights;
    std::vector<Face> skinFaces;
    int renderVertexCount() const { return static_cast<int>(skinVertices.empty() ? position.size() : skinVertices.size() / 4); }
    const std::vector<Face>& renderFaces() const { return skinVertices.empty() ? faces : skinFaces; }

    // `rest` defines the undeformed shape, `start` where the simulation begins.
    int addCloth(const std::vector<vec3>& rest, const std::vector<Face>& tris, const ClothMaterial& m,
                 vec3 color, vec3 trim, const std::vector<vec3>* start = nullptr);
    // `density` and `stiffness` optionally give each tetrahedron its own kg/m^3 and a factor on `young`.
    int addSoftBody(const std::vector<vec3>& rest, const std::vector<int>& tets, const SoftMaterial& m, vec3 color,
                    const std::vector<vec3>* start = nullptr, const std::vector<float>* density = nullptr,
                    const std::vector<float>* stiffness = nullptr);
};

struct ClothGrid { std::vector<vec3> vertices; std::vector<Face> faces; std::vector<float> uv; };
// A horizontal sheet with nx by nz vertices, centred at `centre`, rotated about Y.
ClothGrid makeClothGrid(float width, float depth, int nx, int nz, vec3 centre, float degrees = 0.0f);

struct TetMesh { std::vector<vec3> vertices; std::vector<int> tets; };
TetMesh makeTetBox(vec3 size, int cells, vec3 centre);
TetMesh makeTetGrid(int nx, int ny, int nz, float cell);   // one corner at the origin
TetMesh makeTetBall(float radius, int cells, vec3 centre);

// Vertex-triangle and edge-edge pairs that must never collide because they are neighbours in the
// mesh or across stitches. Sorted rows, ready for binary search.
struct Exclusions { std::vector<int> vtRow, vt, eeRow, ee; };
Exclusions buildExclusions(const World& w, int rings);

}  // namespace nedo
