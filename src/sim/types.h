// Plain data shared by the application and the kernels.
#pragma once
#include "vecmath.h"

namespace nedo {

struct Triangle { int a, b, c; float i00, i01, i10, i11, area, mu, bulk, slope; };
struct Hinge { int x0, x1, x2, x3; float weight; };          // shared edge is (x2, x3)
struct Tet { int a, b, c, d; float inv[9]; float volume, mu, lam; };
struct Face { int a, b, c; };
struct Edge { int a, b; };

enum ColliderType : int { COLLIDER_PLANE = 0, COLLIDER_SPHERE = 1, COLLIDER_CAPSULE = 2 };
struct Collider {
    int type;
    float friction, radius;
    vec3 a, b;          // plane: a = normal, b.x = offset. sphere: a = centre. capsule: a, b = ends
    vec3 da, db;        // motion of a and b during this step
    vec3 spin;          // rotation vector for this step (radians)
};
struct ContactParams {
    float radius, stiffness, frictionEps;    // frictionEps is a distance
    bool bounded = true;                     // limit the force for penetrations deeper than 2 * radius
};
struct Stitch { int i, j, k; float ratio; };                         // vertex i sits between j and k
struct Attachment { int vertex, a, b, c; vec3 weights, offset; };    // a, b, c: vertices of the animated body

}  // namespace nedo
