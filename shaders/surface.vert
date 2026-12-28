#version 330 core
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
uniform mat4 uViewProj;
uniform mat4 uLightViewProj;
uniform mat4 uModel;
uniform float uInset;
out vec3 vWorld;
out vec3 vNormal;
out vec2 vUv;
out vec4 vLight;
void main() {
    vec4 world = uModel * vec4(aPosition - uInset * aNormal, 1.0);
    vWorld = world.xyz;
    vNormal = mat3(uModel) * aNormal;
    vUv = aUv;
    vLight = uLightViewProj * world;
    gl_Position = uViewProj * world;
}
