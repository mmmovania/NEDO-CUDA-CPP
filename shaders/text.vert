#version 330 core
layout(location = 0) in vec2 aPosition;
uniform vec2 uScreen;    // size in text units
uniform vec2 uOffset;
void main() {
    vec2 p = (aPosition + uOffset) / uScreen;
    gl_Position = vec4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}
