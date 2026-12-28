#include "renderer.h"
#include <fstream>
#include <sstream>
#include "glad/gl.h"
#ifdef _MSC_VER
#pragma warning(disable : 4996 4244 4305)
#endif
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "stb/stb_easy_font.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace nedo {
namespace {
constexpr int SHADOW_SIZE = 2048;
const vec3 LIGHT = v3(0.42f, 0.82f, 0.38f) / length(v3(0.42f, 0.82f, 0.38f));

std::string readFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open shader: " + path);
    std::stringstream s; s << f.rdbuf(); return s.str();
}
unsigned compile(GLenum type, const std::string& path) {
    std::string src = readFile(path);
    const char* p = src.c_str();
    unsigned s = glCreateShader(type);
    glShaderSource(s, 1, &p, nullptr);
    glCompileShader(s);
    int ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[2048]; glGetShaderInfoLog(s, sizeof log, nullptr, log); throw std::runtime_error(path + ":\n" + log); }
    return s;
}
unsigned link(const std::string& dir, const char* name) {
    unsigned v = compile(GL_VERTEX_SHADER, dir + "/" + name + ".vert"), f = compile(GL_FRAGMENT_SHADER, dir + "/" + name + ".frag");
    unsigned p = glCreateProgram();
    glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p);
    glDeleteShader(v); glDeleteShader(f);
    int ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { char log[2048]; glGetProgramInfoLog(p, sizeof log, nullptr, log); throw std::runtime_error(std::string(name) + ":\n" + log); }
    return p;
}
int loc(unsigned p, const char* n) { return glGetUniformLocation(p, n); }
void set(unsigned p, const char* n, const mat4& m) { glUniformMatrix4fv(loc(p, n), 1, GL_FALSE, m.m); }
void set(unsigned p, const char* n, vec3 v) { glUniform3f(loc(p, n), v.x, v.y, v.z); }
void set(unsigned p, const char* n, int v) { glUniform1i(loc(p, n), v); }
void vertexLayout() {
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(RenderVertex), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(RenderVertex), reinterpret_cast<void*>(sizeof(vec3)));
}
template <class T>
void fill(GLenum target, unsigned buffer, const std::vector<T>& data, GLenum usage = GL_STATIC_DRAW) {
    glBindBuffer(target, buffer);
    glBufferData(target, static_cast<GLsizeiptr>(data.size() * sizeof(T)), data.data(), usage);
}
}  // namespace

vec3 Camera::ray(float u, float v, float aspect) const {
    vec3 f = normalizeOr(target - eye(), v3(0, 0, -1)), s = normalizeOr(cross(f, v3(0, 1, 0)), v3(1, 0, 0)), up = cross(s, f);
    float h = tanf(FOV / 2);
    return normalizeOr(f + s * ((2 * u - 1) * h * aspect) + up * ((1 - 2 * v) * h), f);
}

Renderer::Renderer(const std::string& dir) {
    surface_ = link(dir, "surface");
    shadow_ = link(dir, "shadow");
    text_ = link(dir, "text");

    glGenVertexArrays(2, vao_); glGenBuffers(1, &uvbo_); glGenBuffers(2, ibo_);

    // unit sphere
    std::vector<RenderVertex> v; std::vector<unsigned> idx;
    const int N = 64, M = 32;
    for (int i = 0; i <= M; i++) for (int j = 0; j <= N; j++) {
        float a = 3.14159265f * i / M, b = 6.2831853f * j / N;
        vec3 p = v3(sinf(a) * cosf(b), cosf(a), sinf(a) * sinf(b));
        v.push_back({p, p});
    }
    for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) {
        unsigned a = i * (N + 1) + j, b = a + N + 1;
        for (unsigned k : {a, a + 1, b, b, a + 1, b + 1}) idx.push_back(k);
    }
    sphereCount_ = static_cast<int>(idx.size());
    glGenVertexArrays(1, &sphereVao_); glGenBuffers(1, &sphereVbo_); glGenBuffers(1, &sphereIbo_);
    glBindVertexArray(sphereVao_);
    fill(GL_ARRAY_BUFFER, sphereVbo_, v);
    fill(GL_ELEMENT_ARRAY_BUFFER, sphereIbo_, idx);
    vertexLayout();

    const float F = 12.0f;
    vec3 up = v3(0, 1, 0);
    std::vector<RenderVertex> q{{v3(-F, 0, -F), up}, {v3(-F, 0, F), up}, {v3(F, 0, -F), up}, {v3(F, 0, F), up}};
    glGenVertexArrays(1, &floorVao_); glGenBuffers(1, &floorVbo_);
    glBindVertexArray(floorVao_);
    fill(GL_ARRAY_BUFFER, floorVbo_, q);
    vertexLayout();

    glGenVertexArrays(1, &textVao_); glGenBuffers(1, &textVbo_); glGenBuffers(1, &textIbo_);
    glBindVertexArray(textVao_);
    glBindBuffer(GL_ARRAY_BUFFER, textVbo_);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, textIbo_);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, nullptr);   // stb_easy_font vertices: x, y, z, colour
    glBindVertexArray(0);

    glGenTextures(1, &shadowTex_);
    glBindTexture(GL_TEXTURE_2D, shadowTex_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    const float one[4] = {1, 1, 1, 1};
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, one);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    glGenFramebuffers(1, &shadowFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, shadowTex_, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) throw std::runtime_error("shadow framebuffer is incomplete");
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}
Renderer::~Renderer() {
    for (unsigned p : {surface_, shadow_, text_}) glDeleteProgram(p);
    for (unsigned* a : {&vao_[0], &vao_[1], &sphereVao_, &floorVao_, &textVao_}) glDeleteVertexArrays(1, a);
    for (unsigned* b : {&vbo_[0], &vbo_[1], &uvbo_, &ibo_[0], &ibo_[1], &sphereVbo_, &sphereIbo_, &floorVbo_, &textVbo_, &textIbo_}) glDeleteBuffers(1, b);
    glDeleteFramebuffers(1, &shadowFbo_);
    glDeleteTextures(1, &shadowTex_);
}

void Renderer::setWorld(const World& w) {
    bodies_ = w.bodies;
    // New buffers each time: the previous ones may have been registered with CUDA.
    glDeleteBuffers(2, vbo_);
    glGenBuffers(2, vbo_);
    const int counts[2] = {w.renderVertexCount(), w.animated ? w.animated->vertexCount : 0};
    for (int i = 0; i < 2; i++) {
        glBindVertexArray(vao_[i]);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_[i]);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(imax2(counts[i], 1) * sizeof(RenderVertex)), nullptr, GL_DYNAMIC_DRAW);
        vertexLayout();
    }
    animatedCount_ = w.animated ? 3 * static_cast<int>(w.animated->faces.size()) : 0;
    if (animatedCount_) fill(GL_ELEMENT_ARRAY_BUFFER, ibo_[1], w.animated->faces);
    glBindVertexArray(vao_[0]);
    std::vector<float> uv = w.uv;
    uv.resize(2 * size_t(counts[0]), 0.0f);
    fill(GL_ARRAY_BUFFER, uvbo_, uv);
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    fill(GL_ELEMENT_ARRAY_BUFFER, ibo_[0], w.renderFaces());
    glBindVertexArray(0);
}
void Renderer::uploadVertices(Solver::Stream s, const std::vector<RenderVertex>& v) {
    glBindBuffer(GL_ARRAY_BUFFER, vbo_[s]);
    glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(v.size() * sizeof(RenderVertex)), v.data());
}

void Renderer::drawObjects(unsigned p, const std::vector<Collider>& colliders, bool shadowPass, bool wireframe, bool showBody) {
    glBindVertexArray(vao_[0]);
    if (!shadowPass) glUniform1f(loc(p, "uInset"), 0.0f);
    set(p, "uModel", mat4{});
    auto drawBody = [](const BodyInfo& b) {
        glDrawElements(GL_TRIANGLES, 3 * b.faceCount, GL_UNSIGNED_INT, reinterpret_cast<void*>(size_t(b.firstFace) * sizeof(Face)));
    };
    for (const BodyInfo& b : bodies_) {
        if (!shadowPass) {
            set(p, "uKind", b.cloth ? 0 : 1);
            set(p, "uColor", b.color);
            set(p, "uTrim", b.trim);
        }
        drawBody(b);
        if (wireframe && !shadowPass) {
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
            glEnable(GL_POLYGON_OFFSET_LINE);
            glPolygonOffset(-1, -1);
            set(p, "uKind", 4);
            set(p, "uColor", v3(0.04f));
            drawBody(b);
            glDisable(GL_POLYGON_OFFSET_LINE);
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        }
    }
    if (animatedCount_ && showBody) {
        glBindVertexArray(vao_[1]);
        if (!shadowPass) {
            set(p, "uKind", 2);
            set(p, "uColor", v3(0.36f, 0.34f, 0.33f));
            glUniform1f(loc(p, "uInset"), 0.002f);      // keeps tight clothing from flickering
        }
        glDrawElements(GL_TRIANGLES, animatedCount_, GL_UNSIGNED_INT, nullptr);
        if (!shadowPass) glUniform1f(loc(p, "uInset"), 0.0f);
    }
    glBindVertexArray(sphereVao_);
    if (!shadowPass) { set(p, "uKind", 2); set(p, "uColor", v3(0.30f, 0.33f, 0.36f)); }
    for (const Collider& c : colliders) {
        if (c.type != COLLIDER_SPHERE) continue;
        // Slightly smaller, so that the flat triangles of the cloth do not cut into it.
        set(p, "uModel", placeAt(c.a, 0.98f * c.radius));
        glDrawElements(GL_TRIANGLES, sphereCount_, GL_UNSIGNED_INT, nullptr);
    }
}

void Renderer::draw(const Camera& cam, int width, int height, const std::vector<Collider>& colliders, bool wireframe, bool showBody, float floorHeight) {
    vec3 centre = cam.target;
    mat4 light = orthographic(1.5f, 0.1f, 6.0f) * lookAt(centre + LIGHT * 3.0f, centre, v3(0, 1, 0));
    glEnable(GL_DEPTH_TEST);

    glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo_);
    glViewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
    glClear(GL_DEPTH_BUFFER_BIT);
    glUseProgram(shadow_);
    set(shadow_, "uLightViewProj", light);
    drawObjects(shadow_, colliders, true, false, showBody);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, width, height);
    glClearColor(0.105f, 0.120f, 0.150f, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(surface_);
    set(surface_, "uViewProj", perspective(Camera::FOV, float(width) / float(height), 0.02f, 40.0f) * lookAt(cam.eye(), cam.target, v3(0, 1, 0)));
    set(surface_, "uLightViewProj", light);
    set(surface_, "uEye", cam.eye());
    set(surface_, "uLightDir", LIGHT);
    set(surface_, "uCentre", v3(cam.target.x, 0, cam.target.z));
    set(surface_, "uShadow", 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, shadowTex_);
    drawObjects(surface_, colliders, false, wireframe, showBody);
    glBindVertexArray(floorVao_);
    set(surface_, "uModel", placeAt(v3(0, floorHeight - 0.001f, 0), 1));
    set(surface_, "uKind", 3);
    set(surface_, "uColor", v3(0.075f, 0.088f, 0.11f));
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(0);
}

void Renderer::text(const std::string& s, float x, float y, int width, int height, float scale, float alpha) {
    std::vector<char> buffer(s.size() * 300 + 1024), copy(s.begin(), s.end());
    copy.push_back(0);
    int quads = stb_easy_font_print(0, 0, copy.data(), nullptr, buffer.data(), static_cast<int>(buffer.size()));
    std::vector<unsigned> idx;
    for (int q = 0; q < quads; q++) for (int k : {0, 1, 2, 0, 2, 3}) idx.push_back(unsigned(4 * q + k));
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(text_);
    glBindVertexArray(textVao_);
    glBindBuffer(GL_ARRAY_BUFFER, textVbo_);
    glBufferData(GL_ARRAY_BUFFER, 4 * 16 * quads, buffer.data(), GL_STREAM_DRAW);
    fill(GL_ELEMENT_ARRAY_BUFFER, textIbo_, idx, GL_STREAM_DRAW);
    glUniform2f(loc(text_, "uScreen"), width / scale, height / scale);
    for (int pass = 0; pass < 2; pass++) {   // drop shadow, then the text
        float d = pass ? 0.0f : 0.6f;
        glUniform2f(loc(text_, "uOffset"), x + d, y + d);
        if (pass) glUniform4f(loc(text_, "uTextColor"), 0.93f, 0.94f, 0.96f, alpha);
        else glUniform4f(loc(text_, "uTextColor"), 0, 0, 0, 0.6f * alpha);
        glDrawElements(GL_TRIANGLES, 6 * quads, GL_UNSIGNED_INT, nullptr);
    }
    glDisable(GL_BLEND);
    glBindVertexArray(0);
}
}  // namespace nedo
