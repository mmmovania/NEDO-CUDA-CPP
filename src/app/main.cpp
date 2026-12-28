// NeDO cloth and soft-body viewer: CUDA simulation, GLFW window, OpenGL 3.3 rendering.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include "renderer.h"
#include "scenes.h"

#define GLAD_GL_IMPLEMENTATION
#include "glad/gl.h"
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"

using namespace nedo;
namespace fs = std::filesystem;

namespace {
const char* HELP =
    "PgUp / PgDn    previous / next scene   Tab  list\n"
    "Left drag      pull cloth or jelly, or orbit\n"
    "Shift + drag   move the sphere\n"
    "Right drag     orbit      Wheel  zoom\n"
    "Space  pause   N  one step   R  restart\n"
    "M  scripted motion   W  wireframe   B  show body\n"
    "+ / -  network iterations per step\n"
    "H  hide this   Esc  quit";

struct App {
    Solver* solver = nullptr;
    Renderer* renderer = nullptr;
    GLFWwindow* window = nullptr;
    Scene scene;
    Camera camera;
    int sceneIndex = 0, resolution = 0, iterations = 0;
    bool paused = false, stepOnce = false, wireframe = false, help = true, motion = true, interop = false, showBody = true, list = false;
    std::string dataDir;
    vec3 followed{};
    enum Drag { NONE, ORBIT, GRAB, SPHERE } drag = NONE;
    double lastX = 0, lastY = 0;
    vec3 grabStart{}, sphereGoal{}, sphereOffset{};
    std::string message;

    void loadScene(int index) {
        const bool restart = index == sceneIndex && ready();
        if (index != sceneIndex) resolution = 0;   // --res only applies to the scene it was given for
        sceneIndex = index;
        drag = NONE;
        message.clear();
        try {
            if (!restart || resolution) scene = makeScene(index, resolution, dataDir);
        } catch (const std::exception& e) {
            message = std::string(sceneName(index)) + ": " + e.what();
            std::cerr << message << "\n";
            scene = Scene();
            scene.name = sceneName(index);
            solver->detachGLBuffers();
            renderer->setWorld(scene.world);
            camera = Camera();
            return;
        }
        if (iterations) scene.config.iterations = iterations;
        motion = true;
        solver->detachGLBuffers();         // must happen before the GL buffers are deleted
        solver->load(scene.world, scene.config);
        startColliders = restart ? startColliders : scene.colliders;
        scene.colliders = startColliders;
        solver->setColliders(scene.colliders, true);
        renderer->setWorld(scene.world);
        interop = solver->attachGLBuffer(Solver::SIMULATED, renderer->vertexBuffer(Solver::SIMULATED));
        if (interop && scene.world.animated) interop = solver->attachGLBuffer(Solver::ANIMATED_BODY, renderer->vertexBuffer(Solver::ANIMATED_BODY));
        if (!restart) {
            camera.target = scene.cameraTarget;
            camera.distance = scene.cameraDistance;
            camera.yaw = scene.cameraYaw;
            camera.pitch = scene.cameraPitch;
        } else if (!scene.cameraPath.empty()) camera.target += scene.cameraPath[0] - followed;
        followed = scene.cameraPath.empty() ? v3(0) : scene.cameraPath[0];
        updateVertices();
    }
    std::vector<Collider> startColliders;
    void switchScene(int index) { iterations = 0; loadScene(index); }
    bool ready() const { return !scene.world.position.empty(); }
    void updateVertices() {
        for (Solver::Stream s : {Solver::SIMULATED, Solver::ANIMATED_BODY}) {
            if (s == Solver::ANIMATED_BODY && !scene.world.animated) continue;
            if (interop) solver->writeGLBuffer(s);
            else renderer->uploadVertices(s, solver->renderVertices(s));
        }
    }
    void followBody() {
        if (scene.cameraPath.empty()) return;
        const std::vector<double>& t = scene.world.animated->times;
        const double now = t[0] + solver->time();
        size_t k = size_t(std::upper_bound(t.begin(), t.end(), now) - t.begin());
        k = std::min(k, t.size() - 1);
        vec3 step = (scene.cameraPath[k] - followed) * 0.12f;     // smooth, slightly behind
        followed += step;
        camera.target += step;
    }
    vec3 mouseRay() const {
        double x, y; int w, h;
        glfwGetCursorPos(window, &x, &y);
        glfwGetWindowSize(window, &w, &h);
        w = std::max(w, 1); h = std::max(h, 1);
        return camera.ray(float(x) / w, float(y) / h, float(w) / h);
    }
    // Where the mouse ray meets the plane through p that faces the camera.
    vec3 onPlane(vec3 p) const {
        vec3 d = mouseRay(), f = normalizeOr(camera.target - camera.eye(), v3(0, 0, -1));
        return camera.eye() + d * (dot(p - camera.eye(), f) / fmax2(dot(d, f), 1e-3f));
    }
    int sphereIndex() const {
        for (size_t i = 0; i < scene.colliders.size(); i++) if (scene.colliders[i].type == COLLIDER_SPHERE) return int(i);
        return -1;
    }
    float hitSphere(const Collider& c, vec3 o, vec3 d) const {
        vec3 q = o - c.a;
        float b = dot(q, d), k = b * b - dot(q, q) + c.radius * c.radius;
        return k < 0 ? 1e9f : -b - sqrtf(k);
    }
    void startDrag(bool shift) {
        if (!ready()) { drag = ORBIT; return; }
        vec3 o = camera.eye(), d = mouseRay();
        int s = sphereIndex();
        float sphereAt = s >= 0 ? hitSphere(scene.colliders[s], o, d) : 1e9f;
        if (shift && sphereAt < 1e8f) return startSphere(s);
        // Closest triangle under the mouse.
        std::vector<vec3> x = solver->positions();
        float best = 1e9f; int vertex = -1;
        for (const Face& f : scene.world.faces) {
            vec3 e1 = x[f.b] - x[f.a], e2 = x[f.c] - x[f.a], p = cross(d, e2);
            float det = dot(e1, p);
            if (fabsf(det) < 1e-12f) continue;
            vec3 t = o - x[f.a], q = cross(t, e1);
            float u = dot(t, p) / det, v = dot(d, q) / det, at = dot(e2, q) / det;
            if (u < 0 || v < 0 || u + v > 1 || at <= 0 || at >= best) continue;
            best = at;
            vertex = u > v ? (u > 1 - u - v ? f.b : f.a) : (v > 1 - u - v ? f.c : f.a);
        }
        if (sphereAt < best) return startSphere(s);
        if (vertex < 0) { drag = ORBIT; return; }
        drag = GRAB;
        grabStart = x[vertex];
        solver->grab(vertex, 0.06f, 8000.0f);
        grabOffset = onPlane(grabStart) - grabStart;
    }
    vec3 grabOffset{};
    void startSphere(int s) {
        drag = SPHERE;
        motion = false;
        sphereGoal = scene.colliders[s].a;
        sphereOffset = onPlane(sphereGoal) - sphereGoal;
    }
    void endDrag() { if (drag == GRAB) solver->release(); drag = NONE; }

    void simulate(int steps) {
        const float frame = steps * scene.config.dt;
        Motion m{scene.colliders, {}};
        if (scene.animate && motion) scene.animate(solver->time() + frame, frame, m);
        if (drag == SPHERE) {
            Collider& c = scene.colliders[sphereIndex()];
            sphereGoal = onPlane(c.a) - sphereOffset;
            sphereGoal.y = fmax2(sphereGoal.y, c.radius);
            vec3 move = sphereGoal - c.a;
            float limit = 1.2f * frame, len = length(move);      // metres per second
            c.a += len > limit ? move * (limit / len) : move;
        }
        if (drag == GRAB) solver->moveGrab(onPlane(grabStart) - grabOffset - grabStart);
        solver->setColliders(scene.colliders);
        if (!m.pins.empty()) solver->setPinTargets(m.pins);
        solver->step(steps);
        for (Collider& c : scene.colliders) c.spin = v3(0);
        followBody();
    }
    void changeIterations(int by) {
        int& it = solver->config().iterations;
        it = std::min(std::max(it + by, 1), 60);
        iterations = scene.config.iterations = it;
    }
};

App& app(GLFWwindow* w) { return *static_cast<App*>(glfwGetWindowUserPointer(w)); }

void onKey(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    App& a = app(w);
    if (key >= GLFW_KEY_1 && key < GLFW_KEY_1 + NUM_BUILTIN && action == GLFW_PRESS) return a.switchScene(key - GLFW_KEY_1);
    switch (key) {
        case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(w, 1); break;
        case GLFW_KEY_SPACE: a.paused = !a.paused; break;
        case GLFW_KEY_N: a.paused = true; a.stepOnce = true; break;
        case GLFW_KEY_R: a.loadScene(a.sceneIndex); break;
        case GLFW_KEY_PAGE_DOWN: if (action == GLFW_PRESS) a.switchScene((a.sceneIndex + 1) % NUM_SCENES); break;
        case GLFW_KEY_PAGE_UP: if (action == GLFW_PRESS) a.switchScene((a.sceneIndex + NUM_SCENES - 1) % NUM_SCENES); break;
        case GLFW_KEY_TAB: a.list = !a.list; break;
        case GLFW_KEY_B: a.showBody = !a.showBody; break;
        case GLFW_KEY_W: a.wireframe = !a.wireframe; break;
        case GLFW_KEY_H: a.help = !a.help; break;
        case GLFW_KEY_M: a.motion = !a.motion; break;
        case GLFW_KEY_EQUAL: case GLFW_KEY_KP_ADD: a.changeIterations(1); break;
        case GLFW_KEY_MINUS: case GLFW_KEY_KP_SUBTRACT: a.changeIterations(-1); break;
        default: break;
    }
}
void onButton(GLFWwindow* w, int button, int action, int mods) {
    App& a = app(w);
    glfwGetCursorPos(w, &a.lastX, &a.lastY);
    if (action == GLFW_RELEASE) return a.endDrag();
    a.endDrag();
    if (button == GLFW_MOUSE_BUTTON_LEFT) a.startDrag((mods & GLFW_MOD_SHIFT) != 0);
    else a.drag = App::ORBIT;
}
void onMove(GLFWwindow* w, double x, double y) {
    App& a = app(w);
    if (a.drag == App::ORBIT) {
        a.camera.yaw -= float(x - a.lastX) * 0.006f;
        a.camera.pitch = clampf(a.camera.pitch + float(y - a.lastY) * 0.006f, -0.05f, 1.5f);
    }
    a.lastX = x; a.lastY = y;
}
void onScroll(GLFWwindow* w, double, double dy) {
    App& a = app(w);
    a.camera.distance = clampf(a.camera.distance * powf(0.9f, float(dy)), 0.3f, 8.0f);
}

std::string findDir(const char* name, const char* argv0) {
    std::error_code ec;
    for (fs::path base : {fs::path(argv0).parent_path(), fs::current_path(ec), fs::path(NEDO_SOURCE_DIR)})
        if (fs::is_directory(base / name, ec)) return (base / name).string();
    throw std::runtime_error(std::string("cannot find the '") + name + "' folder");
}
std::string findData(const std::string& given, const char* argv0) {
    std::error_code ec;
    std::vector<fs::path> places;
    if (!given.empty()) places = {given, fs::path(given) / "nedo-examples"};
    else for (fs::path base : {fs::current_path(ec), fs::path(argv0).parent_path(), fs::path(NEDO_SOURCE_DIR)})
        for (const char* up : {"nedo-examples", "../nedo-examples", "nedo-examples/nedo-examples", "../nedo-examples/nedo-examples"}) places.push_back(base / up);
    for (const fs::path& p : places) if (fs::is_directory(p / "two-layers", ec) || fs::is_directory(p / "twist", ec)) return p.string();
    if (!given.empty()) throw std::runtime_error("no NeDO example data in " + given + " (expected folders such as two-layers and twist)");
    return "";
}
void screenshot(const std::string& path, int w, int h) {
    std::vector<unsigned char> px(size_t(w) * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    stbi_flip_vertically_on_write(1);
    if (!stbi_write_png(path.c_str(), w, h, 3, px.data(), w * 3)) std::cerr << "cannot write " << path << "\n";
}
}  // namespace

int main(int argc, char** argv) {
    std::string weights, shot, data;
    int width = 1280, height = 800, sceneIndex = 0, resolution = 0, iterations = 0, frames = 0;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) { std::cerr << k << " needs a value\n"; std::exit(2); } return argv[++i]; };
        if (k == "--weights") weights = next();
        else if (k == "--scene") sceneIndex = findScene(next());
        else if (k == "--data") data = next();
        else if (k == "--res") resolution = std::atoi(next());
        else if (k == "--iterations") iterations = std::atoi(next());
        else if (k == "--size") { width = std::atoi(next()); height = std::atoi(next()); }
        else if (k == "--frames") frames = std::atoi(next());
        else if (k == "--screenshot") shot = next();
        else {
            std::cout << "usage: nedo_app [--scene NUMBER or NAME] [--data nedo-examples] [--res N] [--iterations N] [--weights file.bin]\n"
                         "                [--size W H] [--frames N] [--screenshot out.png]\n\n" << HELP << "\n\nScenes:\n";
            for (int j = 0; j < NUM_SCENES; j++) std::cout << "  " << j + 1 << "  " << sceneName(j) << (j < NUM_BUILTIN ? "" : "  (NeDO)") << "\n";
            return k == "--help" || k == "-h" ? 0 : 2;
        }
    }
    if (sceneIndex < 0 || sceneIndex >= NUM_SCENES || resolution < 0 || resolution == 1 || iterations < 0 || iterations > 60 || width < 64 || height < 64) {
        std::cerr << "option out of range (try --help)\n";
        return 2;
    }

    glfwSetErrorCallback([](int, const char* m) { std::cerr << "GLFW: " << m << "\n"; });
    if (!glfwInit()) return 1;
    int result = 0;
    try {
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
        glfwWindowHint(GLFW_SAMPLES, 4);
        GLFWwindow* window = glfwCreateWindow(width, height, "NeDO CUDA", nullptr, nullptr);
        if (!window) throw std::runtime_error("cannot create an OpenGL 3.3 window");
        glfwMakeContextCurrent(window);
        if (!gladLoadGL(glfwGetProcAddress)) throw std::runtime_error("cannot load OpenGL functions");
        glfwSwapInterval(1);
        glEnable(GL_MULTISAMPLE);
        std::cout << "OpenGL:     " << glGetString(GL_RENDERER) << "\n";
        {
            if (weights.empty()) weights = findDir("assets", argv[0]) + "/nedo-2026-12-28.bin";
            Solver solver(weights);
            const std::string device = Solver::deviceName();
            std::cout << "Simulation: " << device << "\nWeights:    " << weights << "\n";
            Renderer renderer(findDir("shaders", argv[0]));
            App a;
            a.solver = &solver; a.renderer = &renderer; a.window = window;
            a.dataDir = findData(data, argv[0]);
            std::cout << "NeDO data:  " << (a.dataDir.empty() ? "not found (needed for most NeDO scenes)" : a.dataDir) << "\n";
            a.sceneIndex = sceneIndex; a.resolution = resolution; a.iterations = iterations;
            a.loadScene(sceneIndex);
            std::cout << "CUDA/OpenGL interop: " << (a.interop ? "on" : "off") << "\n";
            glfwSetWindowUserPointer(window, &a);
            glfwSetKeyCallback(window, onKey);
            glfwSetMouseButtonCallback(window, onButton);
            glfwSetCursorPosCallback(window, onMove);
            glfwSetScrollCallback(window, onScroll);

            using Clock = std::chrono::steady_clock;
            auto ms = [](Clock::time_point p, Clock::time_point q) { return std::chrono::duration<float, std::milli>(q - p).count(); };
            auto last = Clock::now();
            float lag = 0, simMs = 0, fps = 60;
            int shown = 0;
            Stats stats;
            const int MAX_STEPS = 6;   // slower than real time: run in slow motion instead of falling behind
            while (!glfwWindowShouldClose(window)) {
                glfwPollEvents();
                auto now = Clock::now();
                float frame = ms(last, now) / 1000;
                last = now;
                fps += (1.0f / fmax2(frame, 1e-4f) - fps) * 0.05f;
                int steps = 0;
                if (!a.ready()) lag = 0;
                else if (a.stepOnce) { steps = 1; a.stepOnce = false; lag = 0; }
                else if (!a.paused) {
                    if (frames) steps = std::max(int(lroundf(1.0f / 60 / a.scene.config.dt)), 1);                       // fixed rate for repeatable captures
                    else {
                        lag += fmin2(frame, 0.1f);
                        steps = std::min(int(lag / a.scene.config.dt), MAX_STEPS);
                        lag = fmin2(lag - steps * a.scene.config.dt, a.scene.config.dt);
                    }
                }
                if (steps) {
                    auto t0 = Clock::now();
                    a.simulate(steps);
                    stats = solver.stats();                      // also waits for the GPU
                    float t = ms(t0, Clock::now()) / steps;
                    simMs = simMs == 0 ? t : simMs + (t - simMs) * 0.1f;
                    if (!stats.finite) {
                        std::cerr << "The simulation became unstable and was restarted.\n";
                        a.loadScene(a.sceneIndex);
                    }
                    if (!frames && a.scene.duration > 0 && solver.time() > a.scene.duration + 1.0f) a.loadScene(a.sceneIndex);
                    a.updateVertices();
                }
                int w, h;
                glfwGetFramebufferSize(window, &w, &h);
                if (w > 0 && h > 0) {
                    a.renderer->draw(a.camera, w, h, a.scene.colliders, a.wireframe, a.showBody, a.scene.floorHeight);
                    float scale = fmax2(roundf(h / 500.0f), 1.0f);
                    char hud[512];
                    std::snprintf(hud, sizeof hud, "%d/%d  %s%s\n%s\n%.0f fps   %.2f ms per step   %d iterations\n%d vertices   %d contact candidates",
                                  a.sceneIndex + 1, NUM_SCENES, a.scene.name.c_str(), a.paused ? "  (paused)" : "", device.c_str(), fps, simMs, solver.config().iterations,
                                  int(a.scene.world.position.size()), stats.pairsVT + stats.pairsEE);
                    a.renderer->text(hud, 10, 10, w, h, scale);
                    if (!a.message.empty()) a.renderer->text(a.message, 10, 60, w, h, scale);
                    if (a.list) {
                        std::string names;
                        for (int i = 0; i < NUM_SCENES; i++) names += (i == a.sceneIndex ? "> " : "  ") + std::to_string(i + 1) + "  " + sceneName(i) + (i < NUM_BUILTIN ? "\n" : "  (NeDO)\n");
                        a.renderer->text(names, w / scale - 215, 10, w, h, scale);
                    }
                    if (a.help) a.renderer->text(HELP, 10, h / scale - 106, w, h, scale, 0.75f);
                }
                shown++;
                bool done = frames && shown >= frames;
                if (done && !shot.empty()) screenshot(shot, w, h);
                glfwSwapBuffers(window);
                if (done) {
                    std::printf("%s: %d frames, %.2f ms per step, max speed %.2f m/s, %d+%d contact candidates\n",
                                a.scene.name.c_str(), shown, simMs, stats.maxSpeed, stats.pairsVT, stats.pairsEE);
                    break;
                }
            }
            solver.detachGLBuffers();
            glfwSetWindowUserPointer(window, nullptr);
        }
        glfwDestroyWindow(window);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        result = 1;
    }
    glfwTerminate();
    return result;
}
