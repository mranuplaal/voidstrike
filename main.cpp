// VOIDSTRIKE — a 3D wave shooter.
//
// Rendering : OpenGL 3.3 core (via SDL3), one dynamic vertex buffer, one shader.
// Gameplay  : mouse-look FPS, WASD + jump, hitscan rifle with magazine/reload,
//             three enemy types, escalating waves, particles, point lights.
//
// C++26 features used:
//   * contracts            -> math, spawning, simulation invariants
//   * std::inplace_vector  -> enemies / projectiles / particles / flashes
//   * std::function_ref    -> non-owning per-entity iteration
//   * = delete("reason")   -> non-copyable Game / Renderer
//   * static_assert in a constexpr function (P2593R1)
//
// Build: make   (g++ -std=c++26 -fcontracts ... -lSDL3 -lGL)

#define GL_GLEXT_PROTOTYPES
#include <SDL3/SDL.h>
#include <SDL3/SDL_opengl.h>
#include <GL/glext.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <inplace_vector>
#include <string>
#include <string_view>
#include <vector>

// ---------------------------------------------------------------------------
// Math
// ---------------------------------------------------------------------------
inline constexpr float kPi = 3.14159265358979323846f;

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() = default;
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
};

[[nodiscard]] constexpr Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] constexpr Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] constexpr Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
[[nodiscard]] constexpr Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] constexpr Vec3 operator*(float s, Vec3 a) { return a * s; }
[[nodiscard]] constexpr Vec3 operator/(Vec3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
constexpr Vec3& operator+=(Vec3& a, Vec3 b) { a = a + b; return a; }
constexpr Vec3& operator-=(Vec3& a, Vec3 b) { a = a - b; return a; }

[[nodiscard]] constexpr float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] constexpr Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] constexpr float length_sq(Vec3 v) { return dot(v, v); }
[[nodiscard]] float length(Vec3 v) { return std::sqrt(length_sq(v)); }

// C++26 contracts: callers must not normalize a zero vector.
[[nodiscard]] Vec3 normalize(Vec3 v)
    pre(length_sq(v) > 1e-12f)
{
    return v / std::sqrt(length_sq(v));
}

[[nodiscard]] constexpr Vec3 lerp(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }
[[nodiscard]] constexpr float lerp(float a, float b, float t) { return a + (b - a) * t; }

[[nodiscard]] constexpr float clampf(float v, const float lo, const float hi)
    pre(lo <= hi)
    post(r: lo <= r && r <= hi)
{
    return std::clamp(v, lo, hi);
}

struct Mat4 {
    std::array<float, 16> m{};
};

[[nodiscard]] Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a.m[static_cast<std::size_t>(k * 4 + row)] *
                       b.m[static_cast<std::size_t>(c * 4 + k)];
            }
            r.m[static_cast<std::size_t>(c * 4 + row)] = sum;
        }
    }
    return r;
}

[[nodiscard]] Mat4 perspective(float fovy_rad, float aspect, float z_near, float z_far) {
    const float f = 1.0f / std::tan(fovy_rad * 0.5f);
    Mat4 r{};
    r.m[0] = f / aspect;
    r.m[5] = f;
    r.m[10] = (z_far + z_near) / (z_near - z_far);
    r.m[11] = -1.0f;
    r.m[14] = (2.0f * z_far * z_near) / (z_near - z_far);
    return r;
}

[[nodiscard]] Mat4 look_at(Vec3 eye, Vec3 center, Vec3 up) {
    const Vec3 f = normalize(center - eye);
    const Vec3 s = normalize(cross(f, up));
    const Vec3 u = cross(s, f);

    Mat4 r{};
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;  r.m[12] = -dot(s, eye);
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;  r.m[13] = -dot(u, eye);
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z; r.m[14] = dot(f, eye);
    r.m[15] = 1.0f;
    return r;
}

[[nodiscard]] Mat4 ortho(float left, float right, float bottom, float top,
                         float z_near, float z_far) {
    Mat4 r{};
    r.m[0] = 2.0f / (right - left);
    r.m[5] = 2.0f / (top - bottom);
    r.m[10] = -2.0f / (z_far - z_near);
    r.m[12] = -(right + left) / (right - left);
    r.m[13] = -(top + bottom) / (top - bottom);
    r.m[14] = -(z_far + z_near) / (z_far - z_near);
    r.m[15] = 1.0f;
    return r;
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
namespace cfg {
inline constexpr int win_w = 1280;
inline constexpr int win_h = 720;
inline constexpr float arena_half = 30.0f;
inline constexpr float wall_height = 7.0f;
inline constexpr float eye_height = 1.7f;
inline constexpr float player_radius = 0.45f;
inline constexpr float gravity = 18.0f;
inline constexpr float jump_speed = 5.6f;
inline constexpr float mouse_sens = 0.0022f;
inline constexpr float fov_deg = 75.0f;
inline constexpr float fog_density = 0.011f;
inline constexpr int max_enemies = 96;
inline constexpr int max_projectiles = 192;
inline constexpr int max_particles = 4096;
inline constexpr int max_flashes = 16;
inline constexpr int max_lights = 8;
inline constexpr int mag_size = 30;
inline constexpr float reload_time = 1.35f;
inline constexpr float fire_interval = 0.105f;
inline constexpr int rifle_damage = 34;
inline constexpr Vec3 fog_color{0.020f, 0.028f, 0.065f};
}  // namespace cfg

// C++26: static_assert inside a constexpr function.
constexpr bool config_ok() {
    static_assert(cfg::win_w > 0 && cfg::win_h > 0, "window must have a size");
    static_assert(cfg::max_enemies > 0, "need enemy capacity");
    static_assert(cfg::max_particles > 0, "need particle capacity");
    static_assert(cfg::mag_size > 0, "magazine must not be empty");
    static_assert(cfg::arena_half > 0.0f, "arena must have a size");
    return true;
}
static_assert(config_ok());

// ---------------------------------------------------------------------------
// Small deterministic RNG (no allocations, no <random> startup cost)
// ---------------------------------------------------------------------------
class Rng {
public:
    explicit constexpr Rng(std::uint32_t seed) : state_(seed) {}

    std::uint32_t next() {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 17;
        state_ ^= state_ << 5;
        return state_;
    }

    float unit() { return static_cast<float>(next() >> 8) / 16777216.0f; }
    float range(float lo, float hi) { return lo + unit() * (hi - lo); }

private:
    std::uint32_t state_;
};

// ---------------------------------------------------------------------------
// Vertex + geometry batching
// ---------------------------------------------------------------------------
struct Vertex {
    float px, py, pz;
    float nx, ny, nz;
    float r, g, b;
    float emissive;
    float alpha;
};

class MeshBatch {
public:
    MeshBatch() { verts_.reserve(262144); }

    MeshBatch(const MeshBatch&) = delete("MeshBatch owns a growable buffer; pass by reference");
    MeshBatch& operator=(const MeshBatch&) = delete("MeshBatch owns a growable buffer; pass by reference");

    void clear() { verts_.clear(); }
    [[nodiscard]] const std::vector<Vertex>& vertices() const { return verts_; }
    [[nodiscard]] std::size_t size() const { return verts_.size(); }

    void quad(Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 n, Vec3 color,
              float emissive = 0.0f, float alpha = 1.0f) {
        push(a, n, color, emissive, alpha);
        push(b, n, color, emissive, alpha);
        push(c, n, color, emissive, alpha);
        push(a, n, color, emissive, alpha);
        push(c, n, color, emissive, alpha);
        push(d, n, color, emissive, alpha);
    }

    void box(Vec3 center, Vec3 half, Vec3 color, float emissive = 0.0f, float alpha = 1.0f) {
        oriented_box(center, half, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, color, emissive, alpha);
    }

    void oriented_box(Vec3 center, Vec3 half, Vec3 right, Vec3 up, Vec3 forward,
                      Vec3 color, float emissive = 0.0f, float alpha = 1.0f) {
        const Vec3 r = right * half.x;
        const Vec3 u = up * half.y;
        const Vec3 f = forward * half.z;

        const Vec3 p0 = center - r - u - f;
        const Vec3 p1 = center + r - u - f;
        const Vec3 p2 = center + r + u - f;
        const Vec3 p3 = center - r + u - f;
        const Vec3 p4 = center - r - u + f;
        const Vec3 p5 = center + r - u + f;
        const Vec3 p6 = center + r + u + f;
        const Vec3 p7 = center - r + u + f;

        quad(p4, p5, p6, p7, forward, color, emissive, alpha);
        quad(p1, p0, p3, p2, -forward, color, emissive, alpha);
        quad(p5, p1, p2, p6, right, color, emissive, alpha);
        quad(p0, p4, p7, p3, -right, color, emissive, alpha);
        quad(p3, p7, p6, p2, up, color, emissive, alpha);
        quad(p0, p1, p5, p4, -up, color, emissive, alpha);
    }

    void sphere(Vec3 center, float radius, Vec3 color, float emissive = 0.0f, float alpha = 1.0f) {
        constexpr int stacks = 6;
        constexpr int slices = 10;
        for (int i = 0; i < stacks; ++i) {
            const float phi0 = kPi * static_cast<float>(i) / stacks;
            const float phi1 = kPi * static_cast<float>(i + 1) / stacks;
            for (int j = 0; j < slices; ++j) {
                const float th0 = 2.0f * kPi * static_cast<float>(j) / slices;
                const float th1 = 2.0f * kPi * static_cast<float>(j + 1) / slices;

                const Vec3 a{std::sin(phi0) * std::cos(th0), std::cos(phi0), std::sin(phi0) * std::sin(th0)};
                const Vec3 b{std::sin(phi1) * std::cos(th0), std::cos(phi1), std::sin(phi1) * std::sin(th0)};
                const Vec3 c{std::sin(phi1) * std::cos(th1), std::cos(phi1), std::sin(phi1) * std::sin(th1)};
                const Vec3 d{std::sin(phi0) * std::cos(th1), std::cos(phi0), std::sin(phi0) * std::sin(th1)};

                quad(center + a * radius, center + b * radius, center + c * radius,
                     center + d * radius, a, color, emissive, alpha);
            }
        }
    }

    void ring(Vec3 center, float inner, float outer, int segments, Vec3 color, float alpha = 1.0f) {
        const Vec3 up{0, 1, 0};
        for (int i = 0; i < segments; ++i) {
            const float a0 = 2.0f * kPi * static_cast<float>(i) / segments;
            const float a1 = 2.0f * kPi * static_cast<float>(i + 1) / segments;
            const Vec3 i0{center.x + std::cos(a0) * inner, center.y, center.z + std::sin(a0) * inner};
            const Vec3 o0{center.x + std::cos(a0) * outer, center.y, center.z + std::sin(a0) * outer};
            const Vec3 i1{center.x + std::cos(a1) * inner, center.y, center.z + std::sin(a1) * inner};
            const Vec3 o1{center.x + std::cos(a1) * outer, center.y, center.z + std::sin(a1) * outer};
            quad(i0, o0, o1, i1, up, color, 1.0f, alpha);
        }
    }

    void billboard(Vec3 center, float half_w, float half_h, Vec3 right, Vec3 up,
                   Vec3 color, float emissive = 0.0f, float alpha = 1.0f) {
        const Vec3 r = right * half_w;
        const Vec3 u = up * half_h;
        const Vec3 n = normalize(cross(right, up));
        quad(center - r - u, center + r - u, center + r + u, center - r + u,
             n, color, emissive, alpha);
    }

    void beam(Vec3 a, Vec3 b, float width, Vec3 color, float alpha, Vec3 camera) {
        const Vec3 d = b - a;
        const float len = length(d);
        if (len < 1e-4f) return;
        const Vec3 dir = d / len;
        const Vec3 mid = (a + b) * 0.5f;
        Vec3 view = camera - mid;
        const float view_len = length(view);
        if (view_len < 1e-4f) return;
        view = view / view_len;

        Vec3 side = cross(dir, view);
        const float side_len = length(side);
        if (side_len < 1e-4f) {
            side = Vec3{0, 1, 0} * (width * 0.5f);
        } else {
            side = side / side_len * (width * 0.5f);
        }
        quad(a - side, a + side, b + side, b - side, view, color, 1.0f, alpha);
    }

    void hud_quad(float x0, float y0, float x1, float y1, float x2, float y2,
                  float x3, float y3, Vec3 color, float alpha) {
        const Vec3 n{0, 0, 1};
        push({x0, y0, 0}, n, color, 0.0f, alpha);
        push({x1, y1, 0}, n, color, 0.0f, alpha);
        push({x2, y2, 0}, n, color, 0.0f, alpha);
        push({x0, y0, 0}, n, color, 0.0f, alpha);
        push({x2, y2, 0}, n, color, 0.0f, alpha);
        push({x3, y3, 0}, n, color, 0.0f, alpha);
    }

    void hud_rect(float x, float y, float w, float h, Vec3 color, float alpha = 1.0f) {
        if (w <= 0.0f || h <= 0.0f) return;
        hud_quad(x, y, x + w, y, x + w, y + h, x, y + h, color, alpha);
    }

    void hud_line(Vec2 a, Vec2 b, float thickness, Vec3 color, float alpha = 1.0f) {
        const float dx = b.x - a.x;
        const float dy = b.y - a.y;
        const float len = std::sqrt(dx * dx + dy * dy);
        if (len < 1e-4f) return;
        const float nx = -dy / len * thickness * 0.5f;
        const float ny = dx / len * thickness * 0.5f;
        hud_quad(a.x - nx, a.y - ny, b.x - nx, b.y - ny,
                 b.x + nx, b.y + ny, a.x + nx, a.y + ny, color, alpha);
    }

private:
    void push(Vec3 p, Vec3 n, Vec3 c, float emissive, float alpha) {
        verts_.push_back(Vertex{p.x, p.y, p.z, n.x, n.y, n.z, c.x, c.y, c.z, emissive, alpha});
    }

    std::vector<Vertex> verts_;
};

// ---------------------------------------------------------------------------
// OpenGL renderer: one shader, one streamed vertex buffer
// ---------------------------------------------------------------------------
struct PointLight {
    Vec3 pos;
    Vec3 color;
    float range = 1.0f;
};

class Renderer {
public:
    Renderer() = default;

    Renderer(const Renderer&) = delete("Renderer owns GL objects; pass by reference");
    Renderer& operator=(const Renderer&) = delete("Renderer owns GL objects; pass by reference");

    ~Renderer() { shutdown(); }

    bool init() {
        const char* vs_src = R"GLSL(
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aEmissive;
layout(location = 4) in float aAlpha;

uniform mat4 uViewProj;

out vec3 vWorld;
out vec3 vNormal;
out vec3 vColor;
out float vEmissive;
out float vAlpha;

void main() {
    vWorld = aPos;
    vNormal = aNormal;
    vColor = aColor;
    vEmissive = aEmissive;
    vAlpha = aAlpha;
    gl_Position = uViewProj * vec4(aPos, 1.0);
}
)GLSL";

        const char* fs_src = R"GLSL(
#version 330 core
in vec3 vWorld;
in vec3 vNormal;
in vec3 vColor;
in float vEmissive;
in float vAlpha;

uniform vec3 uCamPos;
uniform vec3 uLightDir;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform int uLit;
uniform int uNumLights;
uniform vec3 uPointPos[8];
uniform vec3 uPointColor[8];
uniform float uPointRange[8];

out vec4 FragColor;

void main() {
    vec3 base = vColor;
    vec3 color;
    if (uLit == 1) {
        vec3 n = normalize(vNormal);
        vec3 v = normalize(uCamPos - vWorld);
        float diff = max(dot(n, normalize(-uLightDir)), 0.0);
        float rim = pow(1.0 - max(dot(n, v), 0.0), 2.0);
        color = base * (0.30 + 0.70 * diff);
        color += vec3(0.10, 0.22, 0.38) * rim * 0.55;

        for (int i = 0; i < uNumLights; ++i) {
            vec3 d = uPointPos[i] - vWorld;
            float dist = length(d);
            float att = max(0.0, 1.0 - dist / max(uPointRange[i], 0.001));
            att *= att;
            color += base * uPointColor[i] * att * 1.8;
        }

        color = mix(color, base, vEmissive);
        float fog = 1.0 - exp(-length(uCamPos - vWorld) * uFogDensity);
        color = mix(color, uFogColor, clamp(fog, 0.0, 0.92));
    } else {
        color = base;
    }
    FragColor = vec4(color, vAlpha);
}
)GLSL";

        const GLuint vs = compile(GL_VERTEX_SHADER, vs_src);
        const GLuint fs = compile(GL_FRAGMENT_SHADER, fs_src);
        if (vs == 0 || fs == 0) return false;

        program_ = glCreateProgram();
        glAttachShader(program_, vs);
        glAttachShader(program_, fs);
        glLinkProgram(program_);
        glDeleteShader(vs);
        glDeleteShader(fs);

        GLint ok = 0;
        glGetProgramiv(program_, GL_LINK_STATUS, &ok);
        if (ok == 0) {
            char log[2048];
            glGetProgramInfoLog(program_, sizeof log, nullptr, log);
            std::fprintf(stderr, "GL link failed:\n%s\n", log);
            return false;
        }

        u_viewproj_ = glGetUniformLocation(program_, "uViewProj");
        u_campos_ = glGetUniformLocation(program_, "uCamPos");
        u_lightdir_ = glGetUniformLocation(program_, "uLightDir");
        u_fogcolor_ = glGetUniformLocation(program_, "uFogColor");
        u_fogdensity_ = glGetUniformLocation(program_, "uFogDensity");
        u_lit_ = glGetUniformLocation(program_, "uLit");
        u_numlights_ = glGetUniformLocation(program_, "uNumLights");
        u_pointpos_ = glGetUniformLocation(program_, "uPointPos[0]");
        u_pointcolor_ = glGetUniformLocation(program_, "uPointColor[0]");
        u_pointrange_ = glGetUniformLocation(program_, "uPointRange[0]");

        glGenVertexArrays(1, &vao_);
        glBindVertexArray(vao_);
        glGenBuffers(1, &vbo_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);

        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                              reinterpret_cast<void*>(offsetof(Vertex, px)));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                              reinterpret_cast<void*>(offsetof(Vertex, nx)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                              reinterpret_cast<void*>(offsetof(Vertex, r)));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                              reinterpret_cast<void*>(offsetof(Vertex, emissive)));
        glEnableVertexAttribArray(4);
        glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                              reinterpret_cast<void*>(offsetof(Vertex, alpha)));

        glBindVertexArray(0);
        return true;
    }

    void shutdown() {
        if (vbo_ != 0) { glDeleteBuffers(1, &vbo_); vbo_ = 0; }
        if (vao_ != 0) { glDeleteVertexArrays(1, &vao_); vao_ = 0; }
        if (program_ != 0) { glDeleteProgram(program_); program_ = 0; }
    }

    void draw(const MeshBatch& batch, const Mat4& view_proj, bool lit, Vec3 camera,
              const std::array<PointLight, cfg::max_lights>& lights, int light_count,
              float fog_density) {
        if (batch.size() == 0) return;

        glUseProgram(program_);
        glUniformMatrix4fv(u_viewproj_, 1, GL_FALSE, view_proj.m.data());
        glUniform3f(u_campos_, camera.x, camera.y, camera.z);
        glUniform3f(u_lightdir_, -0.45f, -0.80f, -0.38f);
        glUniform3f(u_fogcolor_, cfg::fog_color.x, cfg::fog_color.y, cfg::fog_color.z);
        glUniform1f(u_fogdensity_, fog_density);
        glUniform1i(u_lit_, lit ? 1 : 0);

        const int count = std::clamp(light_count, 0, cfg::max_lights);
        glUniform1i(u_numlights_, count);
        if (count > 0) {
            std::array<float, cfg::max_lights * 3> positions{};
            std::array<float, cfg::max_lights * 3> colors{};
            std::array<float, cfg::max_lights> ranges{};
            for (int i = 0; i < count; ++i) {
                const std::size_t k = static_cast<std::size_t>(i);
                positions[k * 3 + 0] = lights[k].pos.x;
                positions[k * 3 + 1] = lights[k].pos.y;
                positions[k * 3 + 2] = lights[k].pos.z;
                colors[k * 3 + 0] = lights[k].color.x;
                colors[k * 3 + 1] = lights[k].color.y;
                colors[k * 3 + 2] = lights[k].color.z;
                ranges[k] = lights[k].range;
            }
            glUniform3fv(u_pointpos_, count, positions.data());
            glUniform3fv(u_pointcolor_, count, colors.data());
            glUniform1fv(u_pointrange_, count, ranges.data());
        }

        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        const auto& verts = batch.vertices();
        glBufferData(GL_ARRAY_BUFFER,
                     static_cast<GLsizeiptr>(verts.size() * sizeof(Vertex)),
                     verts.data(), GL_STREAM_DRAW);
        glDrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(verts.size()));
        glBindVertexArray(0);
    }

private:
    static GLuint compile(GLenum type, const char* src) {
        const GLuint shader = glCreateShader(type);
        glShaderSource(shader, 1, &src, nullptr);
        glCompileShader(shader);

        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (ok == 0) {
            char log[2048];
            glGetShaderInfoLog(shader, sizeof log, nullptr, log);
            std::fprintf(stderr, "GL shader compile failed:\n%s\n", log);
            glDeleteShader(shader);
            return 0;
        }
        return shader;
    }

    GLuint program_ = 0;
    GLuint vao_ = 0;
    GLuint vbo_ = 0;

    GLint u_viewproj_ = -1;
    GLint u_campos_ = -1;
    GLint u_lightdir_ = -1;
    GLint u_fogcolor_ = -1;
    GLint u_fogdensity_ = -1;
    GLint u_lit_ = -1;
    GLint u_numlights_ = -1;
    GLint u_pointpos_ = -1;
    GLint u_pointcolor_ = -1;
    GLint u_pointrange_ = -1;
};

// ---------------------------------------------------------------------------
// 5x7 bitmap font for the HUD (drawn as quads, no font library needed)
// ---------------------------------------------------------------------------
using Glyph = std::array<std::uint8_t, 7>;

[[nodiscard]] Glyph glyph_for(char ch) {
    switch (ch) {
        case 'A': return {0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001};
        case 'B': return {0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110};
        case 'C': return {0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110};
        case 'D': return {0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110};
        case 'E': return {0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111};
        case 'F': return {0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000};
        case 'G': return {0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110};
        case 'H': return {0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001};
        case 'I': return {0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110};
        case 'J': return {0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100};
        case 'K': return {0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001};
        case 'L': return {0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111};
        case 'M': return {0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001};
        case 'N': return {0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001};
        case 'O': return {0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110};
        case 'P': return {0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000};
        case 'Q': return {0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101};
        case 'R': return {0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001};
        case 'S': return {0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110};
        case 'T': return {0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100};
        case 'U': return {0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110};
        case 'V': return {0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100};
        case 'W': return {0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010};
        case 'X': return {0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001};
        case 'Y': return {0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100};
        case 'Z': return {0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111};
        case '0': return {0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110};
        case '1': return {0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110};
        case '2': return {0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111};
        case '3': return {0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110};
        case '4': return {0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010};
        case '5': return {0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110};
        case '6': return {0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110};
        case '7': return {0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000};
        case '8': return {0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110};
        case '9': return {0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100};
        case ':': return {0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000};
        case '.': return {0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100};
        case '-': return {0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000};
        case '/': return {0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000};
        case '!': return {0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100};
        case '+': return {0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000};
        case '%': return {0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011};
        case '>': return {0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000};
        case '<': return {0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010};
        case '?': return {0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b00000, 0b00100};
        case ',': return {0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b01000};
        case '(': return {0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010};
        case ')': return {0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000};
        default: return {};
    }
}

// ---------------------------------------------------------------------------
// Game data
// ---------------------------------------------------------------------------
enum class State { Title, Playing, Paused, GameOver };
enum class EnemyType : std::uint8_t { Drone, Spitter, Brute };

struct Obstacle {
    Vec3 min;
    Vec3 max;
};

struct Player {
    Vec3 pos{0.0f, 0.0f, 20.0f};  // feet position
    float yaw = 0.0f;
    float pitch = 0.0f;
    float vy = 0.0f;
    float health = 100.0f;
    float bob = 0.0f;
    float bob_time = 0.0f;
    int mag = cfg::mag_size;
    float fire_cd = 0.0f;
    float reload_t = 0.0f;
    bool reloading = false;
    bool on_ground = true;
};

struct Enemy {
    Vec3 pos{};
    EnemyType type = EnemyType::Drone;
    float hp = 1.0f;
    float max_hp = 1.0f;
    float radius = 0.6f;
    float speed = 3.0f;
    float phase = 0.0f;
    float attack_cd = 0.0f;
    float hit_flash = 0.0f;
};

struct Projectile {
    Vec3 pos{};
    Vec3 vel{};
    float life = 0.0f;
    float damage = 0.0f;
    float radius = 0.18f;
    bool hostile = true;
};

struct Particle {
    Vec3 pos{};
    Vec3 vel{};
    Vec3 color{};
    float life = 0.0f;
    float max_life = 1.0f;
    float size = 0.05f;
    float gravity = 0.0f;
};

struct Beam {
    Vec3 a{};
    Vec3 b{};
    Vec3 color{};
    float life = 0.0f;
    float max_life = 1.0f;
    float width = 0.02f;
};

struct Flash {
    Vec3 pos{};
    Vec3 color{};
    float radius = 1.0f;
    float range = 4.0f;
    float life = 0.0f;
    float max_life = 1.0f;
};

struct ShotHit {
    Vec3 point{};
    int enemy = -1;
    bool head = false;
};

// ---------------------------------------------------------------------------
// Game
// ---------------------------------------------------------------------------
class Game {
public:
    Game() = default;

    // C++26: deleted functions with a reason.
    Game(const Game&) = delete("Game owns SDL/GL resources; pass it by reference");
    Game& operator=(const Game&) = delete("Game owns SDL/GL resources; pass it by reference");

    ~Game() { shutdown(); }

    bool init(bool demo, int smoke_frames, const char* screenshot) {
        demo_ = demo;
        smoke_frames_ = smoke_frames;
        screenshot_ = screenshot;
        fixed_step_ = smoke_frames >= 0;

        if (!SDL_Init(SDL_INIT_VIDEO)) {
            std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
            return false;
        }

        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
        SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
        SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
        SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1);
        SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 4);

        const SDL_WindowFlags flags =
            SDL_WINDOW_OPENGL | (fixed_step_ ? SDL_WINDOW_HIDDEN : 0);

        auto create = [&]() -> bool {
            window_ = SDL_CreateWindow("VOIDSTRIKE - C++26 / OpenGL", cfg::win_w, cfg::win_h, flags);
            if (window_ == nullptr) return false;
            context_ = SDL_GL_CreateContext(window_);
            return context_ != nullptr;
        };

        if (!create()) {
            if (window_ != nullptr) {
                SDL_DestroyWindow(window_);
                window_ = nullptr;
            }
            SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 0);
            SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 0);
            if (!create()) {
                std::fprintf(stderr, "SDL/OpenGL init failed: %s\n", SDL_GetError());
                return false;
            }
        }

        SDL_GL_SetSwapInterval(fixed_step_ ? 0 : 1);

        if (!renderer_.init()) {
            std::fprintf(stderr, "Renderer init failed\n");
            return false;
        }

        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glDisable(GL_CULL_FACE);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glEnable(GL_MULTISAMPLE);

        setup_arena();
        reset_game();
        state_ = State::Title;

        if (demo_ || fixed_step_) {
            start_game();
        }
        return true;
    }

    void run() {
        Uint64 last = SDL_GetTicks();

        while (running_) {
            SDL_Event event;
            while (SDL_PollEvent(&event)) {
                handle_event(event);
            }
            if (!running_) break;

            const Uint64 now = SDL_GetTicks();
            const float raw_dt = static_cast<float>(now - last) / 1000.0f;
            last = now;
            const float dt = fixed_step_ ? (1.0f / 60.0f) : clampf(raw_dt, 0.0f, 0.05f);

            update(dt);
            draw();

            if (screenshot_ != nullptr && fixed_step_ && frame_ + 1 >= smoke_frames_) {
                save_screenshot(screenshot_);
            }

            SDL_GL_SwapWindow(window_);
            ++frame_;

            if (fixed_step_ && frame_ >= smoke_frames_) {
                running_ = false;
            }
        }
    }

    void shutdown() {
        renderer_.shutdown();
        if (context_ != nullptr) {
            SDL_GL_DestroyContext(context_);
            context_ = nullptr;
        }
        if (window_ != nullptr) {
            SDL_DestroyWindow(window_);
            window_ = nullptr;
        }
        SDL_Quit();
    }

private:
    // -----------------------------------------------------------------------
    // Setup
    // -----------------------------------------------------------------------
    void setup_arena() {
        obstacles_.clear();

        const float h = cfg::arena_half;
        // Four walls (thick boxes just outside the play field).
        obstacles_.push_back({{-h - 1.0f, -1.0f, -h - 1.0f}, {h + 1.0f, cfg::wall_height, -h}});
        obstacles_.push_back({{-h - 1.0f, -1.0f, h}, {h + 1.0f, cfg::wall_height, h + 1.0f}});
        obstacles_.push_back({{-h - 1.0f, -1.0f, -h - 1.0f}, {-h, cfg::wall_height, h + 1.0f}});
        obstacles_.push_back({{h, -1.0f, -h - 1.0f}, {h + 1.0f, cfg::wall_height, h + 1.0f}});

        // Pillars.
        constexpr std::array<Vec2, 6> pillars{{
            {10.0f, 10.0f}, {-10.0f, 10.0f}, {10.0f, -10.0f},
            {-10.0f, -10.0f}, {20.0f, 0.0f}, {-20.0f, 0.0f},
        }};
        pillars_ = pillars;
        for (const Vec2 p : pillars_) {
            obstacles_.push_back({{p.x - 1.1f, 0.0f, p.y - 1.1f}, {p.x + 1.1f, 5.5f, p.y + 1.1f}});
        }
    }

    void reset_game() {
        player_ = Player{};
        player_.pos = {0.0f, 0.0f, 20.0f};
        player_.yaw = 0.0f;
        player_.pitch = 0.0f;
        player_.health = 100.0f;
        player_.mag = cfg::mag_size;

        enemies_.clear();
        projectiles_.clear();
        particles_.clear();
        beams_.clear();
        flashes_.clear();
        light_count_ = 0;

        score_ = 0;
        wave_ = 0;
        wave_delay_ = 1.0f;
        message_.clear();
        message_timer_ = 0.0f;
        damage_flash_ = 0.0f;
        hit_marker_ = 0.0f;
        shake_ = 0.0f;
        recoil_ = 0.0f;
        muzzle_timer_ = 0.0f;
        death_timer_ = 0.0f;
        mouse_held_ = false;
        demo_fire_ = false;
        frame_ = 0;
    }

    void start_game() {
        reset_game();
        state_ = State::Playing;
        if (!demo_) {
            capture_mouse(true);
        }
    }

    void capture_mouse(bool enable) {
        if (window_ != nullptr) {
            SDL_SetWindowRelativeMouseMode(window_, enable);
        }
    }

    void pause() {
        state_ = State::Paused;
        mouse_held_ = false;
        capture_mouse(false);
    }

    void resume() {
        state_ = State::Playing;
        capture_mouse(!demo_);
    }

    // -----------------------------------------------------------------------
    // Input
    // -----------------------------------------------------------------------
    void handle_event(const SDL_Event& event) {
        if (event.type == SDL_EVENT_QUIT) {
            running_ = false;
            return;
        }

        if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
            handle_key(event.key.key);
        } else if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
            if (event.button.button == SDL_BUTTON_LEFT) {
                mouse_held_ = true;
                if (state_ == State::Title) {
                    start_game();
                } else if (state_ == State::Paused) {
                    resume();
                } else if (state_ == State::GameOver) {
                    start_game();
                }
            }
        } else if (event.type == SDL_EVENT_MOUSE_BUTTON_UP) {
            if (event.button.button == SDL_BUTTON_LEFT) {
                mouse_held_ = false;
            }
        }
    }

    void handle_key(SDL_Keycode key) {
        if (state_ == State::Title) {
            if (key == SDLK_ESCAPE) {
                running_ = false;
            } else if (key == SDLK_SPACE || key == SDLK_RETURN) {
                start_game();
            }
            return;
        }

        if (key == SDLK_ESCAPE) {
            if (state_ == State::Playing) {
                pause();
            } else if (state_ == State::Paused) {
                resume();
            } else if (state_ == State::GameOver) {
                running_ = false;
            }
            return;
        }

        if (state_ == State::Playing) {
            if (key == SDLK_R) {
                begin_reload();
            } else if (key == SDLK_SPACE) {
                jump();
            }
        } else if (state_ == State::GameOver) {
            if (key == SDLK_R || key == SDLK_SPACE || key == SDLK_RETURN) {
                start_game();
            }
        }
    }

    void jump() {
        if (player_.on_ground) {
            player_.vy = cfg::jump_speed;
            player_.on_ground = false;
        }
    }

    // -----------------------------------------------------------------------
    // Simulation
    // -----------------------------------------------------------------------
    void update(float dt) {
        time_ += dt;
        message_timer_ = std::max(0.0f, message_timer_ - dt);
        damage_flash_ = std::max(0.0f, damage_flash_ - dt * 1.6f);
        hit_marker_ = std::max(0.0f, hit_marker_ - dt);
        shake_ = std::max(0.0f, shake_ - dt * 2.2f);
        recoil_ = std::max(0.0f, recoil_ - dt * 6.0f);
        muzzle_timer_ = std::max(0.0f, muzzle_timer_ - dt);

        update_beams(dt);
        update_flashes(dt);

        if (state_ == State::Title) {
            update_particles(dt);
            return;
        }
        if (state_ == State::Paused) {
            return;
        }
        if (state_ == State::GameOver) {
            update_particles(dt);
            death_timer_ += dt;
            if (fixed_step_ && death_timer_ > 1.0f) {
                start_game();
            }
            return;
        }

        update_look();
        if (demo_) {
            demo_control(dt);
        }
        update_player(dt);
        update_weapon(dt);
        update_enemies(dt);
        update_projectiles(dt);
        update_particles(dt);
        update_waves(dt);

        contract_assert(player_.health >= 0.0f && player_.health <= 100.0f);
        contract_assert(player_.mag >= 0 && player_.mag <= cfg::mag_size);
    }

    void update_look() {
        if (demo_) return;
        float dx = 0.0f;
        float dy = 0.0f;
        SDL_GetRelativeMouseState(&dx, &dy);
        player_.yaw += dx * cfg::mouse_sens;
        player_.pitch = clampf(player_.pitch - dy * cfg::mouse_sens, -1.50f, 1.50f);
    }

    void update_player(float dt) {
        const bool* keys = SDL_GetKeyboardState(nullptr);
        contract_assert(keys != nullptr);

        float ix = 0.0f;
        float iz = 0.0f;
        if (keys[SDL_SCANCODE_W]) iz += 1.0f;
        if (keys[SDL_SCANCODE_S]) iz -= 1.0f;
        if (keys[SDL_SCANCODE_D]) ix += 1.0f;
        if (keys[SDL_SCANCODE_A]) ix -= 1.0f;

        Vec3 wish = flat_forward() * iz + right() * ix;
        if (length_sq(wish) > 1e-6f) {
            wish = normalize(wish);
        }

        const float speed = keys[SDL_SCANCODE_LSHIFT] ? 9.2f : 6.2f;
        move_xz(wish.x * speed * dt, wish.z * speed * dt);

        const bool moving = length_sq(wish) > 1e-6f && player_.on_ground;
        player_.bob = lerp(player_.bob, moving ? 1.0f : 0.0f, std::min(1.0f, dt * 8.0f));
        player_.bob_time += dt * (4.0f + player_.bob * 6.0f);

        player_.vy -= cfg::gravity * dt;
        player_.pos.y += player_.vy * dt;
        if (player_.pos.y <= 0.0f) {
            player_.pos.y = 0.0f;
            player_.vy = 0.0f;
            player_.on_ground = true;
        } else {
            player_.on_ground = false;
        }
    }

    void move_xz(float dx, float dz) {
        const float nx = player_.pos.x + dx;
        if (!blocked(nx, player_.pos.z, cfg::player_radius)) {
            player_.pos.x = nx;
        }
        const float nz = player_.pos.z + dz;
        if (!blocked(player_.pos.x, nz, cfg::player_radius)) {
            player_.pos.z = nz;
        }

        const float lim = cfg::arena_half - cfg::player_radius - 0.02f;
        player_.pos.x = clampf(player_.pos.x, -lim, lim);
        player_.pos.z = clampf(player_.pos.z, -lim, lim);
    }

    [[nodiscard]] bool blocked(float x, float z, float radius) const {
        for (const Obstacle& o : obstacles_) {
            if (o.max.y <= 0.05f) continue;
            if (x + radius > o.min.x && x - radius < o.max.x &&
                z + radius > o.min.z && z - radius < o.max.z) {
                return true;
            }
        }
        return false;
    }

    // -----------------------------------------------------------------------
    // Camera / weapon transforms
    // -----------------------------------------------------------------------
    [[nodiscard]] Vec3 forward() const {
        const float cp = std::cos(player_.pitch);
        return {std::sin(player_.yaw) * cp, std::sin(player_.pitch), -std::cos(player_.yaw) * cp};
    }

    [[nodiscard]] Vec3 flat_forward() const {
        return {std::sin(player_.yaw), 0.0f, -std::cos(player_.yaw)};
    }

    [[nodiscard]] Vec3 right() const {
        return {std::cos(player_.yaw), 0.0f, std::sin(player_.yaw)};
    }

    [[nodiscard]] Vec3 up() const {
        return normalize(cross(right(), forward()));
    }

    [[nodiscard]] Vec3 eye_pos() const {
        const float bob = std::sin(player_.bob_time) * 0.045f * player_.bob;
        Vec3 e = player_.pos + Vec3{0.0f, cfg::eye_height + bob, 0.0f};
        if (shake_ > 0.001f) {
            e += right() * (std::sin(time_ * 71.0f) * shake_ * 0.06f);
            e += Vec3{0.0f, 1.0f, 0.0f} * (std::cos(time_ * 57.0f) * shake_ * 0.05f);
        }
        return e;
    }

    [[nodiscard]] Vec3 gun_base() const {
        const float bob = std::sin(player_.bob_time) * 0.012f * player_.bob;
        return eye_pos() + forward() * (0.62f - recoil_ * 0.10f) +
               right() * 0.30f + up() * (-0.24f + bob);
    }

    [[nodiscard]] Vec3 muzzle_position() const {
        return gun_base() + forward() * 0.58f;
    }

    [[nodiscard]] Mat4 view_matrix() const {
        if (state_ == State::Title) {
            const float a = time_ * 0.12f;
            const Vec3 eye{std::cos(a) * 24.0f, 8.0f, std::sin(a) * 24.0f};
            return look_at(eye, {0.0f, 2.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
        }

        Vec3 e = eye_pos();
        if (state_ == State::GameOver) {
            const float t = std::min(1.0f, death_timer_ * 0.9f);
            e.y = lerp(e.y, player_.pos.y + 0.7f, t);
        }
        return look_at(e, e + forward(), {0.0f, 1.0f, 0.0f});
    }

    // -----------------------------------------------------------------------
    // Weapon
    // -----------------------------------------------------------------------
    void update_weapon(float dt) {
        player_.fire_cd = std::max(0.0f, player_.fire_cd - dt);

        if (player_.reloading) {
            player_.reload_t -= dt;
            if (player_.reload_t <= 0.0f) {
                player_.mag = cfg::mag_size;
                player_.reloading = false;
            }
        }

        if ((mouse_held_ || demo_fire_) && !player_.reloading && player_.fire_cd <= 0.0f) {
            fire_weapon();
        }

        if (player_.mag == 0 && !player_.reloading) {
            begin_reload();
        }
    }

    void begin_reload() {
        if (!player_.reloading && player_.mag < cfg::mag_size) {
            player_.reloading = true;
            player_.reload_t = cfg::reload_time;
        }
    }

    void fire_weapon() {
        if (player_.reloading || player_.mag <= 0) return;

        --player_.mag;
        player_.fire_cd = cfg::fire_interval;
        recoil_ = std::min(1.4f, recoil_ + 0.45f);
        player_.pitch = clampf(player_.pitch + 0.006f, -1.50f, 1.50f);
        shake_ = std::min(1.2f, shake_ + 0.18f);
        muzzle_timer_ = 0.055f;

        Vec3 dir = forward();
        dir = normalize(dir + right() * rng_.range(-0.006f, 0.006f) +
                        up() * rng_.range(-0.006f, 0.006f));

        const ShotHit hit = trace_shot(eye_pos(), dir, 120.0f);
        beams_.push_back(Beam{muzzle_position(), hit.point, {0.45f, 0.95f, 1.0f},
                              0.07f, 0.07f, 0.025f});

        if (hit.enemy >= 0) {
            Enemy& e = enemies_[static_cast<std::size_t>(hit.enemy)];
            const int dmg = cfg::rifle_damage * (hit.head ? 2 : 1);
            e.hp -= static_cast<float>(dmg);
            e.hit_flash = 0.15f;
            hit_marker_ = 0.22f;
            spawn_sparks(hit.point, {1.0f, 0.85f, 0.35f}, 9);
            if (e.hp <= 0.0f) {
                kill_enemy(hit.enemy, hit.head);
            }
        } else {
            spawn_sparks(hit.point, {0.40f, 0.75f, 1.0f}, 5);
        }

        if (player_.mag == 0) {
            begin_reload();
        }
    }

    [[nodiscard]] ShotHit trace_shot(Vec3 origin, Vec3 dir, float max_dist) const {
        float best = ray_obstacles(origin, dir, max_dist);
        int best_enemy = -1;

        for (std::size_t i = 0; i < enemies_.size(); ++i) {
            const Enemy& e = enemies_[i];
            float t = 0.0f;
            if (ray_sphere(origin, dir, e.pos, e.radius * 1.05f, t) && t < best) {
                best = t;
                best_enemy = static_cast<int>(i);
            }
        }

        const Vec3 point = origin + dir * best;
        bool head = false;
        if (best_enemy >= 0) {
            const Enemy& e = enemies_[static_cast<std::size_t>(best_enemy)];
            head = point.y > e.pos.y + e.radius * 0.35f;
        }
        return {point, best_enemy, head};
    }

    [[nodiscard]] float ray_obstacles(Vec3 origin, Vec3 dir, float max_t) const {
        float best = max_t;

        for (const Obstacle& o : obstacles_) {
            float tmin = 0.0f;
            float tmax = best;
            bool hit = true;

            const float o_arr[3] = {origin.x, origin.y, origin.z};
            const float d_arr[3] = {dir.x, dir.y, dir.z};
            const float mn[3] = {o.min.x, o.min.y, o.min.z};
            const float mx[3] = {o.max.x, o.max.y, o.max.z};

            for (int a = 0; a < 3; ++a) {
                if (std::abs(d_arr[a]) < 1e-6f) {
                    if (o_arr[a] < mn[a] || o_arr[a] > mx[a]) {
                        hit = false;
                        break;
                    }
                } else {
                    float t1 = (mn[a] - o_arr[a]) / d_arr[a];
                    float t2 = (mx[a] - o_arr[a]) / d_arr[a];
                    if (t1 > t2) std::swap(t1, t2);
                    tmin = std::max(tmin, t1);
                    tmax = std::min(tmax, t2);
                    if (tmin > tmax) {
                        hit = false;
                        break;
                    }
                }
            }

            if (hit && tmax > 0.0f && tmin < best) {
                best = std::max(tmin, 0.0f);
            }
        }

        if (dir.y < -1e-5f) {
            const float t = -origin.y / dir.y;
            if (t > 0.0f && t < best) best = t;
        }
        return best;
    }

    [[nodiscard]] static bool ray_sphere(Vec3 o, Vec3 d, Vec3 c, float r, float& t) {
        const Vec3 oc = o - c;
        const float b = dot(oc, d);
        const float cc = dot(oc, oc) - r * r;
        const float disc = b * b - cc;
        if (disc < 0.0f) return false;

        const float sq = std::sqrt(disc);
        const float t0 = -b - sq;
        const float t1 = -b + sq;
        if (t1 < 0.0f) return false;
        t = (t0 >= 0.0f) ? t0 : t1;
        return true;
    }

    void kill_enemy(int index, bool headshot) {
        contract_assert(index >= 0 && index < static_cast<int>(enemies_.size()));

        const Enemy e = enemies_[static_cast<std::size_t>(index)];
        const int base = (e.type == EnemyType::Drone) ? 100
                       : (e.type == EnemyType::Spitter) ? 150 : 300;
        score_ += headshot ? base * 2 : base;

        const Vec3 color = (e.type == EnemyType::Brute) ? Vec3{1.0f, 0.35f, 0.10f}
                         : (e.type == EnemyType::Spitter) ? Vec3{1.0f, 0.20f, 0.65f}
                         : Vec3{1.0f, 0.55f, 0.15f};
        explode(e.pos, color, e.type == EnemyType::Brute ? 46 : 26);

        enemies_.erase(enemies_.begin() + index);
    }

    // -----------------------------------------------------------------------
    // Effects
    // -----------------------------------------------------------------------
    [[nodiscard]] Vec3 random_unit() {
        for (int i = 0; i < 16; ++i) {
            const Vec3 v{rng_.range(-1.0f, 1.0f), rng_.range(-1.0f, 1.0f), rng_.range(-1.0f, 1.0f)};
            const float l = length_sq(v);
            if (l > 1e-4f && l <= 1.0f) {
                return v / std::sqrt(l);
            }
        }
        return {0.0f, 1.0f, 0.0f};
    }

    void spawn_particle(Vec3 pos, Vec3 vel, Vec3 color, float life, float size, float gravity) {
        if (particles_.size() >= static_cast<std::size_t>(cfg::max_particles)) return;
        particles_.push_back(Particle{pos, vel, color, life, life, size, gravity});
    }

    void spawn_sparks(Vec3 pos, Vec3 color, int count) {
        for (int i = 0; i < count; ++i) {
            spawn_particle(pos, random_unit() * rng_.range(2.0f, 8.0f), color,
                           rng_.range(0.18f, 0.45f), rng_.range(0.025f, 0.075f), 8.0f);
        }
    }

    void explode(Vec3 pos, Vec3 color, int count) {
        for (int i = 0; i < count; ++i) {
            Vec3 v = random_unit() * rng_.range(3.0f, 11.0f);
            v.y += rng_.range(0.0f, 4.0f);
            spawn_particle(pos, v, color, rng_.range(0.35f, 1.1f),
                           rng_.range(0.05f, 0.16f), 7.0f);
        }
        if (flashes_.size() < static_cast<std::size_t>(cfg::max_flashes)) {
            flashes_.push_back(Flash{pos, color, 1.2f, 9.0f, 0.35f, 0.35f});
        }
        shake_ = std::min(1.4f, shake_ + 0.25f);
    }

    void damage_player(float amount) {
        if (state_ != State::Playing) return;

        player_.health = std::max(0.0f, player_.health - amount);
        damage_flash_ = std::min(1.0f, damage_flash_ + 0.6f);
        shake_ = std::min(1.5f, shake_ + 0.5f);

        if (player_.health <= 0.0f) {
            state_ = State::GameOver;
            death_timer_ = 0.0f;
            mouse_held_ = false;
            capture_mouse(false);
        }
    }

    void add_light(Vec3 pos, Vec3 color, float range) {
        if (light_count_ >= cfg::max_lights) return;
        lights_[static_cast<std::size_t>(light_count_)] = PointLight{pos, color, range};
        ++light_count_;
    }

    void for_each_enemy(std::function_ref<void(Enemy&)> fn) {
        for (Enemy& e : enemies_) {
            fn(e);
        }
    }

    // -----------------------------------------------------------------------
    // Enemies, waves, projectiles
    // -----------------------------------------------------------------------
    void update_enemies(float dt) {
        const Vec3 eye = eye_pos();

        for_each_enemy([&](Enemy& e) {
            e.hit_flash = std::max(0.0f, e.hit_flash - dt);
            e.attack_cd = std::max(0.0f, e.attack_cd - dt);
            e.phase += dt;

            const Vec3 to = eye - e.pos;
            const float dist = length(to);
            const Vec3 dir = (dist > 1e-4f) ? to / dist : Vec3{0.0f, 0.0f, 1.0f};

            Vec3 move{};
            switch (e.type) {
                case EnemyType::Drone: {
                    move = Vec3{dir.x, 0.0f, dir.z};
                    if (length_sq(move) > 1e-6f) move = normalize(move);
                    move = move * e.speed;
                    move.y = (2.2f + std::sin(e.phase * 2.1f) * 0.25f - e.pos.y) * 2.0f;
                    break;
                }
                case EnemyType::Spitter: {
                    Vec3 flat{dir.x, 0.0f, dir.z};
                    if (length_sq(flat) > 1e-6f) flat = normalize(flat);
                    Vec3 radial = flat;
                    if (dist < 10.0f) {
                        radial = radial * -1.0f;
                    } else if (dist < 14.0f) {
                        radial = Vec3{};
                    }
                    const Vec3 strafe = right() * std::sin(e.phase * 1.3f);
                    move = radial * e.speed + strafe * (e.speed * 0.45f);
                    move.y = (1.8f - e.pos.y) * 2.0f;
                    break;
                }
                case EnemyType::Brute: {
                    Vec3 flat{dir.x, 0.0f, dir.z};
                    if (length_sq(flat) > 1e-6f) flat = normalize(flat);
                    move = flat * e.speed;
                    move.y = (1.2f - e.pos.y) * 2.0f;
                    break;
                }
            }

            const float nx = e.pos.x + move.x * dt;
            if (!blocked(nx, e.pos.z, e.radius)) e.pos.x = nx;
            const float nz = e.pos.z + move.z * dt;
            if (!blocked(e.pos.x, nz, e.radius)) e.pos.z = nz;
            e.pos.y = clampf(e.pos.y + move.y * dt, 0.6f, 4.0f);

            const float lim = cfg::arena_half - e.radius;
            e.pos.x = clampf(e.pos.x, -lim, lim);
            e.pos.z = clampf(e.pos.z, -lim, lim);

            if (length(eye - e.pos) < e.radius + 0.95f && e.attack_cd <= 0.0f) {
                damage_player(e.type == EnemyType::Brute ? 22.0f : 10.0f);
                e.attack_cd = (e.type == EnemyType::Brute) ? 1.1f : 0.8f;
            }

            if (e.type == EnemyType::Spitter && dist > 4.0f && dist < 28.0f &&
                e.attack_cd <= 0.0f) {
                const Vec3 origin = e.pos + dir * 0.8f;
                Vec3 aim = eye - origin;
                const float aim_len = length(aim);
                if (aim_len > 1e-4f) {
                    aim = aim / aim_len;
                    if (ray_obstacles(origin, aim, aim_len) >= aim_len - 0.3f) {
                        if (projectiles_.size() <
                            static_cast<std::size_t>(cfg::max_projectiles)) {
                            projectiles_.push_back(Projectile{origin, aim * 16.0f, 6.0f, 9.0f,
                                                              0.18f, true});
                            e.attack_cd = 1.9f;
                        }
                    }
                }
            }
        });
    }

    void spawn_enemy(EnemyType type)
        pre(enemies_.size() < static_cast<std::size_t>(cfg::max_enemies))
    {
        const Vec3 base = find_spawn();
        Enemy e{};
        e.type = type;
        e.phase = rng_.range(0.0f, 2.0f * kPi);
        e.attack_cd = rng_.range(0.6f, 1.6f);

        switch (type) {
            case EnemyType::Drone:
                e.radius = 0.62f;
                e.speed = 4.0f + static_cast<float>(wave_) * 0.12f;
                e.max_hp = 55.0f;
                e.pos = {base.x, 2.2f, base.z};
                break;
            case EnemyType::Spitter:
                e.radius = 0.75f;
                e.speed = 2.8f;
                e.max_hp = 85.0f;
                e.pos = {base.x, 1.8f, base.z};
                break;
            case EnemyType::Brute:
                e.radius = 1.15f;
                e.speed = 1.9f;
                e.max_hp = 230.0f;
                e.pos = {base.x, 1.2f, base.z};
                break;
        }

        e.max_hp *= 1.0f + static_cast<float>(wave_ - 1) * 0.07f;
        e.hp = e.max_hp;
        enemies_.push_back(e);
    }

    [[nodiscard]] Vec3 find_spawn() {
        for (int attempt = 0; attempt < 60; ++attempt) {
            const float angle = rng_.range(0.0f, 2.0f * kPi);
            const float radius = rng_.range(19.0f, 27.0f);
            const float x = std::cos(angle) * radius;
            const float z = std::sin(angle) * radius;

            if (blocked(x, z, 1.4f)) continue;
            if (length(Vec3{x, 0.0f, z} - player_.pos) < 9.0f) continue;
            return {x, 0.0f, z};
        }
        return {0.0f, 0.0f, -22.0f};
    }

    void start_wave(int n) {
        wave_ = n;
        wave_delay_ = 4.0f;

        const int count = std::min(4 + n * 2, 22);
        for (int i = 0; i < count; ++i) {
            EnemyType type = EnemyType::Drone;
            const float roll = rng_.unit();
            if (n >= 3 && roll < 0.16f) {
                type = EnemyType::Brute;
            } else if (n >= 2 && roll < 0.45f) {
                type = EnemyType::Spitter;
            }
            spawn_enemy(type);
        }

        message_ = "WAVE " + std::to_string(n);
        message_timer_ = 2.2f;
        flashes_.push_back(Flash{{0.0f, 0.3f, 0.0f}, {0.2f, 0.8f, 1.0f},
                                 3.0f, 10.0f, 0.6f, 0.6f});
    }

    void update_waves(float dt) {
        if (!enemies_.empty()) return;

        wave_delay_ -= dt;
        if (wave_delay_ <= 0.0f) {
            if (wave_ > 0) {
                player_.health = std::min(100.0f, player_.health + 15.0f);
            }
            start_wave(wave_ + 1);
        }
    }

    void update_projectiles(float dt) {
        std::size_t i = 0;
        while (i < projectiles_.size()) {
            Projectile& p = projectiles_[i];
            p.life -= dt;
            p.pos += p.vel * dt;

            bool remove = p.life <= 0.0f || p.pos.y < 0.02f;

            if (!remove) {
                for (const Obstacle& o : obstacles_) {
                    if (p.pos.x >= o.min.x && p.pos.x <= o.max.x &&
                        p.pos.y >= o.min.y && p.pos.y <= o.max.y &&
                        p.pos.z >= o.min.z && p.pos.z <= o.max.z) {
                        remove = true;
                        break;
                    }
                }
            }

            if (!remove) {
                const Vec3 player_center = player_.pos + Vec3{0.0f, 1.0f, 0.0f};
                if (length(p.pos - player_center) < p.radius + 0.72f) {
                    damage_player(p.damage);
                    remove = true;
                }
            }

            if (remove) {
                spawn_sparks(p.pos, {1.0f, 0.3f, 0.65f}, 6);
                projectiles_.erase(projectiles_.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    void update_particles(float dt) {
        std::size_t i = 0;
        while (i < particles_.size()) {
            Particle& p = particles_[i];
            p.life -= dt;
            if (p.life <= 0.0f) {
                particles_.erase(particles_.begin() + static_cast<std::ptrdiff_t>(i));
                continue;
            }
            p.vel.y -= p.gravity * dt;
            p.vel = p.vel * (1.0f - std::min(0.5f, 1.5f * dt));
            p.pos += p.vel * dt;
            if (p.pos.y < 0.03f && p.vel.y < 0.0f) {
                p.pos.y = 0.03f;
                p.vel.y *= -0.35f;
            }
            ++i;
        }
    }

    void update_flashes(float dt) {
        std::size_t i = 0;
        while (i < flashes_.size()) {
            flashes_[i].life -= dt;
            if (flashes_[i].life <= 0.0f) {
                flashes_.erase(flashes_.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    void update_beams(float dt) {
        std::size_t i = 0;
        while (i < beams_.size()) {
            beams_[i].life -= dt;
            if (beams_[i].life <= 0.0f) {
                beams_.erase(beams_.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Demo autopilot (smoke tests / screenshots)
    // -----------------------------------------------------------------------
    void demo_control(float dt) {
        const Vec3 eye = eye_pos();
        int best = -1;
        float best_dist = 1e30f;
        for (std::size_t i = 0; i < enemies_.size(); ++i) {
            const float d = length_sq(enemies_[i].pos - eye);
            if (d < best_dist) {
                best_dist = d;
                best = static_cast<int>(i);
            }
        }

        if (best >= 0) {
            const Vec3 to = enemies_[static_cast<std::size_t>(best)].pos - eye;
            const float len = length(to);
            if (len > 0.1f) {
                const float target_yaw = std::atan2(to.x, -to.z);
                const float target_pitch = std::asin(clampf(to.y / len, -0.85f, 0.85f));

                float dyaw = target_yaw - player_.yaw;
                while (dyaw > kPi) dyaw -= 2.0f * kPi;
                while (dyaw < -kPi) dyaw += 2.0f * kPi;

                player_.yaw += dyaw * std::min(1.0f, dt * 5.0f);
                player_.pitch += (target_pitch - player_.pitch) * std::min(1.0f, dt * 5.0f);

                const float err = std::acos(clampf(dot(forward(), normalize(to)), -1.0f, 1.0f));
                demo_fire_ = err < 0.14f;
            }
        } else {
            demo_fire_ = false;
        }

        const float strafe = std::sin(time_ * 0.7f);
        const Vec3 r = right();
        move_xz(r.x * strafe * 2.2f * dt, r.z * strafe * 2.2f * dt);
    }

    // -----------------------------------------------------------------------
    // Rendering
    // -----------------------------------------------------------------------
    void draw() {
        glViewport(0, 0, cfg::win_w, cfg::win_h);
        glClearColor(cfg::fog_color.x, cfg::fog_color.y, cfg::fog_color.z, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        build_world();

        const Mat4 view = view_matrix();
        const Mat4 proj = perspective(cfg::fov_deg * kPi / 180.0f,
                                      static_cast<float>(cfg::win_w) /
                                          static_cast<float>(cfg::win_h),
                                      0.05f, 200.0f);
        renderer_.draw(world_, proj * view, true, eye_pos(), lights_, light_count_,
                       cfg::fog_density);

        build_hud();
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        const Mat4 ui = ortho(0.0f, static_cast<float>(cfg::win_w),
                              static_cast<float>(cfg::win_h), 0.0f, -1.0f, 1.0f);
        renderer_.draw(hud_, ui, false, {}, lights_, 0, 0.0f);
        glDepthMask(GL_TRUE);
        glEnable(GL_DEPTH_TEST);
    }

    void save_screenshot(const char* path) {
        std::vector<unsigned char> pixels(
            static_cast<std::size_t>(cfg::win_w) * cfg::win_h * 4);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, cfg::win_w, cfg::win_h, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());

        SDL_Surface* surface = SDL_CreateSurface(cfg::win_w, cfg::win_h, SDL_PIXELFORMAT_RGBA32);
        if (surface == nullptr) {
            std::fprintf(stderr, "SDL_CreateSurface failed: %s\n", SDL_GetError());
            return;
        }

        for (int y = 0; y < cfg::win_h; ++y) {
            std::memcpy(static_cast<unsigned char*>(surface->pixels) +
                            static_cast<std::size_t>(y) * surface->pitch,
                        pixels.data() +
                            static_cast<std::size_t>(cfg::win_h - 1 - y) * cfg::win_w * 4,
                        static_cast<std::size_t>(cfg::win_w) * 4);
        }

        if (!SDL_SaveBMP(surface, path)) {
            std::fprintf(stderr, "SDL_SaveBMP failed: %s\n", SDL_GetError());
        } else {
            std::printf("screenshot saved: %s\n", path);
        }
        SDL_DestroySurface(surface);
    }

    void build_world() {
        world_.clear();
        light_count_ = 0;

        build_arena();

        for_each_enemy([this](Enemy& e) { draw_enemy(e); });

        for (const Projectile& p : projectiles_) {
            const Vec3 color{1.0f, 0.25f, 0.62f};
            world_.sphere(p.pos, p.radius * 1.15f, color, 1.0f);
            add_light(p.pos, color, 3.5f);
        }

        for (const Particle& p : particles_) {
            const float t = clampf(p.life / p.max_life, 0.0f, 1.0f);
            const float s = p.size * (0.5f + 0.8f * t);
            world_.box(p.pos, {s, s, s}, p.color, 1.0f, t);
        }

        for (const Flash& f : flashes_) {
            const float t = clampf(f.life / f.max_life, 0.0f, 1.0f);
            world_.sphere(f.pos, f.radius * (1.0f + (1.0f - t) * 0.8f), f.color,
                          1.0f, t * 0.75f);
            add_light(f.pos, f.color, f.range * t);
        }

        for (const Beam& b : beams_) {
            const float t = clampf(b.life / b.max_life, 0.0f, 1.0f);
            world_.beam(b.a, b.b, b.width, b.color, t, eye_pos());
        }

        draw_gun();

        if (muzzle_timer_ > 0.0f) {
            const Vec3 muzzle = muzzle_position();
            const float t = muzzle_timer_ / 0.055f;
            world_.sphere(muzzle, 0.12f * (0.6f + t * 0.6f), {1.0f, 0.75f, 0.30f},
                          1.0f, t);
            add_light(muzzle, {1.0f, 0.70f, 0.30f}, 6.0f);
        }
    }

    void build_arena() {
        const float h = cfg::arena_half;
        const float wh = cfg::wall_height;

        world_.box({0.0f, -0.5f, 0.0f}, {h + 1.0f, 0.5f, h + 1.0f},
                   {0.045f, 0.055f, 0.09f});

        for (int i = -30; i <= 30; i += 2) {
            if (i == 0) continue;
            const Vec3 col{0.03f, 0.22f, 0.30f};
            world_.box({0.0f, 0.01f, static_cast<float>(i)}, {h, 0.008f, 0.02f}, col, 0.7f);
            world_.box({static_cast<float>(i), 0.01f, 0.0f}, {0.02f, 0.008f, h}, col, 0.7f);
        }
        world_.ring({0.0f, 0.02f, 0.0f}, 2.5f, 3.2f, 64, {0.10f, 0.70f, 0.90f}, 0.5f);

        const Vec3 wall_col{0.06f, 0.08f, 0.13f};
        world_.box({0.0f, wh * 0.5f, -h - 0.5f}, {h + 1.0f, wh * 0.5f, 0.5f}, wall_col);
        world_.box({0.0f, wh * 0.5f, h + 0.5f}, {h + 1.0f, wh * 0.5f, 0.5f}, wall_col);
        world_.box({-h - 0.5f, wh * 0.5f, 0.0f}, {0.5f, wh * 0.5f, h + 1.0f}, wall_col);
        world_.box({h + 0.5f, wh * 0.5f, 0.0f}, {0.5f, wh * 0.5f, h + 1.0f}, wall_col);

        const Vec3 strip{0.15f, 0.80f, 1.0f};
        world_.box({0.0f, wh - 0.15f, -h - 0.15f}, {h, 0.07f, 0.07f}, strip, 1.0f);
        world_.box({0.0f, wh - 0.15f, h + 0.15f}, {h, 0.07f, 0.07f}, strip, 1.0f);
        world_.box({-h - 0.15f, wh - 0.15f, 0.0f}, {0.07f, 0.07f, h}, strip, 1.0f);
        world_.box({h + 0.15f, wh - 0.15f, 0.0f}, {0.07f, 0.07f, h}, strip, 1.0f);

        for (const Vec2 p : pillars_) {
            world_.box({p.x, 2.75f, p.y}, {1.1f, 2.75f, 1.1f}, {0.07f, 0.09f, 0.15f});
            world_.box({p.x, 5.55f, p.y}, {1.2f, 0.08f, 1.2f}, {0.20f, 0.75f, 0.95f}, 1.0f);
        }

        for (int sx = -1; sx <= 1; sx += 2) {
            for (int sz = -1; sz <= 1; sz += 2) {
                world_.sphere({static_cast<float>(sx) * h, wh + 0.2f,
                               static_cast<float>(sz) * h},
                              0.28f, {1.0f, 0.40f, 0.15f}, 1.0f);
            }
        }
    }

    void draw_enemy(const Enemy& e) {
        const bool flash = e.hit_flash > 0.0f;
        const Vec3 core = flash ? Vec3{1.0f, 1.0f, 1.0f}
            : (e.type == EnemyType::Drone) ? Vec3{1.0f, 0.35f, 0.15f}
            : (e.type == EnemyType::Spitter) ? Vec3{1.0f, 0.20f, 0.70f}
            : Vec3{1.0f, 0.55f, 0.10f};

        if (e.type == EnemyType::Drone) {
            world_.box(e.pos, {0.55f, 0.16f, 0.55f}, {0.16f, 0.20f, 0.30f});
            world_.sphere(e.pos, 0.28f, core, 1.0f);

            for (int i = 0; i < 4; ++i) {
                const float a = e.phase * 2.5f + static_cast<float>(i) * kPi * 0.5f;
                const Vec3 off{std::cos(a) * 0.78f, 0.12f, std::sin(a) * 0.78f};
                const Vec3 r{std::cos(a), 0.0f, std::sin(a)};
                const Vec3 f{-std::sin(a), 0.0f, std::cos(a)};
                world_.oriented_box(e.pos + off, {0.26f, 0.035f, 0.07f},
                                    r, {0, 1, 0}, f, {0.25f, 0.30f, 0.40f});
            }
        } else if (e.type == EnemyType::Spitter) {
            world_.sphere(e.pos, 0.55f, {0.14f, 0.16f, 0.26f});
            world_.sphere(e.pos, 0.34f, core, 1.0f);

            for (int i = 0; i < 3; ++i) {
                const float a = e.phase * 1.8f + static_cast<float>(i) * 2.094f;
                const Vec3 off{std::cos(a) * 0.90f, std::sin(a * 2.0f) * 0.25f,
                               std::sin(a) * 0.90f};
                world_.box(e.pos + off, {0.12f, 0.12f, 0.12f}, core, 0.8f);
            }
        } else {
            world_.box(e.pos, {1.0f, 0.9f, 1.0f}, {0.20f, 0.15f, 0.15f});
            world_.box(e.pos + Vec3{0.0f, 0.95f, 0.0f}, {0.7f, 0.15f, 0.7f},
                       {0.20f, 0.15f, 0.15f});
            world_.sphere(e.pos + Vec3{0.0f, 0.2f, 0.0f}, 0.40f, core, 1.0f);
        }

        const float t = clampf(e.hp / e.max_hp, 0.0f, 1.0f);
        const Vec3 top = e.pos + Vec3{0.0f, e.radius + 0.55f, 0.0f};
        const Vec3 r = right();
        const Vec3 u{0.0f, 1.0f, 0.0f};
        const float w = 1.1f;

        world_.billboard(top, w * 0.5f + 0.03f, 0.085f, r, u, {0.0f, 0.0f, 0.0f}, 0.0f, 0.55f);
        if (t > 0.0f) {
            const Vec3 fill = lerp({1.0f, 0.2f, 0.2f}, {0.25f, 1.0f, 0.5f}, t);
            world_.billboard(top - r * (w * 0.5f) + r * (w * t * 0.5f),
                             w * t * 0.5f, 0.065f, r, u, fill, 0.0f, 0.95f);
        }
    }

    void draw_gun() {
        const Vec3 f = forward();
        const Vec3 r = right();
        const Vec3 u = up();
        const Vec3 base = gun_base();

        const Vec3 metal{0.13f, 0.15f, 0.20f};
        const Vec3 dark{0.05f, 0.06f, 0.09f};
        const Vec3 accent{0.15f, 0.85f, 1.00f};

        world_.oriented_box(base, {0.055f, 0.055f, 0.26f}, r, u, f, metal);
        world_.oriented_box(base + f * 0.30f, {0.022f, 0.022f, 0.20f}, r, u, f, dark);
        world_.oriented_box(base + f * 0.52f, {0.045f, 0.045f, 0.045f}, r, u, f, metal);
        world_.oriented_box(base - f * 0.14f + u * (-0.11f), {0.040f, 0.10f, 0.045f},
                            r, u, f, dark);
        world_.oriented_box(base + u * 0.065f, {0.020f, 0.012f, 0.20f}, r, u, f, dark);
        world_.oriented_box(base + f * 0.02f + r * 0.057f, {0.008f, 0.022f, 0.14f},
                            r, u, f, accent, 1.0f);
    }

    // -----------------------------------------------------------------------
    // HUD
    // -----------------------------------------------------------------------
    void text(float x, float y, float px, Vec3 color, std::string_view s,
              float alpha = 1.0f) {
        for (char raw : s) {
            char ch = raw;
            if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
            const Glyph g = glyph_for(ch);
            for (int row = 0; row < 7; ++row) {
                for (int col = 0; col < 5; ++col) {
                    if ((g[static_cast<std::size_t>(row)] >> (4 - col)) & 1) {
                        hud_.hud_rect(x + static_cast<float>(col) * px,
                                      y + static_cast<float>(row) * px,
                                      px, px, color, alpha);
                    }
                }
            }
            x += px * 6.0f;
        }
    }

    [[nodiscard]] float text_w(std::string_view s, float px) const {
        if (s.empty()) return 0.0f;
        return (static_cast<float>(s.size()) * 6.0f - 1.0f) * px;
    }

    void text_center(float cx, float y, float px, Vec3 color, std::string_view s,
                     float alpha = 1.0f) {
        text(cx - text_w(s, px) * 0.5f, y, px, color, s, alpha);
    }

    void build_hud() {
        hud_.clear();

        if (state_ == State::Title) {
            build_title_hud();
            return;
        }

        if (state_ == State::Playing) {
            draw_crosshair();
        }

        char buf[96];
        std::snprintf(buf, sizeof buf, "SCORE %06d", score_);
        text(30.0f, 24.0f, 3.0f, {0.75f, 0.90f, 1.0f}, buf);

        std::snprintf(buf, sizeof buf, "WAVE %02d", wave_);
        text_center(static_cast<float>(cfg::win_w) * 0.5f, 24.0f, 3.0f,
                    {0.75f, 0.90f, 1.0f}, buf);

        std::snprintf(buf, sizeof buf, "HOSTILES %02d", static_cast<int>(enemies_.size()));
        text(static_cast<float>(cfg::win_w) - 30.0f - text_w(buf, 3.0f), 24.0f, 3.0f,
             {0.95f, 0.60f, 0.60f}, buf);

        const float hx = 30.0f;
        const float hy = static_cast<float>(cfg::win_h) - 56.0f;
        const float hbw = 280.0f;
        const float hbh = 18.0f;
        hud_.hud_rect(hx - 3.0f, hy - 3.0f, hbw + 6.0f, hbh + 6.0f,
                      {0.05f, 0.08f, 0.12f}, 0.85f);
        const Vec3 hp_color = lerp({1.0f, 0.20f, 0.25f}, {0.25f, 1.0f, 0.55f},
                                   player_.health / 100.0f);
        hud_.hud_rect(hx, hy, hbw * (player_.health / 100.0f), hbh, hp_color, 0.95f);

        text(hx, hy - 32.0f, 3.0f, {0.80f, 0.90f, 1.0f}, "HP");
        std::snprintf(buf, sizeof buf, "%d", static_cast<int>(player_.health + 0.5f));
        text(hx + hbw - text_w(buf, 3.0f), hy - 32.0f, 3.0f, hp_color, buf);

        if (player_.reloading) {
            const float progress = 1.0f - clampf(player_.reload_t / cfg::reload_time, 0.0f, 1.0f);
            const float aw = 190.0f;
            hud_.hud_rect(static_cast<float>(cfg::win_w) - 30.0f - aw,
                          static_cast<float>(cfg::win_h) - 92.0f, aw, 8.0f,
                          {0.05f, 0.08f, 0.12f}, 0.80f);
            hud_.hud_rect(static_cast<float>(cfg::win_w) - 30.0f - aw,
                          static_cast<float>(cfg::win_h) - 92.0f, aw * progress, 8.0f,
                          {0.20f, 0.90f, 1.0f}, 0.95f);
            text(static_cast<float>(cfg::win_w) - 30.0f - aw,
                 static_cast<float>(cfg::win_h) - 122.0f, 3.0f,
                 {0.30f, 0.90f, 1.0f}, "RELOADING");
        } else {
            std::snprintf(buf, sizeof buf, "AMMO %02d / %02d", player_.mag, cfg::mag_size);
            text(static_cast<float>(cfg::win_w) - 30.0f - text_w(buf, 3.0f),
                 static_cast<float>(cfg::win_h) - 56.0f, 3.0f,
                 {0.85f, 0.95f, 1.0f}, buf);
        }

        draw_minimap();

        if (message_timer_ > 0.0f && !message_.empty()) {
            text_center(static_cast<float>(cfg::win_w) * 0.5f, 110.0f, 5.0f,
                        {0.40f, 0.95f, 1.0f}, message_,
                        std::min(1.0f, message_timer_));
        }

        if (damage_flash_ > 0.0f) {
            hud_.hud_rect(0.0f, 0.0f, static_cast<float>(cfg::win_w),
                          static_cast<float>(cfg::win_h), {0.85f, 0.05f, 0.08f},
                          damage_flash_ * 0.35f);
        }

        if (player_.health < 30.0f && state_ == State::Playing) {
            const float pulse = 0.12f + 0.08f * std::sin(time_ * 6.0f);
            const float a = (1.0f - player_.health / 30.0f) * pulse;
            hud_.hud_rect(0.0f, 0.0f, static_cast<float>(cfg::win_w),
                          static_cast<float>(cfg::win_h), {0.70f, 0.05f, 0.05f}, a);
        }

        if (state_ == State::Paused) {
            hud_.hud_rect(0.0f, 0.0f, static_cast<float>(cfg::win_w),
                          static_cast<float>(cfg::win_h), {0.01f, 0.015f, 0.03f}, 0.62f);
            text_center(static_cast<float>(cfg::win_w) * 0.5f,
                        static_cast<float>(cfg::win_h) * 0.5f - 70.0f, 7.0f,
                        {0.40f, 0.95f, 1.0f}, "PAUSED");
            text_center(static_cast<float>(cfg::win_w) * 0.5f,
                        static_cast<float>(cfg::win_h) * 0.5f + 30.0f, 3.0f,
                        {0.80f, 0.90f, 1.0f}, "ESC RESUME");
        }

        if (state_ == State::GameOver) {
            hud_.hud_rect(0.0f, 0.0f, static_cast<float>(cfg::win_w),
                          static_cast<float>(cfg::win_h), {0.01f, 0.015f, 0.03f}, 0.68f);
            text_center(static_cast<float>(cfg::win_w) * 0.5f, 220.0f, 7.0f,
                        {1.0f, 0.25f, 0.30f}, "GAME OVER");

            std::snprintf(buf, sizeof buf, "SCORE %06d", score_);
            text_center(static_cast<float>(cfg::win_w) * 0.5f, 330.0f, 4.0f,
                        {0.90f, 0.95f, 1.0f}, buf);

            std::snprintf(buf, sizeof buf, "WAVE %02d", wave_);
            text_center(static_cast<float>(cfg::win_w) * 0.5f, 390.0f, 3.0f,
                        {0.70f, 0.80f, 0.95f}, buf);

            const float blink = 0.45f + 0.55f * (0.5f + 0.5f * std::sin(time_ * 3.0f));
            text_center(static_cast<float>(cfg::win_w) * 0.5f, 470.0f, 3.0f,
                        {0.85f, 0.95f, 1.0f}, "PRESS R TO RESTART", blink);
        }
    }

    void build_title_hud() {
        hud_.hud_rect(0.0f, 0.0f, static_cast<float>(cfg::win_w),
                      static_cast<float>(cfg::win_h), {0.005f, 0.010f, 0.030f}, 0.35f);

        text_center(static_cast<float>(cfg::win_w) * 0.5f, 150.0f, 10.0f,
                    {0.30f, 0.95f, 1.0f}, "VOIDSTRIKE");
        text_center(static_cast<float>(cfg::win_w) * 0.5f, 250.0f, 3.0f,
                    {0.55f, 0.70f, 0.85f}, "C++26 / OPENGL 3.3 / SDL3");

        const float blink = 0.45f + 0.55f * (0.5f + 0.5f * std::sin(time_ * 3.0f));
        text_center(static_cast<float>(cfg::win_w) * 0.5f, 360.0f, 4.0f,
                    {0.90f, 0.95f, 1.0f}, "CLICK OR PRESS SPACE TO DEPLOY", blink);

        text_center(static_cast<float>(cfg::win_w) * 0.5f, 470.0f, 3.0f,
                    {0.50f, 0.65f, 0.80f}, "WASD MOVE   MOUSE AIM   LMB FIRE");
        text_center(static_cast<float>(cfg::win_w) * 0.5f, 510.0f, 3.0f,
                    {0.50f, 0.65f, 0.80f}, "SPACE JUMP   R RELOAD   ESC PAUSE");
        text_center(static_cast<float>(cfg::win_w) * 0.5f, 600.0f, 2.0f,
                    {0.35f, 0.45f, 0.60f},
                    "CONTRACTS / INPLACE_VECTOR / FUNCTION_REF");
    }

    void draw_crosshair() {
        const float cx = static_cast<float>(cfg::win_w) * 0.5f;
        const float cy = static_cast<float>(cfg::win_h) * 0.5f;
        const float gap = 7.0f + recoil_ * 10.0f;
        const float len = 10.0f;
        const Vec3 col{0.55f, 1.0f, 1.0f};

        hud_.hud_line({cx - gap - len, cy}, {cx - gap, cy}, 2.0f, col, 0.9f);
        hud_.hud_line({cx + gap, cy}, {cx + gap + len, cy}, 2.0f, col, 0.9f);
        hud_.hud_line({cx, cy - gap - len}, {cx, cy - gap}, 2.0f, col, 0.9f);
        hud_.hud_line({cx, cy + gap}, {cx, cy + gap + len}, 2.0f, col, 0.9f);
        hud_.hud_rect(cx - 1.0f, cy - 1.0f, 2.0f, 2.0f, col, 1.0f);

        if (hit_marker_ > 0.0f) {
            const float a = clampf(hit_marker_ / 0.22f, 0.0f, 1.0f);
            const float s = 9.0f + (1.0f - a) * 8.0f;
            const Vec3 white{1.0f, 1.0f, 1.0f};
            hud_.hud_line({cx - s, cy - s}, {cx - s * 0.45f, cy - s * 0.45f}, 2.0f, white, a);
            hud_.hud_line({cx + s, cy - s}, {cx + s * 0.45f, cy - s * 0.45f}, 2.0f, white, a);
            hud_.hud_line({cx - s, cy + s}, {cx - s * 0.45f, cy + s * 0.45f}, 2.0f, white, a);
            hud_.hud_line({cx + s, cy + s}, {cx + s * 0.45f, cy + s * 0.45f}, 2.0f, white, a);
        }
    }

    void draw_minimap() {
        const float panel = 132.0f;
        const float x = static_cast<float>(cfg::win_w) - panel - 24.0f;
        const float y = static_cast<float>(cfg::win_h) * 0.5f - panel * 0.5f;

        hud_.hud_rect(x, y, panel, panel, {0.02f, 0.05f, 0.08f}, 0.55f);
        const Vec3 border{0.20f, 0.80f, 1.0f};
        hud_.hud_line({x, y}, {x + panel, y}, 1.0f, border, 0.6f);
        hud_.hud_line({x + panel, y}, {x + panel, y + panel}, 1.0f, border, 0.6f);
        hud_.hud_line({x + panel, y + panel}, {x, y + panel}, 1.0f, border, 0.6f);
        hud_.hud_line({x, y + panel}, {x, y}, 1.0f, border, 0.6f);

        const float cx = x + panel * 0.5f;
        const float cy = y + panel * 0.5f;
        const float scale = 2.0f;
        const float sy = std::sin(player_.yaw);
        const float cyaw = std::cos(player_.yaw);

        for (const Enemy& e : enemies_) {
            const float dx = e.pos.x - player_.pos.x;
            const float dz = e.pos.z - player_.pos.z;
            const float fwd = dx * sy + dz * (-cyaw);
            const float rgt = dx * cyaw + dz * sy;

            float px = rgt * scale;
            float py = -fwd * scale;
            const float d = std::sqrt(px * px + py * py);
            if (d > 58.0f) {
                px *= 58.0f / d;
                py *= 58.0f / d;
            }

            const Vec3 c = (e.type == EnemyType::Brute) ? Vec3{1.0f, 0.40f, 0.20f}
                         : (e.type == EnemyType::Spitter) ? Vec3{1.0f, 0.30f, 0.80f}
                         : Vec3{1.0f, 0.80f, 0.30f};
            hud_.hud_rect(cx + px - 2.0f, cy + py - 2.0f, 4.0f, 4.0f, c, 0.95f);
        }

        const Vec3 pc{0.40f, 1.0f, 1.0f};
        hud_.hud_line({cx, cy - 6.0f}, {cx - 5.0f, cy + 5.0f}, 2.0f, pc, 1.0f);
        hud_.hud_line({cx, cy - 6.0f}, {cx + 5.0f, cy + 5.0f}, 2.0f, pc, 1.0f);
        hud_.hud_line({cx - 5.0f, cy + 5.0f}, {cx + 5.0f, cy + 5.0f}, 2.0f, pc, 1.0f);
    }

    // -----------------------------------------------------------------------
    // State
    // -----------------------------------------------------------------------
    SDL_Window* window_ = nullptr;
    SDL_GLContext context_ = nullptr;
    Renderer renderer_;
    MeshBatch world_;
    MeshBatch hud_;

    Player player_{};
    std::inplace_vector<Enemy, static_cast<std::size_t>(cfg::max_enemies)> enemies_;
    std::inplace_vector<Projectile, static_cast<std::size_t>(cfg::max_projectiles)> projectiles_;
    std::inplace_vector<Particle, static_cast<std::size_t>(cfg::max_particles)> particles_;
    std::inplace_vector<Beam, 32> beams_;
    std::inplace_vector<Flash, static_cast<std::size_t>(cfg::max_flashes)> flashes_;

    std::vector<Obstacle> obstacles_;
    std::array<Vec2, 6> pillars_{};
    std::array<PointLight, cfg::max_lights> lights_{};
    int light_count_ = 0;

    State state_ = State::Title;
    Rng rng_{0xC0FFEEu};

    int score_ = 0;
    int wave_ = 0;
    float wave_delay_ = 0.0f;
    float time_ = 0.0f;
    float message_timer_ = 0.0f;
    std::string message_;

    float damage_flash_ = 0.0f;
    float hit_marker_ = 0.0f;
    float shake_ = 0.0f;
    float recoil_ = 0.0f;
    float muzzle_timer_ = 0.0f;
    float death_timer_ = 0.0f;

    bool mouse_held_ = false;
    bool demo_fire_ = false;
    bool running_ = true;
    bool demo_ = false;
    bool fixed_step_ = false;

    int smoke_frames_ = -1;
    int frame_ = 0;
    const char* screenshot_ = nullptr;




};

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    int smoke_frames = -1;
    const char* screenshot = nullptr;
    bool demo = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        if (arg == "--frames" && i + 1 < argc) {
            smoke_frames = std::atoi(argv[++i]);
            demo = true;
        } else if (arg == "--screenshot" && i + 1 < argc) {
            screenshot = argv[++i];
        } else if (arg == "--demo") {
            demo = true;
        } else if (arg == "--help") {
            std::printf("VOIDSTRIKE\n"
                        "  WASD / mouse   move / aim\n"
                        "  LMB            fire\n"
                        "  Space          jump\n"
                        "  R              reload\n"
                        "  Esc            pause / quit\n"
                        "  --demo         autopilot (for screenshots)\n"
                        "  --frames N     run N fixed 60 Hz frames, then exit\n"
                        "  --screenshot F save the last frame to F as BMP\n");
            return 0;
        }
    }

    Game game;
    if (!game.init(demo, smoke_frames, screenshot)) {
        return 1;
    }
    game.run();
    return 0;
}



