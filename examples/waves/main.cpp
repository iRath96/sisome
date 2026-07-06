// sisome flagship demo: compute + render in one file, zero interop glue.
// A compute kernel animates the vertices (and analytic-ish normals) of an
// indexed grid mesh every frame; a render pipeline draws it with depth
// testing and a perspective camera. Edit wave_h or the fragment lambda while
// it runs — hot reload picks both up.
#include <sisome.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Vertex {
    sm::float3 pos;
    sm::float3 nrm;
};

struct Varyings {
    sm::float4 position;
    sm::float3 nrm;
    sm::float3 world;
};

// Callable from the GPU kernel and from host code alike.
float wave_h(float x, float z, float t) {
    return 0.14f * std::sin(x * 2.3f + t * 1.7f) * std::cos(z * 1.9f - t * 1.3f) +
           0.07f * std::sin((x + z) * 4.1f + t * 2.9f);
}

int main() {
    sm::device dev;
    sm::window win(960, 600, "sisome waves — one C++ file, compute + render");
    sm::texture2d target = dev.alloc_texture(960, 600);

    // Grid mesh: G x G vertices, indexed triangles.
    const sm::uint G = 128;
    sm::uint g = G;
    sm::buffer<Vertex> verts = dev.alloc<Vertex>(std::size_t(G) * G);
    std::vector<sm::uint> idx;
    idx.reserve(std::size_t(G - 1) * (G - 1) * 6);
    for (sm::uint z = 0; z + 1 < G; ++z)
        for (sm::uint x = 0; x + 1 < G; ++x) {
            sm::uint a = z * G + x, b = a + 1, c = a + G, d = c + 1;
            idx.insert(idx.end(), {a, c, b, b, c, d});
        }
    sm::buffer<sm::uint> indices = dev.upload(idx);

    sm::float3 sun = sm::normalize(sm::float3{0.4f, 0.9f, 0.2f});
    sm::float3 deep{0.05f, 0.22f, 0.35f};
    sm::float3 crest{0.75f, 0.95f, 1.0f};

    const char* limit_env = std::getenv("SISOME_FRAMES");
    int frames_left = limit_env ? std::atoi(limit_env) : -1;

    float t = 0.0f;
    while (win.frame()) {
        dev.poll_reload();

        // --- compute: displace the grid and rebuild normals ----------------
        auto animate = dev.kernel([=](sm::uint i) {
            float fx = float(i % g);
            float fz = float(i / g);
            float x = (fx / float(g - 1u) - 0.5f) * 4.0f;
            float z = (fz / float(g - 1u) - 0.5f) * 4.0f;
            float e = 0.01f;
            Vertex v;
            v.pos = sm::float3{x, wave_h(x, z, t), z};
            sm::float3 dx = sm::float3{2.0f * e, wave_h(x + e, z, t) - wave_h(x - e, z, t), 0.0f};
            sm::float3 dz = sm::float3{0.0f, wave_h(x, z + e, t) - wave_h(x, z - e, t), 2.0f * e};
            v.nrm = sm::normalize(sm::cross(dz, dx));
            verts[i] = v;
        });
        dev.dispatch(animate, std::size_t(G) * G);

        // --- render: perspective camera orbiting the mesh ------------------
        sm::float3 eye{3.2f * std::cos(t * 0.3f), 1.7f, 3.2f * std::sin(t * 0.3f)};
        sm::float4x4 mvp = sm::perspective(1.0f, 960.0f / 600.0f, 0.1f, 20.0f) *
                           sm::look_at(eye, sm::float3{0.0f, -0.1f, 0.0f},
                                       sm::float3{0.0f, 1.0f, 0.0f});

        auto pipe = dev.pipeline(
            [=](sm::uint vid) -> Varyings {
                Vertex v = verts[vid];
                Varyings o;
                o.world = v.pos;
                o.nrm = v.nrm;
                o.position = mvp * sm::float4{v.pos.x, v.pos.y, v.pos.z, 1.0f};
                return o;
            },
            [=](Varyings in) -> sm::float4 {
                sm::float3 n = sm::normalize(in.nrm);
                float diff = sm::clamp(sm::dot(n, sun), 0.0f, 1.0f);
                float height = sm::clamp(in.world.y * 2.2f + 0.5f, 0.0f, 1.0f);
                sm::float3 c = sm::mix(deep, crest, height) * (0.2f + 0.8f * diff);
                return sm::float4{c.x, c.y, c.z, 1.0f};
            });

        dev.draw_indexed(pipe, target, indices, idx.size(),
                         sm::float4{0.02f, 0.03f, 0.06f, 1.0f});
        win.present(dev, target);

        t += 0.016f;
        if (frames_left > 0 && --frames_left == 0) break;
    }

    std::vector<sm::float4> img = dev.read_texture(target);
    std::size_t lit = 0;
    for (const sm::float4& c : img)
        if (c.x + c.y + c.z > 0.2f) ++lit;
    std::printf("waves: %zu of %zu pixels lit — %s\n", lit, img.size(),
                lit > img.size() / 10 ? "ok" : "FAIL");
    return lit > img.size() / 10 ? 0 : 1;
}
