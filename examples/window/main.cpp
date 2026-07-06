// sisome demo: a window. A spinning triangle rendered offscreen and presented
// through a CAMetalLayer. The frame loop polls for hot reload — edit the
// fragment lambda while it runs and save; the colors change live.
#include <sisome.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Varyings {
    sm::float4 position;
    sm::float3 color;
};

int main() {
    sm::device dev;
    sm::window win(800, 600, "sisome — edit the fragment lambda while I run");
    sm::texture2d target = dev.alloc_texture(800, 600);

    std::vector<sm::float3> pos(3), rgb(3);
    pos[0] = sm::float3{-0.7f, -0.55f, 0.0f};
    pos[1] = sm::float3{0.7f, -0.55f, 0.0f};
    pos[2] = sm::float3{0.0f, 0.75f, 0.0f};
    rgb[0] = sm::float3{1.0f, 0.2f, 0.1f};
    rgb[1] = sm::float3{0.2f, 1.0f, 0.3f};
    rgb[2] = sm::float3{0.2f, 0.4f, 1.0f};
    sm::buffer<sm::float3> verts = dev.upload(pos);
    sm::buffer<sm::float3> cols = dev.upload(rgb);

    // For automated runs: SISOME_FRAMES=120 ./window
    const char* limit_env = std::getenv("SISOME_FRAMES");
    int frames_left = limit_env ? std::atoi(limit_env) : -1;

    float t = 0.0f;
    while (win.frame()) {
        dev.poll_reload();

        float ca = std::cos(t), sa = std::sin(t);
        sm::float2x2 rot = {sm::float2{ca, sa}, sm::float2{-sa, ca}};
        float aspect = 600.0f / 800.0f;
        float pulse = 0.75f + 0.25f * std::sin(t * 3.1f);

        auto pipe = dev.pipeline(
            [=](sm::uint vid) -> Varyings {
                Varyings v;
                sm::float2 p = rot * verts[vid].xy;
                v.position = sm::float4{p.x * aspect, p.y, 0.0f, 1.0f};
                v.color = cols[vid] * pulse;
                return v;
            },
            [=](Varyings in) -> sm::float4 {
                return sm::float4{in.color.x, in.color.y, in.color.z, 1.0f};
            });

        dev.draw(pipe, target, 3, sm::float4{0.07f, 0.07f, 0.1f, 1.0f});
        win.present(dev, target);

        t += 0.02f;
        if (frames_left > 0 && --frames_left == 0) break;
    }

    // Sanity for automated runs: the render target must not be all background.
    std::vector<sm::float4> img = dev.read_texture(target);
    std::size_t lit = 0;
    for (const sm::float4& c : img)
        if (c.x + c.y + c.z > 0.5f) ++lit;
    std::printf("window: %zu of %zu pixels lit — %s\n", lit, img.size(),
                lit > img.size() / 20 ? "ok" : "FAIL");
    return lit > img.size() / 20 ? 0 : 1;
}
