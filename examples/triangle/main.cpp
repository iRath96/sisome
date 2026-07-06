// sisome demo: offscreen rendering. A vertex + fragment lambda pair rasterizes
// into a texture; because the lambdas stay host-callable, the verification is
// a tiny CPU rasterizer built from the very same shading code.
#include <sisome.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

struct Varyings {
    sm::float4 position;
    sm::float3 color;
};

int main() {
    sm::device dev;

    std::vector<sm::float3> pos(3), rgb(3);
    pos[0] = sm::float3{-0.8f, -0.7f, 0.0f};
    pos[1] = sm::float3{0.85f, -0.6f, 0.0f};
    pos[2] = sm::float3{0.05f, 0.85f, 0.0f};
    rgb[0] = sm::float3{1.0f, 0.0f, 0.0f};
    rgb[1] = sm::float3{0.0f, 1.0f, 0.0f};
    rgb[2] = sm::float3{0.0f, 0.0f, 1.0f};
    sm::buffer<sm::float3> verts = dev.upload(pos);
    sm::buffer<sm::float3> cols = dev.upload(rgb);
    float brightness = 0.9f;

    const sm::uint W = 160, H = 120;
    sm::texture2d target = dev.alloc_texture(W, H);
    sm::float4 clear{0.05f, 0.05f, 0.08f, 1.0f};

    auto pipe = dev.pipeline(
        [=](sm::uint vid) -> Varyings {
            Varyings v;
            v.position = sm::float4{verts[vid].x, verts[vid].y, 0.0f, 1.0f};
            v.color = cols[vid] * brightness;
            return v;
        },
        [=](Varyings in) -> sm::float4 {
            return sm::float4{in.color.x, in.color.y, in.color.z, 1.0f};
        });

    dev.draw(pipe, target, 3, clear);
    std::vector<sm::float4> img = dev.read_texture(target);

    // CPU reference: run the vertex lambda for the three vertices, walk every
    // pixel, interpolate the varyings barycentrically, run the fragment
    // lambda. Pixels near an edge are skipped (fill rules differ there).
    Varyings v0 = pipe.vfn(0), v1 = pipe.vfn(1), v2 = pipe.vfn(2);
    auto to_screen = [&](sm::float4 p) {  // NDC -> pixel coords (y flips)
        return sm::float2{(p.x + 1.0f) * 0.5f * float(W), (1.0f - p.y) * 0.5f * float(H)};
    };
    sm::float2 s0 = to_screen(v0.position), s1 = to_screen(v1.position),
               s2 = to_screen(v2.position);
    auto edge = [](sm::float2 a, sm::float2 b, sm::float2 p) {
        return (p.x - a.x) * (b.y - a.y) - (p.y - a.y) * (b.x - a.x);
    };
    float area = edge(s0, s1, s2);

    std::size_t bad = 0, checked = 0;
    float max_err = 0.0f;
    for (sm::uint y = 0; y < H; ++y) {
        for (sm::uint x = 0; x < W; ++x) {
            sm::float2 p{float(x) + 0.5f, float(y) + 0.5f};
            float w0 = edge(s1, s2, p) / area;
            float w1 = edge(s2, s0, p) / area;
            float w2 = edge(s0, s1, p) / area;
            float margin = std::fmin(std::fmin(w0, w1), w2);
            if (std::fabs(margin) < 0.02f) continue;  // too close to an edge
            sm::float4 expect = clear;
            if (margin > 0.0f) {
                Varyings in;
                in.position = sm::float4{p.x, p.y, 0.0f, 1.0f};
                in.color = v0.color * w0 + v1.color * w1 + v2.color * w2;
                expect = pipe.ffn(in);
            }
            float err = sm::distance(img[std::size_t(y) * W + x], expect);
            max_err = std::fmax(max_err, err);
            if (err > 1e-3f) ++bad;
            ++checked;
        }
    }
    std::printf("triangle: %zu of %zu pixels diverge from the CPU reference "
                "(max err %.2e)\n", bad, checked, double(max_err));
    std::printf("triangle: %s\n", bad == 0 ? "ok" : "FAIL");
    return bad == 0 ? 0 : 1;
}
