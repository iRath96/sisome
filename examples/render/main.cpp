// sisome demo: matrices and helper functions — a ray-marched sphere,
// GPU-rendered into a buffer, cross-checked on the CPU, printed as ASCII.
#include <sisome.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

// Plain functions, callable from GPU kernels and host code alike. The scanner
// transpiles them transitively — no annotations needed.
float scene(sm::float3 p) {
    float ball = sm::length(p - sm::float3{0.0f, 0.35f, 0.0f}) - 0.85f;
    float ground = p.y + 0.5f;
    return sm::min(ball, ground);
}

sm::float3 scene_normal(sm::float3 p) {
    float e = 5e-4f;
    return sm::normalize(sm::float3{
        scene(p + sm::float3{e, 0.0f, 0.0f}) - scene(p - sm::float3{e, 0.0f, 0.0f}),
        scene(p + sm::float3{0.0f, e, 0.0f}) - scene(p - sm::float3{0.0f, e, 0.0f}),
        scene(p + sm::float3{0.0f, 0.0f, e}) - scene(p - sm::float3{0.0f, 0.0f, e})});
}

int main() {
    sm::device dev;

    sm::uint w = 96, h = 28;
    const std::size_t N = std::size_t(w) * h;
    sm::buffer<float> img = dev.alloc<float>(N);
    float aspect = float(w) / float(h) * 0.5f;  // terminal cells are ~2:1

    // Camera: yaw rotation + position, applied as one float4x4 in the kernel.
    float ca = std::cos(0.5f), sa = std::sin(0.5f);
    sm::float4x4 cam = {sm::float4{ca, 0.0f, -sa, 0.0f},
                        sm::float4{0.0f, 1.0f, 0.0f, 0.0f},
                        sm::float4{sa, 0.0f, ca, 0.0f},
                        sm::float4{1.5f, 0.9f, 2.9f, 1.0f}};

    auto shade = dev.kernel([=](sm::uint i) {
        float px = float(i % w);
        float py = float(i / w);
        sm::float2 ndc = sm::float2{(px + 0.5f) / float(w) * 2.0f - 1.0f,
                                    1.0f - (py + 0.5f) / float(h) * 2.0f};
        sm::float3 org = (cam * sm::float4{0.0f, 0.0f, 0.0f, 1.0f}).xyz;
        sm::float3 dir =
            sm::normalize((cam * sm::float4{ndc.x * aspect, ndc.y, -1.6f, 0.0f}).xyz);

        float t = 0.0f;
        float hit = -1.0f;
        for (int s = 0; s < 100; ++s) {
            float d = scene(org + dir * t);
            if (d < 1e-3f) {
                hit = t;
                break;
            }
            t += d;
            if (t > 30.0f) break;
        }

        float b = 0.02f;  // sky
        if (hit > 0.0f) {
            sm::float3 p = org + dir * hit;
            sm::float3 nrm = scene_normal(p);
            sm::float3 sun = sm::normalize(sm::float3{0.5f, 0.8f, 0.3f});
            b = sm::clamp(sm::dot(nrm, sun), 0.0f, 1.0f) * 0.92f + 0.06f;
        }
        img[i] = b;
    });

    dev.dispatch(shade, N);
    std::vector<float> gpu = dev.read(img);

    dev.dispatch_cpu(shade, N);  // identical closure, CPU
    std::vector<float> cpu = dev.read(img);

    float max_err = 0.0f;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < N; ++i) {
        float err = std::fabs(gpu[i] - cpu[i]);
        if (err > 1e-3f) ++bad;
        max_err = std::fmax(max_err, err);
    }

    const char* ramp = " .:-=+*#%@";
    for (sm::uint y = 0; y < h; ++y) {
        for (sm::uint x = 0; x < w; ++x) {
            int lv = int(gpu[std::size_t(y) * w + x] * 9.99f);
            std::putchar(ramp[lv < 0 ? 0 : (lv > 9 ? 9 : lv)]);
        }
        std::putchar('\n');
    }
    std::printf("render: %zu of %zu pixels diverge (max error %.2e)\n", bad, N,
                double(max_err));
    std::printf("render: %s\n", bad <= 5 ? "ok" : "FAIL");
    return bad <= 5 ? 0 : 1;
}
