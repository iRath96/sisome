// sisome demo: textures — sample with a sampler, write to a texture. The
// runtime keeps CPU and GPU copies coherent lazily, so the same closure runs
// under dispatch_cpu with a host-side bilinear emulation.
#include <sisome.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    sm::device dev;

    // Procedural source: checkerboard with a diagonal color ramp.
    sm::uint sw = 128, sh = 128;
    std::vector<sm::float4> texels(std::size_t(sw) * sh);
    for (sm::uint y = 0; y < sh; ++y)
        for (sm::uint x = 0; x < sw; ++x) {
            float check = float(((x / 16) + (y / 16)) % 2);
            float ramp = (float(x) + float(y)) / float(sw + sh);
            texels[std::size_t(y) * sw + x] = sm::float4{check, ramp, 1.0f - ramp, 1.0f};
        }
    sm::texture2d src = dev.upload_texture(texels, sw, sh);

    sm::uint w = 256, h = 256;
    sm::texture2d dst = dev.alloc_texture(w, h);
    sm::sampler samp{sm::filter::linear, sm::address::repeat};

    float ang = 0.35f;  // rotation built on the host, captured as a matrix
    sm::float2x2 rot = {sm::float2{std::cos(ang), std::sin(ang)},
                        sm::float2{-std::sin(ang), std::cos(ang)}};

    auto warp = dev.kernel([=](sm::uint i) {
        sm::uint x = i % w;
        sm::uint y = i / w;
        sm::float2 uv = sm::float2{float(x) + 0.5f, float(y) + 0.5f} /
                        sm::float2{float(w), float(h)};
        sm::float2 c = uv - 0.5f;
        float r = sm::length(c);
        sm::float2 suv = (rot * c) * (1.0f - 0.35f * r) + 0.5f;  // pinch + rotate
        sm::float4 col = src.sample(samp, suv);
        dst.write(col, sm::uint2{x, y});
    });

    const std::size_t N = std::size_t(w) * h;
    dev.dispatch(warp, N);
    std::vector<sm::float4> gpu = dev.read_texture(dst);

    dev.dispatch_cpu(warp, N);  // identical closure on the CPU
    std::vector<sm::float4> cpu = dev.read_texture(dst);

    // GPU bilinear filtering quantizes subtexel weights (~1/256 steps), so
    // agreement is close but not bit-exact — hence a tolerance here.
    float max_err = 0.0f;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < N; ++i) {
        float err = sm::distance(gpu[i], cpu[i]);
        if (err > 0.02f) ++bad;
        max_err = std::fmax(max_err, err);
    }
    std::printf("texture: %zu of %zu texels diverge (max err %.3e)\n", bad, N,
                double(max_err));
    bool ok = bad <= N / 1000;
    std::printf("texture: %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
