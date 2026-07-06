// sisome demo: vectors, swizzles, and POD structs shared between CPU and GPU.
#include <sisome.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

struct Particle {
    sm::float3 pos;
    sm::float3 vel;
};

int main() {
    sm::device dev;

    const std::size_t N = 100000;
    std::vector<Particle> initial(N);
    for (std::size_t i = 0; i < N; ++i) {
        float t = float(i) * 0.001f;
        initial[i].pos = sm::float3{std::sin(t) * 5.0f, 2.0f + float(i % 50) * 0.1f,
                                    std::cos(t) * 5.0f};
        initial[i].vel = sm::float3{std::cos(t), 0.0f, -std::sin(t)};
    }

    sm::buffer<Particle> ps = dev.upload(initial);
    float dt = 1.0f / 60.0f;
    sm::float3 gravity = {0.0f, -9.81f, 0.0f};
    float bounce = 0.8f;

    auto step = dev.kernel([=](sm::uint i) {
        Particle p = ps[i];
        p.vel += gravity * dt;
        p.pos += p.vel * dt;
        if (p.pos.y < 0.0f) {            // bounce off the ground plane
            p.pos.y = -p.pos.y * bounce;
            p.vel.y = -p.vel.y * bounce;
            p.vel.xz *= 0.9f;            // ground friction, via swizzle write
        }
        float speed = sm::length(p.vel);
        if (speed > 20.0f) p.vel = sm::normalize(p.vel) * 20.0f;
        ps[i] = p;
    });

    const int frames = 60;
    for (int f = 0; f < frames; ++f) dev.dispatch(step, N);
    std::vector<Particle> gpu = dev.read(ps);

    // Rewind the buffer (host-writable: unified memory) and run the identical
    // closure on the CPU.
    for (std::size_t i = 0; i < N; ++i) ps[i] = initial[i];
    for (int f = 0; f < frames; ++f) dev.dispatch_cpu(step, N);
    std::vector<Particle> cpu = dev.read(ps);

    // Shaders are compiled with -fno-fast-math so both sides compute the same
    // math; a handful of outliers can still appear when a rounding difference
    // flips a particle across the bounce threshold.
    float max_err = 0.0f;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < N; ++i) {
        float err = sm::distance(gpu[i].pos, cpu[i].pos);
        if (err > 1e-3f) ++bad;
        max_err = std::fmax(max_err, err);
    }
    std::printf("particles: %zu of %zu diverge (max position error %.2e after %d frames)\n",
                bad, N, double(max_err), frames);
    std::printf("particles: %s\n", bad <= 10 ? "ok" : "FAIL");
    return bad <= 10 ? 0 : 1;
}
