// sisome demo: an interactive N-body galaxy, one C++ file.
//
// Everything single-source has to offer, in ~200 lines:
//   * tiled all-pairs gravity in a threadgroup kernel (shared-memory tiles,
//     barriers) — 16,384 bodies, ~268M interactions per frame;
//   * a kernel *factory*: one dev.kernel_tg call site inside a host lambda,
//     parameterized by ping-pong buffers and per-frame uniforms;
//   * a startup self-test that runs the identical physics closure on the CPU
//     (lane-thread emulation) and demands bit-exact agreement with the GPU;
//   * additive-blended sprite rendering with a shared palette helper;
//   * live interaction (drag to attract, 'r' to reset) and hot reload —
//     edit the force law below while it runs.
#include <sisome.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Varyings {
    sm::float4 position;
    sm::float2 local;
    sm::float3 tint;
};

// Star color by speed — callable from the fragment stage and host code alike.
sm::float3 palette(float s) {
    sm::float3 cold{0.30f, 0.45f, 1.00f};
    sm::float3 warm{1.00f, 0.82f, 0.55f};
    sm::float3 hot{1.00f, 0.42f, 0.72f};
    return s < 0.5f ? sm::mix(cold, warm, s * 2.0f) : sm::mix(warm, hot, s * 2.0f - 1.0f);
}

int main() {
    sm::device dev;

    const sm::uint N = 16384;  // multiple of the 256-wide tile
    std::vector<sm::float4> pos0(N), vel0(N);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (sm::uint i = 0; i < N; ++i) {
        bool bulge = i < N / 5;  // a fifth of the stars form a central bulge
        float r = bulge ? 0.30f * std::pow(u01(rng), 1.5f) + 0.02f
                        : 0.20f + 1.20f * std::sqrt(u01(rng));
        float th = u01(rng) * 6.2831853f;
        float thick = bulge ? 0.5f * r : 0.16f / (0.6f + r);
        float y = (u01(rng) + u01(rng) - 1.0f) * thick;
        pos0[i] = sm::float4{r * std::cos(th), y, r * std::sin(th), 0.26f / float(N)};
        // circular velocity from the same force law the kernel integrates:
        // softened central bulge + the disc mass enclosed at this radius
        float frac = sm::clamp((r - 0.20f) / 1.20f, 0.0f, 1.0f);
        float a_central = 0.55f * r / (r * r * r + 0.005f);
        float a_disc = 0.26f * frac * frac / (r * r);
        float vc = std::sqrt((a_central + a_disc) * r) * (0.97f + 0.06f * u01(rng));
        vel0[i] = sm::float4{-std::sin(th) * vc, 0.0f, std::cos(th) * vc, 0.0f};
    }

    // The physics, written once. A host-side factory returns the same GPU
    // kernel (one call site) configured for any buffers and uniforms.
    auto make_step = [&](sm::buffer<sm::float4> ps, sm::buffer<sm::float4> vs,
                         sm::buffer<sm::float4> pd, sm::buffer<sm::float4> vd,
                         sm::uint n, float dt, sm::float3 apos, float apull) {
        return dev.kernel_tg(256, [=](sm::tg t) {
            sm::shared<sm::float4[256]> tile;
            sm::float4 body = ps[t.gid];
            sm::float3 p = body.xyz;
            sm::float3 v = vs[t.gid].xyz;
            // central bulge, then all-pairs gravity in 256-wide tiles
            sm::float3 acc = p * (-0.55f / (sm::length(p) * sm::dot(p, p) + 0.005f));
            for (sm::uint base = 0u; base < n; base += 256u) {
                tile[t.lid] = ps[base + t.lid];
                t.barrier();
                for (sm::uint j = 0u; j < 256u; ++j) {
                    sm::float3 d = tile[j].xyz - p;
                    float r2 = sm::dot(d, d) + 0.006f;  // softening
                    acc += d * (tile[j].w / (r2 * std::sqrt(r2)));
                }
                t.barrier();
            }
            sm::float3 ad = apos - p;
            acc += ad * (apull / (sm::dot(ad, ad) + 0.05f));
            v += acc * dt;
            p += v * dt;
            pd[t.gid] = sm::float4{p.x, p.y, p.z, body.w};
            vd[t.gid] = sm::float4{v.x, v.y, v.z, 0.0f};
        });
    };

    // --- self-test: the same closure, CPU vs GPU, bit-for-bit --------------
    {
        const sm::uint M = 1024;
        std::vector<sm::float4> sp(pos0.begin(), pos0.begin() + M);
        std::vector<sm::float4> sv(vel0.begin(), vel0.begin() + M);
        sm::buffer<sm::float4> tp = dev.upload(sp), tv = dev.upload(sv);
        sm::buffer<sm::float4> tp2 = dev.alloc<sm::float4>(M),
                               tv2 = dev.alloc<sm::float4>(M);
        auto st = make_step(tp, tv, tp2, tv2, M, 0.008f, sm::float3{}, 0.0f);
        dev.dispatch(st, M);
        std::vector<sm::float4> gpu = dev.read(tp2);
        dev.dispatch_cpu(st, M);
        std::vector<sm::float4> cpu = dev.read(tp2);
        std::size_t bad = 0;
        for (sm::uint i = 0; i < M; ++i)
            if (gpu[i].x != cpu[i].x || gpu[i].y != cpu[i].y || gpu[i].z != cpu[i].z) {
                if (bad == 0)
                    std::printf("DEBUG body %u: gpu=(%.9g %.9g %.9g) cpu=(%.9g %.9g %.9g)\n",
                                i, double(gpu[i].x), double(gpu[i].y), double(gpu[i].z),
                                double(cpu[i].x), double(cpu[i].y), double(cpu[i].z));
                ++bad;
            }
        std::printf("galaxy: self-test — %zu of %u bodies diverge between CPU and "
                    "GPU (%s)\n", bad, M, bad == 0 ? "ok" : "FAIL");
        if (bad != 0) return 1;
    }

    // --- the real thing -----------------------------------------------------
    sm::buffer<sm::float4> pA = dev.upload(pos0), pB = dev.alloc<sm::float4>(N);
    sm::buffer<sm::float4> vA = dev.upload(vel0), vB = dev.alloc<sm::float4>(N);

    const sm::uint W = 1024, H = 640;
    sm::window win(W, H, "sisome galaxy — drag to attract, r to reset");
    sm::texture2d target = dev.alloc_texture(W, H);

    const char* limit_env = std::getenv("SISOME_FRAMES");
    int frames_left = limit_env ? std::atoi(limit_env) : -1;
    auto t0 = std::chrono::steady_clock::now();
    int frames = 0;
    float time = 0.0f;
    bool flip = false;

    while (win.frame()) {
        dev.poll_reload();

        // camera: slow orbit
        sm::float3 eye{2.6f * std::cos(time * 0.09f), 1.7f, 2.6f * std::sin(time * 0.09f)};
        sm::float4x4 mvp =
            sm::perspective(1.05f, float(W) / float(H), 0.05f, 30.0f) *
            sm::look_at(eye, sm::float3{0.0f, 0.0f, 0.0f}, sm::float3{0.0f, 1.0f, 0.0f});

        // mouse drag -> attractor on the camera-facing plane through origin
        sm::float3 fwd = sm::normalize(sm::float3{} - eye);
        sm::float3 right = sm::normalize(sm::cross(fwd, sm::float3{0.0f, 1.0f, 0.0f}));
        sm::float3 up = sm::cross(right, fwd);
        sm::float2 m = win.mouse();
        sm::float3 apos = right * ((m.x - 0.5f) * 3.6f) + up * ((0.5f - m.y) * 2.3f);
        float apull = win.mouse_down() ? 1.5f : 0.0f;

        sm::buffer<sm::float4> ps = flip ? pB : pA, pd = flip ? pA : pB;
        sm::buffer<sm::float4> vs = flip ? vB : vA, vd = flip ? vA : vB;
        auto step = make_step(ps, vs, pd, vd, N, 0.008f, apos, apull);
        dev.dispatch(step, N);

        float size = 0.011f, aspect = float(H) / float(W);
        auto sprites = dev.pipeline(
            [=](sm::uint vid) -> Varyings {
                sm::uint star = vid / 3u;
                sm::uint corner = vid - star * 3u;
                sm::float4 P = pd[star];
                sm::float4 clip = mvp * sm::float4{P.x, P.y, P.z, 1.0f};
                float cx = corner == 1u ? 1.732f : (corner == 2u ? -1.732f : 0.0f);
                float cy = corner == 0u ? 2.0f : -1.0f;
                Varyings o;
                o.local = sm::float2{cx, cy};
                float speed = sm::length(vd[star].xyz);
                o.tint = palette(sm::clamp((speed - 0.55f) * 0.75f, 0.0f, 1.0f));
                clip.x += cx * size * aspect * 2.0f;
                clip.y += cy * size * 2.0f;
                o.position = clip;
                return o;
            },
            [=](Varyings in) -> sm::float4 {
                float r2 = sm::dot(in.local, in.local);
                float a = sm::max(0.0f, 1.0f - r2);
                a = a * a * 0.8f;
                return sm::float4{in.tint.x * a, in.tint.y * a, in.tint.z * a, 1.0f};
            });
        dev.draw(sprites, target, std::size_t(N) * 3,
                 sm::float4{0.010f, 0.012f, 0.022f, 1.0f}, sm::blend::additive);
        win.present(dev, target);

        if (win.key('r')) {
            for (sm::uint i = 0; i < N; ++i) {
                pA[i] = pos0[i];
                vA[i] = vel0[i];
            }
            flip = false;
            continue;
        }
        flip = !flip;
        time += 0.016f;
        if (++frames % 120 == 0) {
            double s = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0).count();
            std::printf("galaxy: %u bodies, %.1f fps — drag to attract, edit the "
                        "force law and save\n", N, frames / s);
        }
        if (frames_left > 0 && --frames_left == 0) break;
    }

    // Verification / screenshot hooks for automated runs.
    std::vector<sm::float4> img = dev.read_texture(target);
    if (const char* dump = std::getenv("SISOME_DUMP")) {
        std::FILE* f = std::fopen(dump, "wb");
        std::fprintf(f, "P6\n%u %u\n255\n", W, H);
        for (const sm::float4& c : img)
            for (float ch : {c.x, c.y, c.z}) {
                float tone = std::sqrt(ch / (1.0f + ch));  // additive HDR -> display
                std::fputc(int(sm::clamp(tone, 0.0f, 1.0f) * 255.0f), f);
            }
        std::fclose(f);
        std::printf("galaxy: wrote %s\n", dump);
    }
    std::size_t lit = 0;
    for (const sm::float4& c : img)
        if (c.x + c.y + c.z > 0.09f) ++lit;  // above the clear color
    std::printf("galaxy: %zu of %zu pixels lit — %s\n", lit, img.size(),
                lit > img.size() / 50 ? "ok" : "FAIL");
    return lit > img.size() / 50 ? 0 : 1;
}
