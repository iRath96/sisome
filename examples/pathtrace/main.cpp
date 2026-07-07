// sisome demo: a progressive path tracer, one C++ file (+ a helper header).
//
// Hardware ray tracing from an ordinary compute kernel: a captured sm::accel
// is Metal's acceleration structure on the GPU and a BVH on the CPU, so the
// SAME closure path-traces on both processors. The startup self-test renders
// one identical frame both ways: sample sequences match bit-for-bit (integer
// hash RNG), so pixels can only disagree where an edge-grazing ray meets the
// documented intersector tolerance — the test asserts that RATE stays tiny.
//
// Run it: the image refines progressively; edit materials or bounce logic
// (here or in tracing.hpp) and save — hot reload resets the accumulator.
#include <sisome.hpp>

#include "tracing.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Mat {
    sm::float3 albedo;
    sm::float3 emission;
};

int main() {
    sm::device dev;

    // --- Cornell box (unit cube, back wall at z=0, open toward +z) ---------
    std::vector<sm::float3> P;
    std::vector<sm::uint> I, TM;
    auto quad = [&](sm::float3 a, sm::float3 b, sm::float3 c, sm::float3 d, sm::uint m) {
        sm::uint base = sm::uint(P.size());
        P.push_back(a); P.push_back(b); P.push_back(c); P.push_back(d);
        for (sm::uint k : {base, base + 1, base + 2, base, base + 2, base + 3}) I.push_back(k);
        TM.push_back(m); TM.push_back(m);
    };
    auto box = [&](sm::float3 lo, sm::float3 hi, sm::uint m) {
        quad(sm::float3{lo.x, lo.y, lo.z}, sm::float3{hi.x, lo.y, lo.z}, sm::float3{hi.x, lo.y, hi.z}, sm::float3{lo.x, lo.y, hi.z}, m);
        quad(sm::float3{lo.x, hi.y, lo.z}, sm::float3{lo.x, hi.y, hi.z}, sm::float3{hi.x, hi.y, hi.z}, sm::float3{hi.x, hi.y, lo.z}, m);
        quad(sm::float3{lo.x, lo.y, lo.z}, sm::float3{lo.x, hi.y, lo.z}, sm::float3{hi.x, hi.y, lo.z}, sm::float3{hi.x, lo.y, lo.z}, m);
        quad(sm::float3{lo.x, lo.y, hi.z}, sm::float3{hi.x, lo.y, hi.z}, sm::float3{hi.x, hi.y, hi.z}, sm::float3{lo.x, hi.y, hi.z}, m);
        quad(sm::float3{lo.x, lo.y, lo.z}, sm::float3{lo.x, lo.y, hi.z}, sm::float3{lo.x, hi.y, hi.z}, sm::float3{lo.x, hi.y, lo.z}, m);
        quad(sm::float3{hi.x, lo.y, lo.z}, sm::float3{hi.x, hi.y, lo.z}, sm::float3{hi.x, hi.y, hi.z}, sm::float3{hi.x, lo.y, hi.z}, m);
    };
    quad(sm::float3{0, 0, 0}, sm::float3{1, 0, 0}, sm::float3{1, 0, 1}, sm::float3{0, 0, 1}, 0);  // floor
    quad(sm::float3{0, 1, 0}, sm::float3{0, 1, 1}, sm::float3{1, 1, 1}, sm::float3{1, 1, 0}, 0);  // ceiling
    quad(sm::float3{0, 0, 0}, sm::float3{0, 1, 0}, sm::float3{1, 1, 0}, sm::float3{1, 0, 0}, 0);  // back
    quad(sm::float3{0, 0, 0}, sm::float3{0, 0, 1}, sm::float3{0, 1, 1}, sm::float3{0, 1, 0}, 1);  // left, red
    quad(sm::float3{1, 0, 0}, sm::float3{1, 1, 0}, sm::float3{1, 1, 1}, sm::float3{1, 0, 1}, 2);  // right, green
    quad(sm::float3{0.35f, 0.9985f, 0.30f}, sm::float3{0.65f, 0.9985f, 0.30f},
         sm::float3{0.65f, 0.9985f, 0.60f}, sm::float3{0.35f, 0.9985f, 0.60f}, 3);  // light
    box(sm::float3{0.10f, 0.0f, 0.12f}, sm::float3{0.42f, 0.62f, 0.44f}, 0);  // tall block
    box(sm::float3{0.55f, 0.0f, 0.48f}, sm::float3{0.85f, 0.31f, 0.78f}, 0);  // short block

    std::vector<Mat> M(4);
    M[0] = {sm::float3{0.73f, 0.73f, 0.73f}, sm::float3{}};
    M[1] = {sm::float3{0.65f, 0.05f, 0.05f}, sm::float3{}};
    M[2] = {sm::float3{0.12f, 0.45f, 0.15f}, sm::float3{}};
    M[3] = {sm::float3{}, sm::float3{15.0f, 12.6f, 9.4f}};

    sm::buffer<sm::float3> verts = dev.upload(P);
    sm::buffer<sm::uint> tidx = dev.upload(I);
    sm::buffer<sm::uint> tmat = dev.upload(TM);
    sm::buffer<Mat> mats = dev.upload(M);
    sm::accel scene = dev.build_accel(verts, tidx);

    // One trace kernel (one call site), parameterized by target + frame.
    auto make_trace = [&](sm::buffer<sm::float4> acc, sm::uint w, sm::uint h,
                          sm::uint frame) {
        float aspect = float(w) / float(h);
        return dev.kernel([=](sm::uint i) {
            sm::uint px = i % w;
            sm::uint py = i / w;
            sm::uint seed = pcg(i * 9781u + frame * 6271u + 1u);
            seed = pcg(seed);
            float jx = to01(seed);
            seed = pcg(seed);
            float jy = to01(seed);

            float u = (float(px) + jx) / float(w) * 2.0f - 1.0f;
            float v = 1.0f - (float(py) + jy) / float(h) * 2.0f;
            sm::ray r;
            r.origin = sm::float3{0.5f, 0.5f, 2.35f};
            r.direction = sm::normalize(sm::float3{u * aspect * 0.42f, v * 0.42f, -1.0f});
            r.min_t = 0.0005f;
            r.max_t = 100.0f;

            sm::float3 total{0.0f, 0.0f, 0.0f};
            sm::float3 throughput{1.0f, 1.0f, 1.0f};
            for (sm::uint bounce = 0u; bounce < 5u; ++bounce) {
                sm::hit hh = scene.intersect(r);
                if (hh.valid == 0u) {
                    break;
                }
                Mat m = mats[tmat[hh.primitive]];
                total += throughput * m.emission;
                if (m.emission.x > 0.0f) {
                    break;  // hit the light: stop this path
                }
                throughput *= m.albedo;
                sm::float3 v0 = verts[tidx[hh.primitive * 3u]];
                sm::float3 e1 = verts[tidx[hh.primitive * 3u + 1u]] - v0;
                sm::float3 e2 = verts[tidx[hh.primitive * 3u + 2u]] - v0;
                sm::float3 n = sm::normalize(sm::cross(e1, e2));
                if (sm::dot(n, r.direction) > 0.0f) {
                    n = -n;
                }
                r.origin = r.origin + r.direction * hh.distance;
                seed = pcg(seed);
                float r1 = to01(seed);
                seed = pcg(seed);
                float r2 = to01(seed);
                r.direction = cosine_dir(n, r1, r2);
            }
            acc[i] += sm::float4{total.x, total.y, total.z, 1.0f};
        });
    };

    // --- self-test: one identical frame, GPU intersector vs CPU BVH --------
    {
        const sm::uint TW = 128, TH = 96;
        sm::buffer<sm::float4> ta = dev.alloc<sm::float4>(std::size_t(TW) * TH);
        sm::buffer<sm::float4> tb = dev.alloc<sm::float4>(std::size_t(TW) * TH);
        dev.dispatch(make_trace(ta, TW, TH, 0u), std::size_t(TW) * TH);
        std::vector<sm::float4> ga = dev.read(ta);
        dev.dispatch_cpu(make_trace(tb, TW, TH, 0u), std::size_t(TW) * TH);
        std::vector<sm::float4> gb = dev.read(tb);
        std::size_t diff = 0;
        for (std::size_t i = 0; i < ga.size(); ++i)
            if (std::fabs(ga[i].x - gb[i].x) > 1e-3f ||
                std::fabs(ga[i].y - gb[i].y) > 1e-3f ||
                std::fabs(ga[i].z - gb[i].z) > 1e-3f)
                ++diff;
        double rate = 100.0 * double(diff) / double(ga.size());
        std::printf("pathtrace: self-test — %zu of %zu pixels differ (%.2f%%; "
                    "edge-grazing rays may: intersect() is tolerance-rated) — %s\n",
                    diff, ga.size(), rate, rate < 2.0 ? "ok" : "FAIL");
        if (rate >= 2.0) return 1;
        dev.free(ta);
        dev.free(tb);
    }

    // --- progressive render ------------------------------------------------
    const sm::uint W = 720, H = 720;
    sm::window win(W, H, "sisome pathtrace — edit materials while I run");
    sm::texture2d frame_tex = dev.alloc_texture(W, H);
    sm::buffer<sm::float4> acc = dev.alloc<sm::float4>(std::size_t(W) * H);
    sm::uint w = W, h = H;

    const char* limit_env = std::getenv("SISOME_FRAMES");
    int frames_left = limit_env ? std::atoi(limit_env) : -1;
    sm::uint frame = 0;
    auto t0 = std::chrono::steady_clock::now();

    while (win.frame()) {
        if (dev.poll_reload() || win.key('r')) {
            for (std::size_t i = 0; i < std::size_t(W) * H; ++i)
                acc[i] = sm::float4{0.0f, 0.0f, 0.0f, 0.0f};
            frame = 0;  // new physics/materials: restart the integral
        }

        dev.dispatch(make_trace(acc, W, H, frame), std::size_t(W) * H);

        auto show = dev.kernel([=](sm::uint i) {
            sm::uint x = i % w;
            sm::uint y = i / w;
            sm::float4 a = acc[i];
            sm::float3 c = a.xyz / sm::max(a.w, 1.0f);
            c = c / (0.35f + c);  // soft tonemap
            frame_tex.write(sm::float4{c.x, c.y, c.z, 1.0f}, sm::uint2{x, y});
        });
        dev.dispatch(show, std::size_t(W) * H);
        win.present(dev, frame_tex);

        ++frame;
        if (frame % 60 == 0) {
            double s = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0).count();
            char hud[160];
            std::snprintf(hud, sizeof hud,
                          "sisome pathtrace — %u spp | %.0f fps | GPU %.1f ms/frame",
                          frame, frame / s, dev.gpu_time_ms() / frame);
            win.set_title(hud);
        }
        if (frames_left > 0 && --frames_left == 0) break;
    }

    std::vector<sm::float4> img = dev.read_texture(frame_tex);
    if (const char* dump = std::getenv("SISOME_DUMP")) {
        std::FILE* f = std::fopen(dump, "wb");
        std::fprintf(f, "P6\n%u %u\n255\n", W, H);
        for (const sm::float4& c : img)
            for (float ch : {c.x, c.y, c.z})
                std::fputc(int(sm::clamp(std::sqrt(ch), 0.0f, 1.0f) * 255.0f), f);
        std::fclose(f);
        std::printf("pathtrace: wrote %s\n", dump);
    }
    std::size_t lit = 0;
    for (const sm::float4& c : img)
        if (c.x + c.y + c.z > 0.05f) ++lit;
    std::printf("pathtrace: %zu of %zu pixels lit — %s\n", lit, img.size(),
                lit > img.size() / 2 ? "ok" : "FAIL");
    return lit > img.size() / 2 ? 0 : 1;
}
