// sisome demo: atomics. A luminance histogram built the classic way — each
// threadgroup fills a shared-memory histogram with atomic adds, then merges
// it into the global one. sm::atomic is integer-only on purpose: integer
// adds are order-independent, so the GPU result, the CPU lane-thread
// emulation, and a sequential host count must all agree EXACTLY.
#include <sisome.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    sm::device dev;

    const sm::uint BINS = 64;
    const std::size_t N = 1 << 20;
    std::vector<float> values(N);
    for (std::size_t i = 0; i < N; ++i) {  // lumpy, deterministic distribution
        float t = float(i) * 0.0002f;
        values[i] = 0.5f + 0.31f * std::sin(t) + 0.19f * std::sin(t * 4.7f + 1.0f);
    }

    sm::buffer<float> data = dev.upload(values);
    sm::buffer<sm::atomic<sm::uint>> hist =
        dev.upload(std::vector<sm::atomic<sm::uint>>(BINS, {0u}));
    sm::uint n = sm::uint(N);

    auto count = dev.kernel_tg(256, [=](sm::tg t) {
        sm::shared<sm::atomic<sm::uint>[64]> local;
        if (t.lid < 64u) {
            local[t.lid].store(0u);
        }
        t.barrier();
        if (t.gid < n) {
            float v = sm::clamp(data[t.gid], 0.0f, 1.0f);
            sm::uint bin = sm::min(sm::uint(v * 64.0f), 63u);
            local[bin].fetch_add(1u);
        }
        t.barrier();
        if (t.lid < 64u) {
            sm::uint c = local[t.lid].load();
            if (c > 0u) {
                hist[t.lid].fetch_add(c);
            }
        }
    });

    dev.dispatch(count, N);
    std::vector<sm::atomic<sm::uint>> gpu = dev.read(hist);

    for (sm::uint b = 0; b < BINS; ++b) hist[b].store(0u);  // host-side reset
    dev.dispatch_cpu(count, N);  // same closure, real threads, real atomics
    std::vector<sm::atomic<sm::uint>> cpu = dev.read(hist);

    std::vector<sm::uint> ref(BINS, 0);  // sequential ground truth
    for (float v : values) {
        float c = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        ref[std::min(sm::uint(c * 64.0f), 63u)]++;
    }

    std::size_t bad = 0;
    sm::uint peak = 1;
    for (sm::uint b = 0; b < BINS; ++b) {
        if (gpu[b].value != ref[b] || cpu[b].value != ref[b]) ++bad;
        peak = std::max(peak, ref[b]);
    }
    for (sm::uint b = 0; b < BINS; ++b) {  // a little terminal flair
        int width = int(48.0f * float(ref[b]) / float(peak));
        std::printf("%2u |%.*s\n", b, width,
                    "................................................");
    }
    std::printf("histogram: %zu of %u bins diverge across GPU / CPU emulation / "
                "sequential — %s\n", bad, BINS, bad == 0 ? "ok" : "FAIL");
    return bad == 0 ? 0 : 1;
}
