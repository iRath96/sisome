// sisome demo: threadgroup compute. A classic tree reduction using shared
// memory and barriers — and because dispatch_cpu emulates threadgroups with
// lane threads and real barriers, the identical closure produces the
// identical reduction tree on the CPU, so results match exactly.
#include <sisome.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    sm::device dev;

    const std::size_t N = 1 << 16;
    const sm::uint TG = 128;
    std::vector<float> xs(N);
    for (std::size_t i = 0; i < N; ++i) xs[i] = float(i % 97) * 0.25f - 6.0f;

    sm::buffer<float> data = dev.upload(xs);
    sm::buffer<float> partials = dev.alloc<float>(N / TG);
    sm::uint n = sm::uint(N);

    auto reduce = dev.kernel_tg(128, [=](sm::tg t) {
        sm::shared<float[128]> sums;
        sums[t.lid] = t.gid < n ? data[t.gid] : 0.0f;
        t.barrier();
        for (sm::uint s = 64u; s > 0u; s /= 2u) {
            if (t.lid < s) {
                sums[t.lid] += sums[t.lid + s];
            }
            t.barrier();
        }
        if (t.lid == 0u) {
            partials[t.group] = sums[0u];
        }
    });

    dev.dispatch(reduce, N);
    std::vector<float> gpu = dev.read(partials);

    dev.dispatch_cpu(reduce, N);  // lane threads + std::barrier, same closure
    std::vector<float> cpu = dev.read(partials);

    std::size_t bad = 0;
    for (std::size_t i = 0; i < gpu.size(); ++i)
        if (gpu[i] != cpu[i]) ++bad;  // identical tree — exact match expected

    double total = 0.0, expect = 0.0;
    for (float p : gpu) total += double(p);
    for (float x : xs) expect += double(x);
    bool sum_ok = std::fabs(total - expect) < 1e-3 * std::fabs(expect);

    std::printf("reduce: %zu of %zu partials differ between GPU and CPU\n", bad, gpu.size());
    std::printf("reduce: total %.3f vs %.3f — %s\n", total, expect,
                bad == 0 && sum_ok ? "ok" : "FAIL");
    return bad == 0 && sum_ok ? 0 : 1;
}
