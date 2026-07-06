// sisome demo: two GPU kernels written as C++ lambdas, single source file.
#include <sisome.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
bool close(float x, float y) { return std::fabs(x - y) < 1e-4f; }
}

int main() {
    sm::device dev;

    const std::size_t N = 1 << 20;
    std::vector<float> xs(N), ys(N);
    for (std::size_t i = 0; i < N; ++i) {
        xs[i] = float(i % 100) * 0.01f;
        ys[i] = float(i % 7);
    }

    sm::buffer<float> a = dev.upload(xs);
    sm::buffer<float> b = dev.upload(ys);
    sm::buffer<float> out = dev.alloc<float>(N);
    float scale = 2.5f;

    // ---- kernel 1: saxpy ---------------------------------------------------
    auto saxpy = dev.kernel([=](sm::uint i) {
        out[i] = scale * a[i] + b[i];
    });
    dev.dispatch(saxpy, N);

    std::vector<float> gpu = dev.read(out);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < N; ++i)
        if (!close(gpu[i], scale * xs[i] + ys[i])) ++bad;
    std::printf("saxpy: %s (%zu of %zu values wrong)\n", bad ? "FAIL" : "ok", bad, N);
    std::size_t total_bad = bad;

    // ---- kernel 2: control flow + intrinsics --------------------------------
    int taps = 3;
    sm::uint count = sm::uint(N);
    sm::buffer<float> smooth = dev.alloc<float>(N);

    auto blur = dev.kernel([=](sm::uint i) {
        float acc = 0.0f;
        int n = 0;
        for (int j = -taps; j <= taps; ++j) {
            int k = int(i) + j;
            if (k >= 0 && k < int(count)) {
                acc += a[k];
                n += 1;
            }
        }
        smooth[i] = std::sqrt(acc / float(n));
    });

    dev.dispatch(blur, N);
    std::vector<float> gpu_blur = dev.read(smooth);

    // Same closure, run on the CPU — single-source means the kernel is also
    // an ordinary callable, so GPU results can be checked against it directly.
    dev.dispatch_cpu(blur, N);
    std::vector<float> cpu_blur = dev.read(smooth);

    bad = 0;
    for (std::size_t i = 0; i < N; ++i)
        if (!close(gpu_blur[i], cpu_blur[i])) ++bad;
    std::printf("blur:  %s (%zu of %zu values differ between GPU and CPU)\n",
                bad ? "FAIL" : "ok", bad, N);
    total_bad += bad;

    return total_bad ? 1 : 0;
}
