// sisome demo: hot reload. Run this, then edit the kernel body below while
// it's running — the scanner re-runs, the MSL recompiles in-process, and the
// GPU output changes without a restart. Capture-list edits are detected and
// ask for a rebuild instead.
#include <sisome.hpp>

#include "tweak.hpp"  // the hot-reloadable body lives in a header

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

int main(int argc, char** argv) {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);

    // With an argument, run as a watchdog test: exit 0 once the output
    // changes, 1 on timeout. Without, loop (nearly) forever for tinkering.
    int max_iters = argc > 1 ? std::atoi(argv[1]) : 1 << 30;

    float first = -1.0f;
    for (int iter = 0; iter < max_iters; ++iter) {
        dev.poll_reload();

        auto k = dev.kernel([=](sm::uint i) {
            out[i] = tweak(float(i));  // <-- or edit tweak.hpp while running
        });
        dev.dispatch(k, 8);
        float v = dev.read(out)[1];

        if (first < 0.0f) first = v;
        if (v != first) {
            std::printf("reload: output changed %g -> %g at iteration %d\n",
                        double(first), double(v), iter);
            return 0;
        }
        if (iter % 25 == 0)
            std::printf("reload: out[1] = %g — edit examples/reload/main.cpp and save\n",
                        double(v));
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::printf("reload: no change observed\n");
    return argc > 1 ? 1 : 0;
}
