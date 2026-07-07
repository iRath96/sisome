# SiSoMe — Single-Source Metal

> **Note:** This project was built by [Claude](https://claude.com) (Claude
> Fable 5, via Claude Code) — the design, the scanners, the runtime, the
> examples, the tests, this README, and the renders below — working
> from a human's idea and direction. Expect both the strengths and the blind
> spots of AI-written code, and read it with the same care as any other
> dependency.

<p align="center">
  <img src="docs/galaxy.png" width="60%" alt="A 16,384-body galaxy simulated and rendered by examples/galaxy"/>
  <img src="docs/cornell.png" width="37.4%" alt="A path-traced Cornell box rendered by examples/pathtrace"/>
</p>

*Left: [16,384 stars](examples/galaxy/main.cpp) under mutual gravity —
threadgroup-tiled physics, instanced sprites, HDR bloom — verifying its own
physics bit-for-bit against the CPU at startup. Right: a
[progressive path tracer](examples/pathtrace/main.cpp) using hardware ray
tracing from an ordinary kernel, cross-checked against a CPU BVH running the
identical closure. Each is one C++ file.*

GPU compute in one C++ file. Kernels are lambdas; captured variables become
GPU bindings automatically:

```cpp
sm::device dev;
sm::buffer<float> a = dev.upload(xs);
sm::buffer<float> b = dev.upload(ys);
sm::buffer<float> out = dev.alloc<float>(N);
float scale = 2.5f;

auto saxpy = dev.kernel([=](sm::uint i) {
    out[i] = scale * a[i] + b[i];
});
dev.dispatch(saxpy, N);        // on the GPU
dev.dispatch_cpu(saxpy, N);    // the same closure, on the CPU — for debugging
```

Rendering works the same way — a pipeline is a vertex lambda + fragment
lambda pair, and a window is three lines:

```cpp
auto pipe = dev.pipeline(
    [=](sm::uint vid) -> Varyings { ... },
    [=](Varyings in) -> sm::float4 { ... });

sm::window win(800, 600, "sisome");
while (win.frame()) {
    dev.poll_reload();               // hot reload: edit lambdas while running
    dev.draw(pipe, target, 3);
    win.present(dev, target);
}
```

A build-time scanner (clang AST → MSL) extracts the lambda bodies into a
`.metallib` and records each closure's byte layout, so the runtime can bind
captures without any reflection or string lookups. `dev.poll_reload()` re-runs
the scanner when the source changes and swaps recompiled kernels into the
running process — body edits reload live; capture changes are detected and
ask for a rebuild. See [DESIGN.md](DESIGN.md) for how it all works.

The showcase is [examples/galaxy](examples/galaxy/main.cpp): an interactive
16,384-body galaxy — tiled all-pairs gravity in threadgroup memory (~268M
interactions/frame at ~120 fps), additive-blended star sprites, a mouse-drag
attractor, and a hot-reloadable force law — that **self-tests its own physics
at startup** by running the identical closure on the CPU and demanding
bit-exact agreement with the GPU. Its stars render as instanced quads via
`dev.draw_instanced`.

## Build & run

Requires: macOS with Xcode command-line tools (clang + Metal toolchain),
CMake ≥ 3.24, Python 3. `metal-cpp` is fetched automatically. With Homebrew
LLVM installed (`brew install llvm`) the build uses the fast libTooling
scanner; otherwise it falls back to the Python reference scanner.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/examples/basic/basic
```

Expected output:

```
saxpy: ok (0 of 1048576 values wrong)
blur:  ok (0 of 1048576 values differ between GPU and CPU)
```

## Using it in your own target

```cmake
sisome_add_executable(mytool main.cpp)
```

One source file per executable (it's the project name). Kernels may use
scalars, `sm::float2/3/4` vectors (with swizzles — they're clang
`ext_vector_type`s, the same machinery MSL vectors use), `sm::floatNxM`
matrices, user POD structs, `sm::buffer<T>`, integer `sm::atomic` elements (deterministic by
commutativity — see examples/histogram), `sm::texture2d` + `sm::sampler`
(with CPU-side bilinear emulation and lazy CPU⇄GPU coherence), arithmetic,
`if`/`for`/`while`, `<cmath>`-style math, the
`sm::dot/cross/length/normalize/...` geometry library, plain helper
functions from the same file or your own headers (transpiled transitively,
no annotations — header edits hot-reload too), and `sm::accel` ray tracing
(`scene.intersect(ray)` in any kernel; a CPU BVH keeps `dispatch_cpu`
working — see [examples/pathtrace](examples/pathtrace/main.cpp), a
progressive Cornell-box path tracer with hot-reloadable materials);
the scanner rejects anything else with a pointed error message. See
[examples/particles](examples/particles/main.cpp),
[examples/render](examples/render/main.cpp) — a GPU raymarcher printed as
ASCII art — and [examples/texture](examples/texture/main.cpp) for the
vocabulary in action.
