#!/usr/bin/env python3
"""Golden tests for sisome-scan's diagnostics: each snippet must be REJECTED
with a message containing the expected substring. A scanner that silently
accepts unsupported constructs would produce garbage bindings — these tests
pin the guardrails.

Usage: diagnostics.py <scanner> <include-dir> [extra clang args...]
(<scanner> may be the sisome-scan binary or the Python reference script)
"""

import concurrent.futures
import os
import subprocess
import sys
import tempfile

PRELUDE = """#include <sisome.hpp>
#include <vector>
"""

CASES = {
    "capture_by_reference": (
        """int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    auto k = dev.kernel([&](sm::uint i) { out[i] = 1.0f; });
}""",
        "captured by reference"),

    "capture_std_vector": (
        """int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    std::vector<float> v(8);
    auto k = dev.kernel([=](sm::uint i) { out[i] = v[i]; });
}""",
        "upload it to an sm::buffer"),

    "double_in_kernel": (
        """int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    auto k = dev.kernel([=](sm::uint i) { double d = 1.0; out[i] = float(d); });
}""",
        "Metal has no 'double'"),

    "non_pod_struct": (
        """struct P { float x; P() : x(1) {} };
int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    P p;
    auto k = dev.kernel([=](sm::uint i) { P q = p; out[i] = q.x; });
}""",
        "must be POD"),

    "recursive_helper": (
        """float fib(float x) { if (x < 2.0f) return x; return fib(x - 1.0f) + fib(x - 2.0f); }
int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    auto k = dev.kernel([=](sm::uint i) { out[i] = fib(float(i)); });
}""",
        "cannot recurse"),

    "helper_touching_global": (
        """float g_scale = 3.0f;
float scaled(float x) { return x * g_scale; }
int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    auto k = dev.kernel([=](sm::uint i) { out[i] = scaled(float(i)); });
}""",
        "pass it as a parameter"),

    "sample_and_write_same_texture": (
        """int main() {
    sm::device dev;
    sm::texture2d t = dev.alloc_texture(8, 8);
    sm::sampler s{};
    auto k = dev.kernel([=](sm::uint i) {
        sm::float4 c = t.sample(s, sm::float2{0.5f, 0.5f});
        t.write(c, sm::uint2{i, 0u});
    });
}""",
        "sampled and written"),

    "partial_vector_init": (
        """int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    auto k = dev.kernel([=](sm::uint i) { sm::float4 v = {1.0f, 2.0f}; out[i] = v.x; });
}""",
        "initialize all 4 components"),

    "vector_bitcast": (
        """int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    sm::int2 v = {1, 2};
    auto k = dev.kernel([=](sm::uint i) { sm::float2 f = (sm::float2)v; out[i] = f.x; });
}""",
        "bitcasts on the host"),

    "host_call_in_kernel": (
        """#include <cstdio>
int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    auto k = dev.kernel([=](sm::uint i) { std::printf("%u", i); out[i] = 0.0f; });
}""",
        "not supported in GPU kernels"),

    "atomic_captured_directly": (
        """int main() {
    sm::device dev;
    sm::buffer<float> out = dev.alloc<float>(8);
    sm::atomic<sm::uint> counter{0u};
    auto k = dev.kernel([=](sm::uint i) { out[i] = float(counter.load()); });
}""",
        "buffer or sm::shared element"),

    "varyings_missing_position": (
        """struct V { sm::float3 color; };
int main() {
    sm::device dev;
    auto p = dev.pipeline(
        [=](sm::uint vid) -> V { V v; v.color = sm::float3{1.0f, 0.0f, 0.0f}; return v; },
        [=](V in) -> sm::float4 { return sm::float4{in.color.x, 0.0f, 0.0f, 1.0f}; });
}""",
        "position"),
}


def run_case(scanner, include_dir, extra, tmp, name, source, expect):
    src = os.path.join(tmp, f"{name}.cpp")
    with open(src, "w") as f:
        f.write(PRELUDE + source + "\n")
    launcher = [sys.executable, scanner] if scanner.endswith(".py") else [scanner]
    proc = subprocess.run(
        [*launcher, "--source", src,
         "--out-header", os.path.join(tmp, f"{name}.h"),
         "--out-metal", os.path.join(tmp, f"{name}.metal"),
         "--", "-std=c++20", f"-I{include_dir}", *extra],
        capture_output=True, text=True)
    if proc.returncode == 0:
        return f"{name}: accepted (expected rejection: {expect!r})"
    if expect not in proc.stderr:
        return (f"{name}: wrong message.\n  expected substring: {expect!r}\n"
                f"  got: {proc.stderr.strip()!r}")
    return None


def main():
    scanner, include_dir, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    with tempfile.TemporaryDirectory() as tmp:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = [pool.submit(run_case, scanner, include_dir, extra, tmp,
                                   name, src, expect)
                       for name, (src, expect) in CASES.items()]
            failures = [r.result() for r in results if r.result()]
    for f in failures:
        print("FAIL", f)
    print(f"diagnostics: {len(CASES) - len(failures)}/{len(CASES)} ok")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
