# SiSoMe — Single-Source Metal: Design

## Vision

GPU code should live next to the CPU code that launches it, in the same C++
file, with the same types, sharing state the way the rest of the language
shares state: **lexical capture**. No shader strings, no reflection APIs, no
`setUniform("mvp", ...)` — a kernel is a lambda, and binding is what capture
already means:

```cpp
sm::device dev;
sm::buffer<float> a = dev.upload(xs);
sm::buffer<float> b = dev.upload(ys);
sm::buffer<float> out = dev.alloc<float>(N);
float scale = 2.5f;

auto saxpy = dev.kernel([=](sm::uint i) {
    out[i] = scale * a[i] + b[i];
});
dev.dispatch(saxpy, N);
```

This is the same single-source model as SYCL/CUDA, built for Metal, with the
whole toolchain small enough to read in an afternoon.

## The capture contract

Only by-value capture is legal. A closure is a value snapshot, which is
exactly what a GPU dispatch needs:

| Captured thing                          | Becomes                              |
|-----------------------------------------|--------------------------------------|
| `sm::buffer<T>`                         | `device T*` at a `[[buffer(n)]]` slot |
| `sm::buffer<atomic<uint>>`              | `device atomic_uint*` (integer-only, order-independent → still bit-exact) |
| `sm::texture2d`                         | `[[texture(n)]]`, access inferred from use |
| `sm::accel`                             | acceleration structure in the buffer table |
| `sm::sampler`                           | cached `MTLSamplerState` at `[[sampler(n)]]` |
| scalars, `sm::float2/3/4`, `sm::floatNxM` | field in one aligned constants blob |
| user POD structs                        | constants blob field + MSL struct def |
| `std::vector`, references, `this`, etc. | scan-time error with a targeted hint  |

Because captures snapshot at lambda creation, per-frame values are handled by
*re-creating the lambda each iteration* — closure construction is free, the
compiled pipeline is cached by call site, and only the constant bytes are
re-extracted per dispatch.

## Architecture

There is no runtime magic. A build-time source transform produces the GPU
half; a small runtime glues the halves together:

```
                 ┌─► tools/sisome_scan.py (clang -ast-dump=json)
                 │      ├─► shaders.metal ─► xcrun metal/metallib ─► <exe>.metallib
main.cpp ────────┤      └─► sisome.gen.h  (kernel descriptors: closure layout,
                 │                          capture table, entry names)
                 └─► clang++ main.cpp  -include sisome.gen.h ─► executable
                                                  │
                        runtime matches call sites, binds captures ◄┘
```

### 1. Finding kernels (two scanners, one contract)

The production scanner is `tools/sisome-scan.cpp`, a clang **libTooling**
binary (~5MB against Homebrew LLVM's `libclang-cpp`): it parses the same
translation unit the host compiler builds and walks the real AST for
`CXXMemberCallExpr` nodes calling `kernel`/`kernel_tg`/`pipeline` on an
`sm::device`. `tools/sisome_scan.py` — the original JSON-AST prototype — is
kept as the **reference and fallback** implementation (used automatically
when LLVM dev libs are absent), and a `scanner_parity` test holds the two to
identical outputs across every example: same manifests, same headers, same
MSL modulo float-literal spelling. The JSON path has one subtlety worth
remembering: clang emits source locations differentially, so the tree is
walked once in document order to materialize absolute locations.

`include/sisome.hpp` is deliberately **Metal-free** — all Metal work lives
behind non-template member functions compiled once in `src/sisome_impl.cpp`.
The scanner and the host compiler therefore parse *identical* code; there is
no `#ifdef DEVICE_PASS` divergence, which is the classic source of drift in
two-pass single-source systems.

### 2. Closure layout — the make-or-break piece

Captured variables live in an anonymous closure object whose members cannot
be named from outside. But the closure's `CXXRecordDecl` in the AST lists one
`FieldDecl` per capture *in layout order*, and the allowed capture types are
plain scalars and single-pointer `sm::buffer` handles — so natural size/align
rules reproduce clang's record layout exactly. The scanner emits a per-call-site
descriptor:

```cpp
{ ::sm::detail::CaptureKind::Buffer, 0u,  0u, ...  "out"   },  // closure offset 0 → slot 0
{ ::sm::detail::CaptureKind::Scalar, 8u,  ... 4u,  "scale" },  // offset 8, 4 bytes → constants
```

At dispatch the runtime reads the closure's raw bytes through this table:
buffer handles are bound at their slots, scalars are packed into one blob for
`setBytes`. Two guards keep this honest:

* `sm::buffer` is `static_assert`ed to stay a single trivially-copyable pointer;
* `device::kernel()` checks `sizeof(F)` against the scanner's computed closure
  size and throws on any mismatch, so layout drift fails loudly, not silently.

### 3. Call-site correlation

`device::kernel()` takes a defaulted `std::source_location`. Both compiles see
identical source within one build, so the runtime matches the location against
the scanner-recorded line *range* of each `dev.kernel(...)` call expression
(ranges must not overlap; the scanner rejects two kernels sharing a line).

### 4. Transpiling the body

The lambda body's AST is pretty-printed as MSL. References to captured
variables arrive as `DeclRefExpr`s to the *original* outer declarations, so a
decl-id map classifies each name: buffer capture → parameter name, scalar
capture → `sm_c.<name>`, locals/thread-index → verbatim. The supported subset
today: arithmetic, comparisons, assignments, `if`/`for`/`while`/`do`,
locals, casts, buffer indexing, a whitelist of `<cmath>`-style calls mapped to
Metal builtins — and calls to **plain functions defined in your own code**,
which are transpiled transitively on first use. "Your own code" means the
scanned file or any non-system header (`#include` is textual inclusion, so
every definition is already in the TU's AST — eligibility is a filter, not a
mechanism; system headers and sisome.hpp itself stay host-only). No `SM_FUNC`
annotation turned out to be needed: the scanner owns the whole AST, so "you
called it from a kernel and it lives in your code" is marker enough. The
scanner emits a depfile so builds re-scan when helper headers change, and the
reload manifest lists them as watch entries so editing a header hot-reloads
exactly like editing the kernel. Helpers take value
parameters, may call each other, and stay ordinary host functions too (which
is what keeps `dispatch_cpu` working). Recursion is rejected at scan time —
GPUs can't recurse anyway.

Everything else is a scan-time error carrying the source line and a
suggestion (e.g. by-reference capture → "capture by value", `std::vector`
capture → "upload to an sm::buffer first", a helper touching a global →
"pass it as a parameter"). Owning the AST is what makes these diagnostics
possible.

### 5. Vector types: clang's `ext_vector_type` IS the Metal vector model

`sm::float2/3/4` (and int/uint variants) are typedefs over
`__attribute__((ext_vector_type(N)))` — the same clang machinery MSL's own
vectors are built on. That buys, with zero wrapper code:

* identical componentwise operators and scalar broadcasts on host and device
  (broadcasts surface as explicit `VectorSplat` casts in the AST, which the
  transpiler renders as `float3(x)`);
* `.xyzw` swizzles as lvalues on the host, transpiled verbatim — with one
  wrinkle: clang's JSON serializer omits the swizzle name from
  `ExtVectorElementExpr`, so the scanner recovers it by slicing the accessor
  token out of the source text via the node's end offset;
* identical layout: `float3` is 16 bytes/16-aligned on both sides, so vectors
  cross the boundary by memcpy, in closures and in buffers alike.

`sm::dot/cross/length/normalize/...` have real host implementations in the
header; inside kernels the transpiler emits **deterministic MSL mirrors** of
that exact arithmetic rather than calling Metal's builtins — builtin
`dot`/`length` summation order is unspecified, and the galaxy demo's startup
self-test caught it drifting from the host by 1 ULP. Matrix multiplies route through
`sm_mul` mirrors for the same reason. With the mirrors plus
`-fno-fast-math -ffp-contract=off` on both sides, "the same closure computes
the same bits" holds literally: the particles sim, the tree reduction, the
16k-body galaxy step, matrix transforms, and even the entire raymarched
image are bit-exact between CPU and GPU.

User POD structs work in captures and as buffer elements: the scanner finds
the `CXXRecordDecl` in the same TU, checks clang's own `isPOD` verdict (which
also implicitly rejects nested `sm::buffer` members), computes the layout with
the same natural alignment rules, and emits an MSL mirror of the struct
definition, dependencies first.

Matrices (`sm::float2x2/3x3/4x4`) are POD structs of column vectors —
column-major with sizes/alignments identical to MSL's `floatNxM`, so they ride
the same constants-blob path as everything else. Host code gets `operator*`
(mat×vec, mat×mat), `operator[]`, and `transpose()`; inside kernels the
transpiler recognizes these sm:: operators and emits them verbatim, where they
resolve to MSL's builtin matrix ops. Shaders and host targets are both built
with `-fno-fast-math` / `-ffp-contract=off`, so the two sides compute
op-for-op comparable results (the particles demo is bit-exact; the raymarcher
agrees to ~1e-4, the residue being library `sqrt` ULP differences).

### 6. Textures: usage-inferred access and lazy coherence

`sm::texture2d` is always float4-valued (mirroring MSL's `texture2d<float>`,
where the pixel format is a creation-time property, not a type). The scanner
transpiles the body *before* emitting the kernel signature, so it knows which
methods each captured texture actually saw: `.sample`/`.read` → `access::sample`,
`.write` → `access::write`, read+write → `access::read_write`, and
sample+write → a scan-time error (Metal forbids it; use two textures).
`sm::sampler` is a POD config; the runtime materializes it into a cached
`MTLSamplerState` from the captured bytes at dispatch.

Textures keep a CPU-side texel mirror with two dirty flags, synced lazily in
whichever direction is stale: a GPU dispatch that reads a host-written texture
uploads it first; host-side `read`/`sample`/`write` (i.e. `dispatch_cpu`)
pull GPU-written texels down on first touch. The host `sample()` implements
nearest/bilinear with clamp/repeat addressing to match Metal's sampling
math — exact except for the GPU's ~8-bit subtexel weight quantization; the
texture example's max CPU/GPU deviation is 1/512, exactly that envelope.

### 7. Ray tracing: hardware intersection from ordinary kernels

Metal's ray tracing needs no special pipeline — an acceleration structure
binds like a buffer and `intersector::intersect()` is a plain function call —
so it slots into the kernel model as one resource type plus one member call:
`dev.build_accel(verts, indices)` returns an `sm::accel`, captured like
anything else, and kernels call `scene.intersect(ray)` to get an `sm::hit`
(distance, barycentrics, primitive id). The scanner emits an
`sm_intersect` bridge over `metal::raytracing` when used.

`build_accel` also builds a CPU BVH twin, so the same closure path-traces
under `dispatch_cpu`. This is the **one deliberate exception** to the
bit-exact guarantee: traversal order and watertight edge rules are the
intersector's implementation details, so edge-grazing rays may disagree —
verify with mismatch *rates*, not equality. In practice the path tracer's
startup self-test (one identical frame, bit-identical RNG sequences, GPU vs
CPU) currently reports 0 divergent pixels of 12,288 on the Cornell scene;
the test budgets 2% anyway.

### 8. Rendering: pipelines are lambda pairs

`dev.pipeline(vertexLambda, fragmentLambda)` reuses the entire kernel
machinery twice: each lambda gets its own capture table, constants blob, and
binding slots (vertex and fragment stages have separate namespaces in Metal).
The vertex lambda is `(sm::uint vid) -> V`; the fragment lambda `(V in) ->
sm::float4`. `V` is an ordinary POD struct — by convention its
`sm::float4 position` field becomes the `[[position]]` clip-space output, and
every other field is rasterizer-interpolated. `dev.draw(pipe, target, n,
clear)` rasterizes a triangle list into any `sm::texture2d` (which then flows
through the usual texture coherence — `read_texture`, `present`, sampling in
a later pass all just work).

There is no `draw_cpu` (a software rasterizer is out of scope), but the
lambdas stay host-callable — the triangle example builds a tiny CPU reference
rasterizer *out of the same lambdas* (vertex → screen positions, barycentric
interpolation, fragment → color) and matches the GPU to ~1e-7 away from
triangle edges.

`sm::window` presents: an 80-line Objective-C++ shim (the only ObjC++ in the
project) owns an NSWindow + CAMetalLayer and pumps events; `present()` hands
the drawable to the C++ runtime, which scale-blits the RGBA32Float target
onto it with an internal compute kernel compiled from source at first use.
Render offscreen, `win.present(dev, target)`, done.

### 9. Hot reload: the GPU program text is fluid, the closure ABI is frozen

Two facts make it work: Metal compiles MSL source at runtime, and every
dispatch/draw already resolves through a descriptor indirection. The scanner
bakes a `ReloadInfo` into the generated header — paths to the generated MSL
and a binding-table manifest, plus its own full command line. Then
`dev.poll_reload()`, called once per frame:

1. Source file mtime changed → re-run the scanner as a subprocess (scan
   errors keep the current shaders and print the diagnostic).
2. Generated files changed → recompile the MSL in-process via
   `newLibrary(source)` and validate each kernel/pipeline **by ordinal**
   against the baked descriptors using a layout fingerprint (closure size +
   per-capture kind/offset/slot/size).
3. Fingerprint matches → swap in a shadow descriptor (new entry name, new
   texture-access flags, new library) and drop the cached PSO. Mismatch —
   i.e. the capture list changed, which the frozen host binary cannot
   express — prints "captures changed — rebuild" and keeps the last built
   version. Nothing ever binds garbage.

The per-frame-lambda idiom makes the swap invisible: the next dispatch simply
finds the new pipeline behind the same descriptor. `dispatch_cpu` keeps
running the old machine code during a reload session — the one asymmetry.

### 10. The free superpower: CPU execution

The lambda is ordinary C++ and `sm::buffer::operator[]` works on the host
(unified memory, shared storage mode), so **the identical closure runs on the
CPU** via `dev.dispatch_cpu(k, n)`. Shader debugging becomes printf-and-
unit-test territory; the basic example validates GPU output against CPU
output of the same closure.

## Decisions made

* **metal-cpp over Objective-C++** — pure C++ everywhere; fetched via CMake
  `FetchContent`, pinned to the `metal-cpp_27` branch.
* **CMake custom-command chain over a driver CLI** — `sisome_add_executable()`
  in `cmake/sisome.cmake` wires scan → metal → metallib → host compile; the
  generated header is force-included (`-include`) so user sources stay clean.
* **libTooling production scanner, Python reference** — the prototype was
  built on `clang -ast-dump=json` (zero LLVM dependency, fast iteration); the
  production tool is C++ against libclang-cpp. What the port bought: closure
  and struct layouts come from `ASTContext::getASTRecordLayout()` — the
  compiler's own truth — so `alignas`/`#pragma pack` structs are *detected
  and rejected* instead of assumed natural; and scans dropped from ~8s to
  ~0.5s, which is what makes hot reload feel instant. The Python scanner
  stays as the fallback (no LLVM libs needed) and as executable
  documentation; the `scanner_parity` test keeps both honest.
* **Metallib discovery by convention** — `<executable>.metallib` next to the
  binary, overridable via `sm::device{path}`.
* **One translation unit per executable** — it's the project name. Multi-TU
  is a registry-merge away if ever needed.

## Current limitations (deliberate MVP cuts)

* Compute kernels: 1-D grids; `dev.kernel` takes an `sm::uint` thread index,
  `dev.kernel_tg(size, ...)` an `sm::tg` with `gid`/`lid`/`group`, `barrier()`,
  and `sm::shared<T[N]>` threadgroup arrays (declare them unconditionally).
  `dispatch_cpu` emulates threadgroups with lane threads + `std::barrier`, so
  reductions produce bit-identical trees on both processors.
* Rendering: triangle lists (plain or uint-indexed) with always-on less-equal
  depth testing; no blending or multiple render targets yet; render targets
  are RGBA32Float.
* No threadgroup memory, no `double` (Metal has none).
* Textures are 2-D RGBA32Float only; a kernel may not sample and write the
  same texture; ping-ponging one texture between CPU and GPU writers works
  through the lazy sync but concurrent mixed writes are undefined.
* Helper functions take value parameters only (no buffers/textures/references),
  must live in your own code (the scanned file or non-system headers), and
  cannot recurse.
* Ray tracing: triangle primitives only, compute kernels only (no fragment
  intersection), static geometry (rebuild the accel for dynamic scenes), and
  intersect() is tolerance-rated rather than bit-exact across CPU/GPU.
* Resource lifetime: the device owns all buffers/textures until destruction;
  `dev.free(handle)` releases GPU memory early. Handles are plain values —
  using one after free() throws a pointed error at dispatch, and host-side
  access faults on null rather than reading stale memory.
* GPU-shared structs must be POD, defined in the same source file, uniquely
  named, and use natural layout (no `#pragma pack` / `alignas`) — the
  runtime's closure-size check catches most violations loudly.
* Vector-to-vector casts are rejected (C++ says bitcast, MSL says convert);
  construct components explicitly.
* Init-captures (`[x = ...]`) and lambdas inside macros are unsupported.

## Roadmap

1. ~~**MVP**: compute, scalar+buffer captures, saxpy + control-flow kernel
   running end-to-end, CPU/GPU cross-validation.~~ ✅ working
2. ~~**Vocabulary**: `float2/3/4` and int/uint vectors via `ext_vector_type`,
   swizzles, shared geometry library, user POD structs in captures and
   buffers.~~ ✅ working (nested-struct layouts are where a libTooling
   `getASTRecordLayout()` port becomes attractive)
3. ~~**Functions & matrices**: same-file helper functions transpiled
   transitively (no annotation needed); `float2x2/3x3/4x4`.~~ ✅ working
4. ~~**Textures**: `texture2d`/`sampler` captures, usage-inferred access,
   CPU-side sampling emulation and lazy CPU⇄GPU coherence to keep
   `dispatch_cpu` honest.~~ ✅ working (more pixel formats + argument
   buffers pending)
5. ~~**Hot reload**: scanner manifest + runtime MSL compilation +
   fingerprint-validated pipeline swapping via `dev.poll_reload()`.~~ ✅ working
6. ~~**Rendering**: `dev.pipeline(vertexLambda, fragmentLambda)` with POD
   varyings structs, offscreen `dev.draw()` into textures, `sm::window`
   presentation with live-reloadable shaders.~~ ✅ working
7. ~~**Real 3D**: always-on depth testing, `draw_indexed()`, host-side
   `perspective`/`look_at` helpers, compute-animated indexed mesh demo.~~
   ✅ working
8. ~~**Threadgroup compute**: `kernel_tg`, `sm::shared` arrays, barriers,
   exact CPU emulation via lane threads.~~ ✅ working
9. ~~**libTooling port**: exact layouts via `getASTRecordLayout()`, ~10x
   faster scans, parity-tested against the Python reference.~~ ✅ working
10. ~~**Galaxy demo** (examples/galaxy): interactive 16k-body tiled N-body
    with a kernel-factory idiom and a bit-exact CPU/GPU startup self-test.
    Drove three additions — window input (mouse/keys), blend modes with
    no-depth-write, and the deterministic geometry mirrors.~~ ✅ working
11. ~~**Atomics**: integer-only `sm::atomic<uint/int>` in buffers and
    `sm::shared` arrays, preserving bit-exactness by commutativity;
    histogram demo agrees exactly across GPU / CPU emulation / sequential.~~
    ✅ working
12. ~~**Instanced rendering**: two-param vertex lambdas + `draw_instanced`;
    galaxy sprites refitted.~~ ✅ working
13. ~~**Polish round**: deterministic matrix multiplies (sm_mul mirrors —
    the last determinism gap; examples/basic now checks a matrix kernel
    bitwise), `dev.gpu_time_ms()` fed by command-buffer completion handlers
    + `window::set_title()` for real HUDs, and an HDR bloom chain in the
    galaxy (bright-pass, separable blur through one factory call site,
    tonemapped composite).~~ ✅ working
14. ~~**Header helpers**: GPU functions/structs from user headers, with
    depfile-driven rebuilds and hot-reload watch lines.~~ ✅ working
15. ~~**Ray tracing**: `sm::accel`/`ray`/`hit`, `intersect()` in kernels,
    CPU BVH twin, progressive Cornell-box path tracer with a
    mismatch-rate self-test.~~ ✅ working (instances/refit and fragment-stage
    intersection remain open)
16. **QoL**: MRT, more pixel formats, disk pipeline cache, richer
    diagnostics, multi-TU.
