// sisome — single-source Metal.
//
// GPU kernels are written as C++ lambdas next to the host code that launches
// them. A build-time scanner (tools/sisome_scan.py) transpiles the lambda
// bodies to MSL and records the closure's byte layout; this header is the
// runtime half that binds captured values to the compiled pipelines.
//
// This header is deliberately Metal-free so that the scanner and the host
// compiler parse the exact same code. All Metal work happens in
// src/sisome_impl.cpp behind the non-template member functions of sm::device.
#pragma once

#include <cstddef>
#include <cstring>
#include <functional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace sm {

using uint = unsigned int;

// --- shared vector types ----------------------------------------------------
// clang's ext_vector_type is the same machinery Metal's <metal_stdlib> vectors
// are built on: identical componentwise operators, .xyzw swizzles as lvalues,
// scalar broadcasts, and — crucially — identical size/alignment (float3 is 16
// bytes on both sides), so vectors cross the host/device boundary by memcpy.
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float3 __attribute__((ext_vector_type(3)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef int int2 __attribute__((ext_vector_type(2)));
typedef int int3 __attribute__((ext_vector_type(3)));
typedef int int4 __attribute__((ext_vector_type(4)));
typedef uint uint2 __attribute__((ext_vector_type(2)));
typedef uint uint3 __attribute__((ext_vector_type(3)));
typedef uint uint4 __attribute__((ext_vector_type(4)));

static_assert(sizeof(float2) == 8 && alignof(float2) == 8);
static_assert(sizeof(float3) == 16 && alignof(float3) == 16, "float3 matches MSL float3, not packed_float3");
static_assert(sizeof(float4) == 16 && alignof(float4) == 16);

// --- matrices ---------------------------------------------------------------
// Column-major, like MSL; sizes/alignments match MSL's floatNxM exactly, so
// matrices cross the host/device boundary by memcpy like everything else.
// POD on purpose (no constructors): construct from columns with braces,
//   float4x4 m = {c0, c1, c2, c3};
struct float2x2 {
    float2 cols[2];
    float2& operator[](int i) { return cols[i]; }
    const float2& operator[](int i) const { return cols[i]; }
};
struct float3x3 {
    float3 cols[3];
    float3& operator[](int i) { return cols[i]; }
    const float3& operator[](int i) const { return cols[i]; }
};
struct float4x4 {
    float4 cols[4];
    float4& operator[](int i) { return cols[i]; }
    const float4& operator[](int i) const { return cols[i]; }
};

static_assert(sizeof(float2x2) == 16 && alignof(float2x2) == 8);
static_assert(sizeof(float3x3) == 48 && alignof(float3x3) == 16);
static_assert(sizeof(float4x4) == 64 && alignof(float4x4) == 16);

inline float2 operator*(float2x2 m, float2 v) { return m.cols[0] * v.x + m.cols[1] * v.y; }
inline float3 operator*(float3x3 m, float3 v) {
    return m.cols[0] * v.x + m.cols[1] * v.y + m.cols[2] * v.z;
}
inline float4 operator*(float4x4 m, float4 v) {
    return m.cols[0] * v.x + m.cols[1] * v.y + m.cols[2] * v.z + m.cols[3] * v.w;
}
inline float2x2 operator*(float2x2 a, float2x2 b) { return {a * b.cols[0], a * b.cols[1]}; }
inline float3x3 operator*(float3x3 a, float3x3 b) {
    return {a * b.cols[0], a * b.cols[1], a * b.cols[2]};
}
inline float4x4 operator*(float4x4 a, float4x4 b) {
    return {a * b.cols[0], a * b.cols[1], a * b.cols[2], a * b.cols[3]};
}

inline float2x2 transpose(float2x2 m) {
    return {float2{m.cols[0].x, m.cols[1].x}, float2{m.cols[0].y, m.cols[1].y}};
}
inline float3x3 transpose(float3x3 m) {
    return {float3{m.cols[0].x, m.cols[1].x, m.cols[2].x},
            float3{m.cols[0].y, m.cols[1].y, m.cols[2].y},
            float3{m.cols[0].z, m.cols[1].z, m.cols[2].z}};
}
inline float4x4 transpose(float4x4 m) {
    return {float4{m.cols[0].x, m.cols[1].x, m.cols[2].x, m.cols[3].x},
            float4{m.cols[0].y, m.cols[1].y, m.cols[2].y, m.cols[3].y},
            float4{m.cols[0].z, m.cols[1].z, m.cols[2].z, m.cols[3].z},
            float4{m.cols[0].w, m.cols[1].w, m.cols[2].w, m.cols[3].w}};
}

// --- shared math --------------------------------------------------------------
// Host implementations; inside kernels the scanner maps these calls (by name)
// onto the corresponding Metal builtins, so results agree on both sides.
inline float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline float3 cross(float3 a, float3 b) { return a.yzx * b.zxy - a.zxy * b.yzx; }

inline float length(float2 v) { return __builtin_sqrtf(dot(v, v)); }
inline float length(float3 v) { return __builtin_sqrtf(dot(v, v)); }
inline float length(float4 v) { return __builtin_sqrtf(dot(v, v)); }

inline float2 normalize(float2 v) { return v / length(v); }
inline float3 normalize(float3 v) { return v / length(v); }
inline float4 normalize(float4 v) { return v / length(v); }

inline float distance(float2 a, float2 b) { return length(a - b); }
inline float distance(float3 a, float3 b) { return length(a - b); }
inline float distance(float4 a, float4 b) { return length(a - b); }

// Host-side camera helpers (Metal conventions: right-handed view looking down
// -z, NDC depth in [0, 1]). Build these on the CPU and capture the result.
inline float4x4 perspective(float fovy, float aspect, float znear, float zfar) {
    float y = 1.0f / __builtin_tanf(fovy * 0.5f);
    float zs = zfar / (znear - zfar);
    return {float4{y / aspect, 0.0f, 0.0f, 0.0f},
            float4{0.0f, y, 0.0f, 0.0f},
            float4{0.0f, 0.0f, zs, -1.0f},
            float4{0.0f, 0.0f, zs * znear, 0.0f}};
}

inline float4x4 look_at(float3 eye, float3 center, float3 up);  // defined after cross/dot

template <class T> T min(T a, T b) { return __builtin_elementwise_min(a, b); }
template <class T> T max(T a, T b) { return __builtin_elementwise_max(a, b); }
template <class T> T clamp(T x, float lo, float hi) { return min(max(x, T(lo)), T(hi)); }
template <class T> T saturate(T x) { return clamp(x, 0.0f, 1.0f); }
template <class T> T mix(T a, T b, float t) { return a + (b - a) * t; }

inline float4x4 look_at(float3 eye, float3 center, float3 up) {
    float3 f = normalize(center - eye);
    float3 s = normalize(cross(f, up));
    float3 u = cross(s, f);
    return {float4{s.x, u.x, -f.x, 0.0f},
            float4{s.y, u.y, -f.y, 0.0f},
            float4{s.z, u.z, -f.z, 0.0f},
            float4{-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0f}};
}

// --- samplers ---------------------------------------------------------------
// A POD description; capturing one binds a cached MTLSamplerState at dispatch.
enum class filter : uint { nearest = 0, linear = 1 };
enum class address : uint { clamp_to_edge = 0, repeat = 1 };

// Color blending for draw()/draw_indexed(). Blending draws keep the depth
// test but disable depth writes (blended fragments shouldn't occlude).
enum class blend : unsigned { none = 0, additive = 1, alpha = 2 };

// --- ray tracing --------------------------------------------------------------
// A ray/hit pair for accel::intersect(). Plain PODs; the scanner emits MSL
// mirrors (sm_ray/sm_hit) with identical layout.
struct ray {
    float3 origin;
    float3 direction;
    float min_t;
    float max_t;
};

struct hit {
    float distance;   // valid only when valid != 0
    float2 bary;      // barycentrics of v1/v2 (v0 weight = 1 - x - y)
    uint primitive;   // triangle index into the accel's index buffer
    uint valid;       // 0 = miss
};

static_assert(sizeof(ray) == 48 && alignof(ray) == 16);
static_assert(sizeof(hit) == 24 && alignof(hit) == 8);

namespace detail {
struct AccelRec;  // opaque: MTLAccelerationStructure + a CPU BVH
hit accel_intersect(const AccelRec* rec, const ray& r);
}  // namespace detail

// Triangle acceleration structure (build with dev.build_accel). intersect()
// runs on the GPU via Metal's intersector and on the CPU via a BVH built at
// creation time. The two are geometrically identical but NOT bit-exact —
// traversal order and watertight edge rules are implementation details — so
// rays grazing triangle edges may disagree. This is the one deliberate
// exception to the bit-exact CPU/GPU guarantee: verify with mismatch RATES,
// not equality (see examples/pathtrace).
struct accel {
    detail::AccelRec* rec_ = nullptr;
    hit intersect(ray r) const { return detail::accel_intersect(rec_, r); }
};

static_assert(sizeof(accel) == sizeof(void*) && std::is_trivially_copyable_v<accel>,
              "sm::accel must stay a single pointer — the scanner assumes this layout");

// --- atomics -----------------------------------------------------------------
// Element type for sm::buffer / sm::shared: buffer<atomic<uint>> becomes
// `device atomic_uint*` on the GPU; the host methods use real atomics, so the
// same closure races correctly under dispatch_cpu. Deliberately integer-only:
// integer add/min/max are order-independent, which preserves the bit-exact
// CPU/GPU guarantee (float atomic sums would depend on scheduling).
// exchange() results are scheduling-dependent — final memory state is not.
template <class T>
struct atomic {
    static_assert(std::is_same_v<T, uint> || std::is_same_v<T, int>,
                  "sm::atomic supports uint and int only (float atomics are not "
                  "deterministic)");
    T value;

    T fetch_add(T x) { return __atomic_fetch_add(&value, x, __ATOMIC_RELAXED); }
    T fetch_min(T x) { return __atomic_fetch_min(&value, x, __ATOMIC_RELAXED); }
    T fetch_max(T x) { return __atomic_fetch_max(&value, x, __ATOMIC_RELAXED); }
    T exchange(T x) { return __atomic_exchange_n(&value, x, __ATOMIC_RELAXED); }
    T load() const { return __atomic_load_n(&value, __ATOMIC_RELAXED); }
    void store(T x) { __atomic_store_n(&value, x, __ATOMIC_RELAXED); }
};

static_assert(sizeof(atomic<uint>) == 4 && alignof(atomic<uint>) == 4 &&
              std::is_trivially_copyable_v<atomic<uint>>,
              "sm::atomic must mirror MSL atomic_uint layout");
struct sampler {
    filter filt = filter::linear;
    address addr = address::clamp_to_edge;
};

namespace detail {

// Host-side record backing an sm::buffer. Owned by the device; sm::buffer is
// a single trivially-copyable pointer so that closure layouts stay simple.
struct BufRec {
    void* contents = nullptr;  // CPU-visible storage (shared storage mode)
    std::size_t count = 0;     // element count
    std::size_t bytes = 0;
    void* mtl = nullptr;       // MTL::Buffer*
};

// Host-side record backing an sm::texture2d. Textures keep a CPU mirror of
// their texels (RGBA32Float) plus dirty flags; the runtime syncs lazily in
// whichever direction is stale, so the same closure works on both processors.
struct TexRec {
    float4* host = nullptr;  // CPU mirror, one float4 per texel
    uint width = 0, height = 0;
    void* mtl = nullptr;      // MTL::Texture*
    void* owner = nullptr;    // sm::device*
    bool gpu_dirty = false;   // GPU copy is newer than the mirror
    bool host_dirty = false;  // mirror is newer than the GPU copy
};

void tex_sync_from_gpu(TexRec* rec);  // waits for the GPU, pulls the texels

// CPU emulation of threadgroup execution: one std::thread per lane, lanes
// synchronized with a std::barrier, groups processed sequentially over a
// shared 32KB arena (Metal's threadgroup memory budget).
void* shared_alloc(std::size_t size, std::size_t align);
void tg_barrier();
void run_threadgroups(std::size_t threads, unsigned tg_size,
                      const std::function<void(uint, uint, uint)>& lane);

enum class CaptureKind : unsigned {
    Buffer = 0, Scalar = 1, Texture = 2, Sampler = 3, Accel = 4
};

// One captured variable: where it lives inside the closure object, and where
// it goes on the GPU side (a buffer/texture/sampler slot, or an offset in the
// constants struct). Generated by sisome-scan.
struct CaptureDesc {
    CaptureKind kind;
    unsigned closure_off;  // byte offset within the closure object
    unsigned slot;         // [[buffer/texture/sampler(slot)]] index
    unsigned const_off;    // offset in the constants blob (Scalar only)
    unsigned size;         // byte size                    (Scalar only)
    unsigned access;       // Texture only: bit 1 = read/sample, bit 2 = write
    const char* name;      // for diagnostics
};

struct KernelDesc {
    const char* entry;  // MSL entry point name
    const char* file;   // basename of the defining source file
    unsigned line_begin;  // line range of the dev.kernel(...) call
    unsigned line_end;
    unsigned closure_size;  // expected sizeof(closure) — layout sanity check
    unsigned const_size;    // total bytes of scalar constants
    unsigned const_slot;    // buffer slot of the constants blob
    const CaptureDesc* caps;
    unsigned ncaps;
    unsigned tg_size;  // 0 = plain 1-D kernel; else fixed threadgroup size
};

// One render stage (vertex or fragment) of a dev.pipeline(...) call.
struct StageDesc {
    const char* entry;
    unsigned closure_size;
    unsigned const_size;
    unsigned const_slot;
    const CaptureDesc* caps;
    unsigned ncaps;
};

struct PipelineDesc {
    const char* file;
    unsigned line_begin;
    unsigned line_end;
    StageDesc vs, fs;
};

// Paths and the scanner invocation for this executable, baked in by the
// scanner itself — everything hot reload needs to re-derive GPU code at
// runtime from an edited source file.
struct ReloadInfo {
    const char* manifest;  // shaders.reload — binding tables of the last scan
    const char* metal;     // shaders.metal — MSL source, compiled at runtime
    const char* source;    // the user's .cpp, watched for edits
    const char* rescan;    // full sisome-scan command line
};

void register_kernels(const KernelDesc* descs, std::size_t n);
void register_pipelines(const PipelineDesc* descs, std::size_t n);
void register_reload(const ReloadInfo* info);
const KernelDesc* find_kernel(const char* path, unsigned line);
const PipelineDesc* find_pipeline(const char* path, unsigned line);

struct AutoRegister {
    AutoRegister(const KernelDesc* kernels, std::size_t nk,
                 const PipelineDesc* pipelines = nullptr, std::size_t np = 0,
                 const ReloadInfo* info = nullptr) {
        if (kernels) register_kernels(kernels, nk);
        if (pipelines) register_pipelines(pipelines, np);
        if (info) register_reload(info);
    }
};

}  // namespace detail

// Thread indices of a threadgroup kernel (dev.kernel_tg). On the GPU these
// map onto the builtin position attributes; on the CPU they come from the
// lane-thread emulation.
struct tg {
    uint gid;    // thread_position_in_grid
    uint lid;    // thread_position_in_threadgroup
    uint group;  // threadgroup_position_in_grid
    void barrier() const { detail::tg_barrier(); }
};

// Threadgroup-shared array for kernel_tg bodies: sm::shared<float[256]> s;
// Transpiles to a `threadgroup` array on the GPU; under dispatch_cpu all
// lanes of a group resolve to the same arena storage (declare these
// unconditionally so every lane allocates in the same order).
template <class T>
struct shared {
    static_assert(std::is_array_v<T>, "declare as sm::shared<float[256]>");
    using elem = std::remove_extent_t<T>;
    T* p_;
    shared() : p_(static_cast<T*>(detail::shared_alloc(sizeof(T), alignof(T)))) {}
    elem& operator[](uint i) const { return (*p_)[i]; }
};

// GPU buffer handle. Capture it by value in a kernel lambda to bind it; on
// the host it is directly readable/writable (unified memory), which is what
// makes dispatch_cpu() work on the same closure.
template <class T>
struct buffer {
    detail::BufRec* rec_ = nullptr;

    T& operator[](uint i) const { return static_cast<T*>(rec_->contents)[i]; }
    std::size_t size() const { return rec_->count; }
};

static_assert(sizeof(buffer<float>) == sizeof(void*) && std::is_trivially_copyable_v<buffer<float>>,
              "sm::buffer must stay a single pointer — the scanner assumes this layout");

// 2-D texture, RGBA32Float, always float4-valued (like MSL's texture2d<float>).
// Host-side reads/writes/samples work on the CPU mirror and participate in
// lazy coherence, so kernels using textures run under dispatch_cpu unchanged.
struct texture2d {
    detail::TexRec* rec_ = nullptr;

    uint width() const { return rec_->width; }
    uint height() const { return rec_->height; }

    float4 read(uint2 xy) const {
        sync();
        return rec_->host[std::size_t(xy.y) * rec_->width + xy.x];
    }

    void write(float4 v, uint2 xy) const {
        sync();
        rec_->host[std::size_t(xy.y) * rec_->width + xy.x] = v;
        rec_->host_dirty = true;
    }

    float4 sample(sampler s, float2 uv) const {
        sync();
        const int w = int(rec_->width), h = int(rec_->height);
        if (s.filt == filter::nearest) {
            return texel(int(__builtin_floorf(uv.x * float(w))),
                         int(__builtin_floorf(uv.y * float(h))), s.addr);
        }
        // Bilinear. GPU hardware quantizes the subtexel weights (~1/256
        // steps), so agreement with the GPU is close but not bit-exact.
        float fx = uv.x * float(w) - 0.5f;
        float fy = uv.y * float(h) - 0.5f;
        float flx = __builtin_floorf(fx), fly = __builtin_floorf(fy);
        int x0 = int(flx), y0 = int(fly);
        float tx = fx - flx, ty = fy - fly;
        float4 c00 = texel(x0, y0, s.addr), c10 = texel(x0 + 1, y0, s.addr);
        float4 c01 = texel(x0, y0 + 1, s.addr), c11 = texel(x0 + 1, y0 + 1, s.addr);
        float4 top = c00 + (c10 - c00) * tx;
        float4 bot = c01 + (c11 - c01) * tx;
        return top + (bot - top) * ty;
    }

private:
    float4 texel(int x, int y, address a) const {
        const int w = int(rec_->width), h = int(rec_->height);
        if (a == address::repeat) {
            x = (x % w + w) % w;
            y = (y % h + h) % h;
        } else {
            x = x < 0 ? 0 : (x >= w ? w - 1 : x);
            y = y < 0 ? 0 : (y >= h ? h - 1 : y);
        }
        return rec_->host[std::size_t(y) * w + x];
    }
    void sync() const {
        if (rec_->gpu_dirty) detail::tex_sync_from_gpu(rec_);
    }
};

static_assert(sizeof(texture2d) == sizeof(void*) && std::is_trivially_copyable_v<texture2d>,
              "sm::texture2d must stay a single pointer — the scanner assumes this layout");

template <class F>
struct kernel_handle {
    F fn;  // must stay the first member: dispatch reads the closure bytes at &fn
    const detail::KernelDesc* desc;
};

template <class F>
struct tg_kernel_handle {
    F fn;  // must stay the first member: dispatch reads the closure bytes at &fn
    const detail::KernelDesc* desc;
};

// A vertex + fragment lambda pair. The lambdas stay host-callable — handy for
// building CPU reference rasterizers out of the very same shading code.
template <class VF, class FF>
struct pipeline_handle {
    VF vfn;
    FF ffn;
    const detail::PipelineDesc* desc;
};

class device {
public:
    // Loads <executable>.metallib next to the binary unless a path is given.
    explicit device(const char* metallib_path = nullptr);
    ~device();
    device(const device&) = delete;
    device& operator=(const device&) = delete;

    template <class T>
    buffer<T> alloc(std::size_t n) {
        static_assert(std::is_trivially_copyable_v<T>, "GPU buffers hold trivially copyable data");
        return buffer<T>{alloc_bytes(n, sizeof(T))};
    }

    template <class T>
    buffer<T> upload(const std::vector<T>& v) {
        buffer<T> b = alloc<T>(v.size());
        std::memcpy(b.rec_->contents, v.data(), v.size() * sizeof(T));
        return b;
    }

    template <class T>
    std::vector<T> read(buffer<T> b) {
        wait();
        std::vector<T> v(b.size());
        std::memcpy(v.data(), b.rec_->contents, b.size() * sizeof(T));
        return v;
    }

    // Builds a triangle acceleration structure (and its CPU BVH twin) from
    // vertex positions and uint triangle indices.
    accel build_accel(buffer<float3> vertices, buffer<uint> indices);

    texture2d alloc_texture(uint width, uint height);  // zero-initialized
    texture2d upload_texture(const std::vector<float4>& texels, uint width, uint height);
    std::vector<float4> read_texture(texture2d t);

    // Releases the GPU memory behind a handle early (everything is otherwise
    // freed when the device is destroyed). Handles are plain values: after
    // free(), surviving copies fault loudly instead of reading stale memory.
    template <class T>
    void free(buffer<T> b) {
        free_buf(b.rec_);
    }
    void free(texture2d t);

    // Turns a lambda into a launchable kernel. The scanner already compiled
    // the body to MSL at build time; this only looks up the metadata for this
    // call site and checks that the closure layout matches what was computed.
    template <class F>
    kernel_handle<F> kernel(F f, std::source_location loc = std::source_location::current()) {
        const detail::KernelDesc* d = detail::find_kernel(loc.file_name(), loc.line());
        if (!d)
            throw std::runtime_error(std::string("sisome: no GPU kernel registered for ") +
                                     loc.file_name() + ":" + std::to_string(loc.line()) +
                                     " — was this file processed by sisome-scan?");
        if (d->closure_size != sizeof(F))
            throw std::runtime_error(std::string("sisome: closure layout mismatch for '") + d->entry +
                                     "': host closure is " + std::to_string(sizeof(F)) +
                                     " bytes, scanner computed " + std::to_string(d->closure_size));
        return kernel_handle<F>{static_cast<F&&>(f), d};
    }

    template <class F>
    void dispatch(const kernel_handle<F>& k, std::size_t n) {
        dispatch_raw(k.desc, &k.fn, n);
    }

    // Threadgroup kernel: the lambda takes an sm::tg and may use sm::shared
    // arrays and t.barrier(). tg_size must be the literal from the scanner's
    // view of this call site.
    template <class F>
    tg_kernel_handle<F> kernel_tg(unsigned tg_size, F f,
                                  std::source_location loc = std::source_location::current()) {
        kernel_handle<F> k = kernel(static_cast<F&&>(f), loc);
        if (k.desc->tg_size != tg_size)
            throw std::runtime_error("sisome: threadgroup size mismatch for '" +
                                     std::string(k.desc->entry) + "' — rebuild");
        return tg_kernel_handle<F>{static_cast<F&&>(k.fn), k.desc};
    }

    // n = total threads; padded up to whole threadgroups (guard on t.gid).
    template <class F>
    void dispatch(const tg_kernel_handle<F>& k, std::size_t n) {
        dispatch_raw(k.desc, &k.fn, n);
    }

    template <class F>
    void dispatch_cpu(const tg_kernel_handle<F>& k, std::size_t n) {
        wait();
        detail::run_threadgroups(n, k.desc->tg_size, [&](uint gid, uint lid, uint group) {
            k.fn(tg{gid, lid, group});
        });
    }

    // Turns a vertex lambda + fragment lambda into a render pipeline. Same
    // call-site metadata mechanism as kernel().
    template <class VF, class FF>
    pipeline_handle<VF, FF> pipeline(VF vf, FF ff,
                                     std::source_location loc = std::source_location::current()) {
        const detail::PipelineDesc* d = detail::find_pipeline(loc.file_name(), loc.line());
        if (!d)
            throw std::runtime_error(std::string("sisome: no render pipeline registered for ") +
                                     loc.file_name() + ":" + std::to_string(loc.line()) +
                                     " — was this file processed by sisome-scan?");
        if (d->vs.closure_size != sizeof(VF) || d->fs.closure_size != sizeof(FF))
            throw std::runtime_error(std::string("sisome: closure layout mismatch for pipeline '") +
                                     d->vs.entry + "' — rebuild");
        return pipeline_handle<VF, FF>{static_cast<VF&&>(vf), static_cast<FF&&>(ff), d};
    }

    // Rasterizes a triangle list into `target`, clearing color and depth
    // first. Depth testing (less-equal) is always on; a Depth32Float buffer
    // matching the target's size is managed internally.
    template <class VF, class FF>
    void draw(const pipeline_handle<VF, FF>& p, texture2d target, std::size_t vertex_count,
              float4 clear = float4{0.0f, 0.0f, 0.0f, 1.0f}, blend b = blend::none) {
        draw_raw(p.desc, &p.vfn, &p.ffn, target.rec_, vertex_count, clear, nullptr, b, 1);
    }

    // Indexed variant: the vertex lambda's parameter is the fetched index.
    template <class VF, class FF>
    void draw_indexed(const pipeline_handle<VF, FF>& p, texture2d target, buffer<uint> indices,
                      std::size_t index_count, float4 clear = float4{0.0f, 0.0f, 0.0f, 1.0f},
                      blend b = blend::none) {
        draw_raw(p.desc, &p.vfn, &p.ffn, target.rec_, index_count, clear, indices.rec_, b, 1);
    }

    // Instanced variant: the vertex lambda takes (sm::uint vid, sm::uint iid).
    template <class VF, class FF>
    void draw_instanced(const pipeline_handle<VF, FF>& p, texture2d target,
                        std::size_t vertices_per_instance, std::size_t instances,
                        float4 clear = float4{0.0f, 0.0f, 0.0f, 1.0f},
                        blend b = blend::none) {
        draw_raw(p.desc, &p.vfn, &p.ffn, target.rec_, vertices_per_instance, clear,
                 nullptr, b, instances);
    }

    // Runs the identical closure on the CPU — single-source debugging.
    template <class F>
    void dispatch_cpu(const kernel_handle<F>& k, std::size_t n) {
        wait();
        for (std::size_t i = 0; i < n; ++i) k.fn(static_cast<uint>(i));
    }

    void wait();

    // Total GPU execution time of completed command buffers, in milliseconds.
    // Monotonic — diff across frames for a per-frame HUD. Fed by completion
    // handlers, so it lags in-flight work by a frame.
    double gpu_time_ms() const;

    // Hot reload: call once per frame/iteration. If the source file changed,
    // re-runs the scanner; if the generated shaders changed, recompiles them
    // in-process and swaps compatible kernels. Body edits reload live;
    // capture-list changes are detected and ask for a rebuild instead of
    // binding garbage. Returns true when a swap happened.
    bool poll_reload();

    void* metal_device_raw();  // id<MTLDevice> — for presentation layers

private:
    friend class window;
    bool apply_reload(const detail::ReloadInfo* info);
    void free_buf(detail::BufRec* rec);
    detail::BufRec* alloc_bytes(std::size_t count, std::size_t elem_size);
    void dispatch_raw(const detail::KernelDesc* d, const void* closure, std::size_t n);
    void draw_raw(const detail::PipelineDesc* d, const void* vclosure, const void* fclosure,
                  detail::TexRec* target, std::size_t count, float4 clear,
                  detail::BufRec* indices, blend b, std::size_t instances);
    // Scale-blits a texture onto a CAMetalDrawable via an internal compute
    // kernel (compiled from source at first use) and presents it.
    void present_raw(detail::TexRec* src, void* drawable_texture, void* drawable);
    void* sampler_state_raw(unsigned filt, unsigned addr);

    struct Impl;
    Impl* impl_;
};

// A macOS window backed by a CAMetalLayer. Render offscreen into an
// sm::texture2d exactly as usual, then present() it each frame:
//
//     sm::window win(800, 600, "sisome");
//     while (win.frame()) {          // pumps events; false once closed
//         ...dev.draw(...)...
//         win.present(dev, target);
//     }
class window {
public:
    window(uint width, uint height, const char* title);
    ~window();
    window(const window&) = delete;
    window& operator=(const window&) = delete;

    bool frame();
    void present(device& dev, texture2d tex);
    void set_title(const char* title);

    // Input, sampled during frame(): mouse position normalized to [0,1]²
    // (top-left origin, matching texture coordinates), left button state,
    // and currently-held ASCII keys (lowercase), e.g. win.key(' ').
    float2 mouse() const;
    bool mouse_down() const;
    bool key(char c) const;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace sm
