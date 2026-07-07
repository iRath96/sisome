// sisome runtime — the only translation unit that touches Metal.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <sisome.hpp>

#include <mach-o/dyld.h>

#include <algorithm>
#include <barrier>
#include <cstdio>
#include <deque>
#include <map>
#include <filesystem>
#include <fstream>
#include <atomic>
#include <memory>
#include <mutex>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

// RAII autorelease pool for the autoreleased objects (command buffers,
// NS::String literals) created inside each runtime call.
struct Pool {
    NS::AutoreleasePool* p;
    Pool() : p(NS::AutoreleasePool::alloc()->init()) {}
    ~Pool() { p->release(); }
};

std::string_view basename_of(std::string_view path) {
    auto pos = path.find_last_of('/');
    return pos == std::string_view::npos ? path : path.substr(pos + 1);
}

std::string error_text(NS::Error* err) {
    if (!err) return "(no error description)";
    return err->localizedDescription()->utf8String();
}

}  // namespace

namespace sm::detail {

namespace {
std::vector<const KernelDesc*>& registry() {
    static std::vector<const KernelDesc*> r;
    return r;
}
std::vector<const PipelineDesc*>& pipeline_registry() {
    static std::vector<const PipelineDesc*> r;
    return r;
}
const ReloadInfo*& reload_info() {
    static const ReloadInfo* info = nullptr;
    return info;
}
}  // namespace

void register_kernels(const KernelDesc* descs, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) registry().push_back(&descs[i]);
}

void register_pipelines(const PipelineDesc* descs, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) pipeline_registry().push_back(&descs[i]);
}

void register_reload(const ReloadInfo* info) {
    reload_info() = info;
}

// Kernels are matched by source position: the std::source_location captured
// at the dev.kernel(...) call site falls inside the line range the scanner
// recorded for that same call expression.
const KernelDesc* find_kernel(const char* path, unsigned line) {
    std::string_view base = basename_of(path);
    for (const KernelDesc* d : registry())
        if (base == d->file && d->line_begin <= line && line <= d->line_end) return d;
    return nullptr;
}

const PipelineDesc* find_pipeline(const char* path, unsigned line) {
    std::string_view base = basename_of(path);
    for (const PipelineDesc* d : pipeline_registry())
        if (base == d->file && d->line_begin <= line && line <= d->line_end) return d;
    return nullptr;
}

namespace {
constexpr std::size_t kTgArenaSize = 32 * 1024;  // Metal's threadgroup budget

thread_local struct LaneState {
    std::barrier<>* bar = nullptr;
    unsigned char* arena = nullptr;
    std::size_t offset = 0;  // bump counter — identical across lanes because
                             // every lane runs the same sm::shared decls in order
} g_lane;
}  // namespace

void* shared_alloc(std::size_t size, std::size_t align) {
    if (!g_lane.arena)
        throw std::runtime_error("sisome: sm::shared is only usable inside a threadgroup "
                                 "kernel (GPU dispatch or dispatch_cpu)");
    g_lane.offset = (g_lane.offset + align - 1) / align * align;
    if (g_lane.offset + size > kTgArenaSize)
        throw std::runtime_error("sisome: sm::shared allocations exceed the 32KB "
                                 "threadgroup memory budget");
    void* p = g_lane.arena + g_lane.offset;
    g_lane.offset += size;
    return p;
}

void tg_barrier() {
    if (!g_lane.bar)
        throw std::runtime_error("sisome: tg::barrier() outside threadgroup execution");
    g_lane.bar->arrive_and_wait();
}

void run_threadgroups(std::size_t threads, unsigned tg_size,
                      const std::function<void(uint, uint, uint)>& lane) {
    if (tg_size == 0)
        throw std::runtime_error("sisome: dispatch_cpu on a non-threadgroup kernel handle");
    std::size_t ngroups = (threads + tg_size - 1) / tg_size;
    std::vector<unsigned char> arena(kTgArenaSize);
    std::barrier<> bar{std::ptrdiff_t(tg_size)};
    std::mutex err_mtx;
    std::string err;

    std::vector<std::thread> lanes;
    lanes.reserve(tg_size);
    for (unsigned lid = 0; lid < tg_size; ++lid) {
        lanes.emplace_back([&, lid] {
            g_lane.bar = &bar;
            g_lane.arena = arena.data();
            try {
                for (std::size_t grp = 0; grp < ngroups; ++grp) {
                    g_lane.offset = 0;
                    lane(uint(grp * tg_size + lid), lid, uint(grp));
                    bar.arrive_and_wait();  // group boundary: arena reuse is safe
                }
            } catch (const std::exception& e) {
                // Kernel-rule violations (e.g. conditional sm::shared decls)
                // throw on every lane symmetrically, so no one is left waiting.
                std::lock_guard lock(err_mtx);
                if (err.empty()) err = e.what();
            }
            g_lane = {};
        });
    }
    for (auto& t : lanes) t.join();
    if (!err.empty()) throw std::runtime_error(err);
}

// --- CPU twin of the acceleration structure --------------------------------
// A plain median-split BVH. Geometrically equivalent to Metal's intersector,
// not bit-exact (documented in the header).
struct AccelRec {
    void* mtl = nullptr;  // MTL::AccelerationStructure*
    struct Node {
        sm::float3 bmin, bmax;
        int left = -1, right = -1;
        unsigned start = 0, count = 0;  // leaf triangle range when count > 0
    };
    std::vector<Node> nodes;
    std::vector<unsigned> order;  // triangle ids, leaf-partitioned
    std::vector<sm::float3> pos;
    std::vector<unsigned> idx;
};

namespace {

void tri_bounds(const AccelRec& a, unsigned t, sm::float3& lo, sm::float3& hi) {
    sm::float3 v0 = a.pos[a.idx[3 * t]], v1 = a.pos[a.idx[3 * t + 1]],
               v2 = a.pos[a.idx[3 * t + 2]];
    lo = sm::min(sm::min(v0, v1), v2);
    hi = sm::max(sm::max(v0, v1), v2);
}

int build_bvh_node(AccelRec& a, unsigned begin, unsigned end) {
    AccelRec::Node n;
    n.bmin = sm::float3{1e30f, 1e30f, 1e30f};
    n.bmax = -n.bmin;
    for (unsigned i = begin; i < end; ++i) {
        sm::float3 lo, hi;
        tri_bounds(a, a.order[i], lo, hi);
        n.bmin = sm::min(n.bmin, lo);
        n.bmax = sm::max(n.bmax, hi);
    }
    int id = int(a.nodes.size());
    a.nodes.push_back(n);
    if (end - begin <= 4) {
        a.nodes[id].start = begin;
        a.nodes[id].count = end - begin;
        return id;
    }
    sm::float3 ext = n.bmax - n.bmin;
    int axis = ext.y > ext.x ? (ext.z > ext.y ? 2 : 1) : (ext.z > ext.x ? 2 : 0);
    unsigned mid = (begin + end) / 2;
    std::nth_element(a.order.begin() + begin, a.order.begin() + mid,
                     a.order.begin() + end, [&](unsigned ta, unsigned tb) {
                         sm::float3 la, ha, lb, hb;
                         tri_bounds(a, ta, la, ha);
                         tri_bounds(a, tb, lb, hb);
                         return (la + ha)[axis] < (lb + hb)[axis];
                     });
    int l = build_bvh_node(a, begin, mid);
    int r = build_bvh_node(a, mid, end);
    a.nodes[id].left = l;
    a.nodes[id].right = r;
    return id;
}

bool ray_box(const sm::ray& r, const sm::float3& inv_d, const sm::float3& bmin,
             const sm::float3& bmax, float t_best) {
    sm::float3 t0 = (bmin - r.origin) * inv_d;
    sm::float3 t1 = (bmax - r.origin) * inv_d;
    sm::float3 lo = sm::min(t0, t1), hi = sm::max(t0, t1);
    float tn = std::max(std::max(lo.x, lo.y), std::max(lo.z, r.min_t));
    float tf = std::min(std::min(hi.x, hi.y), std::min(hi.z, t_best));
    return tn <= tf;
}

// Moller-Trumbore, no culling — matches the intersector's default behavior.
bool ray_tri(const sm::ray& r, const sm::float3& v0, const sm::float3& v1,
             const sm::float3& v2, float t_max, float& t, float& u, float& v) {
    sm::float3 e1 = v1 - v0, e2 = v2 - v0;
    sm::float3 pv = sm::cross(r.direction, e2);
    float det = sm::dot(e1, pv);
    if (det > -1e-12f && det < 1e-12f) return false;
    float inv = 1.0f / det;
    sm::float3 sv = r.origin - v0;
    u = sm::dot(sv, pv) * inv;
    if (u < 0.0f || u > 1.0f) return false;
    sm::float3 qv = sm::cross(sv, e1);
    v = sm::dot(r.direction, qv) * inv;
    if (v < 0.0f || u + v > 1.0f) return false;
    t = sm::dot(e2, qv) * inv;
    return t >= r.min_t && t < t_max;
}

}  // namespace

hit accel_intersect(const AccelRec* rec, const ray& r) {
    hit h{};
    h.valid = 0;
    if (!rec || rec->nodes.empty()) return h;
    float t_best = r.max_t;
    sm::float3 inv_d = 1.0f / r.direction;  // inf on zero components is fine
    int stack[64];
    int sp = 0;
    stack[sp++] = 0;
    while (sp) {
        const AccelRec::Node& n = rec->nodes[stack[--sp]];
        if (!ray_box(r, inv_d, n.bmin, n.bmax, t_best)) continue;
        if (n.count) {
            for (unsigned i = n.start; i < n.start + n.count; ++i) {
                unsigned tri = rec->order[i];
                float t, u, v;
                if (ray_tri(r, rec->pos[rec->idx[3 * tri]],
                            rec->pos[rec->idx[3 * tri + 1]],
                            rec->pos[rec->idx[3 * tri + 2]], t_best, t, u, v)) {
                    t_best = t;
                    h.valid = 1;
                    h.distance = t;
                    h.bary = float2{u, v};
                    h.primitive = tri;
                }
            }
        } else {
            if (sp + 2 <= 64) {
                stack[sp++] = n.left;
                stack[sp++] = n.right;
            }
        }
    }
    return h;
}

void tex_sync_from_gpu(TexRec* rec) {
    static_cast<sm::device*>(rec->owner)->wait();
    auto* t = static_cast<MTL::Texture*>(rec->mtl);
    t->getBytes(rec->host, std::size_t(rec->width) * sizeof(sm::float4),
                MTL::Region(0, 0, rec->width, rec->height), 0);
    rec->gpu_dirty = false;
}

}  // namespace sm::detail

namespace sm {

// A hot-reloaded replacement for a baked kernel: same closure ABI (validated
// against the manifest fingerprint), new GPU program text and access flags.
struct ShadowKernel {
    std::string entry;
    std::vector<detail::CaptureDesc> caps;
    unsigned const_size = 0, const_slot = 0, tg_size = 0;
    MTL::Library* lib = nullptr;  // retained per entry
};

struct ShadowPipeline {
    ShadowKernel vs, fs;  // libs unused on the stages; the pipeline holds one
    MTL::Library* lib = nullptr;
};

// A uniform view over baked StageDescs and hot-reloaded shadows so the
// binding walk below has a single shape to consume.
struct StageView {
    const char* entry;
    const detail::CaptureDesc* caps;
    unsigned ncaps, const_size, const_slot;
};

StageView view_of(const detail::StageDesc& s) {
    return {s.entry, s.caps, s.ncaps, s.const_size, s.const_slot};
}

StageView view_of(const ShadowKernel& s) {
    return {s.entry.c_str(), s.caps.data(), unsigned(s.caps.size()), s.const_size,
            s.const_slot};
}

struct device::Impl {
    MTL::Device* dev = nullptr;
    MTL::CommandQueue* queue = nullptr;
    MTL::Library* lib = nullptr;
    MTL::CommandBuffer* last = nullptr;  // retained; queue is serial, so waiting on the last suffices
    std::unordered_map<const detail::KernelDesc*, MTL::ComputePipelineState*> psos;
    std::vector<std::unique_ptr<detail::BufRec>> bufs;
    std::vector<std::unique_ptr<detail::TexRec>> texs;
    std::vector<std::unique_ptr<detail::AccelRec>> accels;
    std::vector<std::unique_ptr<float4[]>> tex_mirrors;
    std::unordered_map<unsigned, MTL::SamplerState*> samplers;  // key: filter | addr<<8

    std::map<std::pair<const detail::PipelineDesc*, unsigned>, MTL::RenderPipelineState*>
        rpsos;  // keyed by (descriptor, blend mode)
    MTL::ComputePipelineState* present_pso = nullptr;
    std::unordered_map<std::uint64_t, MTL::Texture*> depth_texs;  // key: w<<32|h
    MTL::DepthStencilState* depth_state = nullptr;
    MTL::DepthStencilState* depth_state_nowrite = nullptr;  // for blended draws
    MTL::Texture* depth_for(uint w, uint h);

    // GPU-time accumulator (ns). shared_ptr: completion handlers may still
    // run while the device is being destroyed, so they keep the counter alive.
    std::shared_ptr<std::atomic<std::uint64_t>> gpu_ns =
        std::make_shared<std::atomic<std::uint64_t>>(0);

    std::unordered_map<const detail::KernelDesc*, ShadowKernel> shadow;
    std::unordered_map<const detail::PipelineDesc*, ShadowPipeline> shadow_pipes;
    bool reload_init = false;
    std::filesystem::file_time_type source_seen{}, manifest_seen{}, metal_seen{};
    // headers feeding the GPU code (manifest 'watch' lines) — polled too
    std::vector<std::pair<std::string, std::filesystem::file_time_type>> watch;
};

namespace {
std::string default_metallib_path() {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string exe(size, '\0');
    if (_NSGetExecutablePath(exe.data(), &size) != 0)
        throw std::runtime_error("sisome: cannot determine executable path");
    exe.resize(std::strlen(exe.c_str()));
    std::filesystem::path p = std::filesystem::weakly_canonical(exe);
    p.replace_extension(".metallib");
    return p.string();
}
}  // namespace

device::device(const char* metallib_path) : impl_(new Impl) {
    Pool pool;
    impl_->dev = MTL::CreateSystemDefaultDevice();
    if (!impl_->dev) throw std::runtime_error("sisome: no Metal device available");
    impl_->queue = impl_->dev->newCommandQueue();

    std::string path = metallib_path ? metallib_path : default_metallib_path();
    NS::Error* err = nullptr;
    impl_->lib = impl_->dev->newLibrary(NS::String::string(path.c_str(), NS::UTF8StringEncoding), &err);
    if (!impl_->lib)
        throw std::runtime_error("sisome: failed to load metallib '" + path + "': " + error_text(err));
}

device::~device() {
    if (!impl_) return;
    if (impl_->last) {
        impl_->last->waitUntilCompleted();
        impl_->last->release();
    }
    for (auto& [_, pso] : impl_->psos) pso->release();
    for (auto& [_, pso] : impl_->rpsos) pso->release();
    if (impl_->present_pso) impl_->present_pso->release();
    for (auto& [_, t] : impl_->depth_texs) t->release();
    if (impl_->depth_state) impl_->depth_state->release();
    if (impl_->depth_state_nowrite) impl_->depth_state_nowrite->release();
    for (auto& [_, s] : impl_->samplers) s->release();
    for (auto& [_, sk] : impl_->shadow) sk.lib->release();
    for (auto& [_, sp] : impl_->shadow_pipes) sp.lib->release();
    for (auto& rec : impl_->bufs)
        if (rec->mtl) static_cast<MTL::Buffer*>(rec->mtl)->release();
    for (auto& rec : impl_->texs)
        if (rec->mtl) static_cast<MTL::Texture*>(rec->mtl)->release();
    for (auto& rec : impl_->accels)
        if (rec->mtl) static_cast<MTL::AccelerationStructure*>(rec->mtl)->release();
    if (impl_->lib) impl_->lib->release();
    if (impl_->queue) impl_->queue->release();
    if (impl_->dev) impl_->dev->release();
    delete impl_;
}

texture2d device::alloc_texture(uint width, uint height) {
    Pool pool;
    MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(
        MTL::PixelFormatRGBA32Float, width, height, false);
    td->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite);
    td->setStorageMode(MTL::StorageModeShared);
    MTL::Texture* t = impl_->dev->newTexture(td);
    if (!t)
        throw std::runtime_error("sisome: texture allocation " + std::to_string(width) + "x" +
                                 std::to_string(height) + " failed");
    impl_->tex_mirrors.emplace_back(new float4[std::size_t(width) * height]());
    auto rec = std::make_unique<detail::TexRec>();
    rec->host = impl_->tex_mirrors.back().get();
    rec->width = width;
    rec->height = height;
    rec->mtl = t;
    rec->owner = this;
    impl_->texs.push_back(std::move(rec));
    return texture2d{impl_->texs.back().get()};
}

texture2d device::upload_texture(const std::vector<float4>& texels, uint width, uint height) {
    if (texels.size() != std::size_t(width) * height)
        throw std::runtime_error("sisome: upload_texture got " + std::to_string(texels.size()) +
                                 " texels for a " + std::to_string(width) + "x" +
                                 std::to_string(height) + " texture");
    texture2d t = alloc_texture(width, height);
    std::memcpy(t.rec_->host, texels.data(), texels.size() * sizeof(float4));
    t.rec_->host_dirty = true;  // uploaded to the GPU lazily at first use
    return t;
}

accel device::build_accel(buffer<float3> vertices, buffer<uint> indices) {
    Pool pool;
    if (!impl_->dev->supportsRaytracing())
        throw std::runtime_error("sisome: this GPU does not support ray tracing");
    if (indices.size() % 3 != 0)
        throw std::runtime_error("sisome: build_accel needs triangle indices (3 per tri)");

    auto rec = std::make_unique<detail::AccelRec>();
    const auto* vp = static_cast<const float3*>(vertices.rec_->contents);
    const auto* ip = static_cast<const uint*>(indices.rec_->contents);
    rec->pos.assign(vp, vp + vertices.size());
    rec->idx.assign(ip, ip + indices.size());
    rec->order.resize(rec->idx.size() / 3);
    for (unsigned i = 0; i < rec->order.size(); ++i) rec->order[i] = i;
    if (!rec->order.empty()) detail::build_bvh_node(*rec, 0, unsigned(rec->order.size()));

    auto* g = MTL::AccelerationStructureTriangleGeometryDescriptor::alloc()->init();
    g->setVertexBuffer(static_cast<MTL::Buffer*>(vertices.rec_->mtl));
    g->setVertexStride(sizeof(float3));
    g->setVertexFormat(MTL::AttributeFormatFloat3);
    g->setIndexBuffer(static_cast<MTL::Buffer*>(indices.rec_->mtl));
    g->setIndexType(MTL::IndexTypeUInt32);
    g->setTriangleCount(indices.size() / 3);
    auto* d = MTL::PrimitiveAccelerationStructureDescriptor::alloc()->init();
    const NS::Object* geoms[] = {g};
    d->setGeometryDescriptors(NS::Array::array(geoms, 1));

    MTL::AccelerationStructureSizes sizes = impl_->dev->accelerationStructureSizes(d);
    MTL::AccelerationStructure* as =
        impl_->dev->newAccelerationStructure(sizes.accelerationStructureSize);
    MTL::Buffer* scratch = impl_->dev->newBuffer(sizes.buildScratchBufferSize,
                                                 MTL::ResourceStorageModePrivate);
    if (!as || !scratch)
        throw std::runtime_error("sisome: acceleration structure allocation failed");
    MTL::CommandBuffer* cb = impl_->queue->commandBuffer();
    MTL::AccelerationStructureCommandEncoder* enc = cb->accelerationStructureCommandEncoder();
    enc->buildAccelerationStructure(as, d, scratch, 0);
    enc->endEncoding();
    cb->commit();
    cb->waitUntilCompleted();
    scratch->release();
    d->release();
    g->release();

    rec->mtl = as;
    impl_->accels.push_back(std::move(rec));
    return accel{impl_->accels.back().get()};
}

void device::free_buf(detail::BufRec* rec) {
    if (!rec || !rec->mtl) return;
    wait();  // in-flight work may still reference it
    static_cast<MTL::Buffer*>(rec->mtl)->release();
    rec->mtl = nullptr;
    rec->contents = nullptr;
    rec->count = rec->bytes = 0;
}

void device::free(texture2d t) {
    detail::TexRec* rec = t.rec_;
    if (!rec || !rec->mtl) return;
    wait();
    static_cast<MTL::Texture*>(rec->mtl)->release();
    rec->mtl = nullptr;
    rec->host = nullptr;  // the small CPU mirror stays owned until device teardown
    rec->width = rec->height = 0;
    rec->gpu_dirty = rec->host_dirty = false;
}

std::vector<float4> device::read_texture(texture2d t) {
    if (t.rec_->gpu_dirty) detail::tex_sync_from_gpu(t.rec_);
    return {t.rec_->host, t.rec_->host + std::size_t(t.rec_->width) * t.rec_->height};
}

detail::BufRec* device::alloc_bytes(std::size_t count, std::size_t elem_size) {
    Pool pool;
    std::size_t bytes = std::max<std::size_t>(count * elem_size, 1);
    MTL::Buffer* b = impl_->dev->newBuffer(bytes, MTL::ResourceStorageModeShared);
    if (!b) throw std::runtime_error("sisome: buffer allocation of " + std::to_string(bytes) + " bytes failed");
    auto rec = std::make_unique<detail::BufRec>();
    rec->contents = b->contents();
    rec->count = count;
    rec->bytes = bytes;
    rec->mtl = b;
    impl_->bufs.push_back(std::move(rec));
    return impl_->bufs.back().get();
}

namespace {
std::filesystem::file_time_type mtime_of(const char* path) {
    std::error_code ec;
    auto t = std::filesystem::last_write_time(path, ec);
    return ec ? std::filesystem::file_time_type{} : t;
}

std::vector<std::pair<std::string, std::filesystem::file_time_type>>
load_watch_list(const char* manifest) {
    std::vector<std::pair<std::string, std::filesystem::file_time_type>> out;
    std::ifstream mf(manifest);
    std::string line;
    while (std::getline(mf, line))
        if (line.rfind("watch ", 0) == 0) {
            std::string path = line.substr(6);
            out.emplace_back(path, mtime_of(path.c_str()));
        }
    return out;
}
}  // namespace

bool device::poll_reload() {
    const detail::ReloadInfo* ri = detail::reload_info();
    if (!ri) return false;

    if (!impl_->reload_init) {
        impl_->reload_init = true;
        impl_->source_seen = mtime_of(ri->source);
        impl_->manifest_seen = mtime_of(ri->manifest);
        impl_->metal_seen = mtime_of(ri->metal);
        impl_->watch = load_watch_list(ri->manifest);
    }

    // Source (or a contributing header) edited? Re-run the scanner (it
    // rewrites metal/manifest only when their content actually changes).
    bool edited = false;
    if (auto smt = mtime_of(ri->source); smt != impl_->source_seen) {
        impl_->source_seen = smt;
        edited = true;
    }
    for (auto& [path, seen] : impl_->watch)
        if (auto wmt = mtime_of(path.c_str()); wmt != seen) {
            seen = wmt;
            edited = true;
        }
    if (edited) {
        std::string cmd = std::string(ri->rescan) + " 2>&1";
        std::string out;
        FILE* p = popen(cmd.c_str(), "r");
        char buf[512];
        if (p)
            while (std::fgets(buf, sizeof buf, p)) out += buf;
        int rc = p ? pclose(p) : -1;
        if (rc != 0) {
            std::fprintf(stderr, "sisome: rescan failed — keeping current shaders\n%s",
                         out.c_str());
            return false;
        }
    }

    auto mmt = mtime_of(ri->manifest), gmt = mtime_of(ri->metal);
    if (mmt == impl_->manifest_seen && gmt == impl_->metal_seen) return false;
    impl_->manifest_seen = mmt;
    impl_->metal_seen = gmt;
    impl_->watch = load_watch_list(ri->manifest);  // the set may have changed
    return apply_reload(ri);
}

bool device::apply_reload(const detail::ReloadInfo* ri) {
    Pool pool;

    // Parse the manifest: per-kernel binding tables of the fresh scan.
    struct MCap { unsigned kind, closure_off, slot, const_off, size, access; };
    struct MKernel {
        std::string entry;
        unsigned closure_size = 0, const_size = 0, const_slot = 0, tg_size = 0;
        std::vector<MCap> caps;
    };
    std::ifstream mf(ri->manifest);
    std::string line;
    if (!std::getline(mf, line) || line != "sisome-reload-v1") {
        std::fprintf(stderr, "sisome: unreadable reload manifest '%s'\n", ri->manifest);
        return false;
    }
    struct MPipe {
        MKernel stages[2];
        int nstages = 0;
    };
    std::deque<MKernel> fresh;      // deque: stable pointers while appending
    std::deque<MPipe> fresh_pipes;
    MKernel* cur = nullptr;
    while (std::getline(mf, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "kernel") {
            fresh.emplace_back();
            cur = &fresh.back();
            unsigned ncaps;
            ls >> cur->entry >> cur->closure_size >> cur->const_size >> cur->const_slot >>
                ncaps >> cur->tg_size;
        } else if (tag == "pipeline") {
            fresh_pipes.emplace_back();
            cur = nullptr;
        } else if (tag == "stage" && !fresh_pipes.empty() && fresh_pipes.back().nstages < 2) {
            MPipe& p = fresh_pipes.back();
            cur = &p.stages[p.nstages++];
            unsigned ncaps;
            ls >> cur->entry >> cur->closure_size >> cur->const_size >> cur->const_slot >> ncaps;
        } else if (tag == "cap" && cur) {
            MCap c;
            ls >> c.kind >> c.closure_off >> c.slot >> c.const_off >> c.size >> c.access;
            cur->caps.push_back(c);
        }
    }

    std::ifstream msl_file(ri->metal);
    std::string msl((std::istreambuf_iterator<char>(msl_file)),
                    std::istreambuf_iterator<char>());
    if (msl.empty()) {
        std::fprintf(stderr, "sisome: cannot read '%s'\n", ri->metal);
        return false;
    }

    const auto& baked = detail::registry();
    const auto& baked_pipes = detail::pipeline_registry();
    if (fresh.size() != baked.size() || fresh_pipes.size() != baked_pipes.size()) {
        std::fprintf(stderr,
                     "sisome: kernel/pipeline count changed — rebuild required "
                     "to hot reload\n");
        return false;
    }

    wait();  // old pipelines may be in flight; also required before releasing them

    MTL::CompileOptions* opt = MTL::CompileOptions::alloc()->init();
    opt->setFastMathEnabled(false);
    NS::Error* err = nullptr;
    MTL::Library* lib =
        impl_->dev->newLibrary(NS::String::string(msl.c_str(), NS::UTF8StringEncoding), opt, &err);
    opt->release();
    if (!lib) {
        std::fprintf(stderr, "sisome: shader compile failed — keeping current shaders\n%s\n",
                     error_text(err).c_str());
        return false;
    }

    auto fits = [](const MKernel& m, unsigned closure_size, const detail::CaptureDesc* caps,
                   unsigned ncaps) {
        bool ok = m.closure_size == closure_size && m.caps.size() == ncaps;
        for (unsigned c = 0; ok && c < ncaps; ++c)
            ok = m.caps[c].kind == unsigned(caps[c].kind) &&
                 m.caps[c].closure_off == caps[c].closure_off &&
                 m.caps[c].slot == caps[c].slot &&
                 m.caps[c].const_off == caps[c].const_off &&
                 m.caps[c].size == caps[c].size;
        return ok;
    };
    auto to_shadow = [](const MKernel& m, const detail::CaptureDesc* baked_caps) {
        ShadowKernel sk;
        sk.entry = m.entry;
        sk.const_size = m.const_size;
        sk.const_slot = m.const_slot;
        sk.tg_size = m.tg_size;
        for (std::size_t c = 0; c < m.caps.size(); ++c)
            sk.caps.push_back({detail::CaptureKind(m.caps[c].kind), m.caps[c].closure_off,
                               m.caps[c].slot, m.caps[c].const_off, m.caps[c].size,
                               m.caps[c].access, baked_caps[c].name});
        return sk;
    };

    int swapped = 0;
    for (std::size_t i = 0; i < baked.size(); ++i) {
        const detail::KernelDesc* d = baked[i];
        const MKernel& m = fresh[i];
        if (auto it = impl_->psos.find(d); it != impl_->psos.end()) {
            it->second->release();
            impl_->psos.erase(it);
        }
        if (auto it = impl_->shadow.find(d); it != impl_->shadow.end()) {
            it->second.lib->release();
            impl_->shadow.erase(it);
        }
        if (!fits(m, d->closure_size, d->caps, d->ncaps)) {
            std::fprintf(stderr,
                         "sisome: kernel '%s': captures changed — rebuild to pick this "
                         "up (running the last built version)\n", d->entry);
            continue;
        }
        ShadowKernel sk = to_shadow(m, d->caps);
        lib->retain();
        sk.lib = lib;
        impl_->shadow.emplace(d, std::move(sk));
        ++swapped;
    }
    for (std::size_t i = 0; i < baked_pipes.size(); ++i) {
        const detail::PipelineDesc* d = baked_pipes[i];
        const MPipe& m = fresh_pipes[i];
        for (auto it = impl_->rpsos.begin(); it != impl_->rpsos.end();) {
            if (it->first.first == d) {
                it->second->release();
                it = impl_->rpsos.erase(it);
            } else {
                ++it;
            }
        }
        if (auto it = impl_->shadow_pipes.find(d); it != impl_->shadow_pipes.end()) {
            it->second.lib->release();
            impl_->shadow_pipes.erase(it);
        }
        if (m.nstages != 2 ||
            !fits(m.stages[0], d->vs.closure_size, d->vs.caps, d->vs.ncaps) ||
            !fits(m.stages[1], d->fs.closure_size, d->fs.caps, d->fs.ncaps)) {
            std::fprintf(stderr,
                         "sisome: pipeline '%s': captures changed — rebuild to pick "
                         "this up (running the last built version)\n", d->vs.entry);
            continue;
        }
        ShadowPipeline sp;
        sp.vs = to_shadow(m.stages[0], d->vs.caps);
        sp.fs = to_shadow(m.stages[1], d->fs.caps);
        lib->retain();
        sp.lib = lib;
        impl_->shadow_pipes.emplace(d, std::move(sp));
        ++swapped;
    }
    lib->release();  // shadow entries hold their own references
    if (swapped)
        std::fprintf(stderr, "sisome: hot-reloaded %d kernel(s)/pipeline(s)\n", swapped);
    return swapped > 0;
}

void* device::sampler_state_raw(unsigned filt, unsigned addr) {
    unsigned key = filt | (addr << 8);
    if (auto it = impl_->samplers.find(key); it != impl_->samplers.end()) return it->second;
    Pool pool;
    MTL::SamplerDescriptor* sd = MTL::SamplerDescriptor::alloc()->init();
    auto f = filt ? MTL::SamplerMinMagFilterLinear : MTL::SamplerMinMagFilterNearest;
    auto a = addr ? MTL::SamplerAddressModeRepeat : MTL::SamplerAddressModeClampToEdge;
    sd->setMinFilter(f);
    sd->setMagFilter(f);
    sd->setSAddressMode(a);
    sd->setTAddressMode(a);
    MTL::SamplerState* s = impl_->dev->newSamplerState(sd);
    sd->release();
    if (!s) throw std::runtime_error("sisome: sampler state creation failed");
    impl_->samplers.emplace(key, s);
    return s;
}

namespace {
void track_gpu_time(const std::shared_ptr<std::atomic<std::uint64_t>>& ns,
                    MTL::CommandBuffer* cb) {
    cb->addCompletedHandler([ns](MTL::CommandBuffer* done) {
        double s = done->GPUEndTime() - done->GPUStartTime();
        if (s > 0.0) ns->fetch_add(std::uint64_t(s * 1e9), std::memory_order_relaxed);
    });
}
}  // namespace

double device::gpu_time_ms() const {
    return double(impl_->gpu_ns->load(std::memory_order_relaxed)) / 1e6;
}

void device::dispatch_raw(const detail::KernelDesc* d, const void* closure, std::size_t n) {
    if (n == 0) return;
    Pool pool;

    // A hot-reloaded shadow (same closure ABI, new program text) overrides
    // the baked descriptor and library.
    const char* entry = d->entry;
    const detail::CaptureDesc* caps = d->caps;
    unsigned ncaps = d->ncaps, const_size = d->const_size, const_slot = d->const_slot;
    unsigned tg_size = d->tg_size;
    MTL::Library* lib = impl_->lib;
    if (auto sh = impl_->shadow.find(d); sh != impl_->shadow.end()) {
        entry = sh->second.entry.c_str();
        caps = sh->second.caps.data();
        ncaps = unsigned(sh->second.caps.size());
        const_size = sh->second.const_size;
        const_slot = sh->second.const_slot;
        tg_size = sh->second.tg_size;
        lib = sh->second.lib;
    }

    MTL::ComputePipelineState* pso;
    if (auto it = impl_->psos.find(d); it != impl_->psos.end()) {
        pso = it->second;
    } else {
        MTL::Function* fn = lib->newFunction(NS::String::string(entry, NS::UTF8StringEncoding));
        if (!fn)
            throw std::runtime_error(std::string("sisome: entry point '") + entry +
                                     "' not found (stale build?)");
        NS::Error* err = nullptr;
        pso = impl_->dev->newComputePipelineState(fn, &err);
        fn->release();
        if (!pso)
            throw std::runtime_error(std::string("sisome: pipeline creation for '") + entry +
                                     "' failed: " + error_text(err));
        impl_->psos.emplace(d, pso);
    }

    MTL::CommandBuffer* cb = impl_->queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(pso);

    // Walk the closure bytes with the scanner's capture table: buffers,
    // textures and samplers get bound at their slots, scalars are packed
    // into one constants blob.
    const auto* base = static_cast<const unsigned char*>(closure);
    std::vector<unsigned char> consts(const_size);
    for (unsigned c = 0; c < ncaps; ++c) {
        const detail::CaptureDesc& cap = caps[c];
        if (cap.kind == detail::CaptureKind::Buffer) {
            detail::BufRec* rec;
            std::memcpy(&rec, base + cap.closure_off, sizeof rec);
            if (!rec->mtl)
                throw std::runtime_error(std::string("sisome: buffer '") + cap.name +
                                         "' used after device.free()");
            enc->setBuffer(static_cast<MTL::Buffer*>(rec->mtl), 0, cap.slot);
        } else if (cap.kind == detail::CaptureKind::Texture) {
            detail::TexRec* rec;
            std::memcpy(&rec, base + cap.closure_off, sizeof rec);
            if (rec->host_dirty) {  // CPU wrote the mirror; push it up first
                wait();             // earlier dispatches may still be reading it
                static_cast<MTL::Texture*>(rec->mtl)->replaceRegion(
                    MTL::Region(0, 0, rec->width, rec->height), 0, rec->host,
                    std::size_t(rec->width) * sizeof(float4));
                rec->host_dirty = false;
            }
            enc->setTexture(static_cast<MTL::Texture*>(rec->mtl), cap.slot);
            if (cap.access & 2u) rec->gpu_dirty = true;
        } else if (cap.kind == detail::CaptureKind::Sampler) {
            unsigned cfg[2];  // {filter, address} — sm::sampler's layout
            std::memcpy(cfg, base + cap.closure_off, sizeof cfg);
            enc->setSamplerState(
                static_cast<MTL::SamplerState*>(sampler_state_raw(cfg[0], cfg[1])), cap.slot);
        } else if (cap.kind == detail::CaptureKind::Accel) {
            detail::AccelRec* rec;
            std::memcpy(&rec, base + cap.closure_off, sizeof rec);
            enc->setAccelerationStructure(
                static_cast<MTL::AccelerationStructure*>(rec->mtl), cap.slot);
        } else {
            std::memcpy(consts.data() + cap.const_off, base + cap.closure_off, cap.size);
        }
    }
    if (const_size) enc->setBytes(consts.data(), const_size, const_slot);

    if (tg_size) {
        if (tg_size > pso->maxTotalThreadsPerThreadgroup())
            throw std::runtime_error(std::string("sisome: threadgroup size of '") + entry +
                                     "' exceeds the device limit of " +
                                     std::to_string(pso->maxTotalThreadsPerThreadgroup()));
        NS::UInteger groups = (n + tg_size - 1) / tg_size;
        enc->dispatchThreadgroups(MTL::Size::Make(groups, 1, 1),
                                  MTL::Size::Make(tg_size, 1, 1));
    } else {
        NS::UInteger tg = std::min<NS::UInteger>(pso->maxTotalThreadsPerThreadgroup(), 256);
        enc->dispatchThreads(MTL::Size::Make(n, 1, 1), MTL::Size::Make(tg, 1, 1));
    }
    enc->endEncoding();

    track_gpu_time(impl_->gpu_ns, cb);
    if (impl_->last) impl_->last->release();
    cb->retain();
    impl_->last = cb;
    cb->commit();
}

MTL::Texture* device::Impl::depth_for(uint w, uint h) {
    std::uint64_t key = (std::uint64_t(w) << 32) | h;
    if (auto it = depth_texs.find(key); it != depth_texs.end()) return it->second;
    MTL::TextureDescriptor* td =
        MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatDepth32Float, w, h, false);
    td->setUsage(MTL::TextureUsageRenderTarget);
    td->setStorageMode(MTL::StorageModePrivate);
    MTL::Texture* t = dev->newTexture(td);
    if (!t) throw std::runtime_error("sisome: depth buffer allocation failed");
    depth_texs.emplace(key, t);
    return t;
}

void device::draw_raw(const detail::PipelineDesc* d, const void* vclosure, const void* fclosure,
                      detail::TexRec* target, std::size_t n, float4 clear,
                      detail::BufRec* indices, blend b, std::size_t instances) {
    if (n == 0 || instances == 0) return;
    Pool pool;

    StageView vs = view_of(d->vs), fs = view_of(d->fs);
    MTL::Library* lib = impl_->lib;
    if (auto sh = impl_->shadow_pipes.find(d); sh != impl_->shadow_pipes.end()) {
        vs = view_of(sh->second.vs);
        fs = view_of(sh->second.fs);
        lib = sh->second.lib;
    }

    MTL::RenderPipelineState* pso;
    auto key = std::make_pair(d, unsigned(b));
    if (auto it = impl_->rpsos.find(key); it != impl_->rpsos.end()) {
        pso = it->second;
    } else {
        MTL::Function* vf = lib->newFunction(NS::String::string(vs.entry, NS::UTF8StringEncoding));
        MTL::Function* ff = lib->newFunction(NS::String::string(fs.entry, NS::UTF8StringEncoding));
        if (!vf || !ff)
            throw std::runtime_error(std::string("sisome: render entry points '") + vs.entry +
                                     "'/'" + fs.entry + "' not found (stale build?)");
        MTL::RenderPipelineDescriptor* rd = MTL::RenderPipelineDescriptor::alloc()->init();
        rd->setVertexFunction(vf);
        rd->setFragmentFunction(ff);
        MTL::RenderPipelineColorAttachmentDescriptor* ca = rd->colorAttachments()->object(0);
        ca->setPixelFormat(MTL::PixelFormatRGBA32Float);
        if (b != blend::none) {
            ca->setBlendingEnabled(true);
            ca->setRgbBlendOperation(MTL::BlendOperationAdd);
            ca->setAlphaBlendOperation(MTL::BlendOperationAdd);
            if (b == blend::additive) {
                ca->setSourceRGBBlendFactor(MTL::BlendFactorOne);
                ca->setDestinationRGBBlendFactor(MTL::BlendFactorOne);
                ca->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
                ca->setDestinationAlphaBlendFactor(MTL::BlendFactorOne);
            } else {  // alpha
                ca->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
                ca->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
                ca->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
                ca->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
            }
        }
        rd->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        NS::Error* err = nullptr;
        pso = impl_->dev->newRenderPipelineState(rd, &err);
        rd->release();
        vf->release();
        ff->release();
        if (!pso)
            throw std::runtime_error(std::string("sisome: render pipeline creation for '") +
                                     vs.entry + "' failed: " + error_text(err));
        impl_->rpsos.emplace(key, pso);
    }

    MTL::RenderPassDescriptor* rp = MTL::RenderPassDescriptor::renderPassDescriptor();
    MTL::RenderPassColorAttachmentDescriptor* att = rp->colorAttachments()->object(0);
    att->setTexture(static_cast<MTL::Texture*>(target->mtl));
    att->setLoadAction(MTL::LoadActionClear);
    att->setClearColor(MTL::ClearColor::Make(clear.x, clear.y, clear.z, clear.w));
    att->setStoreAction(MTL::StoreActionStore);
    MTL::RenderPassDepthAttachmentDescriptor* datt = rp->depthAttachment();
    datt->setTexture(impl_->depth_for(target->width, target->height));
    datt->setLoadAction(MTL::LoadActionClear);
    datt->setClearDepth(1.0);
    datt->setStoreAction(MTL::StoreActionDontCare);

    if (!impl_->depth_state) {
        MTL::DepthStencilDescriptor* dd = MTL::DepthStencilDescriptor::alloc()->init();
        dd->setDepthCompareFunction(MTL::CompareFunctionLessEqual);
        dd->setDepthWriteEnabled(true);
        impl_->depth_state = impl_->dev->newDepthStencilState(dd);
        dd->setDepthWriteEnabled(false);
        impl_->depth_state_nowrite = impl_->dev->newDepthStencilState(dd);
        dd->release();
    }

    MTL::CommandBuffer* cb = impl_->queue->commandBuffer();
    MTL::RenderCommandEncoder* enc = cb->renderCommandEncoder(rp);
    enc->setRenderPipelineState(pso);
    enc->setDepthStencilState(b == blend::none ? impl_->depth_state
                                               : impl_->depth_state_nowrite);

    auto bind = [&](const StageView& s, const void* closure, bool vstage) {
        const auto* base = static_cast<const unsigned char*>(closure);
        std::vector<unsigned char> consts(s.const_size);
        for (unsigned c = 0; c < s.ncaps; ++c) {
            const detail::CaptureDesc& cap = s.caps[c];
            if (cap.kind == detail::CaptureKind::Buffer) {
                detail::BufRec* rec;
                std::memcpy(&rec, base + cap.closure_off, sizeof rec);
                if (!rec->mtl)
                    throw std::runtime_error(std::string("sisome: buffer '") + cap.name +
                                             "' used after device.free()");
                auto* buf = static_cast<MTL::Buffer*>(rec->mtl);
                vstage ? enc->setVertexBuffer(buf, 0, cap.slot)
                       : enc->setFragmentBuffer(buf, 0, cap.slot);
            } else if (cap.kind == detail::CaptureKind::Texture) {
                detail::TexRec* rec;
                std::memcpy(&rec, base + cap.closure_off, sizeof rec);
                if (rec->host_dirty) {
                    wait();
                    static_cast<MTL::Texture*>(rec->mtl)->replaceRegion(
                        MTL::Region(0, 0, rec->width, rec->height), 0, rec->host,
                        std::size_t(rec->width) * sizeof(float4));
                    rec->host_dirty = false;
                }
                auto* t = static_cast<MTL::Texture*>(rec->mtl);
                vstage ? enc->setVertexTexture(t, cap.slot)
                       : enc->setFragmentTexture(t, cap.slot);
                // render stages never write textures (scanner-enforced)
            } else if (cap.kind == detail::CaptureKind::Sampler) {
                unsigned cfg[2];
                std::memcpy(cfg, base + cap.closure_off, sizeof cfg);
                auto* ss = static_cast<MTL::SamplerState*>(sampler_state_raw(cfg[0], cfg[1]));
                vstage ? enc->setVertexSamplerState(ss, cap.slot)
                       : enc->setFragmentSamplerState(ss, cap.slot);
            } else {
                std::memcpy(consts.data() + cap.const_off, base + cap.closure_off, cap.size);
            }
        }
        if (s.const_size) {
            vstage ? enc->setVertexBytes(consts.data(), s.const_size, s.const_slot)
                   : enc->setFragmentBytes(consts.data(), s.const_size, s.const_slot);
        }
    };
    bind(vs, vclosure, true);
    bind(fs, fclosure, false);

    if (indices) {
        enc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(n),
                                   MTL::IndexTypeUInt32,
                                   static_cast<MTL::Buffer*>(indices->mtl), 0,
                                   NS::UInteger(instances));
    } else {
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(n),
                            NS::UInteger(instances));
    }
    enc->endEncoding();

    target->gpu_dirty = true;
    target->host_dirty = false;  // the pass clears and overwrites the target

    track_gpu_time(impl_->gpu_ns, cb);
    if (impl_->last) impl_->last->release();
    cb->retain();
    impl_->last = cb;
    cb->commit();
}

void* device::metal_device_raw() {
    return impl_->dev;
}

// Presentation: nearest-neighbor scale from the RGBA32Float source onto the
// drawable (usually BGRA8) — hardware converts on write.
static const char* kPresentMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void sm_present(texture2d<float, access::read> src [[texture(0)]],
                       texture2d<float, access::write> dst [[texture(1)]],
                       uint2 g [[thread_position_in_grid]]) {
    if (g.x >= dst.get_width() || g.y >= dst.get_height()) return;
    float2 uv = (float2(g) + 0.5f) / float2(dst.get_width(), dst.get_height());
    uint2 s = uint2(uv * float2(src.get_width(), src.get_height()));
    s = min(s, uint2(src.get_width() - 1, src.get_height() - 1));
    dst.write(src.read(s), g);
}
)MSL";

void device::present_raw(detail::TexRec* src, void* drawable_texture, void* drawable) {
    Pool pool;
    if (!impl_->present_pso) {
        NS::Error* err = nullptr;
        MTL::CompileOptions* opt = MTL::CompileOptions::alloc()->init();
        MTL::Library* lib = impl_->dev->newLibrary(
            NS::String::string(kPresentMSL, NS::UTF8StringEncoding), opt, &err);
        opt->release();
        if (!lib) throw std::runtime_error("sisome: present shader failed: " + error_text(err));
        MTL::Function* fn =
            lib->newFunction(NS::String::string("sm_present", NS::UTF8StringEncoding));
        impl_->present_pso = impl_->dev->newComputePipelineState(fn, &err);
        fn->release();
        lib->release();
        if (!impl_->present_pso)
            throw std::runtime_error("sisome: present pipeline failed: " + error_text(err));
    }

    if (src->host_dirty) {
        wait();
        static_cast<MTL::Texture*>(src->mtl)->replaceRegion(
            MTL::Region(0, 0, src->width, src->height), 0, src->host,
            std::size_t(src->width) * sizeof(float4));
        src->host_dirty = false;
    }

    auto* dst = static_cast<MTL::Texture*>(drawable_texture);
    MTL::CommandBuffer* cb = impl_->queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(impl_->present_pso);
    enc->setTexture(static_cast<MTL::Texture*>(src->mtl), 0);
    enc->setTexture(dst, 1);
    enc->dispatchThreads(MTL::Size::Make(dst->width(), dst->height(), 1),
                         MTL::Size::Make(16, 16, 1));
    enc->endEncoding();
    cb->presentDrawable(static_cast<MTL::Drawable*>(drawable));

    track_gpu_time(impl_->gpu_ns, cb);
    if (impl_->last) impl_->last->release();
    cb->retain();
    impl_->last = cb;
    cb->commit();
}

void device::wait() {
    if (!impl_->last) return;
    MTL::CommandBuffer* cb = impl_->last;
    impl_->last = nullptr;
    cb->waitUntilCompleted();
    bool failed = cb->status() == MTL::CommandBufferStatusError;
    std::string msg;
    if (failed) msg = "sisome: GPU execution failed: " + error_text(cb->error());
    cb->release();
    if (failed) throw std::runtime_error(msg);
}

}  // namespace sm
