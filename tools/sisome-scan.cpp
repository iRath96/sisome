// sisome-scan (libTooling) — build-time half of single-source Metal.
//
// The C++ production implementation of tools/sisome_scan.py (which remains
// the reference/fallback). Same CLI, same outputs (gen header, MSL, reload
// manifest). What libTooling buys over the JSON-AST prototype:
//
//   * closure and struct layouts come from ASTContext::getASTRecordLayout()
//     — the compiler's own truth, not natural-alignment arithmetic. Structs
//     whose layout cannot be mirrored in MSL (alignas, #pragma pack) are
//     detected and rejected instead of silently assumed away;
//   * no multi-megabyte JSON round-trip per scan, which is what dominated
//     hot-reload latency.
//
// Usage:
//   sisome-scan --source main.cpp --out-header gen.h --out-metal shaders.metal
//               [--out-reload shaders.reload] -- -std=c++20 -Iinclude ...

#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecordLayout.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Tooling/CompilationDatabase.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace clang;

// ---------------------------------------------------------------------------
// Options / globals
// ---------------------------------------------------------------------------

namespace {

struct Options {
    std::string source, outHeader, outMetal, outReload, outDepfile;
    std::vector<std::string> clangArgs;
    std::string rescanCmd;  // this invocation, shell-quoted, for hot reload
};

Options g_opts;
bool g_failed = false;
std::set<std::string> g_contrib;  // user files (beyond main) feeding GPU code

struct ScanError {
    std::string msg;
    unsigned line = 0;  // 0 = no location
    std::string file;   // basename of the location's file
};

[[noreturn]] void fail(ASTContext& ctx, SourceLocation loc, const std::string& msg) {
    unsigned line = 0;
    std::string file;
    if (loc.isValid()) {
        SourceManager& sm = ctx.getSourceManager();
        line = sm.getExpansionLineNumber(loc);
        file = llvm::sys::path::filename(sm.getFilename(sm.getExpansionLoc(loc))).str();
    }
    throw ScanError{msg, line, file};
}

// User code (eligible for transpilation) vs system/toolchain headers.
// sisome.hpp is excluded: its functions are host-only unless whitelisted.
bool isUserFile(ASTContext& ctx, SourceLocation loc) {
    SourceManager& sm = ctx.getSourceManager();
    SourceLocation e = sm.getExpansionLoc(loc);
    if (sm.isInSystemHeader(e)) return false;
    llvm::StringRef name = sm.getFilename(e);
    if (name.empty()) return false;
    if (llvm::sys::path::filename(name) == "sisome.hpp") return false;
    return true;
}

void trackContrib(ASTContext& ctx, SourceLocation loc) {
    SourceManager& sm = ctx.getSourceManager();
    llvm::StringRef name = sm.getFilename(sm.getExpansionLoc(loc));
    if (!name.empty() && !sm.isInMainFile(sm.getExpansionLoc(loc))) {
        llvm::SmallString<256> abs(name);
        llvm::sys::fs::make_absolute(abs);
        g_contrib.insert(std::string(abs));
    }
}

unsigned alignUp(unsigned x, unsigned a) { return (x + a - 1) / a * a; }

std::string baseName(const std::string& path) {
    return llvm::sys::path::filename(path).str();
}

// ---------------------------------------------------------------------------
// Type system
// ---------------------------------------------------------------------------

struct TypeInfo {
    std::string msl;
    unsigned size, align;
};

const std::map<std::string, TypeInfo> TYPES = {
    {"float", {"float", 4, 4}},   {"int", {"int", 4, 4}},
    {"uint", {"uint", 4, 4}},     {"bool", {"bool", 1, 1}},
    {"float2", {"float2", 8, 8}}, {"float3", {"float3", 16, 16}},
    {"float4", {"float4", 16, 16}},
    {"int2", {"int2", 8, 8}},     {"int3", {"int3", 16, 16}},
    {"int4", {"int4", 16, 16}},
    {"uint2", {"uint2", 8, 8}},   {"uint3", {"uint3", 16, 16}},
    {"uint4", {"uint4", 16, 16}},
    {"float2x2", {"float2x2", 16, 8}},
    {"float3x3", {"float3x3", 48, 16}},
    {"float4x4", {"float4x4", 64, 16}},
    // ray tracing PODs, mirrored as sm_ray/sm_hit in the RT preamble
    {"ray", {"sm_ray", 48, 16}},
    {"hit", {"sm_hit", 24, 8}},
};

bool isVectorName(const std::string& t) {
    return TYPES.count(t) && isdigit(t.back()) && t.find('x') == std::string::npos;
}
bool isMatrixName(const std::string& t) {
    return TYPES.count(t) && t.find('x') != std::string::npos;
}

struct RecordInfo {
    unsigned size = 0, align = 1;
    std::vector<std::pair<std::string, std::string>> fields;  // (msl, name)
    bool varyings = false;
    const CXXRecordDecl* decl = nullptr;
};

struct Capture {
    std::string name;
    const ValueDecl* decl = nullptr;
    enum Kind { Buffer, Scalar, Texture, Sampler, Accel } kind = Scalar;
    std::string msl;  // scalar type / buffer element
    unsigned size = 0, align = 0, closureOff = 0, slot = 0, constOff = 0, access = 0;
    bool sampled = false, read = false, written = false;
};

struct Stage {
    std::string stageKind;  // "kernel" | "vertex" | "fragment"
    std::string entry, varyings;
    unsigned lineBegin = 0, lineEnd = 0;
    unsigned closureSize = 0, constSize = 0, constSlot = 0, tgSize = 0;
    std::vector<Capture> caps;
    const ParmVarDecl* param = nullptr;
    std::string paramName;
    const ParmVarDecl* param2 = nullptr;  // vertex stages: [[instance_id]]
    std::string param2Name;
    const Stmt* body = nullptr;
};

struct PipelineInfo {
    unsigned lineBegin = 0, lineEnd = 0;
    Stage vs, fs;
};

class Scan;  // fwd

class Types {
public:
    ASTContext& ctx;
    std::map<std::string, RecordInfo> records;
    std::vector<std::string> order;
    bool geomUsed = false;  // emit the deterministic geometry preamble?
    bool rtUsed = false;    // emit the ray tracing bridge + include?

    explicit Types(ASTContext& c) : ctx(c) {}

    // Canonical short spelling, mirroring the Python scanner's canon().
    std::string canon(QualType qt) const {
        QualType c = qt.getCanonicalType().getUnqualifiedType();
        if (c->isReferenceType())
            return canon(c.getNonReferenceType()) + "&";
        if (c->isPointerType())
            return canon(c->getPointeeType()) + "*";
        if (const auto* v = c->getAs<ExtVectorType>()) {
            std::string base = canon(v->getElementType());
            return base + std::to_string(v->getNumElements());
        }
        if (const auto* bt = c->getAs<BuiltinType>()) {
            switch (bt->getKind()) {
                case BuiltinType::Float: return "float";
                case BuiltinType::Double: return "double";
                case BuiltinType::Int: return "int";
                case BuiltinType::UInt: return "uint";
                case BuiltinType::Bool: return "bool";
                default: break;
            }
            return c.getAsString();
        }
        if (const auto* rd = c->getAsCXXRecordDecl())
            return rd->getNameAsString();
        return c.getAsString();
    }

    TypeInfo info(QualType qt, SourceLocation loc) {
        std::string t = canon(qt);
        std::string pretty = qt.getAsString();
        if (!t.empty() && (t.back() == '&' || t.back() == '*'))
            fail(ctx, loc, "pointers/references ('" + pretty + "') are not supported "
                           "in GPU kernels");
        if (t == "double")
            fail(ctx, loc, "Metal has no 'double' — use float");
        if (auto it = TYPES.find(t); it != TYPES.end()) return it->second;
        if (t == "buffer" || t == "texture2d" || t == "sampler")
            fail(ctx, loc, "buffers, textures and samplers can only be directly "
                           "captured variables of a kernel (not struct fields or "
                           "helper-function parameters)");
        if (t == "atomic")
            fail(ctx, loc, "sm::atomic only works as a buffer or sm::shared "
                           "element type");
        if (t == "accel")
            fail(ctx, loc, "sm::accel can only be a directly captured variable "
                           "of a compute kernel");
        if (const auto* rd = qt.getCanonicalType()->getAsCXXRecordDecl())
            return record(rd, loc);
        fail(ctx, loc, "unsupported type '" + pretty + "' in GPU kernel");
    }

    TypeInfo record(const CXXRecordDecl* rd, SourceLocation loc) {
        std::string name = rd->getNameAsString();
        if (auto it = records.find(name); it != records.end()) {
            if (it->second.decl != rd->getDefinition())
                fail(ctx, loc, "multiple structs named '" + name + "' — GPU-shared "
                               "struct names must be unique");
            return {name, it->second.size, it->second.align};
        }
        const CXXRecordDecl* def = rd->getDefinition();
        if (!def || !isUserFile(ctx, def->getLocation()))
            fail(ctx, loc, "no definition found for struct '" + name + "' — GPU-shared "
                           "structs must be defined in your own code (not a "
                           "system header)");
        if (def->getNumBases() != 0 || !def->isPOD())
            fail(ctx, loc, "struct '" + name + "' must be POD to cross the GPU boundary "
                           "(no base classes, virtuals, or user-declared special "
                           "members)");

        RecordInfo info;
        info.decl = def;
        const ASTRecordLayout& layout = ctx.getASTRecordLayout(def);
        unsigned nat = 0, maxAlign = 1, idx = 0;
        for (const FieldDecl* f : def->fields()) {
            if (f->isBitField())
                fail(ctx, f->getLocation(),
                     "bitfield '" + name + "::" + f->getNameAsString() + "' is not supported");
            TypeInfo ti = this->info(f->getType(), f->getLocation());
            nat = alignUp(nat, ti.align);
            // MSL mirrors use natural layout; the compiler's actual layout
            // must agree or the bytes would be misinterpreted on the GPU.
            if (layout.getFieldOffset(idx) != std::uint64_t(nat) * 8)
                fail(ctx, f->getLocation(),
                     "struct '" + name + "' has a non-natural layout (alignas or "
                     "#pragma pack?) — it cannot be mirrored in MSL");
            info.fields.emplace_back(ti.msl, f->getNameAsString());
            nat += ti.size;
            maxAlign = std::max(maxAlign, ti.align);
            ++idx;
        }
        unsigned natSize = std::max(alignUp(nat, maxAlign), 1u);
        if (std::uint64_t(natSize) != layout.getSize().getQuantity())
            fail(ctx, def->getLocation(),
                 "struct '" + name + "' has a non-natural layout (alignas or "
                 "#pragma pack?) — it cannot be mirrored in MSL");
        info.size = natSize;
        info.align = maxAlign;
        trackContrib(ctx, def->getLocation());
        records.emplace(name, std::move(info));
        order.push_back(name);  // after fields: dependencies emit first
        return {name, natSize, maxAlign};
    }

    std::string mslDef(const std::string& name) const {
        const RecordInfo& r = records.at(name);
        std::string out = "struct " + name + " {\n";
        for (const auto& [msl, fname] : r.fields) {
            std::string attr =
                (r.varyings && fname == "position") ? " [[position]]" : "";
            out += "    " + msl + " " + fname + attr + ";\n";
        }
        out += "};";
        return out;
    }

    // Template argument of sm::buffer<T> / element of sm::shared<T[N]>.
    QualType templateArg(QualType qt) const {
        const auto* spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
            qt.getCanonicalType()->getAsCXXRecordDecl());
        if (!spec || spec->getTemplateArgs().size() < 1) return QualType();
        return spec->getTemplateArgs()[0].getAsType();
    }

    // MSL spelling of a buffer/shared element type, including atomics.
    std::string elemMsl(QualType qt, SourceLocation loc) {
        if (canon(qt) == "atomic") {
            std::string inner = canon(templateArg(qt));
            if (inner != "uint" && inner != "int")
                fail(ctx, loc, "sm::atomic<" + inner + "> is not supported "
                               "(uint and int only)");
            return "atomic_" + inner;
        }
        return info(qt, loc).msl;
    }
};

// ---------------------------------------------------------------------------
// MSL transpiler
// ---------------------------------------------------------------------------

const std::map<std::string, std::string> MATH_FNS = {
    {"sqrt", "metal::sqrt"},   {"sqrtf", "metal::sqrt"}, {"rsqrt", "metal::rsqrt"},
    {"sin", "metal::sin"},     {"cos", "metal::cos"},    {"tan", "metal::tan"},
    {"exp", "metal::exp"},     {"exp2", "metal::exp2"},
    {"log", "metal::log"},     {"log2", "metal::log2"},
    {"pow", "metal::pow"},     {"fmod", "metal::fmod"},
    {"fabs", "metal::abs"},    {"fabsf", "metal::abs"},  {"abs", "metal::abs"},
    {"fmin", "metal::min"},    {"fminf", "metal::min"},  {"min", "metal::min"},
    {"fmax", "metal::max"},    {"fmaxf", "metal::max"},  {"max", "metal::max"},
    {"floor", "metal::floor"}, {"ceil", "metal::ceil"},  {"round", "metal::round"},
    {"clamp", "metal::clamp"}, {"saturate", "metal::saturate"},
    {"transpose", "metal::transpose"},
    // sm:: geometry maps onto emitted mirrors of the host arithmetic, NOT the
    // Metal builtins — builtin dot/length summation order is unspecified, and
    // a 1-ULP difference there breaks the bit-exact CPU/GPU promise.
    {"dot", "sm_dot"},         {"cross", "sm_cross"},    {"length", "sm_length"},
    {"normalize", "sm_normalize"}, {"distance", "sm_distance"}, {"mix", "sm_mix"},
};

const char* GEOM_PREAMBLE =
    "// deterministic mirrors of the sm:: host geometry (bit-exact CPU/GPU)\n"
    "inline float sm_dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }\n"
    "inline float sm_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\n"
    "inline float sm_dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }\n"
    "inline float sm_length(float2 v) { return metal::sqrt(sm_dot(v, v)); }\n"
    "inline float sm_length(float3 v) { return metal::sqrt(sm_dot(v, v)); }\n"
    "inline float sm_length(float4 v) { return metal::sqrt(sm_dot(v, v)); }\n"
    "inline float2 sm_normalize(float2 v) { return v / sm_length(v); }\n"
    "inline float3 sm_normalize(float3 v) { return v / sm_length(v); }\n"
    "inline float4 sm_normalize(float4 v) { return v / sm_length(v); }\n"
    "inline float sm_distance(float2 a, float2 b) { return sm_length(a - b); }\n"
    "inline float sm_distance(float3 a, float3 b) { return sm_length(a - b); }\n"
    "inline float sm_distance(float4 a, float4 b) { return sm_length(a - b); }\n"
    "inline float3 sm_cross(float3 a, float3 b) { return a.yzx * b.zxy - a.zxy * b.yzx; }\n"
    "inline float2 sm_mul(float2x2 m, float2 v) { return m[0] * v.x + m[1] * v.y; }\n"
    "inline float3 sm_mul(float3x3 m, float3 v) { return m[0] * v.x + m[1] * v.y + m[2] * v.z; }\n"
    "inline float4 sm_mul(float4x4 m, float4 v) { return m[0] * v.x + m[1] * v.y + m[2] * v.z + m[3] * v.w; }\n"
    "inline float2x2 sm_mul(float2x2 a, float2x2 b) { return float2x2(sm_mul(a, b[0]), sm_mul(a, b[1])); }\n"
    "inline float3x3 sm_mul(float3x3 a, float3x3 b) { return float3x3(sm_mul(a, b[0]), sm_mul(a, b[1]), sm_mul(a, b[2])); }\n"
    "inline float4x4 sm_mul(float4x4 a, float4x4 b) { return float4x4(sm_mul(a, b[0]), sm_mul(a, b[1]), sm_mul(a, b[2]), sm_mul(a, b[3])); }\n"
    "template <typename T>\n"
    "inline T sm_mix(T a, T b, float t) { return a + (b - a) * t; }\n";

const char* RT_PREAMBLE =
    "// ray tracing bridge: sm::ray / sm::hit mirrors + the intersector call\n"
    "struct sm_ray { float3 origin; float3 direction; float min_t; float max_t; };\n"
    "struct sm_hit { float distance; float2 bary; uint primitive; uint valid; };\n"
    "inline sm_hit sm_intersect(metal::raytracing::primitive_acceleration_structure as, sm_ray r) {\n"
    "    metal::raytracing::ray mr(r.origin, r.direction, r.min_t, r.max_t);\n"
    "    metal::raytracing::intersector<metal::raytracing::triangle_data> it;\n"
    "    auto res = it.intersect(mr, as);\n"
    "    sm_hit h;\n"
    "    h.valid = res.type == metal::raytracing::intersection_type::triangle ? 1u : 0u;\n"
    "    h.distance = res.distance;\n"
    "    h.bary = res.triangle_barycentric_coord;\n"
    "    h.primitive = res.primitive_id;\n"
    "    return h;\n"
    "}\n";

constexpr const char* CONSTS_VAR = "sm_c";

class Funcs;  // fwd

struct Transpiler {
    ASTContext& ctx;
    Types& types;
    Funcs& funcs;
    Stage* stage;  // null for helper-function bodies
    bool allowReturn;
    std::map<const ValueDecl*, std::string> names;
    std::set<const ValueDecl*> scalarIds, known;
    std::map<const ValueDecl*, Capture*> texCaps;

    Transpiler(ASTContext& c, Types& t, Funcs& f, Stage* st,
               const std::vector<std::pair<const ValueDecl*, std::string>>& params = {},
               bool ret = false)
        : ctx(c), types(t), funcs(f), stage(st), allowReturn(ret) {
        if (stage) {
            allowReturn = allowReturn || stage->stageKind == "vertex" ||
                          stage->stageKind == "fragment";
            for (Capture& cap : stage->caps) {
                names[cap.decl] = cap.name;
                if (cap.kind == Capture::Scalar) scalarIds.insert(cap.decl);
                if (cap.kind == Capture::Texture) texCaps[cap.decl] = &cap;
            }
            names[stage->param] = stage->paramName;
            if (stage->param2) names[stage->param2] = stage->param2Name;
        }
        for (auto& [d, n] : params) names[d] = n;
        for (auto& [d, n] : names) known.insert(d);
    }

    [[noreturn]] void err(const Stmt* s, const std::string& msg) {
        fail(ctx, s->getBeginLoc(), msg);
    }

    // -- expressions --------------------------------------------------------

    std::string expr(const Expr* e);

    std::string cond(const Expr* e) {
        std::string s = expr(e);
        if (!s.empty() && s.front() == '(' && s.back() == ')') {
            int depth = 0;
            for (std::size_t i = 0; i < s.size(); ++i) {
                depth += s[i] == '(';
                depth -= s[i] == ')';
                if (depth == 0 && i != s.size() - 1) return s;
            }
            return s.substr(1, s.size() - 2);
        }
        return s;
    }

    std::string declRef(const DeclRefExpr* e) {
        const ValueDecl* d = e->getDecl();
        std::string name = d->getNameAsString();
        if (scalarIds.count(d)) return std::string(CONSTS_VAR) + "." + name;
        if (auto it = names.find(d); it != names.end()) return it->second;
        if (known.count(d)) return name;
        if (isa<VarDecl>(d) || isa<ParmVarDecl>(d)) {
            if (e->isNonOdrUse() == NOUR_Constant)
                err(e, "'" + name + "' refers to an outer constant that was not "
                       "captured — assign it to a local variable and capture that "
                       "instead");
            std::string where = stage ? "capture it" : "pass it as a parameter";
            err(e, "'" + name + "' is declared outside this GPU code — " + where);
        }
        err(e, "reference to '" + name + "' (" +
               std::string(d->getDeclKindName()) + ") is not supported in GPU kernels");
    }

    std::string floatLit(const FloatingLiteral* e) {
        llvm::SmallString<32> s;
        e->getValue().toString(s);
        std::string v(s);
        if (v.find_first_of(".eE") == std::string::npos) v += ".0";
        return v + "f";  // doubles are demoted: Metal is float-only
    }

    std::string intLit(const IntegerLiteral* e) {
        llvm::SmallString<32> s;
        e->getValue().toString(s, 10, /*Signed=*/false);
        std::string v(s);
        if (e->getType()->isUnsignedIntegerType()) v += "u";
        return v;
    }

    std::string castExpr(const ExplicitCastExpr* e) {
        const Expr* op = e->getSubExpr();
        if (isa<InitListExpr>(op->IgnoreImplicit()))
            return expr(op);  // float4{...} — the init list emits the ctor
        if (e->getCastKind() == CK_BitCast)
            err(e, "C-style casts between vector types are bitcasts on the host but "
                   "conversions in MSL — construct the components explicitly instead");
        TypeInfo ti = types.info(e->getType(), e->getBeginLoc());
        return ti.msl + "(" + expr(op) + ")";
    }

    std::string initList(const InitListExpr* il) {
        const InitListExpr* e = il->isSemanticForm() ? il : il->getSemanticForm();
        std::string cn = types.canon(e->getType());
        TypeInfo ti = types.info(e->getType(), e->getBeginLoc());
        std::vector<const Expr*> elems;
        for (const Expr* c : e->inits())
            if (!isa<ImplicitValueInitExpr>(c)) elems.push_back(c);
        if (isMatrixName(cn)) {
            // host-side the columns sit in a nested array init; unwrap it
            if (elems.size() == 1)
                if (const auto* arr = dyn_cast<InitListExpr>(elems[0]->IgnoreImplicit())) {
                    elems.clear();
                    for (const Expr* c : arr->inits())
                        if (!isa<ImplicitValueInitExpr>(c)) elems.push_back(c);
                }
            unsigned nCols = cn[cn.size() - 3] - '0';
            if (elems.size() != nCols)
                err(e, "initialize " + cn + " from all " + std::to_string(nCols) +
                       " columns");
        } else if (isVectorName(cn)) {
            unsigned arity = cn.back() - '0';
            if (elems.size() != arity)
                err(e, "initialize all " + std::to_string(arity) + " components of " +
                       cn + " (or splat from a single scalar without braces)");
        }
        std::string args;
        for (std::size_t i = 0; i < elems.size(); ++i)
            args += (i ? ", " : "") + expr(elems[i]);
        if (isMatrixName(cn) || isVectorName(cn)) return ti.msl + "(" + args + ")";
        return ti.msl + "{" + args + "}";
    }

    std::string opCall(const CXXOperatorCallExpr* e) {
        OverloadedOperatorKind op = e->getOperator();
        if (op == OO_Subscript && e->getNumArgs() == 2) {
            std::string bt = types.canon(e->getArg(0)->getType());
            if (bt == "buffer" || bt == "shared" || isMatrixName(bt))
                return expr(e->getArg(0)) + "[" + expr(e->getArg(1)) + "]";
        }
        if (op == OO_Equal && e->getNumArgs() == 2)
            return "(" + expr(e->getArg(0)) + " = " + expr(e->getArg(1)) + ")";
        if ((op == OO_Star || op == OO_Plus || op == OO_Minus || op == OO_Slash) &&
            e->getNumArgs() == 2) {
            std::string lt = types.canon(e->getArg(0)->getType());
            std::string rt = types.canon(e->getArg(1)->getType());
            // matrix multiplies route through the deterministic sm_mul mirror
            if (op == OO_Star && isMatrixName(lt) && TYPES.count(rt)) {
                types.geomUsed = true;
                return "sm_mul(" + expr(e->getArg(0)) + ", " + expr(e->getArg(1)) + ")";
            }
            if (TYPES.count(lt) && TYPES.count(rt)) {
                const char* sym = op == OO_Star ? "*" : op == OO_Plus ? "+"
                                  : op == OO_Minus ? "-" : "/";
                return "(" + expr(e->getArg(0)) + " " + sym + " " +
                       expr(e->getArg(1)) + ")";
            }
        }
        err(e, "unsupported operator call '" +
               std::string(getOperatorSpelling(op)) + "' in GPU kernel");
    }

    std::string memberCall(const CXXMemberCallExpr* e);
    std::string call(const CallExpr* e);

    std::string member(const MemberExpr* e) {
        const Expr* base = e->getBase();
        std::string bt = types.canon(base->getType());
        if (bt == "tg") {
            std::string m = e->getMemberDecl()->getNameAsString();
            if (m == "gid") return "sm_gid";
            if (m == "lid") return "sm_lid";
            if (m == "group") return "sm_grp";
            err(e, "sm::tg has no member '" + m + "'");
        }
        if (e->isArrow())
            err(e, "'->' member access is not supported in GPU kernels");
        if (e->getMemberDecl()->getNameAsString() == "cols" && isMatrixName(bt))
            err(e, "use m[i] instead of m.cols[i] inside GPU code (MSL matrices "
                   "have no .cols member)");
        return expr(base) + "." + e->getMemberDecl()->getNameAsString();
    }

    // -- statements ---------------------------------------------------------

    void stmt(const Stmt* s, int indent, std::vector<std::string>& out);

    void block(const Stmt* s, int indent, std::vector<std::string>& out) {
        std::string pad(4 * indent, ' ');
        if (isa<CompoundStmt>(s)) {
            stmt(s, indent, out);
            return;
        }
        out.push_back(pad + "{");
        stmt(s, indent + 1, out);
        out.push_back(pad + "}");
    }

    std::string emit();
};

// User helper functions, transpiled transitively on first call.
class Funcs {
public:
    std::map<const FunctionDecl*, std::string> done;
    std::set<const FunctionDecl*> inProgress;
    std::vector<std::string> texts;

    std::string transpile(ASTContext& ctx, Types& types, const FunctionDecl* fd,
                          const Expr* callSite) {
        const FunctionDecl* def = fd->getDefinition();
        if (!def || !def->hasBody() || !isUserFile(ctx, def->getLocation()))
            return "";
        if (auto it = done.find(def); it != done.end()) return it->second;
        std::string name = def->getNameAsString();
        if (inProgress.count(def))
            fail(ctx, callSite->getBeginLoc(),
                 "recursive call to '" + name + "' — GPU code cannot recurse");
        inProgress.insert(def);

        Types& ts = types;
        std::string retSpelling = ts.canon(def->getReturnType());
        std::string ret = retSpelling == "void"
                              ? "void"
                              : ts.info(def->getReturnType(), def->getLocation()).msl;
        std::string sig;
        std::vector<std::pair<const ValueDecl*, std::string>> pmap;
        for (const ParmVarDecl* p : def->parameters()) {
            if (p->getNameAsString().empty())
                fail(ctx, p->getLocation(), "unnamed parameter in '" + name +
                                            "' — GPU-callable functions need named "
                                            "parameters");
            if (!sig.empty()) sig += ", ";
            sig += ts.info(p->getType(), p->getLocation()).msl + " " +
                   p->getNameAsString();
            pmap.emplace_back(p, p->getNameAsString());
        }
        Transpiler t(ctx, ts, *this, nullptr, pmap, /*ret=*/true);
        std::vector<std::string> lines;
        t.stmt(def->getBody(), 0, lines);
        std::string text = "static " + ret + " " + name + "(" + sig + ")\n";
        for (std::size_t i = 0; i < lines.size(); ++i)
            text += lines[i] + (i + 1 < lines.size() ? "\n" : "");
        inProgress.erase(def);
        done[def] = name;
        texts.push_back(text);  // after the body: callees emitted first
        trackContrib(ctx, def->getLocation());
        return name;
    }
};

std::string Transpiler::memberCall(const CXXMemberCallExpr* e) {
    const Expr* obj = e->getImplicitObjectArgument();
    std::string method = e->getMethodDecl()->getNameAsString();
    std::string bt = types.canon(obj->getType());
    if (bt == "tg") {
        if (method == "barrier") return "threadgroup_barrier(mem_flags::mem_threadgroup)";
        err(e, "sm::tg has no GPU method '" + method + "'");
    }
    if (bt == "accel") {
        if (method != "intersect")
            err(e, "sm::accel has no GPU method '" + method + "'");
        if (e->getNumArgs() != 1)
            err(e, "intersect() takes exactly one sm::ray");
        types.rtUsed = true;
        return "sm_intersect(" + expr(obj) + ", " + expr(e->getArg(0)) + ")";
    }
    if (bt == "atomic") {
        static const std::map<std::string, std::string> ATOMIC_FNS = {
            {"fetch_add", "atomic_fetch_add_explicit"},
            {"fetch_min", "atomic_fetch_min_explicit"},
            {"fetch_max", "atomic_fetch_max_explicit"},
            {"exchange", "atomic_exchange_explicit"},
            {"load", "atomic_load_explicit"},
            {"store", "atomic_store_explicit"},
        };
        auto it = ATOMIC_FNS.find(method);
        if (it == ATOMIC_FNS.end())
            err(e, "sm::atomic has no GPU method '" + method + "'");
        std::string args;
        for (unsigned i = 0; i < e->getNumArgs(); ++i)
            args += expr(e->getArg(i)) + ", ";
        return it->second + "(&" + expr(obj) + ", " + args + "memory_order_relaxed)";
    }
    if (bt == "texture2d") {
        const auto* ref = dyn_cast<DeclRefExpr>(obj->IgnoreImplicit());
        Capture* cap = ref ? texCaps.count(ref->getDecl()) ? texCaps[ref->getDecl()]
                                                           : nullptr
                           : nullptr;
        if (!cap)
            err(e, "textures must be captured by the kernel to be used on the GPU");
        if (method == "width" || method == "height")  // MSL spells these get_*
            return expr(obj) + ".get_" + method + "()";
        if (method == "sample") cap->sampled = true;
        else if (method == "read") cap->read = true;
        else if (method == "write") cap->written = true;
        else err(e, "texture2d has no GPU method '" + method + "'");
        std::string args;
        for (unsigned i = 0; i < e->getNumArgs(); ++i)
            args += (i ? ", " : "") + expr(e->getArg(i));
        return expr(obj) + "." + method + "(" + args + ")";
    }
    err(e, "method calls ('" + method + "') are not supported in GPU kernels");
}

std::string Transpiler::call(const CallExpr* e) {
    const FunctionDecl* fd = e->getDirectCallee();
    std::string name = fd ? fd->getNameAsString() : "?";
    std::string target;
    // Resolve the callee before touching the arguments, so unsupported
    // functions get the pointed message (not an error about their args).
    if (auto it = MATH_FNS.find(name); it != MATH_FNS.end()) {
        target = it->second;
        if (target.rfind("sm_", 0) == 0) types.geomUsed = true;
    } else {
        if (fd) target = funcs.transpile(ctx, types, fd, e);
        if (target.empty())
            err(e, "call to '" + name + "' is not supported in GPU kernels — define "
                   "it in this source file (value parameters only) or use the "
                   "built-in math functions");
    }
    std::string args;
    for (unsigned i = 0; i < e->getNumArgs(); ++i)
        args += (i ? ", " : "") + expr(e->getArg(i));
    return target + "(" + args + ")";
}

std::string Transpiler::expr(const Expr* e) {
    switch (e->getStmtClass()) {
        case Stmt::ParenExprClass:
            return "(" + expr(cast<ParenExpr>(e)->getSubExpr()) + ")";
        case Stmt::ExprWithCleanupsClass:
        case Stmt::MaterializeTemporaryExprClass:
        case Stmt::ConstantExprClass:
        case Stmt::CXXBindTemporaryExprClass:
            return expr(cast<Expr>(*e->child_begin()));
        case Stmt::ImplicitCastExprClass: {
            const auto* c = cast<ImplicitCastExpr>(e);
            if (c->getCastKind() == CK_VectorSplat) {
                TypeInfo ti = types.info(c->getType(), c->getBeginLoc());
                return ti.msl + "(" + expr(c->getSubExpr()) + ")";
            }
            return expr(c->getSubExpr());
        }
        case Stmt::DeclRefExprClass:
            return declRef(cast<DeclRefExpr>(e));
        case Stmt::IntegerLiteralClass:
            return intLit(cast<IntegerLiteral>(e));
        case Stmt::FloatingLiteralClass:
            return floatLit(cast<FloatingLiteral>(e));
        case Stmt::CXXBoolLiteralExprClass:
            return cast<CXXBoolLiteralExpr>(e)->getValue() ? "true" : "false";
        case Stmt::BinaryOperatorClass:
        case Stmt::CompoundAssignOperatorClass: {
            const auto* b = cast<BinaryOperator>(e);
            return "(" + expr(b->getLHS()) + " " +
                   std::string(BinaryOperator::getOpcodeStr(b->getOpcode())) + " " +
                   expr(b->getRHS()) + ")";
        }
        case Stmt::UnaryOperatorClass: {
            const auto* u = cast<UnaryOperator>(e);
            std::string op = UnaryOperator::getOpcodeStr(u->getOpcode()).str();
            if (u->isPostfix()) return "(" + expr(u->getSubExpr()) + op + ")";
            return "(" + op + expr(u->getSubExpr()) + ")";
        }
        case Stmt::ConditionalOperatorClass: {
            const auto* c = cast<ConditionalOperator>(e);
            return "(" + expr(c->getCond()) + " ? " + expr(c->getTrueExpr()) + " : " +
                   expr(c->getFalseExpr()) + ")";
        }
        case Stmt::CXXOperatorCallExprClass:
            return opCall(cast<CXXOperatorCallExpr>(e));
        case Stmt::CXXMemberCallExprClass:
            return memberCall(cast<CXXMemberCallExpr>(e));
        case Stmt::CallExprClass:
            return call(cast<CallExpr>(e));
        case Stmt::MemberExprClass:
            return member(cast<MemberExpr>(e));
        case Stmt::ExtVectorElementExprClass: {
            const auto* v = cast<ExtVectorElementExpr>(e);
            return expr(v->getBase()) + "." + v->getAccessor().getName().str();
        }
        case Stmt::InitListExprClass:
            return initList(cast<InitListExpr>(e));
        case Stmt::CXXFunctionalCastExprClass:
        case Stmt::CStyleCastExprClass:
        case Stmt::CXXStaticCastExprClass:
            return castExpr(cast<ExplicitCastExpr>(e));
        case Stmt::CXXConstructExprClass: {
            const auto* c = cast<CXXConstructExpr>(e);
            if (c->getNumArgs() >= 1 && !isa<CXXDefaultArgExpr>(c->getArg(0)))
                return expr(c->getArg(0));  // POD copy/move is transparent
            if (c->getNumArgs() == 0 ||
                isa<CXXDefaultArgExpr>(c->getArg(0))) {
                TypeInfo ti = types.info(c->getType(), c->getBeginLoc());
                return ti.msl + "{}";
            }
            err(e, "unsupported constructor call in GPU kernel");
        }
        default:
            err(e, "unsupported expression '" +
                   std::string(e->getStmtClassName()) + "' in GPU kernel");
    }
}

void Transpiler::stmt(const Stmt* s, int indent, std::vector<std::string>& out) {
    std::string pad(4 * indent, ' ');
    switch (s->getStmtClass()) {
        case Stmt::CompoundStmtClass: {
            out.push_back(pad + "{");
            for (const Stmt* c : cast<CompoundStmt>(s)->body())
                stmt(c, indent + 1, out);
            out.push_back(pad + "}");
            return;
        }
        case Stmt::DeclStmtClass: {
            for (const Decl* d : cast<DeclStmt>(s)->decls()) {
                const auto* var = dyn_cast<VarDecl>(d);
                if (!var)
                    fail(ctx, d->getLocation(), "unsupported declaration '" +
                                                std::string(d->getDeclKindName()) +
                                                "' in kernel");
                std::string cn = types.canon(var->getType());
                if (cn == "shared") {  // sm::shared<float[N]> -> threadgroup array
                    if (!stage || !stage->tgSize)
                        fail(ctx, var->getLocation(),
                             "sm::shared requires a threadgroup kernel (dev.kernel_tg)");
                    QualType arg = types.templateArg(var->getType());
                    const auto* arr =
                        arg.isNull() ? nullptr
                                     : ctx.getAsConstantArrayType(arg);
                    if (!arr)
                        fail(ctx, var->getLocation(),
                             "declare as sm::shared<float[256]>");
                    std::string elem =
                        types.elemMsl(arr->getElementType(), var->getLocation());
                    known.insert(var);
                    out.push_back(pad + "threadgroup " + elem + " " +
                                  var->getNameAsString() + "[" +
                                  std::to_string(arr->getSize().getZExtValue()) + "];");
                    continue;
                }
                TypeInfo ti = types.info(var->getType(), var->getLocation());
                std::string text = pad + ti.msl + " " + var->getNameAsString();
                if (var->hasInit()) text += " = " + expr(var->getInit());
                known.insert(var);
                out.push_back(text + ";");
            }
            return;
        }
        case Stmt::IfStmtClass: {
            const auto* i = cast<IfStmt>(s);
            if (i->getInit() || i->getConditionVariable())
                err(s, "if-statements with initializers are not supported yet");
            out.push_back(pad + "if (" + cond(i->getCond()) + ")");
            block(i->getThen(), indent, out);
            if (i->getElse()) {
                out.push_back(pad + "else");
                block(i->getElse(), indent, out);
            }
            return;
        }
        case Stmt::ForStmtClass: {
            const auto* f = cast<ForStmt>(s);
            std::string initStr;
            if (f->getInit()) {
                std::vector<std::string> initLines;
                stmt(f->getInit(), 0, initLines);
                for (std::size_t i = 0; i < initLines.size(); ++i) {
                    std::string seg = initLines[i];
                    while (!seg.empty() && (seg.front() == ' ')) seg.erase(0, 1);
                    while (!seg.empty() && (seg.back() == ';' || seg.back() == ' '))
                        seg.pop_back();
                    initStr += (i ? "; " : "") + seg;
                }
            }
            std::string condStr = f->getCond() ? cond(f->getCond()) : "";
            std::string incStr = f->getInc() ? expr(f->getInc()) : "";
            out.push_back(pad + "for (" + initStr + "; " + condStr + "; " + incStr + ")");
            block(f->getBody(), indent, out);
            return;
        }
        case Stmt::WhileStmtClass: {
            const auto* w = cast<WhileStmt>(s);
            out.push_back(pad + "while (" + cond(w->getCond()) + ")");
            block(w->getBody(), indent, out);
            return;
        }
        case Stmt::DoStmtClass: {
            const auto* d = cast<DoStmt>(s);
            out.push_back(pad + "do");
            block(d->getBody(), indent, out);
            out.push_back(pad + "while (" + cond(d->getCond()) + ");");
            return;
        }
        case Stmt::ReturnStmtClass: {
            const auto* r = cast<ReturnStmt>(s);
            if (r->getRetValue()) {
                if (!allowReturn) err(s, "kernels cannot return a value");
                out.push_back(pad + "return " + expr(r->getRetValue()) + ";");
            } else {
                out.push_back(pad + "return;");
            }
            return;
        }
        case Stmt::BreakStmtClass: out.push_back(pad + "break;"); return;
        case Stmt::ContinueStmtClass: out.push_back(pad + "continue;"); return;
        case Stmt::NullStmtClass: out.push_back(pad + ";"); return;
        default:
            if (const auto* e = dyn_cast<Expr>(s)) {
                out.push_back(pad + expr(e) + ";");
                return;
            }
            err(s, "unsupported statement '" + std::string(s->getStmtClassName()) +
                   "' in GPU kernel");
    }
}

std::string Transpiler::emit() {
    Stage& k = *stage;
    std::vector<std::string> body;
    stmt(k.body, 0, body);  // first: this infers texture access

    std::vector<Capture*> scalars, buffers, textures, samplers;
    for (Capture& c : k.caps) {
        if (c.kind == Capture::Scalar) scalars.push_back(&c);
        else if (c.kind == Capture::Buffer) buffers.push_back(&c);
        else if (c.kind == Capture::Texture) textures.push_back(&c);
        else if (c.kind == Capture::Sampler) samplers.push_back(&c);
        // Accel captures are emitted separately below.
    }
    std::string constsTy = "Consts_" + k.entry;
    std::string out;
    if (!scalars.empty()) {
        out += "struct " + constsTy + " {\n";
        for (Capture* c : scalars) out += "    " + c->msl + " " + c->name + ";\n";
        out += "};\n\n";
    }

    std::vector<std::string> params;
    std::string dq = k.stageKind == "kernel" ? "device" : "const device";
    for (Capture* c : buffers)
        params.push_back(dq + " " + c->msl + "* " + c->name + " [[buffer(" +
                         std::to_string(c->slot) + ")]]");
    for (Capture* c : textures) {
        if (c->written && c->sampled)
            throw ScanError{"texture '" + c->name + "' is both sampled and written in "
                            "one kernel — Metal forbids this; use two textures"};
        if (c->written && k.stageKind != "kernel")
            throw ScanError{"texture '" + c->name + "': render stages cannot write "
                            "textures — write to the render target instead"};
        std::string acc = (c->written && c->read) ? "read_write"
                          : c->written ? "write" : "sample";
        c->access = (c->written ? 2u : 0u) | (acc == "write" ? 0u : 1u);
        params.push_back("texture2d<float, access::" + acc + "> " + c->name +
                         " [[texture(" + std::to_string(c->slot) + ")]]");
    }
    for (Capture* c : samplers)
        params.push_back("sampler " + c->name + " [[sampler(" +
                         std::to_string(c->slot) + ")]]");
    for (Capture& c : k.caps) {
        if (c.kind != Capture::Accel) continue;
        if (k.stageKind != "kernel")
            throw ScanError{"'" + c.name + "': ray tracing captures are "
                            "compute-kernel-only for now"};
        params.push_back("metal::raytracing::primitive_acceleration_structure " +
                         c.name + " [[buffer(" + std::to_string(c.slot) + ")]]");
    }
    if (!scalars.empty())
        params.push_back("constant " + constsTy + "& " + CONSTS_VAR + " [[buffer(" +
                         std::to_string(k.constSlot) + ")]]");

    std::string sig;
    if (k.stageKind == "kernel" && k.tgSize) {
        params.push_back("uint sm_gid [[thread_position_in_grid]]");
        params.push_back("uint sm_lid [[thread_position_in_threadgroup]]");
        params.push_back("uint sm_grp [[threadgroup_position_in_grid]]");
        sig = "kernel void " + k.entry + "(";
    } else if (k.stageKind == "kernel") {
        params.push_back("uint " + k.paramName + " [[thread_position_in_grid]]");
        sig = "kernel void " + k.entry + "(";
    } else if (k.stageKind == "vertex") {
        if (k.param2)
            params.insert(params.begin(),
                          "uint " + k.param2Name + " [[instance_id]]");
        params.insert(params.begin(), "uint " + k.paramName + " [[vertex_id]]");
        sig = "vertex " + k.varyings + " " + k.entry + "(";
    } else {
        params.insert(params.begin(),
                      k.varyings + " " + k.paramName + " [[stage_in]]");
        sig = "fragment float4 " + k.entry + "(";
    }

    out += sig + "\n";
    for (std::size_t i = 0; i < params.size(); ++i)
        out += "    " + params[i] + (i + 1 < params.size() ? ",\n" : ")\n");
    for (std::size_t i = 0; i < body.size(); ++i)
        out += body[i] + (i + 1 < body.size() ? "\n" : "");
    return out;
}

// ---------------------------------------------------------------------------
// Analysis
// ---------------------------------------------------------------------------

struct Scan {
    ASTContext& ctx;
    Types types;
    Funcs funcs;
    std::string sourceBase, stem;
    std::vector<Stage> kernels;
    std::vector<PipelineInfo> pipelines;

    explicit Scan(ASTContext& c) : ctx(c), types(c) {
        sourceBase = baseName(g_opts.source);
        stem = sourceBase.substr(0, sourceBase.rfind('.'));
        for (char& ch : stem)
            if (!isalnum(ch)) ch = '_';
    }

    unsigned lineOf(SourceLocation loc) {
        return ctx.getSourceManager().getExpansionLineNumber(loc);
    }

    const LambdaExpr* findLambda(const Expr* e) {
        if (const auto* l = dyn_cast<LambdaExpr>(e)) return l;
        for (const Stmt* c : e->children())
            if (const auto* ce = dyn_cast_or_null<Expr>(c))
                if (const LambdaExpr* l = findLambda(ce)) return l;
        return nullptr;
    }

    std::vector<Capture> analyzeCaptures(const LambdaExpr* lam) {
        const CXXRecordDecl* closure = lam->getLambdaClass();
        std::vector<const FieldDecl*> fields;
        for (const FieldDecl* f : closure->fields()) fields.push_back(f);
        std::vector<Capture> caps;
        unsigned idx = 0;
        const ASTRecordLayout* layout =
            fields.empty() ? nullptr : &ctx.getASTRecordLayout(closure);
        for (const LambdaCapture& c : lam->captures()) {
            if (!c.capturesVariable())
                fail(ctx, lam->getBeginLoc(),
                     "unsupported capture (only by-value captures of scalars and "
                     "sm::buffer are allowed — no [&], no 'this')");
            const ValueDecl* var = c.getCapturedVar();
            if (const auto* vd = dyn_cast<VarDecl>(var); vd && vd->isInitCapture())
                fail(ctx, lam->getBeginLoc(),
                     "cannot identify captured variable (init-captures are not "
                     "supported yet)");
            if (idx >= fields.size())
                fail(ctx, lam->getBeginLoc(), "unexpected lambda AST shape");
            const FieldDecl* field = fields[idx];
            QualType qt = field->getType();
            std::string pretty = qt.getAsString();
            Capture cap;
            cap.name = var->getNameAsString();
            cap.decl = var;
            cap.closureOff = unsigned(layout->getFieldOffset(idx) / 8);
            std::string cn = types.canon(qt);
            if (qt->isReferenceType())
                fail(ctx, lam->getBeginLoc(),
                     "'" + cap.name + "' is captured by reference — GPU kernels must "
                     "capture by value ([=])");
            if (cn == "vector")
                fail(ctx, lam->getBeginLoc(),
                     "'" + cap.name + "' is a " + pretty + " — upload it to an "
                     "sm::buffer first and capture that");
            if (cn == "buffer") {
                cap.kind = Capture::Buffer;
                QualType elem = types.templateArg(qt);
                if (elem.isNull())
                    fail(ctx, lam->getBeginLoc(), "unsupported buffer type");
                cap.msl = types.elemMsl(elem, lam->getBeginLoc());
                // size stays 0 in the tables, matching the Python reference
            } else if (cn == "texture2d") {
                cap.kind = Capture::Texture;
                cap.size = cap.align = 8;
            } else if (cn == "sampler") {
                cap.kind = Capture::Sampler;
                cap.size = 8;
                cap.align = 4;
            } else if (cn == "accel") {
                cap.kind = Capture::Accel;
                cap.size = cap.align = 8;
            } else {
                cap.kind = Capture::Scalar;
                TypeInfo ti = types.info(qt, lam->getBeginLoc());
                cap.msl = ti.msl;
                cap.size = ti.size;
                cap.align = ti.align;
            }
            caps.push_back(std::move(cap));
            ++idx;
        }
        if (idx != fields.size())
            fail(ctx, lam->getBeginLoc(),
                 "unsupported capture (only by-value captures of scalars and "
                 "sm::buffer are allowed — no [&], no 'this')");
        return caps;
    }

    void computeLayout(Stage& st, const LambdaExpr* lam) {
        // Closure offsets come from the compiler's record layout (exact);
        // the constants blob layout is ours, mirroring the emitted MSL struct.
        st.closureSize = unsigned(
            ctx.getASTRecordLayout(lam->getLambdaClass()).getSize().getQuantity());
        unsigned constOff = 0, constAlign = 1;
        unsigned nBuf = 0, nTex = 0, nSamp = 0;
        for (Capture& c : st.caps) {
            if (c.kind == Capture::Buffer) c.slot = nBuf++;
            else if (c.kind == Capture::Accel) c.slot = nBuf++;  // shares the buffer table
            else if (c.kind == Capture::Texture) c.slot = nTex++;
            else if (c.kind == Capture::Sampler) c.slot = nSamp++;
            else {
                constOff = alignUp(constOff, c.align);
                c.constOff = constOff;
                constOff += c.size;
                constAlign = std::max(constAlign, c.align);
            }
        }
        st.constSize = constOff ? alignUp(constOff, constAlign) : 0;
        st.constSlot = nBuf;
    }

    Stage makeStage(const LambdaExpr* lam, const std::string& kind,
                    const std::string& entry, const CXXMemberCallExpr* call) {
        Stage st;
        st.stageKind = kind;
        st.entry = entry;
        st.lineBegin = lineOf(call->getBeginLoc());
        st.lineEnd = lineOf(call->getEndLoc());
        st.caps = analyzeCaptures(lam);
        const CXXMethodDecl* op = lam->getCallOperator();
        st.param = op->getParamDecl(0);
        st.paramName = st.param->getNameAsString().empty()
                           ? "i" : st.param->getNameAsString();
        st.body = lam->getBody();
        computeLayout(st, lam);
        return st;
    }

    const LambdaExpr* lambdaArg(const CXXMemberCallExpr* call, unsigned idx) {
        unsigned seen = 0;
        for (unsigned i = 0; i < call->getNumArgs(); ++i) {
            if (isa<CXXDefaultArgExpr>(call->getArg(i))) continue;
            if (const LambdaExpr* l = findLambda(call->getArg(i)))
                if (seen++ == idx) return l;
        }
        return nullptr;
    }

    void analyzeKernel(const CXXMemberCallExpr* call, unsigned tgSize) {
        const LambdaExpr* lam = lambdaArg(call, 0);
        if (!lam)
            fail(ctx, call->getBeginLoc(),
                 tgSize ? "dev.kernel_tg(...) takes a threadgroup size and one lambda"
                        : "dev.kernel(...) takes exactly one lambda");
        const CXXMethodDecl* op = lam->getCallOperator();
        std::string want = tgSize ? "tg" : "uint";
        if (op->getNumParams() != 1 ||
            types.canon(op->getParamDecl(0)->getType()) != want)
            fail(ctx, lam->getBeginLoc(),
                 tgSize ? "kernel_tg lambda must take exactly one sm::tg parameter"
                        : "kernel lambda must take exactly one sm::uint parameter "
                          "(the thread index)");
        if (types.canon(op->getReturnType()) != "void")
            fail(ctx, lam->getBeginLoc(), "kernel lambda must return void");
        std::string entry =
            "sm_k_" + stem + "_" + std::to_string(lineOf(call->getBeginLoc()));
        Stage st = makeStage(lam, "kernel", entry, call);
        st.tgSize = tgSize;
        kernels.push_back(std::move(st));
    }

    void analyzeKernelTg(const CXXMemberCallExpr* call) {
        std::optional<llvm::APSInt> v;
        if (call->getNumArgs() >= 1)
            v = call->getArg(0)->getIntegerConstantExpr(ctx);
        if (!v)
            fail(ctx, call->getBeginLoc(),
                 "dev.kernel_tg(...): the threadgroup size must be an integer "
                 "literal (the scanner bakes it into the MSL)");
        unsigned tgSize = unsigned(v->getZExtValue());
        if (tgSize < 1 || tgSize > 1024)
            fail(ctx, call->getBeginLoc(), "threadgroup size " +
                                           std::to_string(tgSize) +
                                           " out of range (1..1024)");
        analyzeKernel(call, tgSize);
    }

    void analyzePipeline(const CXXMemberCallExpr* call) {
        const LambdaExpr* vlam = lambdaArg(call, 0);
        const LambdaExpr* flam = lambdaArg(call, 1);
        if (!vlam || !flam)
            fail(ctx, call->getBeginLoc(),
                 "dev.pipeline(...) takes a vertex lambda and a fragment lambda");
        unsigned line = lineOf(call->getBeginLoc());

        const CXXMethodDecl* vop = vlam->getCallOperator();
        bool paramsOk = (vop->getNumParams() == 1 || vop->getNumParams() == 2);
        for (unsigned i = 0; paramsOk && i < vop->getNumParams(); ++i)
            paramsOk = types.canon(vop->getParamDecl(i)->getType()) == "uint";
        if (!paramsOk)
            fail(ctx, vlam->getBeginLoc(),
                 "vertex lambda must take one sm::uint parameter (the vertex "
                 "index), or two for instanced drawing (vertex, instance)");
        std::string varyings = types.canon(vop->getReturnType());
        types.info(vop->getReturnType(), vlam->getBeginLoc());
        if (!types.records.count(varyings))
            fail(ctx, vlam->getBeginLoc(),
                 "vertex lambda must return a POD varyings struct");
        RecordInfo& rec = types.records[varyings];
        bool hasPos = false;
        for (auto& [msl, fname] : rec.fields)
            hasPos |= msl == "float4" && fname == "position";
        if (!hasPos)
            fail(ctx, vlam->getBeginLoc(),
                 "varyings struct '" + varyings + "' needs an 'sm::float4 position' "
                 "field (the clip-space output)");
        rec.varyings = true;

        const CXXMethodDecl* fop = flam->getCallOperator();
        if (fop->getNumParams() != 1 ||
            types.canon(fop->getParamDecl(0)->getType()) != varyings)
            fail(ctx, flam->getBeginLoc(),
                 "fragment lambda must take the vertex stage's varyings struct ('" +
                 varyings + "') by value");
        if (types.canon(fop->getReturnType()) != "float4")
            fail(ctx, flam->getBeginLoc(), "fragment lambda must return sm::float4");

        PipelineInfo p;
        p.vs = makeStage(vlam, "vertex", "sm_v_" + stem + "_" + std::to_string(line),
                         call);
        if (vop->getNumParams() == 2) {
            p.vs.param2 = vop->getParamDecl(1);
            p.vs.param2Name = p.vs.param2->getNameAsString().empty()
                                  ? "iid" : p.vs.param2->getNameAsString();
        }
        p.fs = makeStage(flam, "fragment",
                         "sm_f_" + stem + "_" + std::to_string(line), call);
        p.vs.varyings = p.fs.varyings = varyings;
        p.lineBegin = p.vs.lineBegin;
        p.lineEnd = p.vs.lineEnd;
        pipelines.push_back(std::move(p));
    }
};

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

void writeIfChanged(const std::string& path, const std::string& content) {
    {
        std::ifstream in(path);
        if (in) {
            std::string existing((std::istreambuf_iterator<char>(in)),
                                 std::istreambuf_iterator<char>());
            if (existing == content) return;
        }
    }
    llvm::sys::fs::create_directories(llvm::sys::path::parent_path(path));
    std::ofstream out(path);
    out << content;
}

const char* capKindName(Capture::Kind k) {
    switch (k) {
        case Capture::Buffer: return "Buffer";
        case Capture::Scalar: return "Scalar";
        case Capture::Texture: return "Texture";
        case Capture::Sampler: return "Sampler";
        case Capture::Accel: return "Accel";
    }
    return "?";
}

std::string manifestStageLines(const char* tag, const Stage& k) {
    std::ostringstream o;
    o << tag << " " << k.entry << " " << k.closureSize << " " << k.constSize << " "
      << k.constSlot << " " << k.caps.size();
    if (std::string(tag) == "kernel") o << " " << k.tgSize;
    o << "\n";
    for (const Capture& c : k.caps)
        o << "cap " << int(c.kind) << " " << c.closureOff << " " << c.slot << " "
          << c.constOff << " " << c.size << " " << c.access << " " << c.name << "\n";
    return o.str();
}

std::string headerCaps(const Stage& k) {
    std::ostringstream o;
    o << "inline const ::sm::detail::CaptureDesc caps_" << k.entry << "[] = {\n";
    for (const Capture& c : k.caps)
        o << "    { ::sm::detail::CaptureKind::" << capKindName(c.kind) << ", "
          << c.closureOff << "u, " << c.slot << "u, " << c.constOff << "u, " << c.size
          << "u, " << c.access << "u, \"" << c.name << "\" },\n";
    o << "};\n";
    return o.str();
}

std::string headerStageInit(const Stage& k) {
    std::ostringstream o;
    o << "{ \"" << k.entry << "\", " << k.closureSize << "u, " << k.constSize << "u, "
      << k.constSlot << "u, " << (k.caps.empty() ? std::string("nullptr")
                                                 : "caps_" + k.entry)
      << ", " << k.caps.size() << "u }";
    return o.str();
}

std::string cQuote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '\\' || c == '"') out += '\\';
        out += c;
    }
    return out + "\"";
}

void emitOutputs(Scan& scan) {
    // Transpile first: bodies can register additional structs and functions.
    std::vector<Stage*> stages;
    for (Stage& k : scan.kernels) stages.push_back(&k);
    for (PipelineInfo& p : scan.pipelines) {
        stages.push_back(&p.vs);
        stages.push_back(&p.fs);
    }
    std::vector<std::string> bodies;
    for (Stage* st : stages) {
        Transpiler t(scan.ctx, scan.types, scan.funcs, st);
        bodies.push_back(t.emit());
    }

    std::string metal = "// generated by sisome-scan — do not edit\n"
                        "#include <metal_stdlib>\n";
    if (scan.types.rtUsed) metal += "#include <metal_raytracing>\n";
    metal += "using namespace metal;\n\n";
    if (scan.types.rtUsed) metal += std::string(RT_PREAMBLE) + "\n";
    if (scan.types.geomUsed) metal += std::string(GEOM_PREAMBLE) + "\n";
    for (const std::string& name : scan.types.order)
        metal += scan.types.mslDef(name) + "\n\n";
    for (const std::string& fn : scan.funcs.texts) metal += fn + "\n\n";
    for (const std::string& b : bodies) metal += b + "\n\n";
    while (metal.size() > 1 && metal[metal.size() - 1] == '\n' &&
           metal[metal.size() - 2] == '\n')
        metal.pop_back();
    writeIfChanged(g_opts.outMetal, metal);

    std::string mani = "sisome-reload-v1\n";
    for (const std::string& f : g_contrib)
        mani += "watch " + f + "\n";  // hot reload also polls these headers
    for (const Stage& k : scan.kernels) mani += manifestStageLines("kernel", k);
    for (const PipelineInfo& p : scan.pipelines) {
        mani += "pipeline\n";
        mani += manifestStageLines("stage", p.vs);
        mani += manifestStageLines("stage", p.fs);
    }
    writeIfChanged(g_opts.outReload, mani);

    std::ostringstream h;
    h << "// generated by sisome-scan — do not edit\n#pragma once\n"
         "#include <sisome.hpp>\n\nnamespace sm_gen {\n\n";
    for (const Stage* st : stages)
        if (!st->caps.empty()) h << headerCaps(*st);
    h << "\n";
    std::string kernelsRef = "nullptr", pipesRef = "nullptr";
    if (!scan.kernels.empty()) {
        kernelsRef = "sm_kernels";
        h << "inline const ::sm::detail::KernelDesc sm_kernels[] = {\n";
        for (const Stage& k : scan.kernels)
            h << "    { \"" << k.entry << "\", \"" << scan.sourceBase << "\", "
              << k.lineBegin << "u, " << k.lineEnd << "u, " << k.closureSize << "u, "
              << k.constSize << "u, " << k.constSlot << "u, "
              << (k.caps.empty() ? std::string("nullptr") : "caps_" + k.entry) << ", "
              << k.caps.size() << "u, " << k.tgSize << "u },\n";
        h << "};\n";
    }
    if (!scan.pipelines.empty()) {
        pipesRef = "sm_pipelines";
        h << "inline const ::sm::detail::PipelineDesc sm_pipelines[] = {\n";
        for (const PipelineInfo& p : scan.pipelines) {
            h << "    { \"" << scan.sourceBase << "\", " << p.lineBegin << "u, "
              << p.lineEnd << "u,\n";
            h << "      " << headerStageInit(p.vs) << ",\n";
            h << "      " << headerStageInit(p.fs) << " },\n";
        }
        h << "};\n";
    }
    h << "\n";
    if (!scan.kernels.empty() || !scan.pipelines.empty()) {
        h << "inline const ::sm::detail::ReloadInfo sm_reload{\n"
          << "    " << cQuote(g_opts.outReload) << ", " << cQuote(g_opts.outMetal)
          << ", " << cQuote(g_opts.source) << ", " << cQuote(g_opts.rescanCmd)
          << "};\n";
        h << "inline const ::sm::detail::AutoRegister sm_autoreg{ " << kernelsRef
          << ", " << scan.kernels.size() << ", " << pipesRef << ", "
          << scan.pipelines.size() << ", &sm_reload };\n";
    }
    h << "\n}  // namespace sm_gen\n";
    writeIfChanged(g_opts.outHeader, h.str());
}

// ---------------------------------------------------------------------------
// Frontend plumbing
// ---------------------------------------------------------------------------

// Make-style depfile: every non-system file the parse opened, so builds
// re-run the scanner when any user header changes.
void emitDepfile(ASTContext& ctx) {
    SourceManager& sm = ctx.getSourceManager();
    std::string dep = g_opts.outHeader + ":";
    for (auto it = sm.fileinfo_begin(); it != sm.fileinfo_end(); ++it) {
        llvm::StringRef name = it->first.getName();
        std::string n = name.str();
        if (n.empty()) continue;
        bool system = n.find("/usr/include/") != std::string::npos ||
                      n.find(".sdk/") != std::string::npos ||
                      n.find("/c++/v1/") != std::string::npos ||
                      n.find("/lib/clang/") != std::string::npos ||
                      n.find("/Toolchains/") != std::string::npos;
        if (system) continue;
        llvm::SmallString<256> abs(n);
        llvm::sys::fs::make_absolute(abs);
        dep += " \\\n  " + std::string(abs);
    }
    dep += "\n";
    writeIfChanged(g_opts.outDepfile, dep);
}

struct CallSites : RecursiveASTVisitor<CallSites> {
    ASTContext& ctx;
    std::vector<std::pair<unsigned, const CXXMemberCallExpr*>> kernelCalls,
        tgCalls, pipelineCalls;
    std::set<std::pair<unsigned, unsigned>> seen;

    explicit CallSites(ASTContext& c) : ctx(c) {}

    bool VisitCXXMemberCallExpr(const CXXMemberCallExpr* e) {
        const CXXMethodDecl* md = e->getMethodDecl();
        if (!md || !md->getIdentifier()) return true;
        llvm::StringRef name = md->getIdentifier()->getName();
        if (name != "kernel" && name != "kernel_tg" && name != "pipeline") return true;
        const CXXRecordDecl* parent = md->getParent();
        if (!parent || !parent->getIdentifier() ||
            parent->getIdentifier()->getName() != "device")
            return true;
        SourceManager& sm = ctx.getSourceManager();
        if (!sm.isInMainFile(sm.getExpansionLoc(e->getBeginLoc()))) return true;
        unsigned lb = sm.getExpansionLineNumber(e->getBeginLoc());
        unsigned le = sm.getExpansionLineNumber(e->getEndLoc());
        if (!seen.insert({lb, le}).second) return true;  // template repeats
        if (name == "kernel") kernelCalls.emplace_back(lb, e);
        else if (name == "kernel_tg") tgCalls.emplace_back(lb, e);
        else pipelineCalls.emplace_back(lb, e);
        return true;
    }
};

class Consumer : public ASTConsumer {
public:
    void HandleTranslationUnit(ASTContext& ctx) override {
        if (ctx.getDiagnostics().hasErrorOccurred()) {
            g_failed = true;
            return;
        }
        try {
            CallSites sites(ctx);
            sites.TraverseDecl(ctx.getTranslationUnitDecl());

            Scan scan(ctx);
            std::vector<std::pair<unsigned, const CXXMemberCallExpr*>> all =
                sites.kernelCalls;
            for (auto& c : sites.tgCalls) all.push_back(c);
            std::sort(all.begin(), all.end(),
                      [](auto& a, auto& b) { return a.first < b.first; });
            std::set<const CXXMemberCallExpr*> tgSet;
            for (auto& [_, c] : sites.tgCalls) tgSet.insert(c);
            for (auto& [_, c] : all) {
                if (tgSet.count(c)) scan.analyzeKernelTg(c);
                else scan.analyzeKernel(c, 0);
            }
            std::sort(sites.pipelineCalls.begin(), sites.pipelineCalls.end(),
                      [](auto& a, auto& b) { return a.first < b.first; });
            for (auto& [_, c] : sites.pipelineCalls) scan.analyzePipeline(c);

            // Overlapping call sites would make runtime matching ambiguous.
            std::vector<std::pair<unsigned, unsigned>> ranges;
            for (const Stage& k : scan.kernels)
                ranges.emplace_back(k.lineBegin, k.lineEnd);
            for (const PipelineInfo& p : scan.pipelines)
                ranges.emplace_back(p.lineBegin, p.lineEnd);
            std::sort(ranges.begin(), ranges.end());
            for (std::size_t i = 1; i < ranges.size(); ++i)
                if (ranges[i].first <= ranges[i - 1].second)
                    throw ScanError{
                        "GPU call sites at lines " + std::to_string(ranges[i - 1].first) +
                        " and " + std::to_string(ranges[i].first) + " overlap — put "
                        "each dev.kernel/pipeline(...) call on its own lines"};

            emitOutputs(scan);
            if (!g_opts.outDepfile.empty()) emitDepfile(ctx);
            llvm::outs() << "sisome-scan: " << scan.sourceBase << ": "
                         << scan.kernels.size() << " kernel(s), "
                         << scan.pipelines.size() << " pipeline(s)\n";
        } catch (const ScanError& e) {
            std::string base = e.file.empty() ? baseName(g_opts.source) : e.file;
            if (e.line)
                llvm::errs() << base << ":" << e.line << ": " << e.msg << "\n";
            else
                llvm::errs() << "sisome-scan error: " << e.msg << "\n";
            g_failed = true;
        }
    }
};

class Action : public ASTFrontendAction {
public:
    std::unique_ptr<ASTConsumer> CreateASTConsumer(CompilerInstance&,
                                                   llvm::StringRef) override {
        return std::make_unique<Consumer>();
    }
};

std::string shellQuote(const std::string& s) {
    // Allowlist, not blocklist: () <> ; & etc. are all shell-special too.
    static const char* kSafe =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-+=/.,:@";
    if (!s.empty() && s.find_first_not_of(kSafe) == std::string::npos) return s;
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
}

std::string absPath(const std::string& p) {
    llvm::SmallString<256> s(p);
    llvm::sys::fs::make_absolute(s);
    return std::string(s);
}

}  // namespace

int main(int argc, const char** argv) {
    std::vector<std::string> pre;
    int dashdash = argc;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--") {
            dashdash = i;
            break;
        }
    for (int i = 1; i < dashdash; ++i) pre.push_back(argv[i]);
    for (int i = dashdash + 1; i < argc; ++i) g_opts.clangArgs.push_back(argv[i]);

    for (std::size_t i = 0; i < pre.size(); ++i) {
        auto next = [&]() -> std::string {
            if (++i >= pre.size()) {
                llvm::errs() << "sisome-scan: missing value for " << pre[i - 1] << "\n";
                std::exit(2);
            }
            return pre[i];
        };
        if (pre[i] == "--source") g_opts.source = next();
        else if (pre[i] == "--out-header") g_opts.outHeader = next();
        else if (pre[i] == "--out-metal") g_opts.outMetal = next();
        else if (pre[i] == "--out-reload") g_opts.outReload = next();
        else if (pre[i] == "--out-depfile") g_opts.outDepfile = next();
        else if (g_opts.source.empty()) g_opts.source = pre[i];
    }
    if (g_opts.source.empty() || g_opts.outHeader.empty() || g_opts.outMetal.empty()) {
        llvm::errs() << "usage: sisome-scan --source S --out-header H --out-metal M "
                        "[--out-reload R] -- <clang args>\n";
        return 2;
    }
    if (g_opts.outReload.empty()) g_opts.outReload = g_opts.outMetal + ".reload";
    g_opts.source = absPath(g_opts.source);
    g_opts.outHeader = absPath(g_opts.outHeader);
    g_opts.outMetal = absPath(g_opts.outMetal);
    g_opts.outReload = absPath(g_opts.outReload);

    // The hot-reload rescan command: this exact invocation, absolute paths.
    std::vector<std::string> cmd = {absPath(argv[0]),
                                    "--source", g_opts.source,
                                    "--out-header", g_opts.outHeader,
                                    "--out-metal", g_opts.outMetal,
                                    "--out-reload", g_opts.outReload,
                                    "--"};
    for (const std::string& a : g_opts.clangArgs) cmd.push_back(a);
    for (std::size_t i = 0; i < cmd.size(); ++i)
        g_opts.rescanCmd += (i ? " " : "") + shellQuote(cmd[i]);

    std::vector<std::string> args = g_opts.clangArgs;
    args.push_back("-fsyntax-only");
    clang::tooling::FixedCompilationDatabase db(".", args);
    clang::tooling::ClangTool tool(db, {g_opts.source});
    int rc = tool.run(
        clang::tooling::newFrontendActionFactory<Action>().get());
    if (rc != 0) {
        llvm::errs() << "sisome-scan error: clang failed while parsing "
                     << g_opts.source << " (see errors above)\n";
        return 1;
    }
    return g_failed ? 1 : 0;
}
