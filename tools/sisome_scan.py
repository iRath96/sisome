#!/usr/bin/env python3
"""sisome-scan: build-time half of single-source Metal.

Parses a C++ translation unit with clang's JSON AST dump, finds every
`dev.kernel([=](sm::uint i) { ... })` call site, and emits:

  * a .metal file with each lambda body transpiled to an MSL kernel, and
  * a generated header with per-call-site binding metadata (closure byte
    layout -> buffer slots / constants blob) that the sisome runtime uses
    to bind captured values at dispatch time.

Usage:
  sisome_scan.py --source main.cpp --out-header sisome.gen.h \
                 --out-metal shaders.metal -- -std=c++20 -Iinclude
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys


class ScanError(Exception):
    def __init__(self, msg, node=None):
        loc = ""
        if node is not None:
            line = node_line(node)
            file = node_file(node)
            if line is not None:
                loc = f"{os.path.basename(file) if file else ''}:{line}"
        super().__init__(f"{loc}: {msg}" if loc else msg)
        self.located = bool(loc)


# ---------------------------------------------------------------------------
# AST loading and location normalization
# ---------------------------------------------------------------------------

def dump_ast(source, clang_args):
    cmd = ["xcrun", "clang++", *clang_args, "-fsyntax-only",
           "-Xclang", "-ast-dump=json", source]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise ScanError(f"clang failed while parsing {source} (see errors above)")
    return json.loads(proc.stdout)


def normalize_locations(root):
    """clang's JSON dump encodes source locations differentially: 'file' and
    'line' are omitted when unchanged from the previously printed location.
    Walk the tree in document order and materialize them everywhere."""
    state = {"file": None, "line": None}

    def fill(loc):
        if "spellingLoc" in loc or "expansionLoc" in loc:
            for key in ("spellingLoc", "expansionLoc"):
                if key in loc:
                    fill(loc[key])
            src = loc.get("expansionLoc") or loc.get("spellingLoc")
            loc.setdefault("file", src.get("file"))
            loc.setdefault("line", src.get("line"))
            return
        if "offset" not in loc:
            return  # invalid/empty location
        if "file" in loc:
            state["file"] = loc["file"]
        else:
            loc["file"] = state["file"]
        if "line" in loc:
            state["line"] = loc["line"]
        else:
            loc["line"] = state["line"]

    def is_loc(d):
        return isinstance(d, dict) and (
            "offset" in d or "spellingLoc" in d or "expansionLoc" in d)

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():  # insertion order == document order
                if key == "loc" and is_loc(value):
                    fill(value)
                elif key == "range" and isinstance(value, dict):
                    for part in ("begin", "end"):
                        if is_loc(value.get(part)):
                            fill(value[part])
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(root)


def node_file(node):
    rng = node.get("range") if isinstance(node, dict) else None
    if rng and isinstance(rng.get("begin"), dict):
        return rng["begin"].get("file")
    loc = node.get("loc") if isinstance(node, dict) else None
    if isinstance(loc, dict):
        return loc.get("file")
    return None


def is_user_file(path):
    """User code (eligible for transpilation) vs system/toolchain headers.
    sisome.hpp is excluded: its functions are host-only unless whitelisted."""
    if not path:
        return False
    if os.path.basename(path) == "sisome.hpp":
        return False
    p = path.replace("\\", "/")
    return not any(m in p for m in ("/usr/include/", "/usr/lib/", ".sdk/",
                                    "/c++/v1/", "/lib/clang/", "/Toolchains/"))


def node_line(node):
    rng = node.get("range") if isinstance(node, dict) else None
    if rng and isinstance(rng.get("begin"), dict):
        return rng["begin"].get("line")
    loc = node.get("loc") if isinstance(node, dict) else None
    if isinstance(loc, dict):
        return loc.get("line")
    return None


def children(node):
    return [c for c in node.get("inner", []) if isinstance(c, dict) and c.get("kind")]


def find_first(node, kind):
    if isinstance(node, dict):
        if node.get("kind") == kind:
            return node
        for c in node.get("inner", []):
            r = find_first(c, kind)
            if r:
                return r
    return None


# ---------------------------------------------------------------------------
# Kernel discovery
# ---------------------------------------------------------------------------

def find_calls(root, source_base, method):
    sites = []
    seen_ranges = set()

    def walk(node):
        if isinstance(node, dict):
            if node.get("kind") == "CXXMemberCallExpr":
                inner = node.get("inner", [])
                if inner and inner[0].get("kind") == "MemberExpr" \
                        and inner[0].get("name") == method:
                    obj = next((c for c in inner[0].get("inner", [])
                                if isinstance(c, dict)), {})
                    if "device" in obj.get("type", {}).get("qualType", ""):
                        begin = node["range"]["begin"]
                        in_main = begin.get("file") and \
                            os.path.basename(begin["file"]) == source_base
                        key = (begin.get("line"), node["range"]["end"].get("line"))
                        if in_main and key not in seen_ranges:
                            seen_ranges.add(key)  # template instantiations repeat call sites
                            sites.append(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(root)
    sites.sort(key=lambda n: n["range"]["begin"]["line"])
    return sites


# ---------------------------------------------------------------------------
# Types and layout
# ---------------------------------------------------------------------------

# canonical name -> (MSL spelling, size, align). Vector sizes/alignments are
# those of clang's ext_vector_type, which match MSL exactly (float3 = 16/16).
TYPES = {
    "float": ("float", 4, 4),
    "int": ("int", 4, 4),
    "uint": ("uint", 4, 4),
    "bool": ("bool", 1, 1),
    "float2": ("float2", 8, 8),
    "float3": ("float3", 16, 16),
    "float4": ("float4", 16, 16),
    "int2": ("int2", 8, 8),
    "int3": ("int3", 16, 16),
    "int4": ("int4", 16, 16),
    "uint2": ("uint2", 8, 8),
    "uint3": ("uint3", 16, 16),
    "uint4": ("uint4", 16, 16),
    # column-major matrices; sm::floatNxM structs mirror MSL layout
    "float2x2": ("float2x2", 16, 8),
    "float3x3": ("float3x3", 48, 16),
    "float4x4": ("float4x4", 64, 16),
    # ray tracing PODs, mirrored as sm_ray/sm_hit in the RT preamble
    "ray": ("sm_ray", 48, 16),
    "hit": ("sm_hit", 24, 8),
}

VECTOR_TYPES = {t for t in TYPES if t[-1].isdigit() and "x" not in t}
MATRIX_TYPES = {t for t in TYPES if "x" in t}

VEC_RE = re.compile(r"^(float|int|unsigned int) "
                    r"__attribute__\(\(ext_vector_type\((\d+)\)\)\)$")
VEC_BASE = {"float": "float", "int": "int", "unsigned int": "uint"}


def strip_type(qual_type):
    t = qual_type.strip()
    for prefix in ("const ", "volatile "):
        while t.startswith(prefix):
            t = t[len(prefix):]
    return t.strip()


def align_up(x, a):
    return (x + a - 1) // a * a


class TypeSystem:
    """Resolves C++ type spellings to MSL names and layout, including user POD
    structs discovered in the translation unit."""

    def __init__(self, record_index=None):
        self.record_index = record_index or {}  # name -> [CXXRecordDecl, ...]
        self.records = {}       # name -> {"size", "align", "msl_def"}
        self.record_order = []  # emission order, dependencies first
        self.geom_used = False  # emit the deterministic geometry preamble?
        self.rt_used = False    # emit the ray tracing bridge + include?

    def canon(self, qual_type):
        t = re.sub(r"\bsm::", "", strip_type(qual_type))
        m = VEC_RE.match(t)
        if m:
            return f"{VEC_BASE[m.group(1)]}{m.group(2)}"
        if t == "unsigned int":
            return "uint"
        return t

    def info(self, qual_type, node=None):
        """-> (msl_name, size, align). Raises ScanError for unsupported types."""
        t = self.canon(qual_type)
        if t.endswith("&") or t.endswith("*"):
            raise ScanError(f"pointers/references ('{qual_type}') are not supported "
                            f"in GPU kernels", node)
        if t == "double":
            raise ScanError("Metal has no 'double' — use float", node)
        if t in TYPES:
            return TYPES[t]
        if "buffer<" in t or t in ("texture2d", "sampler"):
            raise ScanError("buffers, textures and samplers can only be directly "
                            "captured variables of a kernel (not struct fields or "
                            "helper-function parameters)", node)
        if t.startswith("atomic<") or t == "atomic":
            raise ScanError("sm::atomic only works as a buffer or sm::shared "
                            "element type", node)
        if t == "accel":
            raise ScanError("sm::accel can only be a directly captured variable "
                            "of a compute kernel", node)
        name = t.split("::")[-1]
        if name in self.records or name in self.record_index:
            return self.record(name, node)
        raise ScanError(f"unsupported type '{qual_type}' in GPU kernel", node)

    def record(self, name, node=None):
        if name in self.records:
            r = self.records[name]
            return (name, r["size"], r["align"])
        decls = self.record_index.get(name, [])
        if not decls:
            raise ScanError(f"no definition found for struct '{name}' — GPU-shared "
                            f"structs must be defined in your own code (not a "
                            f"system header)", node)
        if len(decls) > 1:
            raise ScanError(f"multiple structs named '{name}' — GPU-shared struct "
                            f"names must be unique", node)
        decl = decls[0]
        if decl.get("bases") or not decl.get("definitionData", {}).get("isPOD"):
            raise ScanError(f"struct '{name}' must be POD to cross the GPU boundary "
                            f"(no base classes, virtuals, or user-declared special "
                            f"members)", decl)
        offset, max_align = 0, 1
        fields = []
        for f in decl.get("inner", []):
            if not isinstance(f, dict) or f.get("isImplicit") or f.get("kind") != "FieldDecl":
                continue
            if f.get("isBitfield"):
                raise ScanError(f"bitfield '{name}::{f.get('name')}' is not supported", f)
            msl, size, align = self.info(f["type"]["qualType"], f)
            offset = align_up(offset, align) + size
            max_align = max(max_align, align)
            fields.append((msl, f["name"]))
        size = max(align_up(offset, max_align), 1)
        self.records[name] = {"size": size, "align": max_align, "fields": fields,
                              "varyings": False}
        CONTRIB.add(decl.get("loc", {}).get("file"))
        self.record_order.append(name)  # after fields: dependencies emit first
        return (name, size, max_align)

    def msl_def(self, name):
        r = self.records[name]
        lines = [f"struct {name} {{"]
        for msl, fname in r["fields"]:
            # In a varyings struct the 'position' field carries the clip-space
            # output; everything else is rasterizer-interpolated.
            attr = " [[position]]" if r["varyings"] and fname == "position" else ""
            lines.append(f"    {msl} {fname}{attr};")
        lines.append("};")
        return "\n".join(lines)


class FunctionRegistry:
    """User helper functions reachable from kernels. No annotation needed:
    any function defined in the scanned source file is fair game — the
    scanner transpiles it (transitively) on first call."""

    def __init__(self, index=None):
        self.index = index or {}  # decl id -> FunctionDecl node with a body
        self.done = {}            # decl id -> emitted name
        self.texts = []           # emission order, dependencies first
        self.in_progress = set()  # recursion guard


# Populated in main(); module-global so the transpiler can reach them.
TS = TypeSystem()
FUNCS = FunctionRegistry()
SOURCE_BASE = ""
FILE_BYTES = {}  # path -> bytes, for source-text recovery (swizzles)


def file_bytes(path):
    if path not in FILE_BYTES:
        try:
            with open(path, "rb") as f:
                FILE_BYTES[path] = f.read()
        except OSError:
            FILE_BYTES[path] = b""
    return FILE_BYTES[path]
CONTRIB = set()  # user files (beyond the main source) feeding the GPU code


def elem_msl(qual_type, node=None):
    """MSL spelling of a buffer/shared element type, including atomics."""
    canon = TS.canon(qual_type)
    m = re.match(r"atomic<(.+)>$", canon)
    if m:
        inner = TS.canon(m.group(1))
        if inner not in ("uint", "int"):
            raise ScanError(f"sm::atomic<{m.group(1)}> is not supported "
                            f"(uint and int only)", node)
        return f"atomic_{inner}"
    return TS.info(qual_type, node)[0]


def buffer_elem(qual_type, node=None):
    m = re.search(r"buffer<(.+)>\s*$", strip_type(qual_type))
    if not m:
        raise ScanError(f"unsupported buffer type '{qual_type}'", node)
    return elem_msl(m.group(1), node)


def collect_records(root, source_base):
    """Index complete, named struct/class definitions from user code."""
    index = {}

    def walk(node):
        if isinstance(node, dict):
            if node.get("kind") == "CXXRecordDecl" and node.get("completeDefinition") \
                    and node.get("name") and not node.get("isImplicit"):
                loc_file = node.get("loc", {}).get("file")
                if is_user_file(loc_file):
                    index.setdefault(node["name"], [])
                    if not any(d["id"] == node["id"] for d in index[node["name"]]):
                        index[node["name"]].append(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(root)
    return index


def collect_functions(root, source_base):
    """Index free functions with bodies defined in user code, keyed by decl
    id. Call sites may reference a forward declaration's id, so entries are
    also registered under previousDecl ids."""
    index = {}

    def walk(node):
        if isinstance(node, dict):
            if node.get("kind") == "FunctionDecl" and not node.get("isImplicit"):
                loc_file = node.get("loc", {}).get("file")
                has_body = any(isinstance(c, dict) and c.get("kind") == "CompoundStmt"
                               for c in node.get("inner", []))
                if has_body and is_user_file(loc_file):
                    index[node["id"]] = node
                    if node.get("previousDecl"):
                        index[node["previousDecl"]] = node
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(root)
    return index


def compute_layout(captures, call):
    """Byte offsets of the captures inside the closure object. The closure's
    fields are plain non-packed members laid out in declaration order, so
    natural size/alignment rules reproduce clang's record layout for the
    types we allow. The constants blob must also round up to its own max
    alignment — MSL pads the struct the same way, and setBytes with a short
    length fails validation."""
    offset, max_align = 0, 1
    const_off, const_align = 0, 1
    n_buffers = n_textures = n_samplers = 0
    for cap in captures:
        if cap["kind"] == "buffer":
            size = align = 8
            cap["slot"] = n_buffers
            n_buffers += 1
        elif cap["kind"] == "texture":
            size, align = cap["size"], cap["align"]
            cap["slot"] = n_textures
            n_textures += 1
        elif cap["kind"] == "sampler":
            size, align = cap["size"], cap["align"]
            cap["slot"] = n_samplers
            n_samplers += 1
        elif cap["kind"] == "accel":
            size, align = 8, 8
            cap["slot"] = n_buffers  # accel structures share the buffer table
            n_buffers += 1
        else:
            size, align = cap["size"], cap["align"]
            cap["const_off"] = const_off = align_up(const_off, align)
            const_off += size
            const_align = max(const_align, align)
        offset = align_up(offset, align)
        cap["closure_off"] = offset
        offset += size
        max_align = max(max_align, align)
    closure_size = max(align_up(offset, max_align), 1)
    const_size = align_up(const_off, const_align) if const_off else 0
    return closure_size, const_size, n_buffers


# ---------------------------------------------------------------------------
# Kernel analysis
# ---------------------------------------------------------------------------

def find_lambda_args(call):
    """LambdaExprs among a call's arguments. Closures with non-trivially-
    copyable captures arrive wrapped in copy construction nodes, so search
    each argument subtree, not direct children."""
    return [r for c in call["inner"][1:]
            if (r := find_first(c, "LambdaExpr")) is not None]


def analyze_closure(lam):
    """Shared lambda analysis: captures, parameters, body, call operator."""
    inner = children(lam)
    record, body = inner[0], inner[-1]
    if record.get("kind") != "CXXRecordDecl" or body.get("kind") != "CompoundStmt":
        raise ScanError("unexpected lambda AST shape", lam)
    init_exprs = inner[1:-1]

    fields = [f for f in children(record) if f["kind"] == "FieldDecl"]
    if len(fields) != len(init_exprs):
        raise ScanError("unsupported capture (only by-value captures of scalars "
                        "and sm::buffer are allowed — no [&], no 'this')", lam)

    captures = []
    for field, init in zip(fields, init_exprs):
        ref = find_first(init, "DeclRefExpr")
        if ref is None or "referencedDecl" not in ref:
            raise ScanError("cannot identify captured variable (init-captures are "
                            "not supported yet)", init)
        qual_type = field["type"]["qualType"]
        cap = {
            "name": ref["referencedDecl"]["name"],
            "decl_id": ref["referencedDecl"]["id"],
            "type": qual_type,
        }
        stripped = strip_type(qual_type)
        if stripped.endswith("&"):
            raise ScanError(f"'{cap['name']}' is captured by reference — GPU kernels "
                            f"must capture by value ([=])", init)
        if re.search(r"\bstd::vector<", stripped) or stripped.startswith("vector<"):
            raise ScanError(f"'{cap['name']}' is a {stripped} — upload it to an "
                            f"sm::buffer first and capture that", init)
        canon = TS.canon(qual_type)
        if "buffer<" in stripped:
            cap["kind"] = "buffer"
            cap["elem"] = buffer_elem(qual_type, init)
        elif canon == "texture2d":
            cap.update(kind="texture", size=8, align=8,
                       sampled=False, read=False, written=False)
        elif canon == "sampler":
            cap.update(kind="sampler", size=8, align=4)
        elif canon == "accel":
            cap.update(kind="accel", size=8, align=8)
        else:
            cap["kind"] = "scalar"
            cap["msl"], cap["size"], cap["align"] = TS.info(qual_type, init)
        captures.append(cap)

    method = next(c for c in children(record)
                  if c["kind"] == "CXXMethodDecl" and c.get("name") == "operator()")
    params = [p for p in children(method) if p["kind"] == "ParmVarDecl"]
    return captures, params, body, method


def stem_of(source_base):
    return re.sub(r"\W", "_", os.path.splitext(source_base)[0])


def return_type(fn_decl):
    """Return type spelling of a function/method type — lambdas with explicit
    return types print as 'auto (params) const -> Ret'."""
    qt = fn_decl["type"]["qualType"]
    if "->" in qt:
        return qt.split("->")[-1].strip()
    return qt.split("(")[0].strip()


def make_stage(lam, captures, params, body, stage, entry, source_base, call):
    closure_size, const_size, n_buffers = compute_layout(captures, call)
    return {
        "stage": stage,
        "entry": entry,
        "file": source_base,
        "line_begin": call["range"]["begin"]["line"],
        "line_end": call["range"]["end"]["line"],
        "closure_size": closure_size,
        "const_size": const_size,
        "const_slot": n_buffers,
        "captures": captures,
        "param_name": params[0].get("name", "i"),
        "param_id": params[0]["id"],
        "body": body,
        "tg_size": 0,
    }


def analyze_kernel(call, source_base):
    lams = find_lambda_args(call)
    if len(lams) != 1:
        raise ScanError("dev.kernel(...) takes exactly one lambda", call)
    lam = lams[0]
    captures, params, body, method = analyze_closure(lam)
    if len(params) != 1 or TS.canon(params[0]["type"]["qualType"]) != "uint":
        raise ScanError("kernel lambda must take exactly one sm::uint parameter "
                        "(the thread index)", lam)
    if return_type(method) != "void":
        raise ScanError("kernel lambda must return void", lam)
    entry = f"sm_k_{stem_of(source_base)}_{call['range']['begin']['line']}"
    return make_stage(lam, captures, params, body, "kernel", entry, source_base, call)


def analyze_kernel_tg(call, source_base):
    lams = find_lambda_args(call)
    if len(lams) != 1:
        raise ScanError("dev.kernel_tg(...) takes a threadgroup size and one lambda", call)
    lit = find_first(call["inner"][1], "IntegerLiteral")
    if lit is None:
        raise ScanError("dev.kernel_tg(...): the threadgroup size must be an integer "
                        "literal (the scanner bakes it into the MSL)", call)
    tg_size = int(lit["value"])
    if not 1 <= tg_size <= 1024:
        raise ScanError(f"threadgroup size {tg_size} out of range (1..1024)", call)
    lam = lams[0]
    captures, params, body, method = analyze_closure(lam)
    if len(params) != 1 or TS.canon(params[0]["type"]["qualType"]) != "tg":
        raise ScanError("kernel_tg lambda must take exactly one sm::tg parameter", lam)
    if return_type(method) != "void":
        raise ScanError("kernel lambda must return void", lam)
    entry = f"sm_k_{stem_of(source_base)}_{call['range']['begin']['line']}"
    stage = make_stage(lam, captures, params, body, "kernel", entry, source_base, call)
    stage["tg_size"] = tg_size
    return stage


def analyze_pipeline(call, source_base):
    lams = find_lambda_args(call)
    if len(lams) != 2:
        raise ScanError("dev.pipeline(...) takes a vertex lambda and a fragment "
                        "lambda", call)
    line = call["range"]["begin"]["line"]
    stem = stem_of(source_base)

    # vertex: (sm::uint vid [, sm::uint iid]) -> Varyings
    v_caps, v_params, v_body, v_method = analyze_closure(lams[0])
    if len(v_params) not in (1, 2) or \
            any(TS.canon(pp["type"]["qualType"]) != "uint" for pp in v_params):
        raise ScanError("vertex lambda must take one sm::uint parameter (the "
                        "vertex index), or two for instanced drawing "
                        "(vertex, instance)", lams[0])
    v_ret = return_type(v_method)
    varyings = TS.canon(v_ret)
    TS.info(v_ret, lams[0])  # registers/validates the record
    if varyings not in TS.records:
        raise ScanError("vertex lambda must return a POD varyings struct", lams[0])
    rec = TS.records[varyings]
    if ("float4", "position") not in rec["fields"]:
        raise ScanError(f"varyings struct '{varyings}' needs an 'sm::float4 position' "
                        f"field (the clip-space output)", lams[0])
    rec["varyings"] = True

    # fragment: (Varyings in) -> sm::float4
    f_caps, f_params, f_body, f_method = analyze_closure(lams[1])
    if len(f_params) != 1 or TS.canon(f_params[0]["type"]["qualType"]) != varyings:
        raise ScanError(f"fragment lambda must take the vertex stage's varyings "
                        f"struct ('{varyings}') by value", lams[1])
    if TS.canon(return_type(f_method)) != "float4":
        raise ScanError("fragment lambda must return sm::float4", lams[1])

    vs = make_stage(lams[0], v_caps, v_params, v_body, "vertex",
                    f"sm_v_{stem}_{line}", source_base, call)
    if len(v_params) == 2:
        vs["param2_id"] = v_params[1]["id"]
        vs["param2_name"] = v_params[1].get("name", "iid")
    fs = make_stage(lams[1], f_caps, f_params, f_body, "fragment",
                    f"sm_f_{stem}_{line}", source_base, call)
    vs["varyings"] = fs["varyings"] = varyings
    return {"file": source_base, "line_begin": vs["line_begin"],
            "line_end": vs["line_end"], "vs": vs, "fs": fs}


# ---------------------------------------------------------------------------
# MSL transpiler
# ---------------------------------------------------------------------------

MATH_FNS = {
    "sqrt": "metal::sqrt", "sqrtf": "metal::sqrt", "rsqrt": "metal::rsqrt",
    "sin": "metal::sin", "cos": "metal::cos", "tan": "metal::tan",
    "exp": "metal::exp", "exp2": "metal::exp2",
    "log": "metal::log", "log2": "metal::log2",
    "pow": "metal::pow", "fmod": "metal::fmod",
    "fabs": "metal::abs", "fabsf": "metal::abs", "abs": "metal::abs",
    "fmin": "metal::min", "fminf": "metal::min", "min": "metal::min",
    "fmax": "metal::max", "fmaxf": "metal::max", "max": "metal::max",
    "floor": "metal::floor", "ceil": "metal::ceil", "round": "metal::round",
    "clamp": "metal::clamp", "saturate": "metal::saturate",
    "transpose": "metal::transpose",
    # sm:: geometry maps onto emitted mirrors of the host arithmetic, NOT the
    # Metal builtins — builtin dot/length summation order is unspecified, and
    # a 1-ULP difference there breaks the bit-exact CPU/GPU promise.
    "dot": "sm_dot", "cross": "sm_cross", "length": "sm_length",
    "normalize": "sm_normalize", "distance": "sm_distance", "mix": "sm_mix",
}

RT_PREAMBLE = """\
// ray tracing bridge: sm::ray / sm::hit mirrors + the intersector call
struct sm_ray { float3 origin; float3 direction; float min_t; float max_t; };
struct sm_hit { float distance; float2 bary; uint primitive; uint valid; };
inline sm_hit sm_intersect(metal::raytracing::primitive_acceleration_structure as, sm_ray r) {
    metal::raytracing::ray mr(r.origin, r.direction, r.min_t, r.max_t);
    metal::raytracing::intersector<metal::raytracing::triangle_data> it;
    auto res = it.intersect(mr, as);
    sm_hit h;
    h.valid = res.type == metal::raytracing::intersection_type::triangle ? 1u : 0u;
    h.distance = res.distance;
    h.bary = res.triangle_barycentric_coord;
    h.primitive = res.primitive_id;
    return h;
}
"""

GEOM_PREAMBLE = """\
// deterministic mirrors of the sm:: host geometry (bit-exact CPU/GPU)
inline float sm_dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
inline float sm_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float sm_dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline float sm_length(float2 v) { return metal::sqrt(sm_dot(v, v)); }
inline float sm_length(float3 v) { return metal::sqrt(sm_dot(v, v)); }
inline float sm_length(float4 v) { return metal::sqrt(sm_dot(v, v)); }
inline float2 sm_normalize(float2 v) { return v / sm_length(v); }
inline float3 sm_normalize(float3 v) { return v / sm_length(v); }
inline float4 sm_normalize(float4 v) { return v / sm_length(v); }
inline float sm_distance(float2 a, float2 b) { return sm_length(a - b); }
inline float sm_distance(float3 a, float3 b) { return sm_length(a - b); }
inline float sm_distance(float4 a, float4 b) { return sm_length(a - b); }
inline float3 sm_cross(float3 a, float3 b) { return a.yzx * b.zxy - a.zxy * b.yzx; }
inline float2 sm_mul(float2x2 m, float2 v) { return m[0] * v.x + m[1] * v.y; }
inline float3 sm_mul(float3x3 m, float3 v) { return m[0] * v.x + m[1] * v.y + m[2] * v.z; }
inline float4 sm_mul(float4x4 m, float4 v) { return m[0] * v.x + m[1] * v.y + m[2] * v.z + m[3] * v.w; }
inline float2x2 sm_mul(float2x2 a, float2x2 b) { return float2x2(sm_mul(a, b[0]), sm_mul(a, b[1])); }
inline float3x3 sm_mul(float3x3 a, float3x3 b) { return float3x3(sm_mul(a, b[0]), sm_mul(a, b[1]), sm_mul(a, b[2])); }
inline float4x4 sm_mul(float4x4 a, float4x4 b) { return float4x4(sm_mul(a, b[0]), sm_mul(a, b[1]), sm_mul(a, b[2]), sm_mul(a, b[3])); }
template <typename T>
inline T sm_mix(T a, T b, float t) { return a + (b - a) * t; }
"""

TRANSPARENT_EXPRS = {
    "ExprWithCleanups", "MaterializeTemporaryExpr",
    "ConstantExpr", "CXXBindTemporaryExpr", "FullExpr",
}

CONSTS_VAR = "sm_c"

ATOMIC_FNS = {
    "fetch_add": "atomic_fetch_add_explicit",
    "fetch_min": "atomic_fetch_min_explicit",
    "fetch_max": "atomic_fetch_max_explicit",
    "exchange": "atomic_exchange_explicit",
    "load": "atomic_load_explicit",
    "store": "atomic_store_explicit",
}


class Transpiler:
    """Emits MSL for one kernel body or one helper-function body. Tracks which
    decl ids are legal to reference (captures, parameters, locals declared so
    far) so that reaching into host state fails with a pointed error."""

    def __init__(self, kernel=None, params=(), allow_return=False):
        self.k = kernel
        self.allow_return = allow_return or \
            (kernel is not None and kernel.get("stage") in ("vertex", "fragment"))
        self.scalar_ids = set()
        self.buffer_ids = set()
        self.names = {}
        if kernel is not None:
            self.scalar_ids = {c["decl_id"] for c in kernel["captures"] if c["kind"] == "scalar"}
            self.buffer_ids = {c["decl_id"] for c in kernel["captures"] if c["kind"] == "buffer"}
            self.names = {c["decl_id"]: c["name"] for c in kernel["captures"]}
            self.names[kernel["param_id"]] = kernel["param_name"]
            if kernel.get("param2_id"):
                self.names[kernel["param2_id"]] = kernel["param2_name"]
        for pid, pname in params:
            self.names[pid] = pname
        self.known = set(self.names)  # grows as locals are declared
        self.tex_caps = {c["decl_id"]: c
                         for c in (kernel["captures"] if kernel else ())
                         if c["kind"] == "texture"}

    # -- expressions --------------------------------------------------------

    def expr(self, n):
        kind = n.get("kind")
        if kind in TRANSPARENT_EXPRS or kind == "ParenExpr":
            kids = children(n)
            if len(kids) != 1:
                raise ScanError(f"unexpected shape of {kind}", n)
            inner = self.expr(kids[0])
            return f"({inner})" if kind == "ParenExpr" else inner
        handler = getattr(self, "e_" + kind, None)
        if handler is None:
            raise ScanError(f"unsupported expression '{kind}' in GPU kernel", n)
        return handler(n)

    def e_ImplicitCastExpr(self, n):
        (operand,) = children(n)
        if n.get("castKind") == "VectorSplat":
            msl = TS.info(n["type"]["qualType"], n)[0]
            return f"{msl}({self.expr(operand)})"
        return self.expr(operand)

    def e_DeclRefExpr(self, n):
        decl = n.get("referencedDecl", {})
        decl_id = decl.get("id")
        name = decl.get("name", "?")
        if decl_id in self.scalar_ids:
            return f"{CONSTS_VAR}.{name}"
        if decl_id in self.names:
            return self.names[decl_id]
        if decl_id in self.known:
            return name  # a local declared earlier in this body
        if decl.get("kind") in ("VarDecl", "ParmVarDecl"):
            if n.get("nonOdrUseReason") == "constant":
                raise ScanError(f"'{name}' refers to an outer constant that was not "
                                f"captured — assign it to a local variable and capture "
                                f"that instead", n)
            where = "capture it" if self.k else "pass it as a parameter"
            raise ScanError(f"'{name}' is declared outside this GPU code — {where}", n)
        raise ScanError(f"reference to '{name}' ({decl.get('kind')}) is not "
                        f"supported in GPU kernels", n)

    def e_IntegerLiteral(self, n):
        suffix = "u" if "unsigned" in n.get("type", {}).get("qualType", "") else ""
        return n["value"] + suffix

    def e_FloatingLiteral(self, n):
        v = n["value"]
        if not any(c in v for c in ".eE"):
            v += ".0"
        return v + "f"  # doubles are demoted: Metal is float-only

    def e_CXXBoolLiteralExpr(self, n):
        return "true" if n.get("value") else "false"

    def e_BinaryOperator(self, n):
        lhs, rhs = children(n)
        return f"({self.expr(lhs)} {n['opcode']} {self.expr(rhs)})"

    e_CompoundAssignOperator = e_BinaryOperator

    def e_UnaryOperator(self, n):
        (operand,) = children(n)
        op = n["opcode"]
        if n.get("isPostfix"):
            return f"({self.expr(operand)}{op})"
        return f"({op}{self.expr(operand)})"

    def e_ConditionalOperator(self, n):
        cond, a, b = children(n)
        return f"({self.expr(cond)} ? {self.expr(a)} : {self.expr(b)})"

    def e_CXXOperatorCallExpr(self, n):
        kids = children(n)
        fn = find_first(kids[0], "DeclRefExpr")
        name = fn.get("referencedDecl", {}).get("name") if fn else None
        if name == "operator[]" and len(kids) == 3:
            base_type = kids[1].get("type", {}).get("qualType", "")
            if "buffer<" in base_type or "shared<" in base_type \
                    or TS.canon(base_type) in MATRIX_TYPES:
                return f"{self.expr(kids[1])}[{self.expr(kids[2])}]"
        if name == "operator=" and len(kids) == 3:  # POD copy-assignment
            return f"({self.expr(kids[1])} = {self.expr(kids[2])})"
        # sm:: matrix/vector operators exist as MSL builtins — emit verbatim,
        # EXCEPT matrix multiplies: the builtin's summation order is
        # unspecified, so those route through the deterministic sm_mul mirror.
        if name and name.startswith("operator") and len(kids) == 3:
            op = name[len("operator"):]
            lt = TS.canon(kids[1].get("type", {}).get("qualType", ""))
            rt = TS.canon(kids[2].get("type", {}).get("qualType", ""))
            if op == "*" and lt in MATRIX_TYPES and rt in TYPES:
                TS.geom_used = True
                return f"sm_mul({self.expr(kids[1])}, {self.expr(kids[2])})"
            if op in ("*", "+", "-", "/") and lt in TYPES and rt in TYPES:
                return f"({self.expr(kids[1])} {op} {self.expr(kids[2])})"
        raise ScanError(f"unsupported operator call '{name}' in GPU kernel", n)

    def e_CXXMemberCallExpr(self, n):
        kids = children(n)
        callee = kids[0]
        method = callee.get("name") if callee.get("kind") == "MemberExpr" else None
        obj = children(callee)[0] if callee.get("kind") == "MemberExpr" else None
        # Prefer the desugared spelling: accessor results come back as sugar
        # like 'elem' (shared's member typedef), not 'sm::atomic<uint>'.
        tobj = obj.get("type", {}) if obj is not None else {}
        ocanon = TS.canon(tobj.get("desugaredQualType", tobj.get("qualType", "")))
        if obj is not None and ocanon == "tg":
            if method == "barrier":
                return "threadgroup_barrier(mem_flags::mem_threadgroup)"
            raise ScanError(f"sm::tg has no GPU method '{method}'", n)
        if obj is not None and ocanon == "accel":
            if method != "intersect":
                raise ScanError(f"sm::accel has no GPU method '{method}'", n)
            if len(kids) != 2:
                raise ScanError("intersect() takes exactly one sm::ray", n)
            TS.rt_used = True
            return f"sm_intersect({self.expr(obj)}, {self.expr(kids[1])})"
        if obj is not None and ocanon.startswith("atomic"):
            if method not in ATOMIC_FNS:
                raise ScanError(f"sm::atomic has no GPU method '{method}'", n)
            args = "".join(f"{self.expr(a)}, " for a in kids[1:])
            return f"{ATOMIC_FNS[method]}(&{self.expr(obj)}, {args}memory_order_relaxed)"
        if obj is not None and ocanon == "texture2d":
            ref = find_first(obj, "DeclRefExpr")
            cap = self.tex_caps.get(ref["referencedDecl"]["id"]) if ref else None
            if cap is None:
                raise ScanError("textures must be captured by the kernel to be "
                                "used on the GPU", n)
            if method in ("width", "height"):  # MSL spells these get_*
                return f"{self.expr(obj)}.get_{method}()"
            if method == "sample":
                cap["sampled"] = True
            elif method == "read":
                cap["read"] = True
            elif method == "write":
                cap["written"] = True
            else:
                raise ScanError(f"texture2d has no GPU method '{method}'", n)
            args = ", ".join(self.expr(a) for a in kids[1:])
            return f"{self.expr(obj)}.{method}({args})"
        raise ScanError(f"method calls ('{method}') are not supported in GPU kernels", n)

    def e_MemberExpr(self, n):
        # Method calls never reach here (their CXXMemberCallExpr parent is
        # rejected), so this is always plain field access.
        if n.get("isArrow"):
            raise ScanError("'->' member access is not supported in GPU kernels", n)
        (base,) = children(n)
        if TS.canon(base.get("type", {}).get("qualType", "")) == "tg":
            # the sm::tg parameter dissolves into the builtin thread indices
            mapping = {"gid": "sm_gid", "lid": "sm_lid", "group": "sm_grp"}
            if n.get("name") in mapping:
                return mapping[n["name"]]
            raise ScanError(f"sm::tg has no member '{n.get('name')}'", n)
        if n.get("name") == "cols" \
                and TS.canon(base.get("type", {}).get("qualType", "")) in MATRIX_TYPES:
            raise ScanError("use m[i] instead of m.cols[i] inside GPU code "
                            "(MSL matrices have no .cols member)", n)
        return f"{self.expr(base)}.{n['name']}"

    def e_ExtVectorElementExpr(self, n):
        # clang's JSON dump omits the swizzle name; recover it from the source
        # text — the range's end location is exactly the accessor token.
        (base,) = children(n)
        end = n.get("range", {}).get("end", {})
        off, tok_len, path = end.get("offset"), end.get("tokLen"), end.get("file")
        if off is None or tok_len is None or not path:
            raise ScanError("cannot recover vector swizzle (is the kernel inside "
                            "a macro?)", n)
        swizzle = file_bytes(path)[off:off + tok_len].decode("utf-8", "replace")
        if not re.fullmatch(r"[xyzwrgba]{1,4}", swizzle):
            raise ScanError(f"unexpected vector accessor '{swizzle}'", n)
        return f"{self.expr(base)}.{swizzle}"

    def e_InitListExpr(self, n):
        canon = TS.canon(n["type"]["qualType"])
        msl = TS.info(n["type"]["qualType"], n)[0]
        elems = [c for c in children(n) if c["kind"] != "ImplicitValueInitExpr"]
        if canon in MATRIX_TYPES:
            # host-side the columns sit in a nested array init; unwrap it
            if len(elems) == 1 and elems[0].get("kind") == "InitListExpr":
                elems = [c for c in children(elems[0])
                         if c["kind"] != "ImplicitValueInitExpr"]
            n_cols = int(canon[-3])
            if len(elems) != n_cols:
                raise ScanError(f"initialize {canon} from all {n_cols} columns", n)
            args = ", ".join(self.expr(c) for c in elems)
            return f"{msl}({args})"
        args = ", ".join(self.expr(c) for c in elems)
        if canon in VECTOR_TYPES:
            arity = int(canon[-1])
            if len(elems) != arity:
                raise ScanError(f"initialize all {arity} components of {canon} "
                                f"(or splat from a single scalar without braces)", n)
            return f"{msl}({args})"
        return f"{msl}{{{args}}}"

    def e_CXXConstructExpr(self, n):
        kids = children(n)
        if len(kids) == 1:  # POD copy/move construction is transparent
            return self.expr(kids[0])
        if not kids:
            return f"{TS.info(n['type']['qualType'], n)[0]}{{}}"
        raise ScanError("unsupported constructor call in GPU kernel", n)

    def e_CallExpr(self, n):
        kids = children(n)
        fn = find_first(kids[0], "DeclRefExpr")
        ref = fn.get("referencedDecl", {}) if fn else {}
        name = ref.get("name")
        # Resolve the callee before touching the arguments, so unsupported
        # functions get the pointed message (not an error about their args).
        if name in MATH_FNS:
            target = MATH_FNS[name]
            if target.startswith("sm_"):
                TS.geom_used = True
        else:
            target = transpile_function(ref.get("id"), n)
            if not target:
                raise ScanError(f"call to '{name}' is not supported in GPU kernels — "
                                f"define it in this source file (value parameters "
                                f"only) or use the built-in math functions", n)
        args = ", ".join(self.expr(a) for a in kids[1:])
        return f"{target}({args})"

    def cast(self, n):
        (operand,) = children(n)
        if operand.get("kind") == "InitListExpr":
            return self.expr(operand)  # float4{...} — the init list emits the ctor
        if n.get("castKind") == "BitCast":
            raise ScanError("C-style casts between vector types are bitcasts on the "
                            "host but conversions in MSL — construct the components "
                            "explicitly instead", n)
        target = TS.info(n["type"]["qualType"], n)[0]
        return f"{target}({self.expr(operand)})"

    e_CXXFunctionalCastExpr = cast
    e_CStyleCastExpr = cast
    e_CXXStaticCastExpr = cast

    def cond(self, n):
        """Expression in a condition slot — drop the emitter's outermost
        parentheses (if/while add their own) to avoid ((a == b)) warnings."""
        s = self.expr(n)
        if s.startswith("(") and s.endswith(")"):
            depth = 0
            for i, ch in enumerate(s):
                depth += ch == "("
                depth -= ch == ")"
                if depth == 0 and i != len(s) - 1:
                    return s  # outer parens don't span the whole expression
            return s[1:-1]
        return s

    # -- statements ---------------------------------------------------------

    def stmt(self, n, indent):
        pad = "    " * indent
        kind = n.get("kind")
        if kind == "CompoundStmt":
            lines = [pad + "{"]
            for c in children(n):
                lines.extend(self.stmt(c, indent + 1))
            lines.append(pad + "}")
            return lines
        if kind == "DeclStmt":
            lines = []
            for var in children(n):
                if var["kind"] != "VarDecl":
                    raise ScanError(f"unsupported declaration '{var['kind']}' in kernel", var)
                sh = re.match(r"shared<(.+?)\s*\[(\d+)\]\s*>$",
                              TS.canon(var["type"]["qualType"]))
                if sh:  # sm::shared<float[256]> s; -> threadgroup float s[256];
                    if not (self.k and self.k.get("tg_size")):
                        raise ScanError("sm::shared requires a threadgroup kernel "
                                        "(dev.kernel_tg)", var)
                    elem = elem_msl(sh.group(1), var)
                    self.known.add(var["id"])
                    lines.append(f"{pad}threadgroup {elem} {var['name']}[{sh.group(2)}];")
                    continue
                ty = TS.info(var["type"]["qualType"], var)[0]
                init = children(var)
                text = f"{pad}{ty} {var['name']}"
                if init:
                    text += f" = {self.expr(init[-1])}"
                self.known.add(var["id"])
                lines.append(text + ";")
            return lines
        if kind == "IfStmt":
            if n.get("hasInit") or n.get("hasVar"):
                raise ScanError("if-statements with initializers are not supported yet", n)
            kids = children(n)
            cond, then = kids[0], kids[1]
            lines = [f"{pad}if ({self.cond(cond)})"]
            lines.extend(self.block(then, indent))
            if n.get("hasElse"):
                lines.append(f"{pad}else")
                lines.extend(self.block(kids[2], indent))
            return lines
        if kind == "ForStmt":
            slots = [c if isinstance(c, dict) and c.get("kind") else None
                     for c in n.get("inner", [])]
            if len(slots) != 5:
                raise ScanError("unsupported for-statement shape", n)
            init, _cond_var, cond, inc, body = slots
            init_s = "; ".join(l.strip().rstrip(";") for l in self.stmt(init, 0)) if init else ""
            cond_s = self.cond(cond) if cond else ""
            inc_s = self.expr(inc) if inc else ""
            lines = [f"{pad}for ({init_s}; {cond_s}; {inc_s})"]
            lines.extend(self.block(body, indent))
            return lines
        if kind == "WhileStmt":
            cond, body = children(n)
            lines = [f"{pad}while ({self.cond(cond)})"]
            lines.extend(self.block(body, indent))
            return lines
        if kind == "DoStmt":
            body, cond = children(n)
            lines = [f"{pad}do"]
            lines.extend(self.block(body, indent))
            lines.append(f"{pad}while ({self.cond(cond)});")
            return lines
        if kind == "ReturnStmt":
            kids = children(n)
            if kids:
                if not self.allow_return:
                    raise ScanError("kernels cannot return a value", n)
                return [pad + f"return {self.expr(kids[0])};"]
            return [pad + "return;"]
        if kind == "BreakStmt":
            return [pad + "break;"]
        if kind == "ContinueStmt":
            return [pad + "continue;"]
        if kind == "NullStmt":
            return [pad + ";"]
        # anything else must be an expression statement
        return [pad + self.expr(n) + ";"]

    def block(self, n, indent):
        """Emit a statement as a braced block (bodies of if/for/while)."""
        if n.get("kind") == "CompoundStmt":
            return self.stmt(n, indent)
        pad = "    " * indent
        return [pad + "{", *self.stmt(n, indent + 1), pad + "}"]

    # -- kernel -------------------------------------------------------------

    def emit(self):
        k = self.k
        stage = k.get("stage", "kernel")
        body = self.stmt(k["body"], 0)  # first: this infers texture access
        out = []
        scalars = [c for c in k["captures"] if c["kind"] == "scalar"]
        buffers = [c for c in k["captures"] if c["kind"] == "buffer"]
        textures = [c for c in k["captures"] if c["kind"] == "texture"]
        samplers = [c for c in k["captures"] if c["kind"] == "sampler"]
        consts_ty = f"Consts_{k['entry']}"

        if scalars:
            out.append(f"struct {consts_ty} {{")
            for c in scalars:
                out.append(f"    {c['msl']} {c['name']};")
            out.append("};")
            out.append("")

        dq = "device" if stage == "kernel" else "const device"  # stages read only
        params = [f"{dq} {c['elem']}* {c['name']} [[buffer({c['slot']})]]"
                  for c in buffers]
        for c in textures:
            if c["written"] and c["sampled"]:
                raise ScanError(f"texture '{c['name']}' is both sampled and written "
                                f"in one kernel — Metal forbids this; use two textures")
            if c["written"] and stage != "kernel":
                raise ScanError(f"texture '{c['name']}': render stages cannot write "
                                f"textures — write to the render target instead")
            acc = "read_write" if (c["written"] and c["read"]) else \
                  ("write" if c["written"] else "sample")
            c["access"] = (2 if c["written"] else 0) | (0 if acc == "write" else 1)
            params.append(f"texture2d<float, access::{acc}> {c['name']} "
                          f"[[texture({c['slot']})]]")
        for c in samplers:
            params.append(f"sampler {c['name']} [[sampler({c['slot']})]]")
        for c in k["captures"]:
            if c["kind"] != "accel":
                continue
            if stage != "kernel":
                raise ScanError(f"'{c['name']}': ray tracing captures are "
                                f"compute-kernel-only for now")
            params.append(f"metal::raytracing::primitive_acceleration_structure "
                          f"{c['name']} [[buffer({c['slot']})]]")
        if scalars:
            params.append(f"constant {consts_ty}& {CONSTS_VAR} [[buffer({k['const_slot']})]]")

        if stage == "kernel" and k.get("tg_size"):
            params.append("uint sm_gid [[thread_position_in_grid]]")
            params.append("uint sm_lid [[thread_position_in_threadgroup]]")
            params.append("uint sm_grp [[threadgroup_position_in_grid]]")
            sig = f"kernel void {k['entry']}("
        elif stage == "kernel":
            params.append(f"uint {k['param_name']} [[thread_position_in_grid]]")
            sig = f"kernel void {k['entry']}("
        elif stage == "vertex":
            if k.get("param2_id"):
                params.insert(0, f"uint {k['param2_name']} [[instance_id]]")
            params.insert(0, f"uint {k['param_name']} [[vertex_id]]")
            sig = f"vertex {k['varyings']} {k['entry']}("
        else:
            params.insert(0, f"{k['varyings']} {k['param_name']} [[stage_in]]")
            sig = f"fragment float4 {k['entry']}("

        out.append(sig)
        out.append(",\n".join("    " + p for p in params) + ")")
        out.extend(body)
        return "\n".join(out)


def transpile_function(decl_id, call_node):
    """Transpile a user helper function on first call from GPU code; returns
    its emitted name, or None if the id is not a function from the main file."""
    if decl_id in FUNCS.done:
        return FUNCS.done[decl_id]
    node = FUNCS.index.get(decl_id)
    if node is None:
        return None
    name = node["name"]
    if node["id"] in FUNCS.in_progress:
        raise ScanError(f"recursive call to '{name}' — GPU code cannot recurse", call_node)
    FUNCS.in_progress.add(node["id"])

    params = [p for p in children(node) if p["kind"] == "ParmVarDecl"]
    body = children(node)[-1]
    if body.get("kind") != "CompoundStmt":
        raise ScanError(f"unexpected body shape in '{name}'", node)
    ret_spelling = return_type(node)
    ret = "void" if ret_spelling == "void" else TS.info(ret_spelling, node)[0]

    sig, pmap = [], []
    for p in params:
        if not p.get("name"):
            raise ScanError(f"unnamed parameter in '{name}' — GPU-callable functions "
                            f"need named parameters", p)
        sig.append(f"{TS.info(p['type']['qualType'], p)[0]} {p['name']}")
        pmap.append((p["id"], p["name"]))

    t = Transpiler(params=pmap, allow_return=True)
    lines = t.stmt(body, 0)
    text = f"static {ret} {name}({', '.join(sig)})\n" + "\n".join(lines)

    FUNCS.in_progress.discard(node["id"])
    FUNCS.done[decl_id] = FUNCS.done[node["id"]] = name
    FUNCS.texts.append(text)  # after the body: callees emitted first
    CONTRIB.add(node.get("loc", {}).get("file"))
    return name


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def emit_metal(stages, path):
    # Transpile first: bodies can register additional structs (locals).
    bodies = []
    for k in stages:
        bodies.append(Transpiler(k).emit())
    parts = ["// generated by sisome-scan — do not edit",
             "#include <metal_stdlib>"]
    if TS.rt_used:
        parts.append("#include <metal_raytracing>")
    parts.extend(["using namespace metal;", ""])
    if TS.rt_used:
        parts.append(RT_PREAMBLE)
    if TS.geom_used:
        parts.append(GEOM_PREAMBLE)
    for name in TS.record_order:  # dependencies first
        parts.append(TS.msl_def(name))
        parts.append("")
    for text in FUNCS.texts:  # user helper functions, callees first
        parts.append(text)
        parts.append("")
    for body in bodies:
        parts.append(body)
        parts.append("")
    write_if_changed(path, "\n".join(parts))


CAP_KIND_IDS = {"buffer": 0, "scalar": 1, "texture": 2, "sampler": 3, "accel": 4}


def manifest_stage_lines(tag, k):
    tg = f" {k['tg_size']}" if tag == "kernel" else ""
    lines = [f"{tag} {k['entry']} {k['closure_size']} {k['const_size']} "
             f"{k['const_slot']} {len(k['captures'])}{tg}"]
    for c in k["captures"]:
        lines.append(f"cap {CAP_KIND_IDS[c['kind']]} {c['closure_off']} "
                     f"{c.get('slot', 0)} {c.get('const_off', 0)} "
                     f"{c.get('size', 0)} {c.get('access', 0)} {c['name']}")
    return lines


def emit_manifest(kernels, pipelines, path):
    """Reload sidecar: the same binding tables as the generated header, in a
    trivially parseable text form the runtime re-reads after a rescan."""
    lines = ["sisome-reload-v1"]
    for f in sorted(os.path.abspath(f) for f in CONTRIB
                    if f and os.path.basename(f) != SOURCE_BASE):
        lines.append(f"watch {f}")  # hot reload also polls these headers
    for k in kernels:
        lines.extend(manifest_stage_lines("kernel", k))
    for p in pipelines:
        lines.append("pipeline")
        lines.extend(manifest_stage_lines("stage", p["vs"]))
        lines.extend(manifest_stage_lines("stage", p["fs"]))
    write_if_changed(path, "\n".join(lines) + "\n")


def header_caps_lines(k):
    lines = [f"inline const ::sm::detail::CaptureDesc caps_{k['entry']}[] = {{"]
    for c in k["captures"]:
        kind = {"buffer": "Buffer", "scalar": "Scalar",
                "texture": "Texture", "sampler": "Sampler",
                "accel": "Accel"}[c["kind"]]
        lines.append(f"    {{ ::sm::detail::CaptureKind::{kind}, "
                     f"{c['closure_off']}u, {c.get('slot', 0)}u, {c.get('const_off', 0)}u, "
                     f"{c.get('size', 0)}u, {c.get('access', 0)}u, \"{c['name']}\" }},")
    lines.append("};")
    return lines


def header_stage_init(k):
    caps = f"caps_{k['entry']}" if k["captures"] else "nullptr"
    return (f"{{ \"{k['entry']}\", {k['closure_size']}u, {k['const_size']}u, "
            f"{k['const_slot']}u, {caps}, {len(k['captures'])}u }}")


def emit_header(kernels, pipelines, path, reload_paths):
    lines = ["// generated by sisome-scan — do not edit",
             "#pragma once",
             "#include <sisome.hpp>",
             "",
             "namespace sm_gen {",
             ""]
    for k in kernels + [s for p in pipelines for s in (p["vs"], p["fs"])]:
        if k["captures"]:
            lines.extend(header_caps_lines(k))
    lines.append("")

    kernels_ref, pipes_ref = "nullptr", "nullptr"
    if kernels:
        kernels_ref = "sm_kernels"
        lines.append("inline const ::sm::detail::KernelDesc sm_kernels[] = {")
        for k in kernels:
            caps = f"caps_{k['entry']}" if k["captures"] else "nullptr"
            lines.append(f"    {{ \"{k['entry']}\", \"{k['file']}\", "
                         f"{k['line_begin']}u, {k['line_end']}u, {k['closure_size']}u, "
                         f"{k['const_size']}u, {k['const_slot']}u, {caps}, "
                         f"{len(k['captures'])}u, {k['tg_size']}u }},")
        lines.append("};")
    if pipelines:
        pipes_ref = "sm_pipelines"
        lines.append("inline const ::sm::detail::PipelineDesc sm_pipelines[] = {")
        for p in pipelines:
            lines.append(f"    {{ \"{p['file']}\", {p['line_begin']}u, {p['line_end']}u,")
            lines.append(f"      {header_stage_init(p['vs'])},")
            lines.append(f"      {header_stage_init(p['fs'])} }},")
        lines.append("};")
    lines.append("")
    if kernels or pipelines:
        manifest, metal, source, rescan = (json.dumps(p) for p in reload_paths)
        lines.append(f"inline const ::sm::detail::ReloadInfo sm_reload{{")
        lines.append(f"    {manifest}, {metal}, {source}, {rescan}}};")
        lines.append(f"inline const ::sm::detail::AutoRegister sm_autoreg{{"
                     f" {kernels_ref}, {len(kernels)}, {pipes_ref}, {len(pipelines)}, "
                     f"&sm_reload }};")
    lines.append("")
    lines.append("}  // namespace sm_gen")
    write_if_changed(path, "\n".join(lines) + "\n")


def write_if_changed(path, content):
    if os.path.exists(path):
        with open(path) as f:
            if f.read() == content:
                return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-header", required=True)
    ap.add_argument("--out-metal", required=True)
    ap.add_argument("--out-reload", default=None,
                    help="reload manifest path (default: <out-metal>.reload)")
    ap.add_argument("--out-depfile", default=None,
                    help="write a make-style depfile listing included headers")
    ap.add_argument("clang_args", nargs="*",
                    help="flags after '--' are forwarded to clang")
    args = ap.parse_args()
    args.source = os.path.abspath(args.source)  # stable paths in the AST
    if args.out_reload is None:
        args.out_reload = args.out_metal + ".reload"

    source_base = os.path.basename(args.source)
    try:
        global TS, FUNCS, SOURCE_BASE
        CONTRIB.clear()
        FILE_BYTES.clear()
        SOURCE_BASE = source_base
        ast = dump_ast(args.source, args.clang_args)
        normalize_locations(ast)
        TS = TypeSystem(collect_records(ast, source_base))
        FUNCS = FunctionRegistry(collect_functions(ast, source_base))
        kernels = [analyze_kernel(c, source_base)
                   for c in find_calls(ast, source_base, "kernel")]
        kernels += [analyze_kernel_tg(c, source_base)
                    for c in find_calls(ast, source_base, "kernel_tg")]
        kernels.sort(key=lambda k: k["line_begin"])  # registration order = file order
        pipelines = [analyze_pipeline(c, source_base)
                     for c in find_calls(ast, source_base, "pipeline")]

        # overlapping line ranges would make runtime call-site matching ambiguous
        sites = sorted(kernels + pipelines, key=lambda s: s["line_begin"])
        for a, b in zip(sites, sites[1:]):
            if b["line_begin"] <= a["line_end"]:
                raise ScanError(f"GPU call sites at lines {a['line_begin']} and "
                                f"{b['line_begin']} overlap — put each "
                                f"dev.kernel/pipeline(...) call on its own lines")

        stages = kernels + [s for p in pipelines for s in (p["vs"], p["fs"])]
        emit_metal(stages, args.out_metal)
        emit_manifest(kernels, pipelines, args.out_reload)
        # The rescan command lets the runtime re-derive GPU code from an
        # edited source file at runtime (hot reload).
        rescan = " ".join(shlex.quote(a) for a in [
            sys.executable, os.path.abspath(__file__),
            "--source", os.path.abspath(args.source),
            "--out-header", os.path.abspath(args.out_header),
            "--out-metal", os.path.abspath(args.out_metal),
            "--out-reload", os.path.abspath(args.out_reload),
            "--", *args.clang_args])
        emit_header(kernels, pipelines, args.out_header,
                    (os.path.abspath(args.out_reload), os.path.abspath(args.out_metal),
                     os.path.abspath(args.source), rescan))
        names = [k["entry"] for k in kernels] + \
                [f"{p['vs']['entry']}+{p['fs']['entry']}" for p in pipelines]
        print(f"sisome-scan: {source_base}: {len(kernels)} kernel(s), "
              f"{len(pipelines)} pipeline(s): " + ", ".join(names))
        if args.out_depfile:
            subprocess.run(["xcrun", "clang++", *args.clang_args, "-MM",
                            "-MT", args.out_header, "-MF", args.out_depfile,
                            args.source], capture_output=True)
    except ScanError as e:
        located = getattr(e, "located", False) or str(e).startswith(":")
        msg = f"{source_base}{e}" if str(e).startswith(":") else str(e)
        sys.stderr.write(f"{msg}\n" if located else f"sisome-scan error: {msg}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
