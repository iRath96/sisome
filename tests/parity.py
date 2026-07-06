#!/usr/bin/env python3
"""Scanner parity: the libTooling scanner and the Python reference must emit
equivalent outputs for every example — identical manifests, identical
generated headers (modulo the embedded ReloadInfo paths), and identical MSL
modulo float literal spelling (both spellings must parse to the same value).

Usage: parity.py <sisome-scan-binary> <repo-root> [extra clang args...]
"""

import concurrent.futures
import glob
import os
import re
import subprocess
import sys
import tempfile

FLOAT_RE = re.compile(r"^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?f$")


def tokens_equal(a, b):
    if a == b:
        return True
    if FLOAT_RE.match(a) and FLOAT_RE.match(b):
        return float(a[:-1]) == float(b[:-1])
    return False


def msl_equal(a, b):
    ta = re.findall(r"[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?f|\S", a)
    tb = re.findall(r"[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?f|\S", b)
    return len(ta) == len(tb) and all(tokens_equal(x, y) for x, y in zip(ta, tb))


def strip_reload(header):
    return "\n".join(l for l in header.splitlines()
                     if "sm_reload" not in l and not l.strip().startswith('"'))


def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{proc.stderr}")


def check_example(binary, root, extra, tmp, src):
    name = os.path.basename(os.path.dirname(src))
    py, cc = os.path.join(tmp, name + "_py"), os.path.join(tmp, name + "_cc")
    include = os.path.join(root, "include")
    run([sys.executable, os.path.join(root, "tools", "sisome_scan.py"),
         "--source", src, "--out-header", py + ".h", "--out-metal", py + ".metal",
         "--out-reload", py + ".reload", "--", "-std=c++20", f"-I{include}"])
    run([binary, "--source", src, "--out-header", cc + ".h", "--out-metal",
         cc + ".metal", "--out-reload", cc + ".reload", "--", "-std=c++20",
         f"-I{include}", *extra])
    problems = []
    if open(py + ".reload").read() != open(cc + ".reload").read():
        problems.append("manifest differs")
    if not msl_equal(open(py + ".metal").read(), open(cc + ".metal").read()):
        problems.append("MSL differs")
    if strip_reload(open(py + ".h").read()) != strip_reload(open(cc + ".h").read()):
        problems.append("generated header differs")
    return name, problems


def main():
    binary, root, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    sources = sorted(glob.glob(os.path.join(root, "examples", "*", "main.cpp")))
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(check_example, binary, root, extra, tmp, s)
                    for s in sources]
            for f in futs:
                name, problems = f.result()
                if problems:
                    failures.append(f"{name}: {', '.join(problems)}")
                print(f"parity: {name}: {'FAIL' if problems else 'ok'}")
    for f in failures:
        print("FAIL", f)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
