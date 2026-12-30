#!/usr/bin/env python3
"""Build the ONNX Runtime multi-DLL compatibility matrix report.

For every onnxruntime DLL discovered under --lib-root this script:
1. probes the reported ORT version and negotiated C API version via ortprobe;
2. runs the full pure-Go ./ort binding test suite against that DLL;
3. checks the VLM manifest runtime_compat gate with the real model:
   - DLLs older than manifest min_ort_version must be rejected by vlm.New with
     the typed min_ort_version error (TestRealModelRuntimeCompatRejectBelowMinORT);
   - DLLs at/above min_ort_version must load the real fp16 model and pass one
     CPU-only golden generation case (TestRealModelExecutionPolicies/
     cpu_only_never_loads_cuda_provider).

The report is validated by tools/vlm_m5/ortmatrixcheck in CI. This script
requires the repo-sibling ORT DLL directory and the local model artifact; it is
not part of the pure-Go CI test suite.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMA = "m5-ort-dll-matrix-v1"
TOOL = "tools/vlm_m5/11_ort_dll_matrix.py"
PROBE = "tools/vlm_m5/ortprobe"
DEFAULT_LIB_ROOT = "../lib"
DEFAULT_MODEL_DIR = "models/vlm/wevisone-vl-2b-onnx"
DEFAULT_VARIANT = "fp16"
REJECT_TEST = "TestRealModelRuntimeCompatRejectBelowMinORT"
ALLOW_TEST = "TestRealModelExecutionPolicies/cpu_only_never_loads_cuda_provider"
SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_path(value: str, root: Path) -> Path:
    p = Path(value)
    if not p.is_absolute():
        p = root / p
    return p.resolve()


def logical_path(value: str, root: Path) -> Path:
    """Return an absolute path without resolving directory symlinks.

    The repository's models/ directory may be a symlink/junction to a shared
    sibling artifact tree; report paths must stay repo-relative while file
    access still works through the link.
    """
    p = Path(value)
    if not p.is_absolute():
        p = root / p
    return Path(os.path.normpath(os.path.abspath(p)))


def parse_semver(text: str) -> tuple[int, int, int]:
    m = SEMVER_RE.fullmatch(text.strip())
    if not m:
        raise ValueError(f"invalid semantic version: {text!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_command(cmd: list[str], env: dict[str, str], cwd: Path, timeout: int) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", errors="replace")
        return 124, out + f"\nTIMEOUT after {timeout}s\n"


def failed_test_names(output: str) -> list[str]:
    names = []
    seen = set()
    for line in output.splitlines():
        m = re.match(r"^--- FAIL: (\S+)", line)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            names.append(m.group(1))
    return names


def last_error_line(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        return "command failed without output"
    return lines[-1][:500]


def base_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CGO_ENABLED"] = "0"
    for key in (
        "RAVEN_ORT_LIB_PATH",
        "RAVEN_ORT_STATIC_MODEL",
        "RAVEN_VLM_MODEL_DIR",
        "RAVEN_VLM_POLICY",
        "RAVEN_VLM_VARIANT",
        "RAVEN_VLM_SKIP_HASH",
        "RAVEN_VLM_ALLOW_UNVERIFIED",
        "RAVEN_VLM_EXPECT_RUNTIME_REJECT",
    ):
        env.pop(key, None)
    return env


def go_env_info(root: Path, env: dict[str, str]) -> tuple[str, str, str]:
    code, out = run_command(["go", "version"], env, root, 60)
    if code != 0:
        raise RuntimeError(f"go version failed: {out.strip()}")
    go_version = out.strip()
    code, out = run_command(["go", "env", "-json", "GOOS", "GOARCH"], env, root, 60)
    if code != 0:
        raise RuntimeError(f"go env failed: {out.strip()}")
    info = json.loads(out)
    return go_version, info["GOOS"], info["GOARCH"]


def build_probe(root: Path, env: dict[str, str], tmp: Path) -> Path:
    name = "ortprobe.exe" if sys.platform == "win32" else "ortprobe"
    target = tmp / name
    code, out = run_command(["go", "build", "-o", str(target), "./" + PROBE], env, root, 180)
    if code != 0:
        raise RuntimeError(f"build ortprobe failed: {out.strip()}")
    return target


def probe_dll(probe: Path, dll: Path, root: Path, env: dict[str, str]) -> dict:
    code, out = run_command([str(probe), "-lib", str(dll)], env, root, 60)
    if code != 0:
        raise RuntimeError(f"ortprobe failed for {dll}: {out.strip()}")
    lines = [line for line in out.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"ortprobe produced no output for {dll}")
    try:
        res = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ortprobe output is not JSON for {dll}: {lines[-1]!r}") from exc
    for key in ("version", "api_version", "alive"):
        if key not in res:
            raise RuntimeError(f"ortprobe result missing {key}: {res}")
    if not res["alive"]:
        raise RuntimeError(f"ortprobe engine not alive for {dll}")
    return res


def run_vlm_compat(root: Path, dll: Path, model_dir: Path, variant: str, expected: str, env: dict[str, str]) -> tuple[bool, str, str]:
    vlm_env = dict(env)
    vlm_env["RAVEN_ORT_LIB_PATH"] = str(dll)
    vlm_env["RAVEN_VLM_MODEL_DIR"] = str(model_dir)
    vlm_env["RAVEN_VLM_VARIANT"] = variant
    vlm_env["RAVEN_VLM_SKIP_HASH"] = "1"
    if expected == "reject_below_min":
        vlm_env["RAVEN_VLM_EXPECT_RUNTIME_REJECT"] = "1"
        test_name = REJECT_TEST
        cmd = ["go", "test", "-count=1", "-v", "-run", f"^{test_name}$", "./vision/vlm"]
        pass_marker = re.compile(r"^\s*--- PASS: " + re.escape(test_name) + r" \(", re.MULTILINE)
    else:
        test_name = ALLOW_TEST
        cmd = [
            "go",
            "test",
            "-count=1",
            "-v",
            "-run",
            "TestRealModelExecutionPolicies/cpu_only_never_loads_cuda_provider",
            "./vision/vlm",
        ]
        pass_marker = re.compile(
            r"^\s*--- PASS: TestRealModelExecutionPolicies/cpu_only_never_loads_cuda_provider \(",
            re.MULTILINE,
        )
    code, out = run_command(cmd, vlm_env, root, 600)
    if code != 0:
        return False, test_name, "VLM compatibility test failed: " + last_error_line(out)
    if not pass_marker.search(out):
        return False, test_name, "expected VLM compatibility PASS marker not found (test skipped or not run)"
    return True, test_name, ""


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ONNX Runtime DLL compatibility matrix report")
    parser.add_argument("--lib-root", default=DEFAULT_LIB_ROOT, help="directory containing onnxruntime-* DLL folders")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="VLM model directory containing manifest.json")
    parser.add_argument("--variant", default=DEFAULT_VARIANT, help="manifest variant for VLM compatibility test")
    parser.add_argument("--out", required=True, help="output JSON report path")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    root = repo_root()
    lib_root = resolve_path(args.lib_root, root)
    model_dir = logical_path(args.model_dir, root)
    out_path = resolve_path(args.out, root)

    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"ort-matrix: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        compat = manifest["vlm"]["runtime_compat"]
        min_version = str(compat["min_ort_version"])
        min_semver = parse_semver(min_version)
        required_api = int(compat["ort_api_version"])
        graph_contract = int(manifest["vlm"]["graph_contract_version"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ort-matrix: invalid manifest {manifest_path}: {exc}", file=sys.stderr)
        return 2
    try:
        manifest_rel = manifest_path.relative_to(root).as_posix()
    except ValueError:
        print("ort-matrix: model directory must be inside the repository", file=sys.stderr)
        return 2
    if not lib_root.is_dir():
        print(f"ort-matrix: lib root not found: {lib_root}", file=sys.stderr)
        return 2
    dlls = sorted(lib_root.glob("onnxruntime-*/lib/onnxruntime.dll"))
    if not dlls:
        print(f"ort-matrix: no onnxruntime-*/lib/onnxruntime.dll under {lib_root}", file=sys.stderr)
        return 2
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.variant):
        print(f"ort-matrix: invalid variant {args.variant!r}", file=sys.stderr)
        return 2

    env = base_env()
    try:
        go_version, goos, goarch = go_env_info(root, env)
        manifest_sha = sha256_file(manifest_path)
        entries = []
        any_failed = False
        with tempfile.TemporaryDirectory(prefix="raven-ort-matrix-") as tmpdir:
            probe = build_probe(root, env, Path(tmpdir))
            for dll in dlls:
                rel = dll.relative_to(lib_root).as_posix()
                probed = probe_dll(probe, dll, root, env)
                reported_version = str(probed["version"])
                reported_api = int(probed["api_version"])
                try:
                    reported_semver = parse_semver(reported_version)
                except ValueError as exc:
                    raise RuntimeError(f"unexpected ONNX Runtime version {reported_version!r} from {rel}: {exc}") from exc
                expected = "reject_below_min" if reported_semver < min_semver else "allow"

                ort_env = dict(env)
                ort_env["RAVEN_ORT_LIB_PATH"] = str(dll)
                code, ort_out = run_command(["go", "test", "-count=1", "./ort"], ort_env, root, 300)
                ort_failed_names = failed_test_names(ort_out)
                ort_passed = code == 0
                ort_error = ""
                if not ort_passed and not ort_failed_names:
                    ort_error = last_error_line(ort_out)
                if not ort_passed:
                    any_failed = True

                vlm_passed, vlm_test, vlm_error = run_vlm_compat(root, dll, model_dir, args.variant, expected, env)
                if not vlm_passed:
                    any_failed = True

                ort_tests: dict = {
                    "package": "./ort",
                    "passed": ort_passed,
                    "failed_tests": ort_failed_names,
                }
                if ort_error:
                    ort_tests["error"] = ort_error
                vlm_compat: dict = {
                    "expected": expected,
                    "test": vlm_test,
                    "passed": vlm_passed,
                }
                if vlm_error:
                    vlm_compat["error"] = vlm_error
                entries.append(
                    {
                        "dll": rel,
                        "sha256": sha256_file(dll),
                        "reported_version": reported_version,
                        "reported_api_version": reported_api,
                        "ort_tests": ort_tests,
                        "vlm_compat": vlm_compat,
                    }
                )
                status = "PASS" if ort_passed and vlm_passed else "FAIL"
                print(
                    f"ort-matrix: {status} {reported_version} api={reported_api} dll={rel} "
                    f"ort={ort_passed} vlm={expected}:{vlm_passed}",
                    flush=True,
                )

        entries.sort(key=lambda e: (parse_semver(e["reported_version"]), e["dll"]))
        summary = {
            "total": len(entries),
            "passed": sum(1 for e in entries if e["ort_tests"]["passed"] and e["vlm_compat"]["passed"]),
            "allow": sum(1 for e in entries if e["vlm_compat"]["expected"] == "allow"),
            "reject_below_min": sum(1 for e in entries if e["vlm_compat"]["expected"] == "reject_below_min"),
        }
        report = {
            "schema": SCHEMA,
            "tool": TOOL,
            "probe": PROBE,
            "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "go_version": go_version,
            "goos": goos,
            "goarch": goarch,
            "manifest": {
                "path": manifest_rel,
                "sha256": manifest_sha,
                "graph_contract_version": graph_contract,
                "min_ort_version": min_version,
                "ort_api_version": required_api,
            },
            "vlm_variant": args.variant,
            "entries": entries,
            "summary": summary,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(
            f"ort-matrix: wrote {out_path} entries={summary['total']} passed={summary['passed']} "
            f"allow={summary['allow']} reject_below_min={summary['reject_below_min']}"
        )
        return 1 if any_failed else 0
    except (RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"ort-matrix: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
