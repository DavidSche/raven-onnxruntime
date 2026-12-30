#!/usr/bin/env python3
"""M0: capture exact Windows CUDA/cuDNN/ORT DLL and driver version evidence.

All paths are repo-relative or resolved from environment variables / PATH.
Overrides:
  RAVEN_VLM_M0_OUT      output directory (default: <repo>/../_vlm_m0/output)
  RAVEN_ORT_LIB_PATH    full path to onnxruntime.dll (optional)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PARENT = REPO.parent
OUT = Path(os.environ.get("RAVEN_VLM_M0_OUT", str(PARENT / "_vlm_m0" / "output"))) / "environment_evidence.json"


def find_ort_lib() -> Path:
    env = os.environ.get("RAVEN_ORT_LIB_PATH")
    if env:
        p = Path(env)
        return p.parent if p.suffix.lower() == ".dll" else p
    matches = sorted((PARENT / "lib").glob("onnxruntime-win-x64-gpu_cuda13-*"))
    if matches:
        return matches[0] / "lib"
    return PARENT / "lib" / "onnxruntime-win-x64-gpu_cuda13-1.32.0" / "lib"


def find_cuda_file(name: str) -> Path | None:
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        candidate = Path(entry.strip('"')) / name
        if candidate.is_file():
            return candidate
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        for sub in ("bin/x64", "bin"):
            p = Path(cuda_path) / sub / name
            if p.is_file():
                return p
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_versions(paths: list[Path]) -> list[dict]:
    ps_paths = ",".join(
        ("'" + str(p).replace("'", "''") + "'") if p else "''" for p in paths
    )
    script = f"""
$paths = @({ps_paths})
$out = foreach ($p in $paths) {{
  if ($p -and (Test-Path $p)) {{
    $i = Get-Item $p
    [pscustomobject]@{{
      path=$p
      bytes=$i.Length
      file_version=$i.VersionInfo.FileVersion
      product_version=$i.VersionInfo.ProductVersion
    }}
  }} else {{ [pscustomobject]@{{path=$p; missing=$true}} }}
}}
$out | ConvertTo-Json -Depth 4
"""
    raw = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", script], text=True, encoding="utf-8"
    )
    return json.loads(raw)


def run_cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # pragma: no cover - environment probe
        return f"<error: {exc}>"


def main() -> int:
    ort_lib = find_ort_lib()
    torch_lib = Path(sysconfig.get_paths()["purelib"]) / "torch" / "lib"
    cudart = find_cuda_file("cudart64_13.dll")
    cudnn = find_cuda_file("cudnn64_9.dll")
    nvcc = find_cuda_file("nvcc.exe")
    nvidia_smi = shutil.which("nvidia-smi")
    paths = [
        ort_lib / "onnxruntime.dll",
        ort_lib / "onnxruntime_providers_cuda.dll",
        ort_lib / "onnxruntime_providers_shared.dll",
        ort_lib / "onnxruntime_providers_tensorrt.dll",
        cudart,
        cudnn,
        torch_lib / "cudnn64_9.dll",
        torch_lib / "cudart64_13.dll",
    ]
    info = file_versions([p for p in paths if p is not None])
    for item in info:
        if not item.get("missing"):
            item["sha256"] = sha256(Path(item["path"]))

    evidence = {
        "note": (
            "ORT Go probe process is pure Go and resolves cudnn64_9/cudart64_13 from PATH; "
            "the PyTorch venv loads its bundled torch/lib copies when importing torch."
        ),
        "resolved": {
            "ort_lib": str(ort_lib),
            "cudart64_13": str(cudart) if cudart else None,
            "cudnn64_9": str(cudnn) if cudnn else None,
            "torch_lib": str(torch_lib),
            "nvcc": str(nvcc) if nvcc else None,
            "nvidia_smi": nvidia_smi,
        },
        "dlls": info,
        "where": [
            line
            for line in run_cmd(
                ["cmd", "/c", "where cudart64_13.dll & where cudnn64_9.dll & where nvcc.exe"]
            ).splitlines()
            if line.strip() and not line.startswith("INFO:")
        ],
        "nvcc_version": run_cmd([str(nvcc), "--version"]) if nvcc else "<nvcc not found>",
        "nvidia_smi_query": run_cmd(
            [
                nvidia_smi or "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ]
        ),
        "nvidia_smi_version": run_cmd([nvidia_smi or "nvidia-smi", "--version"]),
        "env": {
            "CUDA_PATH": os.environ.get("CUDA_PATH"),
            "RAVEN_ORT_LIB_PATH": os.environ.get("RAVEN_ORT_LIB_PATH"),
        },
    }
    OUT.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    print(json.dumps(evidence, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
