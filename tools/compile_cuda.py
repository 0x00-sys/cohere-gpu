"""Compile kernels/cuda/cohere.cu into embeddable PTX modules (sm_80 and sm_75) using NVRTC.

Works with either `nvidia-cuda-nvrtc-cu12` / `torch` in the Python venv or a system CUDA Toolkit.
End users do not need to run this; precompiled PTX is checked into kernels/cuda/.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


def find_nvrtc() -> tuple[ctypes.CDLL, list[str]]:
    site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
    lib_candidates = [
        site / "cuda_nvrtc" / "lib" / "libnvrtc.so.12",
        site / "cu13" / "lib" / "libnvrtc.so.13",
        Path("/usr/local/cuda/lib64/libnvrtc.so"),
    ]
    inc_candidates = [
        site / "cuda_nvrtc" / "include",
        site / "cuda_nvcc" / "include",
        site / "cu13" / "include",
        Path("/usr/local/cuda/include"),
    ]
    if cuda_path := os.environ.get("CUDA_PATH"):
        p = Path(cuda_path)
        inc_candidates.insert(0, p / "include")
        for dll in sorted((p / "bin").glob("nvrtc64_*.dll"), reverse=True):
            lib_candidates.insert(0, dll)

    includes = [str(p) for p in inc_candidates if p.exists()]
    for cand in lib_candidates:
        if cand.exists():
            # Ensure sibling builtins shared lib can be located by libnvrtc
            lib_dir = str(cand.parent)
            if os.name == "nt":
                os.add_dll_directory(lib_dir)
            else:
                ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
            return ctypes.CDLL(str(cand)), includes

    raise RuntimeError("libnvrtc not found (install nvidia-cuda-nvrtc-cu12 or CUDA Toolkit)")


def compile_ptx(nvrtc: ctypes.CDLL, src_bytes: bytes, arch: str, includes: list[str]) -> bytes:
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"cohere.cu", 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")

    opts = [
        f"--gpu-architecture={arch}".encode(),
        b"--use_fast_math",
        b"--std=c++17",
        b"-default-device",
    ] + [f"-I{inc}".encode() for inc in includes]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)

    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
    log_size = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
    if log_size.value > 1:
        log = ctypes.create_string_buffer(log_size.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        text = log.value.decode("utf-8", errors="replace").strip()
        if text:
            print(f"[{arch}] nvrtc log:\n{text}")
    if rc != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"nvrtcCompileProgram({arch}) failed with code {rc}")

    ptx_size = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
    ptx = ctypes.create_string_buffer(ptx_size.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx.raw[: ptx_size.value - 1]  # strip trailing NUL


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "kernels" / "cuda" / "cohere.cu").read_bytes()
    cond_src = (root / "kernels" / "cuda" / "cohere_cond.cu").read_bytes()
    nvrtc, includes = find_nvrtc()
    print(f"includes: {includes}")

    for arch, name in (("compute_80", "cohere_sm80.ptx"), ("compute_75", "cohere_sm75.ptx")):
        ptx = compile_ptx(nvrtc, src, arch, includes)
        out = root / "kernels" / "cuda" / name
        out.write_bytes(ptx)
        print(f"wrote {out} ({len(ptx) / 1024:.1f} KiB)")

    for arch, name in (("compute_80", "cohere_cond_sm80.ptx"), ("compute_75", "cohere_cond_sm75.ptx")):
        ptx = compile_ptx(nvrtc, cond_src, arch, includes)
        out = root / "kernels" / "cuda" / name
        out.write_bytes(ptx)
        print(f"wrote {out} ({len(ptx) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
