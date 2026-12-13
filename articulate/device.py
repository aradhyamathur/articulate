"""Compute device selection: GPU (CUDA) by default, CPU as fallback.

Only the 2D pose network runs through this (ONNX Runtime): it dominates the
runtime of joint detection (~1 s/image on CPU vs ~50 ms on an RTX GPU, with
keypoints identical to < 1 px).  Rendering already uses the GPU through EGL;
segmentation / booleans / validation are CPU (scipy, manifold3d) and take
seconds, so they are not worth a GPU array dependency."""
from __future__ import annotations

_cache = {}


def cuda_available() -> bool:
    """True if ONNX Runtime can actually create CUDA sessions here."""
    if "cuda" not in _cache:
        ok = False
        try:
            import onnxruntime as ort

            try:  # onnxruntime-gpu >= 1.21: load CUDA/cuDNN from the pip wheels
                ort.preload_dlls()
            except Exception:
                pass
            ok = "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            ok = False
        _cache["cuda"] = ok
    return _cache["cuda"]


def resolve_device(pref: str = "auto", log=None) -> str:
    """'auto' -> 'cuda' if usable else 'cpu'; 'cuda' falls back to 'cpu' with a
    warning; 'cpu' stays 'cpu'."""
    pref = (pref or "auto").lower()
    if pref == "cpu":
        return "cpu"
    if cuda_available():
        return "cuda"
    if log and pref == "cuda":
        log("  WARNING: CUDA requested but not usable (install onnxruntime-gpu[cuda,cudnn]); using CPU")
    return "cpu"
