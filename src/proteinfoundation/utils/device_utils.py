"""Backend-agnostic device selection for Proteina-Complexa.

Upstream the codebase assumes an NVIDIA CUDA GPU: it hard-asserts
``torch.cuda.is_available()``, calls ``.cuda()`` directly and defaults to
``bf16-mixed`` precision.  This module centralises device handling so the same
code runs on:

==============  ==================================================================
Backend         Notes
==============  ==================================================================
``cuda``        NVIDIA.  Unchanged behaviour, still the default when present.
``rocm``        AMD via HIP.  PyTorch's ROCm build masquerades as ``torch.cuda``,
                so tensors still use ``cuda`` device strings; only capability
                reporting differs.
``directml``    AMD/Intel/Qualcomm via DirectML (Windows and WSL2).  The only
                route to a *consumer* AMD GPU such as an RX 6800 under Windows,
                because AMD's ROCm WSL support covers RDNA3/RDNA4 only.
``mps``         Apple silicon.
``cpu``         Always available.
==============  ==================================================================

Selection order is ``cuda/rocm -> directml -> mps -> cpu`` and can be overridden
with the ``COMPLEXA_DEVICE`` environment variable (``auto``, ``cuda``, ``rocm``,
``directml``, ``mps``, ``cpu``, or an explicit string like ``cuda:1``).

DirectML output is verified against the CPU: on the shipped 7V11 ligand target
(400 steps, three samples) both produce mean CA-CA 3.797-3.807 A with 0/299
backbone bonds out of tolerance and no clashes, agreeing sample for sample.

DirectML defects this module absorbs
------------------------------------
All were found by running the model on an RX 6800, not from documentation.
The first is silent corruption rather than a crash, which is why the fix is
applied globally instead of at the call sites.

* **``float * bool`` returns bool and discards the values.**  ``x * mask[...,
  None]`` is the masking idiom used throughout the flow matcher and feature
  factories, so this destroyed coordinates at the first mask with nothing
  raised.  :func:`_install_directml_compat` repairs multiplication itself.
* **``torch.eye(device=...)`` returns an empty tensor**, and the next operation
  on it dies with ``std::system_error``.  Use :func:`eye`.
* **``F.one_hot`` and ``Tensor.scatter_add_`` are broken.**  Use :func:`one_hot`
  and :mod:`proteinfoundation.utils.scatter_utils`.
* **Mixed-dtype ``torch.where`` segfaults**, e.g. guarding an int64 count with a
  float scalar.
* **``torch.inference_mode`` is unsafe** -- operating on a view of a batch
  tensor inside it raises "Cannot set version_counter for inference tensor".
  Use :func:`inference_context`.
* **bfloat16 aborts the process** in native code, so it cannot be caught in
  Python.  :func:`autocast_dtype` and :func:`resolve_precision` never hand bf16
  to DirectML.
* **``torch.linalg`` decompositions fail or segfault** (``svd``, ``det``,
  ``inv``, ``eigh``, ``solve`` and friends).  They are patched to run on the
  CPU and return to the device; the matrices involved are tiny.
* **More native crashes, all patched in place** so third-party code (RF3,
  LigandMPNN) is covered too: ``isnan`` on anything but float32, ``einsum``
  patterns it cannot map, ``unique`` on narrow integers (silently empty),
  ``cross``, ``scatter_``, ``layer_norm`` on rank >= 5 or over several dims,
  ``cdist`` (wrong shape), in-place writes through sliced views (silently
  dropped), and ``torch.load(map_location=dml)``.
* **There is no ``torch.cuda`` module**, so cache and synchronise helpers are
  guarded.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import Any

import torch
from loguru import logger

__all__ = [
    "BACKEND_CPU",
    "BACKEND_CUDA",
    "BACKEND_DIRECTML",
    "BACKEND_MPS",
    "BACKEND_ROCM",
    "autocast_dtype",
    "cpu_fallback",
    "describe_device",
    "device_arg_for_lightning",
    "empty_cache",
    "eye",
    "get_backend",
    "get_device",
    "inference_context",
    "is_gpu_available",
    "log_device_banner",
    "one_hot",
    "require_gpu",
    "resolve_precision",
    "supports_bfloat16",
    "synchronize",
    "to_device",
]

BACKEND_CUDA = "cuda"
BACKEND_ROCM = "rocm"
BACKEND_DIRECTML = "directml"
BACKEND_MPS = "mps"
BACKEND_CPU = "cpu"

_ENV_VAR = "COMPLEXA_DEVICE"

# Backends whose tensors are addressed with a "cuda" device string. PyTorch's
# ROCm build reuses the entire torch.cuda namespace, so ROCm belongs here.
_CUDA_LIKE = (BACKEND_CUDA, BACKEND_ROCM)


def _directml_module():
    """Import ``torch_directml`` if installed, else ``None``."""
    try:
        import torch_directml

        return torch_directml
    except Exception:  # pragma: no cover - import guard
        return None


def _torch_cuda_usable() -> bool:
    """True when torch reports a usable CUDA/HIP device.

    ``torch.cuda.is_available()`` can raise on broken driver installs, so this
    is defensive rather than a bare call.
    """
    try:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:  # pragma: no cover - driver weirdness
        return False


def _is_rocm_build() -> bool:
    """True when the installed torch was built against ROCm/HIP."""
    return getattr(torch.version, "hip", None) is not None


def _mps_usable() -> bool:
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:  # pragma: no cover
        return False


def _resolve_backend() -> str:
    """Resolve the backend to use: one of the ``BACKEND_*`` constants.

    Honours ``COMPLEXA_DEVICE``. An explicit request for an unavailable backend
    is a hard error rather than a silent downgrade -- a benchmark that quietly
    ran on the CPU would be worse than a crash.
    """
    requested = os.environ.get(_ENV_VAR, "auto").strip().lower()

    if requested not in ("", "auto"):
        base = requested.split(":", 1)[0]
        if base in _CUDA_LIKE:
            if not _torch_cuda_usable():
                raise RuntimeError(
                    f"{_ENV_VAR}={requested!r} but torch reports no CUDA/HIP device. "
                    "Check the driver and that torch was built for your GPU."
                )
            return BACKEND_ROCM if _is_rocm_build() else BACKEND_CUDA
        if base == BACKEND_DIRECTML:
            dml = _directml_module()
            if dml is None or dml.device_count() == 0:
                raise RuntimeError(
                    f"{_ENV_VAR}={requested!r} but torch_directml is unavailable or sees no device. "
                    "Install it with `pip install torch-directml` (requires torch 2.4.1)."
                )
            logger.info(
                "DirectML backend selected. Output matches CPU on the shipped 7V11 target "
                "(mean CA-CA 3.797-3.807 A, no bad backbone bonds), but it is less widely "
                "exercised than CUDA/ROCm -- validate long runs with "
                "script_utils/gpu_time/validate_backend_outputs.py."
            )
            return BACKEND_DIRECTML
        if base == BACKEND_MPS:
            if not _mps_usable():
                raise RuntimeError(f"{_ENV_VAR}={requested!r} but MPS is unavailable.")
            return BACKEND_MPS
        if base == BACKEND_CPU:
            return BACKEND_CPU
        raise ValueError(f"Unknown {_ENV_VAR} value {requested!r}.")

    if _torch_cuda_usable():
        return BACKEND_ROCM if _is_rocm_build() else BACKEND_CUDA

    if _mps_usable():
        return BACKEND_MPS

    dml = _directml_module()
    if dml is not None:
        try:
            if dml.device_count() > 0:
                return BACKEND_DIRECTML
        except Exception:  # pragma: no cover
            pass

    return BACKEND_CPU


@functools.lru_cache(maxsize=1)
def get_backend() -> str:
    """Return the active backend, installing any backend compatibility fixes.

    Cached wrapper around :func:`_resolve_backend`; see that function for the
    selection rules and the ``COMPLEXA_DEVICE`` override.

    Selecting DirectML also installs the ``float * bool`` promotion fix (see
    :func:`_install_directml_compat`). It is applied here, rather than at import
    or in each entry point, so that no code path can reach a DirectML tensor
    without the repair in place -- the bug it guards against corrupts data
    silently.
    """
    backend = _resolve_backend()
    if backend == BACKEND_DIRECTML:
        _install_directml_compat()
    return backend


@functools.lru_cache(maxsize=8)
def get_device(index: int = 0) -> torch.device:
    """Return the ``torch.device`` for the active backend.

    Args:
        index: GPU ordinal, ignored on CPU.

    Returns:
        A device usable directly in ``.to(...)`` calls.
    """
    backend = get_backend()
    requested = os.environ.get(_ENV_VAR, "auto").strip().lower()

    # An explicit "cuda:1" style override carries its own ordinal.
    if ":" in requested:
        base, _, idx = requested.partition(":")
        if base in _CUDA_LIKE and idx.isdigit():
            index = int(idx)

    if backend in _CUDA_LIKE:
        return torch.device(f"cuda:{index}")
    if backend == BACKEND_DIRECTML:
        return _directml_module().device(index)
    if backend == BACKEND_MPS:
        return torch.device("mps")
    return torch.device("cpu")


def is_gpu_available() -> bool:
    """True when any GPU backend (CUDA, ROCm, DirectML, MPS) is active."""
    return get_backend() != BACKEND_CPU


def require_gpu(feature: str) -> None:
    """Raise a clear error when ``feature`` genuinely cannot run on the CPU.

    Prefer letting things run slowly on the CPU; reserve this for paths that
    would otherwise fail deep inside a third-party library with an unhelpful
    message.

    Args:
        feature: Human-readable name used in the error message.
    """
    if not is_gpu_available():
        raise RuntimeError(
            f"{feature} requires a GPU, but no GPU backend was found. "
            f"Set {_ENV_VAR}=cpu only for pipeline stages that support it, or "
            "install a GPU backend (CUDA, ROCm, or torch-directml)."
        )


def supports_bfloat16() -> bool:
    """True when bf16 is safe on the active backend.

    DirectML aborts the process on bf16 tensors, so this is a safety gate and
    not merely a performance hint.
    """
    backend = get_backend()
    if backend == BACKEND_DIRECTML:
        return False
    if backend == BACKEND_MPS:
        return False
    if backend in _CUDA_LIKE:
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:  # pragma: no cover
            return False
    # CPU bf16 works but is slow and unhelpful for numerics-sensitive sampling.
    return False


def autocast_dtype(default: torch.dtype = torch.float32) -> torch.dtype:
    """Return the dtype autocast should use, respecting backend limits.

    Mirrors the deprecated ``torch.get_autocast_gpu_dtype()`` but is correct on
    non-CUDA backends and never returns bf16 where that would abort.
    """
    if not torch.is_autocast_enabled():
        return default
    backend = get_backend()
    if backend in _CUDA_LIKE:
        dtype = torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype") else torch.float16
    elif backend == BACKEND_CPU:
        dtype = torch.get_autocast_dtype("cpu") if hasattr(torch, "get_autocast_dtype") else torch.float32
    else:
        dtype = torch.float16

    if dtype == torch.bfloat16 and not supports_bfloat16():
        return torch.float16 if backend != BACKEND_CPU else torch.float32
    return dtype


def resolve_precision(requested: str | int) -> str | int:
    """Map a Lightning precision setting onto something the backend can run.

    ``bf16-mixed`` is the upstream default; on DirectML it would abort the
    process, and on CPU it is pathologically slow, so both are redirected.

    Args:
        requested: A Lightning precision value, e.g. ``"bf16-mixed"`` or ``32``.

    Returns:
        A precision value safe for the active backend.
    """
    backend = get_backend()
    text = str(requested).lower()

    if "bf16" in text and not supports_bfloat16():
        replacement = "32-true" if backend in (BACKEND_CPU, BACKEND_DIRECTML) else "16-mixed"
        logger.warning(
            f"Precision {requested!r} is unsupported on backend {backend!r}; using {replacement!r}. "
            "(DirectML aborts on bfloat16; CPU bf16 is far slower than fp32.)"
        )
        return replacement

    if "16" in text and backend == BACKEND_CPU and "32" not in text:
        logger.warning(f"Precision {requested!r} is slow on CPU; using '32-true'.")
        return "32-true"

    return requested


def device_arg_for_lightning() -> tuple[str, Any]:
    """Return ``(accelerator, devices)`` for ``lightning.Trainer``.

    DirectML is not a Lightning accelerator, so the Trainer is told to use the
    CPU while the model itself is moved to the DirectML device by the caller.
    """
    backend = get_backend()
    if backend in _CUDA_LIKE:
        return "gpu", 1
    if backend == BACKEND_MPS:
        return "mps", 1
    return "cpu", 1


def empty_cache() -> None:
    """Release cached GPU memory where the backend supports it."""
    backend = get_backend()
    if backend in _CUDA_LIKE:
        try:
            torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass
    elif backend == BACKEND_MPS:
        try:
            torch.mps.empty_cache()
        except Exception:  # pragma: no cover
            pass
    # DirectML manages its own allocations and exposes no cache API.


def synchronize() -> None:
    """Block until queued GPU work has finished, where supported.

    Needed for honest timing: DirectML and CUDA both dispatch asynchronously.
    """
    backend = get_backend()
    if backend in _CUDA_LIKE:
        try:
            torch.cuda.synchronize()
        except Exception:  # pragma: no cover
            pass
    elif backend == BACKEND_MPS:
        try:
            torch.mps.synchronize()
        except Exception:  # pragma: no cover
            pass
    elif backend == BACKEND_DIRECTML:
        # torch_directml has no synchronize(); a device->host copy forces a flush.
        try:
            torch.empty(1, device=get_device()).cpu()
        except Exception:  # pragma: no cover
            pass


def cpu_fallback(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run ``fn`` on the CPU and move tensor results back to the input device.

    DirectML does not implement ``linalg.inv``, ``linalg.eigh`` or
    ``linalg.solve``; rather than scatter try/except blocks through the maths
    code, call those through this helper.

    Args:
        fn: Callable to invoke.
        *args: Positional arguments; tensors are moved to the CPU.
        **kwargs: Keyword arguments; tensors are moved to the CPU.

    Returns:
        ``fn``'s result with tensors restored to the original device.
    """
    origin: torch.device | None = None
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor):
            origin = value.device
            break

    def _down(value: Any) -> Any:
        return value.cpu() if isinstance(value, torch.Tensor) else value

    def _up(value: Any) -> Any:
        if origin is None or not isinstance(value, torch.Tensor):
            return value
        return value.to(origin)

    result = fn(*[_down(a) for a in args], **{k: _down(v) for k, v in kwargs.items()})

    if isinstance(result, torch.Tensor):
        return _up(result)
    if isinstance(result, tuple):
        return tuple(_up(r) for r in result)
    if isinstance(result, list):
        return [_up(r) for r in result]
    return result


def to_device(obj: Any, device: torch.device | None = None) -> Any:
    """Recursively move tensors in ``obj`` to ``device`` (default: active device).

    Handles tensors, modules, dicts, lists and tuples; other values pass through.
    """
    target = device if device is not None else get_device()

    if isinstance(obj, torch.Tensor | torch.nn.Module):
        return obj.to(target)
    if isinstance(obj, dict):
        return {k: to_device(v, target) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_device(v, target) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_device(v, target) for v in obj)
    return obj


def describe_device() -> str:
    """Return a one-line human-readable description of the active device."""
    backend = get_backend()
    if backend in _CUDA_LIKE:
        try:
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            label = "ROCm/HIP" if backend == BACKEND_ROCM else "CUDA"
            return f"{label}: {name} ({total:.1f} GiB)"
        except Exception:  # pragma: no cover
            return f"{backend} (properties unavailable)"
    if backend == BACKEND_DIRECTML:
        dml = _directml_module()
        try:
            return f"DirectML: {dml.device_name(0)}"
        except Exception:  # pragma: no cover
            return "DirectML (name unavailable)"
    if backend == BACKEND_MPS:
        return "MPS: Apple silicon"
    try:
        return f"CPU: {os.cpu_count()} logical cores"
    except Exception:  # pragma: no cover
        return "CPU"


_directml_compat_installed = False

# How often the DirectML __setitem__ workaround had to detour via the CPU, and
# how many bytes that moved. A hot fallback is the first thing to look at if
# DirectML feels unexpectedly slow.
_setitem_fallbacks: dict[str, int] = {"count": 0, "bytes": 0}


def _describe_key(key: Any) -> str:
    """Summarise a ``__setitem__`` key for diagnostics, without dumping tensors."""
    parts = []
    for k in key if isinstance(key, tuple) else (key,):
        if isinstance(k, torch.Tensor):
            parts.append(f"tensor{tuple(k.shape)}:{k.dtype}")
        elif isinstance(k, slice):
            parts.append("slice(None)" if k == slice(None) else f"slice({k.start},{k.stop},{k.step})")
        elif k is Ellipsis:
            parts.append("...")
        else:
            parts.append(repr(k))
    return "[" + ", ".join(parts) + "]"


def directml_fallback_stats() -> dict[str, int]:
    """Return how often the DirectML ``__setitem__`` CPU fallback was used.

    Keys: ``count`` and ``bytes``. Both stay zero on other backends, and on
    DirectML when every write took the fast on-device path.
    """
    return dict(_setitem_fallbacks)


def _patch_directml_device_ctor() -> None:
    """Let ``torch_directml.device()`` accept a ``torch.device``.

    ``torch_directml.device(device_id)`` wants an ``int``, but torch's own
    deserialiser calls ``device_module.device(device)`` with a ``torch.device``
    when you pass ``map_location=`` to :func:`torch.load`::

        torch.load(ckpt, map_location=dml)
        # TypeError: '>=' not supported between 'torch.device' and 'int'

    That makes the ordinary way of loading a checkpoint onto the GPU fail for
    every DirectML user. Loading to CPU and moving afterwards is the usual
    workaround, but it has to be remembered at every call site in every
    third-party tool. Accepting the object here fixes all of them, including
    LigandMPNN and anything else that loads weights straight to the device.

    Idempotent, and never touches the int path.
    """
    try:
        import torch_directml
    except ImportError:
        return

    def wrap(original: Any) -> Any:
        if getattr(original, "_accepts_torch_device", False):
            return original

        def patched_device(device_id: Any = None, *args: Any, **kwargs: Any) -> Any:
            if isinstance(device_id, torch.device):
                # 'privateuseone:0' -> 0; a bare 'privateuseone' is the default.
                device_id = device_id.index
            elif isinstance(device_id, str):
                _, _, tail = device_id.partition(":")
                device_id = int(tail) if tail.isdigit() else None
            if device_id is None:
                return original(*args, **kwargs)
            return original(device_id, *args, **kwargs)

        patched_device._accepts_torch_device = True  # type: ignore[attr-defined]
        return patched_device

    torch_directml.device = wrap(torch_directml.device)
    # torch resolves the backend module as ``torch.privateuseone``, which
    # torch_directml registers as a *separate* PrivateUse1Module class holding
    # its own copy of ``device``. Patching only the top-level name leaves the
    # path that torch.load actually takes untouched, so patch both.
    module = getattr(torch, "privateuseone", None)
    if module is not None and hasattr(module, "device"):
        try:
            module.device = staticmethod(wrap(module.device))  # type: ignore[assignment]
        except (AttributeError, TypeError):
            pass


def _install_directml_compat() -> None:
    """Repair DirectML defects that corrupt results without raising.

    Two patches, both applied globally rather than at call sites because the
    failures are silent and a missed site leaves wrong numbers behind.

    **1. ``float * bool`` returns bool and discards the values.**

    This is the most dangerous DirectML defect found: multiplying a float
    tensor by a bool tensor returns a **bool** tensor and discards the values,
    where every other backend promotes to float. ::

        x = torch.randn(2, 4, 3, device=dml)
        m = torch.ones(2, 4, 1, dtype=torch.bool, device=dml)
        (x * m).dtype   # torch.bool, and x's values are gone

    ``x * mask[..., None]`` is the standard masking idiom here and appears in
    about forty places across the flow matcher and feature factories. Patching
    each call site would leave silent corruption behind the first one missed --
    and the corruption is silent precisely because bool is a valid dtype, so
    the error only surfaces later (or never, just as wrong coordinates).

    Patching multiplication itself fixes every site at once, including the
    vendored openfold and colabdesign code. Scalars are untouched, and
    ``bool * bool`` stays bool so pair masks still work.

    **2. ``torch.cdist`` returns the wrong shape**: ``[b, 1, n, 1]`` instead of
    ``[b, n, m]``, again with no error, so the result broadcasts into plausible
    nonsense wherever pairwise distances are used.

    Idempotent, and a no-op on every backend other than DirectML.
    """
    global _directml_compat_installed
    if _directml_compat_installed:
        return
    _directml_compat_installed = True

    _patch_directml_device_ctor()

    original_mul = torch.Tensor.mul
    original_imul = torch.Tensor.mul_

    def _scalar_dtype(value: Any) -> torch.dtype | None:
        """The dtype CPU torch would promote a bool tensor to for `value`."""
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return torch.int64
        if isinstance(value, float):
            return torch.get_default_dtype()
        return None

    def _promote(a: Any, b: Any) -> tuple[Any, Any]:
        """Cast a lone bool operand up to the other operand's dtype.

        Scalars count.  ``1e9 * bool_mask`` is float32 on CPU but stays
        **bool** on DirectML, so the usual attention-masking idiom
        ``attn + bias - 1e9 * (~mask)`` dies one line later with
        "Subtraction, the `-` operator, with a bool tensor is not
        supported" -- pointing at the subtraction, while the fault is in the
        multiply. Found in RF3's af3_diffusion_transformer.atom_attention.
        """
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.dtype == torch.bool and b.dtype != torch.bool:
                a = a.to(b.dtype)
            elif b.dtype == torch.bool and a.dtype != torch.bool:
                b = b.to(a.dtype)
        elif isinstance(a, torch.Tensor) and a.dtype == torch.bool:
            dtype = _scalar_dtype(b)
            if dtype is not None:
                a = a.to(dtype)
        elif isinstance(b, torch.Tensor) and b.dtype == torch.bool:
            dtype = _scalar_dtype(a)
            if dtype is not None:
                b = b.to(dtype)
        return a, b

    def patched_mul(self: Any, other: Any, *args: Any, **kwargs: Any) -> Any:
        self, other = _promote(self, other)
        return original_mul(self, other, *args, **kwargs)

    def patched_mul_(self: Any, other: Any, *args: Any, **kwargs: Any) -> Any:
        # In-place cannot change self's dtype, so only `other` is adjusted.
        if isinstance(other, torch.Tensor) and other.dtype == torch.bool and self.dtype != torch.bool:
            other = other.to(self.dtype)
        return original_imul(self, other, *args, **kwargs)

    torch.Tensor.mul = patched_mul
    torch.Tensor.__mul__ = patched_mul
    torch.Tensor.__rmul__ = patched_mul
    torch.Tensor.mul_ = patched_mul_
    torch.Tensor.__imul__ = patched_mul_

    # torch.isnan ABORTS THE PROCESS on DirectML for every dtype except
    # float32 -- float64, int64, int32, bool and uint8 all core-dump with
    # "terminate called without an active exception" and no Python
    # traceback. On CPU, isnan of an integer tensor is simply all-False.
    #
    # Any NaN guard that walks a mixed dict of features therefore kills the
    # run: RF3's foundry.utils.torch._assert_no_nans recurses over the whole
    # network-input dict, hits the first integer tensor and dies. The
    # traceback points at the guard, which reads as "the data has NaNs" when
    # in fact nothing has been checked yet.
    original_isnan = torch.isnan

    def patched_isnan(input: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if isinstance(input, torch.Tensor) and input.device.type == "privateuseone":
            if not input.is_floating_point():
                # Integers and bools are never NaN -- CPU returns all-False.
                return torch.zeros(input.shape, dtype=torch.bool, device=input.device)
            if input.dtype != torch.float32:
                return original_isnan(input.cpu(), *args, **kwargs).to(input.device)
        return original_isnan(input, *args, **kwargs)

    torch.isnan = patched_isnan
    torch.Tensor.isnan = patched_isnan

    # torch.einsum aborts on DirectML for contractions it cannot map, with
    # no traceback. "bsli,bsmj->blmij" (RF3's OuterProductMean: two rank-4
    # operands producing a rank-5 result) is one; simple rank-3 cases are
    # fine, so this is pattern-specific rather than einsum being absent.
    #
    # Every two-operand contraction is a batched matmul once the indices are
    # sorted into batch / contracted / free-left / free-right and permuted
    # into place, and bmm is solid on this backend. Anything this cannot
    # normalise (three or more operands, repeated indices within one
    # operand, implicit output) is computed on the CPU instead: slower, but
    # correct, and it never aborts.
    original_einsum = torch.einsum

    def _expand_ellipsis(eq: str, operands: tuple) -> str:
        """Rewrite `...` into explicit letters so the parser sees one form."""
        if "..." not in eq:
            return eq
        lhs, _, rhs = eq.partition("->")
        terms = lhs.split(",")
        pool = [c for c in "zyxwvutsrqponmlkjihgfedcba" if c not in eq]
        width = 0
        for term, op in zip(terms, operands):
            if "..." in term:
                width = max(width, op.dim() - (len(term) - 3))
        batch = "".join(pool[:width])
        terms = [t.replace("...", batch[width - (op.dim() - (len(t) - 3)):])
                 if "..." in t else t for t, op in zip(terms, operands)]
        if rhs:
            rhs = rhs.replace("...", batch)
            return ",".join(terms) + "->" + rhs
        return ",".join(terms)

    def _einsum_two(eq: str, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | None:
        """Two-operand contraction as a bmm, or None if not normalisable."""
        lhs, arrow, rhs = eq.partition("->")
        if not arrow:
            return None
        terms = lhs.split(",")
        if len(terms) != 2:
            return None
        ta, tb = terms
        if len(ta) != a.dim() or len(tb) != b.dim():
            return None
        if len(set(ta)) != len(ta) or len(set(tb)) != len(tb) or len(set(rhs)) != len(rhs):
            return None  # repeated index (a diagonal), not a plain contraction

        sa, sb, so = set(ta), set(tb), set(rhs)
        if not so <= (sa | sb):
            return None
        batch = [c for c in ta if c in sb and c in so]
        contracted = [c for c in ta if c in sb and c not in so]
        free_a = [c for c in ta if c not in sb and c in so]
        free_b = [c for c in tb if c not in sa and c in so]
        if set(batch) | set(free_a) | set(free_b) != so:
            return None  # an output index appears in neither operand

        # Index sizes broadcast: RF3's Kabsch calls this with (Nambig, 1, L, 3)
        # against (1, Nbatch, L, 3), so a shared index can be 1 in one operand
        # and N in the other. Taking whichever operand was seen last gives the
        # wrong reshape and a bogus bmm, so take the max and expand both
        # operands to it first.
        dims: dict[str, int] = {}
        for term, op in ((ta, a), (tb, b)):
            for c, n in zip(term, op.shape):
                if dims.get(c, 1) == 1:
                    dims[c] = n
                elif n != 1 and n != dims[c]:
                    return None  # genuinely incompatible; let the caller fall back

        a = a.expand(*[dims[c] for c in ta])
        b = b.expand(*[dims[c] for c in tb])

        pa = a.permute([ta.index(c) for c in batch + free_a + contracted])
        pb = b.permute([tb.index(c) for c in batch + contracted + free_b])
        nb = int(torch.tensor([dims[c] for c in batch]).prod()) if batch else 1
        na = int(torch.tensor([dims[c] for c in free_a]).prod()) if free_a else 1
        nc = int(torch.tensor([dims[c] for c in contracted]).prod()) if contracted else 1
        nbb = int(torch.tensor([dims[c] for c in free_b]).prod()) if free_b else 1

        # .reshape, not .view: the expand above leaves zero-stride dims.
        out = torch.bmm(pa.reshape(nb, na, nc), pb.reshape(nb, nc, nbb))
        out = out.reshape([dims[c] for c in batch + free_a + free_b])
        order = batch + free_a + free_b
        return out.permute([order.index(c) for c in rhs])

    def patched_einsum(*args: Any, **kwargs: Any) -> Any:
        if not args or not isinstance(args[0], str):
            return original_einsum(*args, **kwargs)
        eq, operands = args[0], args[1:]
        if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
            operands = tuple(operands[0])
        if not any(isinstance(o, torch.Tensor)
                   and o.device.type == "privateuseone" for o in operands):
            return original_einsum(*args, **kwargs)

        expanded = _expand_ellipsis(eq, operands)
        if len(operands) == 2:
            out = _einsum_two(expanded, operands[0], operands[1])
            if out is not None:
                return out
        device = next(o.device for o in operands if isinstance(o, torch.Tensor))
        cpu = [o.cpu() if isinstance(o, torch.Tensor) else o for o in operands]
        return original_einsum(expanded, *cpu, **kwargs).to(device)

    torch.einsum = patched_einsum

    # DirectML has no bfloat16, and a cast to it aborts the process rather
    # than raising. Model code casts unconditionally -- RF3's pairformer
    # sets `force_bfloat16 = True` and does
    #     if ... and A_I.device.type != "mps": A_I = A_I.to(torch.bfloat16)
    # already carving out MPS, another non-CUDA backend that cannot do it.
    # Rather than patch each such site, bfloat16 requests on this backend
    # are served as float32, which is what supports_bfloat16() and
    # resolve_precision() already promise elsewhere in this module.
    original_to = torch.Tensor.to

    def _demote_bf16(value: Any) -> Any:
        return torch.float32 if value is torch.bfloat16 else value

    def patched_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        targets_dml = self.device.type == "privateuseone" or any(
            (isinstance(a, torch.device) and a.type == "privateuseone")
            or (isinstance(a, str) and a.startswith("privateuseone"))
            for a in args
        )
        if targets_dml:
            args = tuple(_demote_bf16(a) for a in args)
            if kwargs.get("dtype") is torch.bfloat16:
                kwargs = {**kwargs, "dtype": torch.float32}
        return original_to(self, *args, **kwargs)

    original_bfloat16 = torch.Tensor.bfloat16

    def patched_bfloat16(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self.device.type == "privateuseone":
            return self.float()
        return original_bfloat16(self, *args, **kwargs)

    torch.Tensor.to = patched_to
    torch.Tensor.bfloat16 = patched_bfloat16

    # torch.unique returns an EMPTY tensor on DirectML for narrow integer
    # dtypes -- int16 in particular -- instead of the distinct values. It
    # does not raise, so the caller silently gets nothing: RF3's symmetry
    # resolution derives its subunit ids this way from an int16
    # `molecule_iid` and ends up calling max() on an empty dict, which
    # surfaces as "ValueError: max() iterable argument is empty" far from
    # the real fault. int64 is fine, which is why a casual probe misses it.
    #
    # This is the cdist failure mode again: a wrong answer rather than an
    # error. unique() is small and rare, so it is computed on the CPU.
    original_unique = torch.unique

    def patched_unique(input: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(input, torch.Tensor) and input.device.type == "privateuseone":
            out = original_unique(input.cpu(), *args, **kwargs)
            if isinstance(out, tuple):
                return tuple(o.to(input.device) for o in out)
            return out.to(input.device)
        return original_unique(input, *args, **kwargs)

    original_unique_consecutive = torch.unique_consecutive

    def patched_unique_consecutive(input: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(input, torch.Tensor) and input.device.type == "privateuseone":
            out = original_unique_consecutive(input.cpu(), *args, **kwargs)
            if isinstance(out, tuple):
                return tuple(o.to(input.device) for o in out)
            return out.to(input.device)
        return original_unique_consecutive(input, *args, **kwargs)

    torch.unique = patched_unique
    torch.Tensor.unique = patched_unique
    torch.unique_consecutive = patched_unique_consecutive
    torch.Tensor.unique_consecutive = patched_unique_consecutive

    # The torch.linalg decompositions segfault on DirectML -- svd and det
    # taking RF3's Kabsch superposition (_rms_align in af3_losses) down with
    # them. The matrices involved are 3x3, so computing them on the CPU is
    # both correct and free; even at larger sizes these are a rounding error
    # next to the attention stack they sit beside.
    def _cpu_linalg(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            device = next(
                (a.device for a in args
                 if isinstance(a, torch.Tensor) and a.device.type == "privateuseone"),
                None,
            )
            if device is None:
                return fn(*args, **kwargs)
            moved = tuple(
                a.cpu() if isinstance(a, torch.Tensor) else a for a in args
            )
            out = fn(*moved, **kwargs)
            if isinstance(out, torch.Tensor):
                return out.to(device)
            if isinstance(out, tuple):
                moved_out = [
                    o.to(device) if isinstance(o, torch.Tensor) else o for o in out
                ]
                # linalg returns named tuples (torch.return_types.svd and
                # friends), which are structseqs: their constructor takes one
                # sequence, not varargs. Splatting raises "structseq() takes
                # at most 2 arguments".
                try:
                    return type(out)(moved_out)
                except TypeError:
                    return tuple(moved_out)
            return out

        return wrapper

    for _name in ("svd", "det", "slogdet", "eigh", "eig", "inv", "solve",
                  "qr", "cholesky", "lstsq", "matrix_rank", "pinv", "norm"):
        _fn = getattr(torch.linalg, _name, None)
        if _fn is not None:
            setattr(torch.linalg, _name, _cpu_linalg(_fn))
    for _name in ("svd", "det", "slogdet", "inverse", "cholesky", "qr"):
        _fn = getattr(torch, _name, None)
        if _fn is not None:
            setattr(torch, _name, _cpu_linalg(_fn))

    # torch.eye(n, device=dml) returns an EMPTY tensor instead of an identity
    # matrix, and the next operation on it aborts with std::system_error.
    # This module's `eye()` helper has always worked around it, but only for
    # callers that use the helper: RF3's Kabsch calls torch.eye directly and
    # dies. Patching the function itself covers third-party code too.
    original_eye = torch.eye

    def patched_eye(*args: Any, **kwargs: Any) -> torch.Tensor:
        device = kwargs.get("device")
        is_dml = (isinstance(device, torch.device) and device.type == "privateuseone") \
            or (isinstance(device, str) and device.startswith("privateuseone"))
        if not is_dml:
            return original_eye(*args, **kwargs)
        host_kwargs = {k: v for k, v in kwargs.items() if k != "device"}
        return original_eye(*args, **host_kwargs).to(device)

    torch.eye = patched_eye

    # Deliberately NOT patching subtraction. CPU torch refuses
    # `float_tensor - bool_tensor` too, so promoting it here would make
    # DirectML accept code that fails everywhere else -- the shims exist to
    # make this backend match CPU, not to be more permissive than it.
    # Promoting the multiply above is enough for the masking idiom.

    # torch.cdist returns the wrong SHAPE on DirectML -- [b, 1, n, 1] instead of
    # [b, n, m] -- with no error, so the result broadcasts into plausible
    # nonsense. Compute it from ops that are known good on this backend.
    def patched_cdist(x1: torch.Tensor, x2: torch.Tensor, p: float = 2.0, **kwargs: Any) -> torch.Tensor:
        diff = x1.unsqueeze(-2) - x2.unsqueeze(-3)
        if p == 2.0:
            return torch.sqrt((diff * diff).sum(-1).clamp(min=0.0))
        return diff.abs().pow(p).sum(-1).pow(1.0 / p)

    torch.cdist = patched_cdist

    # aten::linalg_cross has no DirectML kernel. The plugin's automatic CPU
    # fallback is supposed to cover that, but for this operator the fallback
    # segfaults (seen in LigandMPNN's frame construction, data_utils.py:944,
    # `torch.cross(b, c, axis=-1)`). Three multiplies and three subtractions
    # stay on the GPU and are correct for any batch shape.
    original_cross = torch.cross

    def patched_cross(a: torch.Tensor, b: torch.Tensor, dim: int | None = None,
                      *args: Any, **kwargs: Any) -> torch.Tensor:
        # torch.cross accepts `axis=` as an alias for `dim=`.
        dim = kwargs.pop("axis", dim)
        if not (isinstance(a, torch.Tensor) and a.device.type == "privateuseone"):
            return original_cross(a, b, dim, *args, **kwargs) if dim is not None \
                else original_cross(a, b, *args, **kwargs)
        if dim is None:
            # torch's legacy rule: the first dimension of size 3.
            dim = next(i for i, s in enumerate(a.shape) if s == 3)
        a0, a1, a2 = a.unbind(dim)
        b0, b1, b2 = b.unbind(dim)
        return torch.stack((a1 * b2 - a2 * b1,
                            a2 * b0 - a0 * b2,
                            a0 * b1 - a1 * b0), dim=dim)

    torch.cross = patched_cross
    torch.Tensor.cross = patched_cross  # type: ignore[method-assign]
    torch.linalg.cross = patched_cross  # type: ignore[assignment]

    # aten::one_hot segfaults on DirectML. The call sites inside this repo use
    # device_utils.one_hot explicitly, but third-party code we do not own does
    # not -- LigandMPNN's PositionalEncodings.forward crashes the process on
    # the first encoder layer. Patch the function so every caller is covered.
    original_one_hot = torch.nn.functional.one_hot

    def patched_one_hot(tensor: torch.Tensor, num_classes: int = -1) -> torch.Tensor:
        if tensor.device.type != "privateuseone":
            return original_one_hot(tensor, num_classes)
        if num_classes < 0:
            num_classes = int(tensor.max().item()) + 1
        classes = torch.arange(num_classes, device=tensor.device)
        return (tensor.long().unsqueeze(-1) == classes).to(torch.long)

    torch.nn.functional.one_hot = patched_one_hot

    # aten::layer_norm segfaults on DirectML for any input of rank >= 5. Not a
    # size limit -- a (2, 3, 4, 5, 8) tensor kills the process just as reliably
    # as a (4, 296, 25, 25, 32) one, while every rank-4 shape is fine. The
    # normalisation only ever touches the trailing `normalized_shape` dims, so
    # folding the leading dims into one is exactly equivalent.
    original_layer_norm = torch.nn.functional.layer_norm

    def patched_layer_norm(input: torch.Tensor, normalized_shape: Any,
                           weight: torch.Tensor | None = None,
                           bias: torch.Tensor | None = None,
                           eps: float = 1e-5) -> torch.Tensor:
        if input.device.type != "privateuseone":
            return original_layer_norm(input, normalized_shape, weight, bias, eps)

        keep = len(normalized_shape) if hasattr(normalized_shape, "__len__") else 1

        # Normalising over more than one trailing dim segfaults regardless of
        # rank -- RF3's auxiliary heads call
        #     F.layer_norm(x, normalized_shape=x.shape)
        # (every dim, no weight/bias) on a rank-3 tensor and kill the process.
        # Flattening cannot help here because the offending dims are the
        # normalised ones, so compute the statistics directly; mean, var and
        # rsqrt are all sound on this backend.
        if keep > 1:
            dims = tuple(range(input.dim() - keep, input.dim()))
            mean = input.mean(dim=dims, keepdim=True)
            var = input.var(dim=dims, unbiased=False, keepdim=True)
            out = (input - mean) * torch.rsqrt(var + eps)
            if weight is not None:
                out = out * weight
            if bias is not None:
                out = out + bias
            return out

        if input.dim() <= 4:
            return original_layer_norm(input, normalized_shape, weight, bias, eps)
        lead, tail = input.shape[:-keep], input.shape[-keep:]
        flat = input.reshape(-1, *tail)
        out = original_layer_norm(flat, normalized_shape, weight, bias, eps)
        return out.reshape(*lead, *tail)

    torch.nn.functional.layer_norm = patched_layer_norm

    # aten::scatter_ segfaults on DirectML (as aten::scatter_add_ already did,
    # which is why scatter_utils exists). LigandMPNN's autoregressive decoder
    # writes one position per batch row through it, once per residue per
    # layer -- ~900 calls per design -- so a CPU round-trip per call would
    # cost about a gigabyte of PCIe traffic. A compare-against-arange mask is
    # exact and stays on the GPU whenever index covers self's other dims,
    # which is the shape every caller here actually uses.
    original_scatter_ = torch.Tensor.scatter_

    def patched_scatter_(self: torch.Tensor, dim: int, index: torch.Tensor,
                         src: Any, **kwargs: Any) -> torch.Tensor:
        if self.device.type != "privateuseone" or kwargs:
            return original_scatter_(self, dim, index, src, **kwargs)
        dim = dim % self.dim()
        others_match = all(index.shape[d] == self.shape[d]
                           for d in range(self.dim()) if d != dim)
        if not others_match:
            # Rare shape: correctness beats speed, so go through the host.
            out = original_scatter_(self.cpu(), dim, index.cpu(),
                                    src.cpu() if isinstance(src, torch.Tensor) else src)
            return self.copy_(out.to(self.device))

        shape = [1] * self.dim()
        shape[dim] = self.shape[dim]
        pos = torch.arange(self.shape[dim], device=self.device).reshape(shape)
        result = self
        for k in range(index.shape[dim]):
            idx_k = index.select(dim, k).unsqueeze(dim)          # broadcasts over dim
            val_k = (src.select(dim, k).unsqueeze(dim)
                     if isinstance(src, torch.Tensor) else src)
            result = torch.where(pos == idx_k, val_k, result)
        return self.copy_(result)

    torch.Tensor.scatter_ = patched_scatter_  # type: ignore[method-assign]

    # In-place writes through a view made by mixed integer+slice indexing are
    # SILENTLY DROPPED: `t[:, :, 1, :] = src` leaves t untouched, because
    # __getitem__ returns a copy rather than a view there. This is how the
    # model built its coordinate tensor
    # (x_t_coord[:, :, 1, :] = bb_ca in concat_pair_feature_factory), so every
    # distance feature saw zeros.
    #
    # select() and narrow() DO return real views whose in-place ops land, so
    # the common "one integer index, everything else full slices" case is
    # rewritten to select().copy_(). Anything more exotic round-trips through
    # the CPU, which is slow but correct.
    original_setitem = torch.Tensor.__setitem__

    def _basic_view(tensor: torch.Tensor, keys: tuple) -> torch.Tensor | None:
        """Build a writable view with select()/narrow(), or None if unsupported.

        Chained select/narrow give real views on DirectML, so this keeps the
        write on the device. Returns None for keys needing the CPU fallback
        (tensor indices, boolean masks, strided or reversed slices).
        """
        if Ellipsis in keys:
            pos = keys.index(Ellipsis)
            missing = tensor.dim() - (len(keys) - 1)
            if missing < 0:
                return None
            keys = keys[:pos] + (slice(None),) * missing + keys[pos + 1 :]

        view = tensor
        dim = 0
        for k in keys:
            if isinstance(k, bool) or not isinstance(k, int | slice):
                return None
            if isinstance(k, int):
                if dim >= view.dim():
                    return None
                view = view.select(dim, k)
                continue
            if k == slice(None):
                dim += 1
                continue
            start, stop, step = k.indices(view.shape[dim])
            if step != 1 or stop < start:
                return None
            view = view.narrow(dim, start, stop - start)
            dim += 1
        return view

    def patched_setitem(self: torch.Tensor, key: Any, value: Any) -> None:
        if self.device.type != "privateuseone":
            return original_setitem(self, key, value)

        keys = key if isinstance(key, tuple) else (key,)

        # Advanced indexing, e.g. feats[row_idx, col_idx] = v. index_put_ is
        # correct on DirectML and keeps this on the device; without it these
        # are the hot path that dominates the CPU fallback.
        if keys and all(isinstance(k, torch.Tensor) and k.dtype != torch.bool for k in keys):
            try:
                indices = tuple(k.to(self.device) if k.device != self.device else k for k in keys)
                val = value
                if not isinstance(val, torch.Tensor):
                    val = torch.as_tensor(val, dtype=self.dtype, device=self.device)
                else:
                    if val.device != self.device:
                        val = val.to(self.device)
                    if val.dtype != self.dtype:
                        val = val.to(self.dtype)
                self.index_put_(indices, val)
                return None
            except Exception:  # pragma: no cover - fall through to the CPU path
                pass

        view = _basic_view(self, keys)
        if view is not None:
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value, dtype=self.dtype, device=self.device)
            elif value.device != self.device:
                value = value.to(self.device)
            if value.dtype != view.dtype:
                value = value.to(view.dtype)
            view.copy_(value.expand_as(view) if value.shape != view.shape else value)
            return None

        # Exotic key (tensor index, boolean mask, strided slice): fall back to
        # the CPU, which is correct but costs two full transfers of this
        # tensor. Counted so a hot one can be found rather than guessed at --
        # read it with directml_fallback_stats().
        _setitem_fallbacks["count"] += 1
        _setitem_fallbacks["bytes"] += self.numel() * self.element_size()
        if _setitem_fallbacks["count"] <= 5:
            logger.debug(
                f"DirectML __setitem__ CPU fallback #{_setitem_fallbacks['count']}: "
                f"key={_describe_key(key)} on tensor {tuple(self.shape)} {self.dtype}"
            )
        host = self.cpu()
        original_setitem(host, key, value.cpu() if isinstance(value, torch.Tensor) else value)
        self.copy_(host.to(self.device))
        return None

    torch.Tensor.__setitem__ = patched_setitem

    logger.debug(
        "Installed DirectML compatibility fixes "
        "(float*bool promotion, cdist, dropped in-place slice writes)"
    )


def inference_context() -> Any:
    """Return the strictest no-grad context the active backend can survive.

    ``torch.inference_mode()`` is the right choice almost everywhere: it skips
    version-counter bookkeeping and is faster than ``torch.no_grad()``.

    DirectML cannot support it. Multiplying by a view of a batch tensor inside
    inference mode raises::

        RuntimeError: Cannot set version_counter for inference tensor

    which kills sampling in the flow matcher. The same code is fine under
    ``torch.no_grad()``, so DirectML gets that instead -- correctness over the
    small bookkeeping saving.

    Usable as either a decorator or a context manager::

        @inference_context()
        def predict_step(self, batch, batch_idx): ...
    """
    if get_backend() == BACKEND_DIRECTML:
        return torch.no_grad()
    return torch.inference_mode(mode=True)


def eye(
    n: int,
    m: int | None = None,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``torch.eye`` that is correct on every backend.

    On DirectML ``torch.eye(n, device=dml)`` returns an **empty** tensor rather
    than an identity matrix, and the next op on it aborts the process with
    ``std::system_error``. Building on the CPU and copying across is correct
    everywhere and costs nothing -- identity matrices here are 3x3.

    Args:
        n: Number of rows.
        m: Number of columns; defaults to ``n``.
        device: Target device; defaults to the active device.
        dtype: Result dtype.

    Returns:
        An identity matrix on ``device``.
    """
    target = device if device is not None else get_device()
    host = torch.eye(n, m if m is not None else n, dtype=dtype)
    return host.to(target)


def one_hot(indices: torch.Tensor, num_classes: int, dtype: torch.dtype | None = None) -> torch.Tensor:
    """``F.one_hot`` that is correct on every backend.

    ``aten::one_hot`` is broken on DirectML. Comparing against ``arange`` uses
    only ops that work there and keeps the result on-device, avoiding a
    host round-trip on the model's hot path.

    Args:
        indices: Integer tensor of class indices.
        num_classes: Width of the one-hot dimension.
        dtype: Result dtype; defaults to ``torch.long``, matching ``F.one_hot``.

    Returns:
        Tensor shaped ``(*indices.shape, num_classes)``.
    """
    if get_backend() != BACKEND_DIRECTML:
        out = torch.nn.functional.one_hot(indices.long(), num_classes)
        return out if dtype is None else out.to(dtype)

    classes = torch.arange(num_classes, device=indices.device)
    out = indices.long().unsqueeze(-1) == classes
    return out.to(dtype if dtype is not None else torch.long)


def log_device_banner() -> None:
    """Log the active backend once, at startup."""
    logger.info(f"Compute backend: {get_backend()} | {describe_device()}")
    if get_backend() == BACKEND_DIRECTML:
        logger.info(
            "DirectML notes: bfloat16 is unavailable (fp32/fp16 only) and "
            "linalg.inv/eigh/solve run on the CPU via cpu_fallback()."
        )
