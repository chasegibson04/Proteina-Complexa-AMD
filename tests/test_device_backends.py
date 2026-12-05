"""Tests for the multi-backend device layer.

These run on whatever backend is active (CUDA, ROCm, DirectML, MPS or CPU) and
are written so the whole file is meaningful on a CPU-only machine -- GPU-only
assertions are skipped rather than failed.

Run the backend-selection tests against a specific backend with, e.g.::

    COMPLEXA_DEVICE=cpu pytest tests/test_device_backends.py
    COMPLEXA_DEVICE=directml pytest tests/test_device_backends.py
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from proteinfoundation.utils.device_utils import (
    BACKEND_CPU,
    BACKEND_CUDA,
    BACKEND_DIRECTML,
    BACKEND_MPS,
    BACKEND_ROCM,
    autocast_dtype,
    cpu_fallback,
    describe_device,
    empty_cache,
    get_backend,
    get_device,
    is_gpu_available,
    resolve_precision,
    supports_bfloat16,
    synchronize,
    to_device,
)
from proteinfoundation.utils.device_utils import eye as device_eye
from proteinfoundation.utils.device_utils import one_hot as device_one_hot
from proteinfoundation.utils.scatter_utils import scatter_mean, scatter_sum

ALL_BACKENDS = {BACKEND_CUDA, BACKEND_ROCM, BACKEND_DIRECTML, BACKEND_MPS, BACKEND_CPU}

# Every subprocess here must have a deadline.  DirectML has no preemption and
# no queue timeout: when another process holds the GPU, `import torch_directml`,
# `device_count()` and `device(0)` all still succeed, and then the first real
# tensor op blocks *forever*.  Without a timeout one busy GPU turns the whole
# suite into a hang with no output -- which is exactly what it did on a shared
# machine -- instead of a skip.
# Generous on purpose.  DirectML compiles shaders on the first operation of a
# process, and on a contended GPU that cold start has been measured at 208 s
# (every op after it: well under 3 s).  A timeout tuned to the warm case
# reports a working GPU as broken.
SUBPROCESS_TIMEOUT = 600
_DIRECTML_PROBE = (
    "import torch, torch_directml as dml;"
    "d = dml.device(0);"
    "x = torch.ones(4).to(d);"
    "assert float(x.sum().cpu()) == 4.0;"
    "print('usable')"
)
_directml_usable_cache: bool | None = None


# ---------------------------------------------------------------- backend ---


def test_backend_is_known():
    assert get_backend() in ALL_BACKENDS


def test_device_is_usable():
    """A tensor must actually allocate on the reported device."""
    x = torch.zeros(4, 4, device=get_device())
    assert x.sum().item() == 0.0


def test_describe_device_is_informative():
    text = describe_device()
    assert isinstance(text, str) and text


def test_is_gpu_available_matches_backend():
    assert is_gpu_available() == (get_backend() != BACKEND_CPU)


def test_empty_cache_and_synchronize_never_raise():
    """These are called in cleanup paths and must be safe on every backend."""
    empty_cache()
    synchronize()


def test_auto_detection_prefers_a_gpu_when_one_exists():
    """Auto-detection should pick an available GPU over the CPU.

    DirectML was briefly excluded here while it produced degraded geometry;
    that was a silent in-place-write bug (see
    test_inplace_slice_write_lands), and output now matches CPU, so it is
    auto-selected again.
    """
    env = dict(os.environ)
    env.pop("COMPLEXA_DEVICE", None)
    code = (
        "from proteinfoundation.utils.device_utils import get_backend; print(get_backend())"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env,
        capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT,
    )
    assert out.returncode == 0, out.stderr
    chosen = out.stdout.strip().splitlines()[-1]
    assert chosen in ALL_BACKENDS
    if _directml_available():
        assert chosen != BACKEND_CPU, "a DirectML device exists but the CPU was chosen"


def test_directml_opt_in_is_honoured():
    """An explicit DirectML request must select it and allocate there."""
    _skip_unless_directml_usable()
    env = dict(os.environ, COMPLEXA_DEVICE="directml")
    code = (
        "import torch;"
        "from proteinfoundation.utils.device_utils import get_backend, get_device;"
        "assert get_backend() == 'directml';"
        "x = torch.ones(8, device=get_device());"
        "assert float(x.sum().cpu()) == 8.0;"
        "print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT)
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout


def _directml_available() -> bool:
    """A DirectML device is *present*. Says nothing about whether it is free."""
    try:
        import torch_directml

        return torch_directml.device_count() > 0
    except Exception:
        return False


def _directml_usable() -> bool:
    """A DirectML device is present **and will actually complete an op**.

    Presence is not availability.  Probed once per session in a subprocess so
    that a wedged or occupied device costs one timeout rather than hanging the
    run; an in-process probe could not be interrupted.
    """
    global _directml_usable_cache
    if _directml_usable_cache is not None:
        return _directml_usable_cache
    if not _directml_available():
        _directml_usable_cache = False
        return False
    try:
        out = subprocess.run(
            [sys.executable, "-c", _DIRECTML_PROBE],
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT,
        )
        _directml_usable_cache = out.returncode == 0 and "usable" in out.stdout
    except subprocess.TimeoutExpired:
        _directml_usable_cache = False
    return _directml_usable_cache


def _skip_unless_directml_usable() -> None:
    if not _directml_available():
        pytest.skip("torch_directml not installed")
    if not _directml_usable():
        pytest.skip(
            "a DirectML device exists but will not complete an op within "
            f"{SUBPROCESS_TIMEOUT}s -- the GPU is busy with another job, "
            "or the device node is wedged, which a SIGKILL of a "
            "process mid-operation can do; `wsl --terminate Ubuntu-24.04` "
            "recreates /dev/dxg and clears it"
        )


def test_explicit_cpu_override_in_subprocess():
    """COMPLEXA_DEVICE=cpu must force the CPU backend regardless of hardware."""
    env = dict(os.environ, COMPLEXA_DEVICE="cpu")
    code = (
        "from proteinfoundation.utils.device_utils import get_backend, get_device;"
        "assert get_backend() == 'cpu', get_backend();"
        "assert get_device().type == 'cpu';"
        "print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT)
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout


def test_unknown_backend_rejected_in_subprocess():
    """A typo'd backend must fail loudly, not silently fall back to the CPU."""
    env = dict(os.environ, COMPLEXA_DEVICE="definitely-not-a-backend")
    code = "from proteinfoundation.utils.device_utils import get_backend; get_backend()"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT)
    assert out.returncode != 0
    assert "Unknown" in out.stderr or "ValueError" in out.stderr


# ---------------------------------------------------------------- dtypes ---


def test_directml_never_reports_bf16_support():
    """bf16 aborts the DirectML process at the C++ level, so this gate must hold."""
    if get_backend() == BACKEND_DIRECTML:
        assert supports_bfloat16() is False


def test_autocast_dtype_never_bf16_when_unsupported():
    if not supports_bfloat16():
        assert autocast_dtype() != torch.bfloat16


def test_autocast_dtype_defaults_outside_autocast():
    """Outside an autocast block the caller's dtype is preserved."""
    assert autocast_dtype(default=torch.float64) == torch.float64


@pytest.mark.parametrize("requested", ["bf16-mixed", "bf16", "bf16-true"])
def test_resolve_precision_rejects_bf16_when_unsupported(requested):
    resolved = resolve_precision(requested)
    if not supports_bfloat16():
        assert "bf16" not in str(resolved)
    else:
        assert resolved == requested


def test_resolve_precision_passes_through_fp32():
    assert resolve_precision("32-true") == "32-true"


def test_bf16_is_never_materialised_on_directml():
    """The real safety property: no bf16 tensor is ever created on DirectML.

    Run in a subprocess because a violation aborts the interpreter rather than
    raising, which would otherwise take the whole test session down.
    """
    if get_backend() != BACKEND_DIRECTML:
        pytest.skip("DirectML-specific guard")
    code = (
        "import torch;"
        "from proteinfoundation.utils.device_utils import autocast_dtype, supports_bfloat16;"
        "assert supports_bfloat16() is False;"
        "assert autocast_dtype() is not torch.bfloat16;"
        "print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT)
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout


# ------------------------------------------------------------ cpu_fallback ---


def test_cpu_fallback_returns_to_origin_device():
    # Note: device_eye, not torch.eye -- see test_eye_is_a_real_identity_matrix.
    a = device_eye(3).unsqueeze(0).repeat(2, 1, 1) * 2.0
    out = cpu_fallback(torch.linalg.inv, a)
    assert out.device == a.device
    expected = torch.eye(3).unsqueeze(0).repeat(2, 1, 1) * 0.5
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-5)


def test_cpu_fallback_handles_tuple_results():
    a = device_eye(3).unsqueeze(0).repeat(2, 1, 1)
    vals, vecs = cpu_fallback(torch.linalg.eigh, a)
    assert vals.device == a.device
    assert vecs.device == a.device
    torch.testing.assert_close(vals.cpu(), torch.ones(2, 3), rtol=1e-4, atol=1e-5)


def test_cpu_fallback_passes_non_tensors_through():
    assert cpu_fallback(lambda x, k=1: x + k, 2, k=3) == 5


# ------------------------------------------------- broken-creation-op shims ---


def test_eye_is_a_real_identity_matrix():
    """Regression: torch.eye(device=dml) returns an EMPTY tensor on DirectML.

    The next op on that tensor aborts the process with std::system_error, which
    took out Kabsch alignment (align_utils) before device_utils.eye existed.
    """
    got = device_eye(3)
    assert got.shape == (3, 3), f"expected 3x3 identity, got shape {tuple(got.shape)}"
    assert got.numel() == 9
    torch.testing.assert_close(got.cpu(), torch.eye(3))


def test_eye_is_usable_in_arithmetic():
    """The real failure mode was a crash on first use, not a bad value."""
    scaled = device_eye(3) * 2.0
    assert scaled.shape == (3, 3)
    torch.testing.assert_close(scaled.cpu(), torch.eye(3) * 2.0)


def test_eye_repeat_matches_kabsch_usage():
    """Exactly the expression align_utils builds its reflection matrix from."""
    batched = device_eye(3).repeat(4, 1, 1)
    assert batched.shape == (4, 3, 3)
    torch.testing.assert_close(batched.cpu(), torch.eye(3).repeat(4, 1, 1))


def test_eye_non_square_and_dtype():
    got = device_eye(3, 4, dtype=torch.float64)
    assert got.shape == (3, 4)
    assert got.dtype == torch.float64


def test_eye_lands_on_active_device():
    assert device_eye(3).device == get_device()


def test_one_hot_matches_reference():
    """aten::one_hot is broken on DirectML; the shim must match F.one_hot."""
    idx = torch.tensor([0, 2, 1, 2], device=get_device())
    got = device_one_hot(idx, num_classes=3)
    assert got.shape == (4, 3)
    expected = torch.nn.functional.one_hot(torch.tensor([0, 2, 1, 2]), 3)
    torch.testing.assert_close(got.cpu().long(), expected)


def test_one_hot_is_multipliable():
    """feature_utils does `one_hot(...) * 1.0`, which crashed on the broken op."""
    idx = torch.tensor([0, 1], device=get_device())
    got = device_one_hot(idx, num_classes=2) * 1.0
    torch.testing.assert_close(got.cpu().float(), torch.tensor([[1.0, 0.0], [0.0, 1.0]]))


def test_one_hot_preserves_batch_shape():
    idx = torch.zeros(2, 5, dtype=torch.long, device=get_device())
    assert device_one_hot(idx, num_classes=7).shape == (2, 5, 7)


def test_one_hot_stays_on_device():
    idx = torch.tensor([0, 1], device=get_device())
    assert device_one_hot(idx, num_classes=2).device == get_device()


# ------------------------------------------------ type-promotion integrity ---


def test_float_times_bool_mask_stays_float():
    """Regression: on DirectML `float * bool` returned bool and dropped the data.

    `x * mask[..., None]` is the masking idiom used throughout the flow matcher
    and feature factories, so this silently corrupted every masked tensor.
    """
    device = get_device()
    x = torch.randn(2, 4, 3, device=device)
    mask = torch.ones(2, 4, 1, dtype=torch.bool, device=device)
    mask[1, 2:] = False

    out = x * mask
    assert out.dtype == x.dtype, f"float * bool produced {out.dtype}, expected {x.dtype}"
    torch.testing.assert_close(out.cpu(), x.cpu() * mask.cpu().to(x.dtype), rtol=1e-5, atol=1e-6)


def test_bool_times_float_reflected_also_promotes():
    device = get_device()
    x = torch.randn(2, 4, 3, device=device)
    mask = torch.ones(2, 4, 1, dtype=torch.bool, device=device)
    assert (mask * x).dtype == x.dtype


def test_bool_times_bool_stays_bool():
    """Pair masks are built as `mask[..., None, :] * mask[..., None]`."""
    device = get_device()
    mask = torch.ones(2, 4, dtype=torch.bool, device=device)
    pair = mask[..., None, :] * mask[..., None]
    assert pair.dtype == torch.bool


def test_scalar_multiply_is_unaffected():
    device = get_device()
    x = torch.randn(4, 4, device=device)
    torch.testing.assert_close((x * 2.0).cpu(), x.cpu() * 2.0)


def test_masking_preserves_values_where_mask_is_true():
    """The corruption showed up as lost values, not just a wrong dtype."""
    device = get_device()
    x = torch.arange(12, dtype=torch.float32, device=device).reshape(1, 4, 3)
    mask = torch.tensor([[True, True, False, False]], device=device)[..., None]
    out = (x * mask).cpu()
    torch.testing.assert_close(out[0, :2], x.cpu()[0, :2])
    torch.testing.assert_close(out[0, 2:], torch.zeros(2, 3))


def test_inplace_slice_write_lands():
    """Regression: `t[:, :, 1, :] = src` was SILENTLY DROPPED on DirectML.

    __getitem__ with an integer index followed by further slicing returns a
    copy rather than a view there, so the write went nowhere and the tensor
    stayed zero. This is exactly how the model builds its coordinate tensor
    (x_t_coord[:, :, 1, :] = bb_ca), so every distance feature saw zeros.
    """
    device = get_device()
    t = torch.zeros(2, 4, 6, 3, device=device)
    src = torch.full((2, 4, 3), 5.0, device=device)
    t[:, :, 1, :] = src

    got = t.cpu()
    assert got.abs().max() > 0, "in-place slice write was dropped"
    torch.testing.assert_close(got[:, :, 1, :], torch.full((2, 4, 3), 5.0))
    # Untouched slots must stay zero.
    torch.testing.assert_close(got[:, :, 0, :], torch.zeros(2, 4, 3))
    torch.testing.assert_close(got[:, :, 2, :], torch.zeros(2, 4, 3))


def test_inplace_slice_write_matches_cpu_exactly():
    torch.manual_seed(0)
    src_cpu = torch.randn(2, 4, 3)
    expected = torch.zeros(2, 4, 6, 3)
    expected[:, :, 1, :] = src_cpu

    device = get_device()
    got = torch.zeros(2, 4, 6, 3, device=device)
    got[:, :, 1, :] = src_cpu.to(device)
    torch.testing.assert_close(got.cpu(), expected)


def test_inplace_write_trailing_int_index():
    """The `mask[:, :, 1] = m` form (integer last) must also be correct."""
    device = get_device()
    t = torch.zeros(2, 4, 6, device=device)
    t[:, :, 1] = torch.ones(2, 4, device=device)
    got = t.cpu()
    torch.testing.assert_close(got[:, :, 1], torch.ones(2, 4))
    assert got.sum().item() == 8.0


def test_inplace_write_scalar_and_multi_index():
    """Scalar fills and multi-integer keys (the Kabsch SS[:, -1, -1] form)."""
    device = get_device()
    t = torch.zeros(2, 3, 3, device=device)
    t[:, -1, -1] = 1.0
    torch.testing.assert_close(t.cpu()[:, -1, -1], torch.ones(2))

    u = torch.zeros(2, 4, 6, 3, device=device)
    u[..., 0] = 2.0
    torch.testing.assert_close(u.cpu()[..., 0], torch.full((2, 4, 6), 2.0))


def test_inplace_write_full_tensor_forms():
    device = get_device()
    t = torch.zeros(3, 4, device=device)
    t[:] = torch.ones(3, 4, device=device)
    assert t.cpu().sum().item() == 12.0

    u = torch.zeros(3, 4, device=device)
    u[0] = torch.ones(4, device=device)
    assert u.cpu().sum().item() == 4.0


def test_cdist_has_the_right_shape():
    """Regression: DirectML's cdist returns [b, 1, n, 1] instead of [b, n, m].

    No error is raised, so the wrong shape broadcasts into plausible nonsense
    wherever pairwise distances feed the pair representation.
    """
    device = get_device()
    a = torch.randn(2, 7, 3, device=device)
    b = torch.randn(2, 5, 3, device=device)
    assert tuple(torch.cdist(a, b).shape) == (2, 7, 5)


def test_cdist_matches_cpu_values():
    torch.manual_seed(0)
    a_cpu = torch.randn(2, 6, 3)
    b_cpu = torch.randn(2, 4, 3)
    device = get_device()
    got = torch.cdist(a_cpu.to(device), b_cpu.to(device)).cpu()
    expected = torch.sqrt(((a_cpu.unsqueeze(-2) - b_cpu.unsqueeze(-3)) ** 2).sum(-1))
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)


def test_cdist_self_distance_diagonal_is_zero():
    device = get_device()
    p = torch.randn(1, 8, 3, device=device)
    d = torch.cdist(p, p).cpu()
    torch.testing.assert_close(torch.diagonal(d, dim1=-2, dim2=-1), torch.zeros(1, 8), atol=1e-4, rtol=0)


def test_masked_mean_matches_cpu():
    """align_utils.mean_w_mask ran torch.where on mixed dtypes and segfaulted."""
    from proteinfoundation.utils.align_utils import mean_w_mask

    device = get_device()
    torch.manual_seed(0)
    a_cpu = torch.randn(2, 6, 3)
    mask_cpu = torch.ones(2, 6, dtype=torch.bool)
    mask_cpu[1, 4:] = False

    got = mean_w_mask(a_cpu.to(device), mask_cpu.to(device))
    expected = mean_w_mask(a_cpu, mask_cpu)
    torch.testing.assert_close(got.cpu(), expected, rtol=1e-4, atol=1e-5)


def test_masked_mean_of_fully_masked_row_is_zero():
    """An all-False row must give 0, not NaN from a 0/0 divide."""
    from proteinfoundation.utils.align_utils import mean_w_mask

    device = get_device()
    a = torch.randn(1, 4, 3, device=device)
    mask = torch.zeros(1, 4, dtype=torch.bool, device=device)
    out = mean_w_mask(a, mask).cpu()
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out, torch.zeros_like(out))


# ------------------------------------------------------- inference context ---


def test_inference_context_is_usable_as_context_manager():
    from proteinfoundation.utils.device_utils import inference_context

    device = get_device()
    with inference_context():
        x = torch.randn(2, 4, 3, device=device)
        mask = torch.ones(2, 4, dtype=torch.bool, device=device)
        # Exactly the flow-matcher pattern that failed under inference_mode.
        out = (x - x.mean(dim=-2, keepdim=True)) * mask[..., None]
    assert out.shape == (2, 4, 3)
    assert torch.isfinite(out.cpu()).all()


def test_inference_context_works_as_decorator():
    from proteinfoundation.utils.device_utils import inference_context

    @inference_context()
    def run():
        return torch.randn(4, 4, device=get_device()).sum()

    assert torch.isfinite(run().cpu())


def test_directml_avoids_inference_mode():
    from proteinfoundation.utils.device_utils import inference_context

    ctx = inference_context()
    if get_backend() == BACKEND_DIRECTML:
        assert isinstance(ctx, torch.no_grad)
    else:
        assert isinstance(ctx, torch.inference_mode)


# --------------------------------------------------------------- to_device ---


def test_to_device_moves_nested_structures():
    device = get_device()
    payload = {
        "a": torch.zeros(2),
        "b": [torch.zeros(2), torch.ones(2)],
        "c": ("text", 7, torch.zeros(1)),
    }
    moved = to_device(payload, device)
    assert moved["a"].device == device
    assert moved["b"][1].device == device
    assert moved["c"][0] == "text" and moved["c"][1] == 7
    assert moved["c"][2].device == device


# ----------------------------------------------------------------- scatter ---


def _reference_scatter_mean(src, index, dim_size):
    """Straightforward loop implementation to check the vectorised version."""
    out = torch.zeros(dim_size, src.shape[1])
    for bucket in range(dim_size):
        rows = src[index == bucket]
        if rows.numel():
            out[bucket] = rows.mean(dim=0)
    return out


def test_scatter_mean_matches_reference():
    torch.manual_seed(0)
    src = torch.randn(10, 4)
    index = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 3, 3])
    got = scatter_mean(src, index, dim=0, dim_size=4)
    torch.testing.assert_close(got, _reference_scatter_mean(src, index, 4))


def test_scatter_mean_empty_buckets_are_zero_not_nan():
    """Upstream torch_scatter yields 0 for empty buckets; 0/0 would give NaN."""
    src = torch.ones(3, 2)
    index = torch.tensor([0, 0, 2])
    got = scatter_mean(src, index, dim=0, dim_size=4)
    assert not torch.isnan(got).any()
    torch.testing.assert_close(got[1], torch.zeros(2))
    torch.testing.assert_close(got[3], torch.zeros(2))


def test_scatter_sum_matches_index_add():
    torch.manual_seed(0)
    src = torch.randn(12, 5)
    index = torch.randint(0, 4, (12,))
    expected = torch.zeros(4, 5).index_add_(0, index, src)
    torch.testing.assert_close(scatter_sum(src, index, dim=0, dim_size=4), expected)


def test_scatter_mean_infers_dim_size():
    src = torch.ones(4, 2)
    index = torch.tensor([0, 1, 1, 2])
    assert scatter_mean(src, index, dim=0).shape == (3, 2)


def test_scatter_mean_runs_on_active_device():
    """scatter_add_ is the one op this shim needs; it must work on the GPU."""
    device = get_device()
    src = torch.randn(8, 3, device=device)
    index = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], device=device)
    got = scatter_mean(src, index, dim=0, dim_size=4)
    assert got.device == src.device
    torch.testing.assert_close(
        got.cpu(),
        scatter_mean(src.cpu(), index.cpu(), dim=0, dim_size=4),
        rtol=1e-4,
        atol=1e-5,
    )


def test_scatter_mean_preserves_dtype():
    src = torch.ones(4, 2, dtype=torch.float64)
    index = torch.tensor([0, 0, 1, 1])
    assert scatter_mean(src, index, dim=0, dim_size=2).dtype == torch.float64


# -------------------------------------------------------------- numerics ---


def test_core_model_ops_run_on_active_device():
    """The ops the transformer actually needs must work on this backend."""
    device = get_device()
    b, n, heads, dim = 2, 32, 4, 64
    x = torch.randn(b, n, dim, device=device)

    normed = torch.nn.functional.layer_norm(x, (dim,))
    q = normed.view(b, n, heads, dim // heads).transpose(1, 2)
    bias = torch.randn(b, heads, n, n, device=device)
    attn = torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=bias)
    out = attn.transpose(1, 2).reshape(b, n, dim)

    assert out.shape == (b, n, dim)
    assert torch.isfinite(out.cpu()).all()


def test_gpu_matches_cpu_numerically():
    """GPU results must agree with the CPU reference within fp32 tolerance."""
    if not is_gpu_available():
        pytest.skip("no GPU backend active")
    torch.manual_seed(0)
    a_cpu = torch.randn(64, 128)
    b_cpu = torch.randn(128, 64)
    device = get_device()
    got = (a_cpu.to(device) @ b_cpu.to(device)).cpu()
    torch.testing.assert_close(got, a_cpu @ b_cpu, rtol=1e-3, atol=1e-3)


def test_backward_pass_on_active_device():
    device = get_device()
    x = torch.randn(4, 8, device=device, requires_grad=True)
    layer = torch.nn.Linear(8, 8).to(device)
    layer(x).pow(2).sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad.cpu()).all()


# -------------------------------------------------------------- lightning ---


def test_make_trainer_builds_for_active_backend():
    from proteinfoundation.utils.lightning_backends import make_trainer

    trainer = make_trainer(logger=False, enable_checkpointing=False)
    assert trainer is not None


def test_make_trainer_downgrades_bf16_when_unsupported():
    from proteinfoundation.utils.lightning_backends import make_trainer

    trainer = make_trainer(precision="bf16-mixed", logger=False, enable_checkpointing=False)
    if not supports_bfloat16():
        assert "bf16" not in str(trainer.precision)


def test_directml_accelerator_registers():
    from proteinfoundation.utils.lightning_backends import DirectMLAccelerator

    assert isinstance(DirectMLAccelerator.auto_device_count(), int)
    if get_backend() == BACKEND_DIRECTML:
        assert DirectMLAccelerator.is_available()


# ------------------------------------------------- third-party op shims ---
#
# Six more DirectML defects, found while porting LigandMPNN onto this backend.
# Five of the six kill the process outright rather than raising, so there is
# nothing to catch and no traceback -- the run simply stops. They are patched
# globally in _install_directml_compat() because the broken operators are
# reached from third-party code we do not own.


def test_load_checkpoint_to_device_does_not_abort(tmp_path):
    """torch.load(map_location=<directml>) used to abort the interpreter.

    torch's deserialiser calls device_module.device(device) with a
    torch.device; torch_directml.device() wanted an int and raised TypeError,
    and once that was fixed the on-device deserialisation aborted. The
    supported route is to load on CPU and move.
    """
    path = tmp_path / "ckpt.pt"
    torch.save({"w": torch.randn(8, 8), "meta": {"n": 3}}, path)
    device = get_device()
    ckpt = torch.load(path, map_location="cpu")
    moved = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
             for k, v in ckpt.items()}
    assert moved["w"].shape == (8, 8)
    torch.testing.assert_close(moved["w"].cpu(), ckpt["w"])


def test_directml_device_ctor_accepts_torch_device():
    """torch.privateuseone.device(torch.device(...)) must not raise."""
    if get_backend() != BACKEND_DIRECTML:
        pytest.skip("DirectML-only shim")
    module = getattr(torch, "privateuseone", None)
    assert module is not None
    module.device(get_device())  # raised TypeError before the patch


def test_cross_matches_cpu():
    """aten::linalg_cross has no DirectML kernel; its CPU fallback segfaults."""
    torch.manual_seed(0)
    a_cpu, b_cpu = torch.randn(4, 7, 3), torch.randn(4, 7, 3)
    device = get_device()
    got = torch.cross(a_cpu.to(device), b_cpu.to(device), dim=-1).cpu()
    torch.testing.assert_close(got, torch.cross(a_cpu, b_cpu, dim=-1),
                               rtol=1e-4, atol=1e-5)


def test_one_hot_matches_cpu():
    """aten::one_hot segfaults on DirectML; F.one_hot is patched globally."""
    idx_cpu = torch.randint(0, 6, (3, 11))
    device = get_device()
    got = torch.nn.functional.one_hot(idx_cpu.to(device), 6).cpu()
    assert got.shape == (3, 11, 6)
    torch.testing.assert_close(got, torch.nn.functional.one_hot(idx_cpu, 6))


@pytest.mark.parametrize("shape", [(2, 3, 8), (2, 3, 4, 8), (2, 3, 4, 5, 8),
                                   (2, 3, 4, 5, 6, 8)])
def test_layer_norm_survives_high_rank(shape):
    """layer_norm segfaults on DirectML for rank >= 5, at any size.

    (2, 3, 4, 5, 8) killed the process just as reliably as
    (4, 296, 25, 25, 32), so this is about rank and not about memory.
    """
    torch.manual_seed(0)
    x_cpu = torch.randn(*shape)
    norm_cpu = torch.nn.LayerNorm(8)
    device = get_device()
    norm = torch.nn.LayerNorm(8).to(device)
    norm.load_state_dict(norm_cpu.state_dict())
    got = norm(x_cpu.to(device)).cpu()
    assert got.shape == shape
    torch.testing.assert_close(got, norm_cpu(x_cpu), rtol=1e-3, atol=1e-4)


def test_scatter_matches_cpu():
    """aten::scatter_ segfaults on DirectML, as scatter_add_ already did."""
    torch.manual_seed(0)
    base_cpu = torch.zeros(2, 9, 5)
    index_cpu = torch.randint(0, 9, (2, 1, 5))
    src_cpu = torch.randn(2, 1, 5)
    expected = base_cpu.clone().scatter_(1, index_cpu, src_cpu)

    device = get_device()
    got = base_cpu.clone().to(device).scatter_(
        1, index_cpu.to(device), src_cpu.to(device)).cpu()
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_scatter_falls_back_when_index_is_narrower():
    """The on-device mask path needs index to cover self's other dims.

    When it does not, the shim round-trips through the host rather than
    returning something plausible and wrong.
    """
    torch.manual_seed(0)
    base_cpu = torch.zeros(2, 9, 5)
    index_cpu = torch.randint(0, 9, (1, 1, 5))
    src_cpu = torch.randn(1, 1, 5)
    expected = base_cpu.clone().scatter_(1, index_cpu, src_cpu)

    device = get_device()
    got = base_cpu.clone().to(device).scatter_(
        1, index_cpu.to(device), src_cpu.to(device)).cpu()
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


# ------------------------------------------------- scalar x bool promotion ---
# `1e9 * bool_mask` is float32 on CPU but stays bool on DirectML, so the
# standard attention-mask idiom `attn + bias - 1e9 * (~mask)` fails at the
# SUBTRACTION with "Subtraction, the `-` operator, with a bool tensor is not
# supported" while the real fault is the multiply. Found in RF3's
# af3_diffusion_transformer.atom_attention.


def test_float_scalar_times_bool_mask_is_float():
    mask = torch.ones(4, 4, dtype=torch.bool, device=get_device())
    assert (1e9 * mask).dtype == torch.get_default_dtype()
    assert (mask * 1e9).dtype == torch.get_default_dtype()


def test_int_scalar_times_bool_mask_matches_cpu():
    mask = torch.ones(4, dtype=torch.bool, device=get_device())
    ref = torch.ones(4, dtype=torch.bool) * 2
    assert (mask * 2).dtype == ref.dtype, "int x bool must match CPU promotion"


def test_bool_scalar_times_bool_mask_stays_bool():
    mask = torch.ones(4, dtype=torch.bool, device=get_device())
    assert (mask * True).dtype == torch.bool


def test_attention_mask_idiom_runs():
    """The exact shape of the RF3 line that exposed this."""
    attn = torch.zeros(2, 4, 4, device=get_device())
    bias = torch.ones(2, 4, 4, device=get_device())
    mask = torch.zeros(2, 4, 4, dtype=torch.bool, device=get_device())
    out = attn + bias - 1e9 * mask
    assert out.dtype == torch.get_default_dtype()
    assert float(out.sum().cpu()) == pytest.approx(32.0)


def test_subtracting_a_bool_tensor_is_refused_like_cpu():
    """CPU torch refuses this, so DirectML must too.

    An earlier version of the shim promoted bool operands in subtraction,
    which made DirectML accept code that raises everywhere else. The shims
    exist to make this backend match CPU, not to exceed it.
    """
    a = torch.ones(4, device=get_device())
    b = torch.ones(4, dtype=torch.bool, device=get_device())
    with pytest.raises(RuntimeError):
        _ = a - b


# ----------------------------------------------------------- isnan dtypes ---
# torch.isnan ABORTS the process on DirectML for every dtype except float32
# (float64, int64, int32, bool, uint8 all core-dump with no traceback). Any
# NaN guard walking a mixed dict of tensors therefore kills the run -- this
# is what stopped RF3, inside foundry's _assert_no_nans.


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.int64, torch.int32,
              torch.bool, torch.uint8],
)
def test_isnan_survives_every_dtype(dtype):
    x = torch.ones(8, dtype=dtype, device=get_device())
    out = torch.isnan(x)
    assert out.dtype == torch.bool
    assert out.shape == x.shape
    assert not bool(out.any().cpu()), "ones() contains no NaN in any dtype"


def test_isnan_method_form_also_survives():
    x = torch.ones(4, dtype=torch.int64, device=get_device())
    assert not bool(x.isnan().any().cpu())


def test_isnan_still_detects_real_nans():
    """The shim must not turn the check into a no-op for floats."""
    x = torch.tensor([0.0, float("nan"), 1.0], device=get_device())
    out = torch.isnan(x)
    assert bool(out.any().cpu())
    assert int(out.sum().cpu()) == 1


def test_isnan_over_a_mixed_dict_is_the_rf3_pattern():
    """RF3's guard recurses over a dict mixing float and integer tensors."""
    feats = {
        "coords": torch.zeros(2, 3, device=get_device()),
        "index": torch.arange(4, device=get_device()),
        "mask": torch.ones(4, dtype=torch.bool, device=get_device()),
    }
    assert not any(bool(torch.isnan(v).any().cpu()) for v in feats.values())


# ---------------------------------------------------------------- einsum ---
# torch.einsum aborts on DirectML for contractions it cannot map (RF3's
# OuterProductMean, "bsli,bsmj->blmij": rank-4 x rank-4 -> rank-5). The shim
# decomposes two-operand contractions into a bmm and falls back to the CPU
# for anything it cannot normalise. Every equation RF3 actually uses is
# checked against the CPU result.

RF3_EINSUMS = [
    ("bsli,bsmj->blmij", (1, 2, 5, 3), (1, 2, 5, 3)),   # OuterProductMean
    ("bli,bmj->blmij", (1, 5, 3), (1, 5, 3)),           # structure_bias
    ("ijh,sjhc->sihc", (4, 4, 2), (3, 4, 2, 6)),        # RF3_blocks
    ("bijhd,bikhd->bijkh", (1, 3, 3, 2, 4), (1, 3, 3, 2, 4)),
    ("bijkh,bikhd->bijhd", (1, 3, 3, 3, 2), (1, 3, 3, 2, 4)),
    ("bikd,bjkd->bijd", (1, 3, 4, 5), (1, 3, 4, 5)),
    ("bkid,bkjd->bijd", (1, 4, 3, 5), (1, 4, 3, 5)),
    ("...ihd,...jhd->...ijh", (2, 3, 2, 4), (2, 3, 2, 4)),
    ("...ijh,...jhc->...ihc", (2, 3, 3, 2), (2, 3, 2, 5)),
]


@pytest.mark.parametrize("eq,sa,sb", RF3_EINSUMS)
def test_einsum_matches_cpu(eq, sa, sb):
    a_cpu, b_cpu = torch.randn(*sa), torch.randn(*sb)
    expected = torch.einsum(eq, a_cpu, b_cpu)
    got = torch.einsum(eq, a_cpu.to(get_device()), b_cpu.to(get_device())).cpu()
    assert got.shape == expected.shape, f"{eq}: shape {got.shape} != {expected.shape}"
    assert torch.allclose(got, expected, atol=1e-4), f"{eq}: values differ"


def test_einsum_three_operands_falls_back_correctly():
    a, b, c = torch.randn(2, 3), torch.randn(3, 4), torch.randn(4, 5)
    expected = torch.einsum("ij,jk,kl->il", a, b, c)
    got = torch.einsum(
        "ij,jk,kl->il", a.to(get_device()), b.to(get_device()), c.to(get_device())
    ).cpu()
    assert torch.allclose(got, expected, atol=1e-4)


def test_einsum_implicit_output_falls_back_correctly():
    a, b = torch.randn(2, 3), torch.randn(3, 4)
    expected = torch.einsum("ij,jk", a, b)
    got = torch.einsum("ij,jk", a.to(get_device()), b.to(get_device())).cpu()
    assert torch.allclose(got, expected, atol=1e-4)


def test_einsum_plain_matmul_still_right():
    a, b = torch.randn(8, 16), torch.randn(16, 4)
    expected = a @ b
    got = torch.einsum("ij,jk->ik", a.to(get_device()), b.to(get_device())).cpu()
    assert torch.allclose(got, expected, atol=1e-4)


# --------------------------------------------------------------- bfloat16 ---
# A cast to bfloat16 ABORTS on DirectML rather than raising. Model code casts
# unconditionally: RF3's pairformer sets force_bfloat16 = True and already
# exempts MPS, another non-CUDA backend that cannot do it. On this backend a
# bfloat16 request is served as float32.


def test_cast_to_bfloat16_does_not_abort():
    x = torch.ones(4, device=get_device())
    out = x.to(torch.bfloat16)
    assert out.shape == x.shape
    if get_backend() == BACKEND_DIRECTML:
        assert out.dtype == torch.float32, "bf16 must be served as float32 here"


def test_bfloat16_method_does_not_abort():
    x = torch.ones(4, device=get_device())
    out = x.bfloat16()
    if get_backend() == BACKEND_DIRECTML:
        assert out.dtype == torch.float32


def test_to_with_dtype_kwarg_is_demoted():
    x = torch.ones(4, device=get_device())
    out = x.to(dtype=torch.bfloat16)
    if get_backend() == BACKEND_DIRECTML:
        assert out.dtype == torch.float32


def test_to_still_moves_devices_and_other_dtypes():
    """The shim must not disturb ordinary .to() calls."""
    x = torch.ones(4)
    assert x.to(get_device()).device.type == get_device().type
    assert x.to(torch.float64).dtype == torch.float64
    assert x.to(get_device()).to(torch.int32).dtype == torch.int32


def test_rf3_force_bfloat16_idiom_runs():
    """The exact pairformer line that aborted."""
    a = torch.randn(2, 8, 16, device=get_device())
    if a.device.type != "mps":
        a = a.to(torch.bfloat16)
    assert float(a.sum().cpu()) == pytest.approx(float(a.sum().cpu()))


# ------------------------------------------------ layer_norm, multi-dim ---
# Normalising over more than one trailing dim segfaults on DirectML at ANY
# rank -- the earlier rank>=5 flatten does not help, because the offending
# dims are the normalised ones. RF3's auxiliary heads do
# F.layer_norm(x, normalized_shape=x.shape) on a rank-3 tensor.


@pytest.mark.parametrize("shape", [(1, 64, 128), (2, 8, 16), (4, 4, 4, 8)])
def test_layer_norm_over_all_dims_matches_cpu(shape):
    x = torch.randn(*shape)
    expected = torch.nn.functional.layer_norm(x, x.shape)
    got = torch.nn.functional.layer_norm(
        x.to(get_device()), x.shape
    ).cpu()
    assert got.shape == expected.shape
    assert torch.allclose(got, expected, atol=1e-4)


def test_layer_norm_over_two_trailing_dims_matches_cpu():
    x = torch.randn(3, 5, 8, 16)
    expected = torch.nn.functional.layer_norm(x, (8, 16))
    got = torch.nn.functional.layer_norm(x.to(get_device()), (8, 16)).cpu()
    assert torch.allclose(got, expected, atol=1e-4)


def test_layer_norm_multidim_with_weight_and_bias():
    x = torch.randn(2, 4, 6)
    w = torch.randn(4, 6)
    b = torch.randn(4, 6)
    expected = torch.nn.functional.layer_norm(x, (4, 6), w, b)
    got = torch.nn.functional.layer_norm(
        x.to(get_device()), (4, 6), w.to(get_device()), b.to(get_device())
    ).cpu()
    assert torch.allclose(got, expected, atol=1e-4)


def test_layer_norm_single_dim_unchanged():
    """The common case must still go through the native path correctly."""
    x = torch.randn(2, 8, 16)
    expected = torch.nn.functional.layer_norm(x, (16,))
    got = torch.nn.functional.layer_norm(x.to(get_device()), (16,)).cpu()
    assert torch.allclose(got, expected, atol=1e-4)


# ----------------------------------------------------------------- unique ---
# torch.unique returns an EMPTY tensor on DirectML for narrow integer dtypes
# (int16 especially) instead of the distinct values, without raising. RF3's
# symmetry resolution reads subunit ids from an int16 tensor this way and
# then calls max() on an empty dict. int64 works, so a probe at the default
# dtype misses it entirely -- this is the cdist failure mode again.


@pytest.mark.parametrize(
    "dtype", [torch.int16, torch.int8, torch.uint8, torch.int32,
              torch.int64, torch.float32],
)
def test_unique_matches_cpu_for_every_dtype(dtype):
    src = torch.tensor([3, 1, 1, 2, 3, 2, 0], dtype=dtype)
    expected = torch.unique(src)
    got = torch.unique(src.to(get_device())).cpu()
    assert got.numel() > 0, f"unique() returned nothing for {dtype}"
    assert torch.equal(got.to(expected.dtype), expected)


def test_unique_of_a_constant_int16_is_not_empty():
    """The exact RF3 case: a single-valued int16 id vector."""
    x = torch.zeros(498, dtype=torch.int16, device=get_device())
    out = torch.unique(x).cpu()
    assert out.tolist() == [0]


def test_unique_with_counts_and_inverse():
    src = torch.tensor([2, 1, 2, 0], dtype=torch.int16)
    e_vals, e_inv, e_cnt = torch.unique(src, return_inverse=True, return_counts=True)
    g_vals, g_inv, g_cnt = torch.unique(
        src.to(get_device()), return_inverse=True, return_counts=True
    )
    assert torch.equal(g_vals.cpu().to(e_vals.dtype), e_vals)
    assert torch.equal(g_inv.cpu().to(e_inv.dtype), e_inv)
    assert torch.equal(g_cnt.cpu().to(e_cnt.dtype), e_cnt)


def test_tensor_unique_method_form():
    x = torch.tensor([5, 5, 7], dtype=torch.int16, device=get_device())
    assert x.unique().cpu().tolist() == [5, 7]


# ----------------------------------------------------------- linalg on DML ---
# torch.linalg.svd / det segfault on DirectML, taking Kabsch superposition
# with them (RF3's _rms_align in af3_losses). The matrices are 3x3, so these
# are computed on the CPU.


def test_linalg_svd_matches_cpu():
    a = torch.randn(4, 3, 3)
    eu, es, ev = torch.linalg.svd(a)
    gu, gs, gv = torch.linalg.svd(a.to(get_device()))
    assert torch.allclose(gs.cpu(), es, atol=1e-4)
    assert gu.shape == eu.shape and gv.shape == ev.shape


def test_linalg_det_matches_cpu():
    a = torch.randn(5, 3, 3)
    assert torch.allclose(torch.linalg.det(a.to(get_device())).cpu(),
                          torch.linalg.det(a), atol=1e-4)


def test_linalg_inv_matches_cpu():
    a = torch.eye(3).repeat(2, 1, 1) * 2.0
    assert torch.allclose(torch.linalg.inv(a.to(get_device())).cpu(),
                          torch.linalg.inv(a), atol=1e-5)


def test_kabsch_superposition_runs_on_device():
    """The RF3 _rms_align shape: SVD, det, sign correction, recomposition."""
    dev = get_device()
    moving = torch.randn(2, 1, 8, 3, device=dev)
    fixed = torch.randn(1, 3, 8, 3, device=dev)
    c = torch.einsum("...ji,...jk->...ik", moving, fixed)
    u, s, v = torch.linalg.svd(c)
    r = u @ v
    f = torch.eye(3, device=dev)[None, None].repeat(2, 3, 1, 1)
    f[..., -1, -1] = torch.sign(torch.linalg.det(r))
    r = u @ f @ v
    assert r.shape == (2, 3, 3, 3)
    assert bool(torch.isfinite(r.cpu()).all())


# ------------------------------------------------ einsum with broadcasting ---
# A shared index can be 1 in one operand and N in the other. RF3's Kabsch
# does einsum("...ji,...jk->...ik", (Nambig,1,L,3), (1,Nbatch,L,3)). The
# first version of the decomposition took whichever operand it saw last for
# each index size, reshaped wrongly and aborted.


@pytest.mark.parametrize(
    "sa,sb",
    [
        ((2, 1, 8, 3), (1, 3, 8, 3)),   # the RF3 Kabsch call
        ((1, 4, 6, 3), (5, 1, 6, 3)),
        ((1, 1, 4, 2), (3, 2, 4, 2)),
    ],
)
def test_einsum_broadcasts_batch_dims_like_cpu(sa, sb):
    eq = "...ji,...jk->...ik"
    a, b = torch.randn(*sa), torch.randn(*sb)
    expected = torch.einsum(eq, a, b)
    got = torch.einsum(eq, a.to(get_device()), b.to(get_device())).cpu()
    assert got.shape == expected.shape, f"{got.shape} != {expected.shape}"
    assert torch.allclose(got, expected, atol=1e-4)


def test_einsum_broadcast_in_a_free_index():
    a, b = torch.randn(1, 5, 4), torch.randn(3, 5, 6)
    expected = torch.einsum("bij,bik->bjk", a, b)
    got = torch.einsum("bij,bik->bjk", a.to(get_device()), b.to(get_device())).cpu()
    assert torch.allclose(got, expected, atol=1e-4)


def test_linalg_svd_returns_a_named_tuple():
    """The CPU-fallback wrapper must rebuild torch's structseq correctly.

    torch.linalg.svd returns torch.return_types.svd, a structseq whose
    constructor takes a single sequence. Splatting it raises
    "structseq() takes at most 2 arguments (3 given)".
    """
    a = torch.randn(2, 3, 3, device=get_device())
    out = torch.linalg.svd(a)
    assert hasattr(out, "U") and hasattr(out, "S") and hasattr(out, "Vh")
    u, s, vh = out
    assert u.device.type == a.device.type
    assert s.shape == (2, 3)


def test_linalg_slogdet_named_fields_survive():
    a = torch.eye(3, device=get_device())[None].repeat(2, 1, 1)
    out = torch.linalg.slogdet(a)
    assert hasattr(out, "sign") and hasattr(out, "logabsdet")


# ----------------------------------------------------------- torch.eye ---
# torch.eye(n, device=dml) returns an EMPTY tensor; the next op on it aborts
# with std::system_error. This module's eye() helper worked around it for
# callers that used the helper -- RF3's Kabsch calls torch.eye directly, so
# the function itself is now patched.


def test_torch_eye_direct_is_a_real_identity():
    out = torch.eye(3, device=get_device())
    assert out.shape == (3, 3), f"torch.eye returned {out.shape}"
    assert torch.equal(out.cpu(), torch.eye(3))


def test_torch_eye_two_arg_form():
    out = torch.eye(3, 4, device=get_device())
    assert out.shape == (3, 4)
    assert torch.equal(out.cpu(), torch.eye(3, 4))


def test_torch_eye_repeat_is_the_rf3_kabsch_idiom():
    f = torch.eye(3, 3, device=get_device())[None, None].repeat(2, 3, 1, 1)
    assert f.shape == (2, 3, 3, 3)
    f[..., -1, -1] = -1.0
    assert float(f.cpu()[0, 0, -1, -1]) == -1.0


def test_torch_eye_honours_dtype():
    out = torch.eye(2, device=get_device(), dtype=torch.float64)
    assert out.dtype == torch.float64
    assert out.shape == (2, 2)
