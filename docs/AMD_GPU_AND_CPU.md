# AMD GPU and CPU guide

This fork adds non-CUDA inference to Proteina-Complexa. The tested setup is an
RX 6800 (16 GB) under WSL2 using DirectML, with CPU runs for comparison.
The [README](../README.md) has the install and first-run commands.

## Backend support

| Backend | Setup | Validation in this fork |
|---|---|---|
| DirectML | Windows + WSL2, PyTorch 2.4.1 | RX 6800; ligand generation and backend tests |
| CPU | Linux or WSL2, PyTorch 2.7.0 from the installer | Ligand generation; backend tests on 2.4.1 and 2.7.0 |
| ROCm | Native Linux, PyTorch 2.7.0 with ROCm 6.3 | Installer option only; not tested on hardware |
| CUDA | Upstream NVIDIA setup, PyTorch 2.7.0 with CUDA 12.6 | Not retested for this fork |
| MPS | Automatic device detection on Apple silicon | No validated install or end-to-end results |

Automatic selection checks CUDA/ROCm, then MPS, then DirectML, then CPU.
ROCm uses PyTorch's `torch.cuda` interface. Set `COMPLEXA_DEVICE` to select a
backend explicitly:

```bash
export COMPLEXA_DEVICE=directml
python -c "from proteinfoundation.utils.device_utils import log_device_banner; log_device_banner()"
```

Other values are `cpu`, `rocm`, `cuda`, `mps`, and indexed CUDA devices such
as `cuda:1`. An unavailable explicit backend raises an error. DirectML's
operation-level CPU fallbacks still apply when DirectML is selected.

## Installation and paths

Use the [README setup instructions](../README.md#install), including editing
`.env`, running both init steps, and downloading the correct model weights.
For DirectML, run the installer inside WSL2 with a current Windows GPU driver.
Microsoft's [WSL guide](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-wsl)
covers the host requirements. Don't install a Linux display driver inside WSL.

The installer accepts `--backend directml|cpu|rocm|cuda`, with CUDA as the
default. `--minimal` skips JAX/AF2, tmol, Foundry/RF3, and Modin/Ray. To use
that install with the ligand config, select `single-pass` and set
`generation.reward_model=null`; the default config constructs an RF3 reward.

For non-CUDA full installs, the script selects CPU JAX. Full reward and
evaluation pipelines need their own weights and, for some metrics, external
binaries. They haven't all been validated on these backends.

The installer pins DirectML to `torch==2.4.1+cpu` plus `torch-directml`.
If another package changes torch, check the environment before running:

```bash
python -c "import torch, torch_directml; print(torch.__version__, torch_directml.device_count())"
```

Keep the clone and checkpoints on WSL's Linux filesystem. In a measured read
of the 4 GB autoencoder, the Windows-mounted filesystem delivered 8 MB/s
(498 s), compared with 514 MB/s (7.6 s) on WSL ext4. These are file-read
measurements, separate from generation time.

The local ligand pipeline uses `./ckpts` directly. If the checkpoint directory
is elsewhere, pass both paths:

```bash
# Add these overrides to the generation command in the README:
++ckpt_path=/path/to/ckpts \
++autoencoder_ckpt_path=/path/to/ckpts/complexa_ligand_ae.ckpt
```

## Validation results

The recorded CPU/DirectML comparison used the released ligand checkpoint,
`39_7V11_LIGAND`, 100-residue binders, single-pass sampling, and 400 steps.
Each slash-separated value is one sample.

| Backend | Mean CA–CA (Å; expected about 3.80) | Backbone bonds outside ±0.25 Å | CA clashes |
|---|---|---|---|
| CPU | 3.807 / 3.798 / 3.796 | 0 of 299 per sample | 0 |
| DirectML | 3.807 / 3.798 / 3.797 | 0 of 299 per sample | 0 |

A further recorded DirectML batch of eight passed the geometry checks, with
mean CA spacing of 3.785–3.803 Å. Fresh-clone release checks also passed on
DirectML (eight samples) and CPU (two samples). The release record reports
130 backend tests passing on DirectML with torch 2.4.1 and CPU with torch
2.4.1 and 2.7.0.

These results check backend operations and basic backbone geometry on the
tested target. They don't establish identical coordinates, binding affinity,
or performance across all pipelines and targets.

Run the geometry checker on new outputs:

```bash
python -m script_utils.gpu_time.validate_backend_outputs /path/to/run
```

It checks N–CA, CA–C, and peptide C–N bond lengths, mean CA spacing, radius of
gyration, and non-adjacent CA clashes under 3 Å. It prefers `*_binder.pdb`
files; if none exist, it reads every PDB in the directory. For full-complex
outputs, provide a separate directory of binder chains to avoid counting
chain boundaries as peptide bonds. A successful exit allows up to 10% of
backbone bonds outside tolerance; inspect the reported counts as well.
Check that it actually found PDB files: an empty directory also exits successfully.

The released protein and ligand checkpoints need
`USE_V2_COMPLEXA_ARCH=False`. AME uses `True`, set in its pipeline config.
Checkpoint loading uses `strict=False`, so the wrong architecture can load
without an error and produce collapsed structures.

## Measured throughput

RX 6800 (16 GB) under WSL2, compared with a Xeon Gold 5218R using 32 CPU
threads. These are generation seconds per sample for a 100-residue ligand
binder at 400 steps in fp32.

| Batch size | CPU | DirectML |
|---|---|---|
| 1 | 244 s | 477 s |
| 3 | — | 257 s |
| 8 | 189 s | 134 s |

Batch size 8 was about 1.41 times faster on DirectML than CPU in this test.
At batch size 1, DirectML was slower. Small batches spend much of their time
on operation dispatch. Eight samples per batch is a reasonable starting point
on this card; memory requirements increase with structure size.

Set both the number of samples and the batch size for a batch of eight:

```bash
# Add these overrides to the README generation command:
++generation.dataloader.dataset.nres.nsamples=8 \
++generation.dataloader.batch_size=8
```

`generation.search.max_batch_size` inherits `dataloader.batch_size` in the
ligand config. Setting batch size alone leaves the default sample count at two.
The [benchmark script](../script_utils/gpu_time/benchmark_backends.py) measures
individual model blocks; those results aren't end-to-end generation timings.

## RX 6800 under WSL2

ROCm did not expose the RX 6800 to the tested WSL environment. `/dev/dxg`
and `libdxcore.so` were present, but `rocminfo` listed only a CPU agent after
installing AMD's WSL ROCr runtime. DirectML reached the GPU through Direct3D 12.

That observation applies to this machine and driver setup. This fork doesn't
establish ROCm compatibility for other cards, drivers, or native Linux systems.
The `--backend rocm` option selects PyTorch's ROCm 6.3 wheels; check the
[PyTorch version instructions](https://pytorch.org/get-started/previous-versions/)
and your GPU's compatibility before using it.

## DirectML workarounds

The issues below were observed with torch-directml / PyTorch 2.4.1 on the
RX 6800. They describe this tested stack, rather than every DirectML version
or device. The patches are installed by `get_backend()` in
[`device_utils.py`](../src/proteinfoundation/utils/device_utils.py).

### Incorrect results without an exception

| Operation | Observed behavior | Workaround |
|---|---|---|
| Float tensor multiplied by a bool mask | Returns bool and loses the float values | Promote operand dtypes before multiplication; bool × bool stays bool |
| Assignment such as `t[:, :, 1, :] = x` | Write is dropped | Use `select`/`narrow` views for basic indexing, `index_put_` for advanced indexing, or CPU fallback |
| `torch.cdist` | Wrong shape for the tested batched inputs | Compute distances using supported tensor operations |
| `torch.eye` | Empty tensor | Construct on CPU and copy to the device |
| `torch.unique` on int16 | Empty tensor | Run on CPU |

The sliced-assignment issue affected the coordinate tensor used for pairwise
distance features. Before the fix, generation completed but the resulting
backbones had mean CA spacing of 4.86–5.55 Å and about 63% of backbone bonds
outside tolerance. This is why the release checks include output geometry
as well as operation tests.

### Crashes and unsupported operations

| Operation | Observed issue | Workaround |
|---|---|---|
| bfloat16 | Native abort | Use fp32; requested bf16 precision is rewritten to `32-true` |
| `F.one_hot` | Segfault | Compare indices against `arange` on the device |
| `Tensor.scatter_add_` | Native abort | Repo uses `scatter_utils` with `index_add_`; no global patch |
| `Tensor.scatter_` | Segfault | Masked `where`; CPU fallback for unsupported cases |
| `torch.cross` | Segfault | Explicit multiply/subtract components |
| `F.layer_norm` | Segfault for rank ≥5 or multiple normalized dimensions | Reshape or calculate mean/variance directly |
| `torch.isnan` outside float32 | Native abort | All-False for integers; CPU for other floating types |
| Some `torch.einsum` patterns | Native abort | Rewrite supported patterns as `bmm`; otherwise CPU |
| `torch.linalg` decompositions | Segfault or `E_INVALIDARG` | CPU fallback |
| `torch.load(map_location=dml)` | Device-constructor `TypeError` | Wrap `torch_directml.device()` to accept a `torch.device` |

The linalg fallback handles small matrices used in alignment, but it applies
to other matrix sizes too. CPU transfers can affect performance.

Mixed-dtype `torch.where` also segfaulted in the alignment code.
`align_utils.mean_w_mask` now uses `clamp(min=1)` to avoid that branch.

`torch.inference_mode()` raised
`RuntimeError: Cannot set version_counter for inference tensor` on batch views.
`inference_context()` uses `torch.no_grad()` on DirectML. Autocast also failed
on `aten::normal_`; the tested inference path uses fp32.

These patches cover the operations exercised by the tests and generation runs.
Other unsupported operations may warn and fall back to CPU, raise an error,
or need another workaround. To inspect the compatibility layer's counted
fallbacks:

```python
from proteinfoundation.utils.device_utils import directml_fallback_stats
print(directml_fallback_stats())
```

## Rewards and evaluation

- AF2/ColabDesign uses JAX. This installer's non-CUDA path selects CPU JAX.
- Amber relaxation defaults to CPU for DirectML, MPS, and CPU. The wrapper
  treats ROCm as a CUDA device, so its OpenMM path still needs hardware validation.
- tmol has compiled extensions and may need additional build dependencies.
  Its installation and reward path aren't guaranteed by a successful minimal install.
- RF3 was exercised on CPU in the local setup. That doesn't establish complete
  DirectML or ROCm support for RF3 and its dependencies.
- Foldseek, MMseqs2, DSSP, and `sc` aren't installed by the public environment
  builder. Check the paths in `.env` before enabling metrics that need them.

`COMPLEXA_DEVICE` controls this fork's PyTorch device selection. It doesn't
configure JAX or guarantee that every external tool follows that selection.
Training on non-CUDA devices hasn't been validated.

## Tests and source

```bash
# With pytest installed in the active environment:
COMPLEXA_DEVICE=cpu pytest tests/test_device_backends.py
COMPLEXA_DEVICE=directml pytest tests/test_device_backends.py
```

Native DirectML aborts terminate pytest too. When investigating a crashing
operation, run the relevant test separately.

- [Device selection and compatibility patches](../src/proteinfoundation/utils/device_utils.py)
- [Lightning integration](../src/proteinfoundation/utils/lightning_backends.py)
- [Scatter replacement](../src/proteinfoundation/utils/scatter_utils.py)
- [Backend tests](../tests/test_device_backends.py)
- [Benchmarks and geometry validator](../script_utils/gpu_time/)

The repo's `.gitattributes` keeps shell scripts in LF format for WSL and Linux.
