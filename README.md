# Proteina-Complexa for AMD GPUs and CPU

This is a fork of NVIDIA's [Proteina-Complexa](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa),
the flow-matching model for designing protein binders against protein and
small-molecule targets. Upstream needs an NVIDIA GPU. This fork runs the
same code and the same released weights on:

- **AMD Radeon cards on Windows**, through DirectML under WSL2. This is the
  only working route for RDNA2 cards like the RX 6800 on Windows, because
  ROCm under WSL doesn't see them.
- **AMD cards on Linux** through ROCm.
- **Any machine with no GPU** at all.

NVIDIA behaviour is unchanged. If CUDA is available it's still picked first.

For the method itself (what the model does, the benchmarks, the wet-lab
results), see the [upstream README](docs/UPSTREAM_README.md), the
[paper](https://arxiv.org/abs/2603.27950) and the
[project page](https://research.nvidia.com/labs/genair/proteina-complexa/).

## Does it give the same answers?

Yes. I checked that rather than assuming it. DirectML has several bugs that
return wrong numbers without raising an error (details below), and the first
working build turned out to be one of them: it finished, wrote sensible-looking
PDB files, and had the wrong local geometry.

These are the final numbers for the shipped `39_7V11_LIGAND` target, run with
the released ligand checkpoint and 400 sampling steps:

| Backend | Mean CA–CA (ideal 3.80 Å) | Backbone bonds out of tolerance | Clashes |
|---|---|---|---|
| CPU | 3.807 / 3.798 / 3.796 Å | 0 of 299 | 0 |
| DirectML (RX 6800) | 3.807 / 3.798 / 3.797 Å | 0 of 299 | 0 |

The two backends agree sample for sample. There's also a test suite (about 130
tests) that runs each patched operation on the device and compares it with the
CPU result.

## Speed

These are seconds per sample for a 100-residue ligand binder at 400 steps,
comparing an RX 6800 under WSL2 with a 32-thread Xeon Gold 5218R:

| Batch size | CPU | DirectML |
|---|---|---|
| 1 | 244 s | 477 s |
| 8 | 189 s | **134 s** |

At batch size 1, DirectML is slower than the CPU because it spends its time
launching small operations. Use a batch size of 8 or more on DirectML. On
native Linux with a supported card, use ROCm instead.

## Install

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The installer
creates `.venv` in the repo.

```bash
git clone https://github.com/chasegibson04/Proteina-Complexa-AMD.git
cd Proteina-Complexa-AMD

./env/build_uv_env.sh --minimal --backend directml   # AMD/Intel GPU, Windows + WSL2
# or: --backend cpu    (no GPU)
# or: --backend rocm   (AMD GPU, native Linux)
# or: --backend cuda   (NVIDIA; this is the default)

source .venv/bin/activate
python env/smoke_test.py --minimal --backend directml
```

`--minimal` installs enough to generate designs. Leave it off to also install
AlphaFold2 (through JAX), tmol and RoseTTAFold3 for the reward and evaluation
steps. On non-NVIDIA machines those run on the CPU.

For DirectML, run everything inside WSL2 (Ubuntu 22.04 or 24.04) with a recent
Windows GPU driver. You don't need any GPU packages inside WSL, because Windows
provides the device. `torch-directml` only exists for PyTorch 2.4.1, so the
DirectML environment is pinned to that version.

## Set up and get the weights

The model weights are NVIDIA's, released under the
[NVIDIA Open Model License](licenses/license_weights.txt). This repo doesn't
include or redistribute them. Download them from NVIDIA with the upstream tool:

```bash
complexa init          # writes .env; edit it if your paths differ
complexa init uv       # writes env.sh from .env
source env.sh          # needed in every new shell before complexa commands
complexa download --all
```

If you're on WSL, keep the checkpoints on the Linux filesystem (for example
under `~` or `/opt`), not on a mounted Windows drive. Reading the 4 GB
autoencoder through `/mnt/c` ran at 8 MB/s. From ext4 it ran at 514 MB/s.

## Run it

The commands are the same as upstream, and the backend is picked
automatically. With a `--minimal` install, run the generation step on its own:

```bash
complexa generate configs/search_ligand_binder_local_pipeline.yaml \
    ++run_name=ligand_test \
    ++generation.task_name=39_7V11_LIGAND \
    ++generation.search.algorithm=single-pass \
    ++generation.reward_model=null \
    ++generation.dataloader.batch_size=8
```

`reward_model=null` turns off the RF3 reward, which the minimal install
doesn't include. The search algorithms other than `single-pass` need a
reward, so use those with the full install.

Leave `USE_V2_COMPLEXA_ARCH` at `False` for the protein and ligand
checkpoints. Only the AME pipeline uses `True`, and its config sets it for
you. If it's wrong, the checkpoint still loads without an error, but every
structure comes out collapsed. Running
`python -m script_utils.gpu_time.validate_backend_outputs <output dir>` on
your results catches this and other silent failures.

`complexa design` runs generation, evaluation and analysis in one go.
Evaluation refolds the designs with ESMFold, AlphaFold2 or RF3, so it needs
the full install and those models' weights.

To force a backend, set `COMPLEXA_DEVICE`:

```bash
export COMPLEXA_DEVICE=cpu    # or directml, rocm, cuda, mps, cuda:1
```

If you ask for a backend that isn't there, you get an error. It never falls
back to the CPU without telling you, so a benchmark can't quietly run on the
wrong device. To see what was picked:

```bash
python -c "from proteinfoundation.utils.device_utils import log_device_banner; log_device_banner()"
```

## Backend support

| Backend | Status |
|---|---|
| `cuda` (NVIDIA) | Upstream behaviour, unchanged |
| `directml` (AMD/Intel on Windows + WSL2) | Tested on an RX 6800; output matches the CPU |
| `cpu` | Tested; output matches the reference |
| `rocm` (AMD on Linux) | Goes through PyTorch's CUDA path. The installer supports it, but I haven't run it on ROCm hardware |
| `mps` (Apple silicon) | Gets selected automatically; barely tested |

## What changed from upstream

The backend code is in `src/proteinfoundation/utils/`:

- **`device_utils.py`** chooses the backend. It also replaces the upstream
  code that assumed CUDA: the hard `torch.cuda.is_available()` assert, direct
  `.cuda()` calls and `bf16-mixed` precision, which DirectML can't run. On
  DirectML it patches the torch operations that crash or return wrong results.
- **`lightning_backends.py`** lets PyTorch Lightning drive a DirectML device.
  Lightning's `accelerator="gpu"` setting only knows about CUDA.
- **`scatter_utils.py`** is a plain-PyTorch replacement for `torch_scatter`.
  `torch_scatter` is a compiled extension that only ships CUDA and CPU builds.

About twenty call sites across the model, metrics and rewards were updated to
use these. Other changes:

- `env/build_uv_env.sh` and `env/smoke_test.py` take a `--backend` option.
- `.gitattributes` forces LF line endings. Without it, a Windows checkout breaks
  every shell script under WSL, including the weight downloader.
- The tests are in `tests/test_device_backends.py`. There are also a benchmark
  and an output validator in `script_utils/gpu_time/`.

### DirectML bugs worth knowing about

If you're porting another model to DirectML, these are worth knowing. They
were found by running this model, not taken from documentation:

- **`float_tensor * bool_mask` returns a bool tensor**, so the values are lost.
  This is the standard masking idiom, and it destroyed the coordinates at the
  first mask without any error.
- **Writing through a sliced view is silently dropped.** For example,
  `t[:, :, 1, :] = x` leaves `t` unchanged.
- **`torch.cdist` returns the wrong shape**, and `torch.eye` and `torch.unique`
  (on int16) return empty tensors. None of these raises an error.
- **bfloat16, `isnan` on anything but float32, some `einsum` patterns,
  `cross`, `one_hot`, `scatter_`, high-rank `layer_norm` and the `linalg`
  decompositions** crash the whole process from native code, so Python can't
  catch them.

All of them are handled automatically when DirectML is selected. The full
list, with workarounds and the reasoning behind each, is in
[docs/AMD_GPU_AND_CPU.md](docs/AMD_GPU_AND_CPU.md).

## Tests

```bash
COMPLEXA_DEVICE=cpu      pytest tests/test_device_backends.py
COMPLEXA_DEVICE=directml pytest tests/test_device_backends.py
```

## Limitations

- AlphaFold2 (JAX), Amber relaxation and tmol have no AMD GPU path. They run
  on the CPU here, so full evaluation pipelines are slower than on NVIDIA.
- Training hasn't been validated off CUDA. This fork targets inference.
- DirectML can't run bfloat16, so it runs in fp32.

## Documentation

| | |
|---|---|
| [AMD GPU and CPU guide](docs/AMD_GPU_AND_CPU.md) | Setup, measurements, every DirectML caveat |
| [Upstream README](docs/UPSTREAM_README.md) | Full upstream install, configuration, data and CLI reference |
| [Inference](docs/INFERENCE.md) · [Configuration](docs/CONFIGURATION_GUIDE.md) · [Evaluation](docs/EVALUATION_METRICS.md) · [Training](docs/TRAINING.md) | Upstream guides; they apply unchanged |

## License and credit

All the modeling work is by NVIDIA and the Proteina-Complexa authors. Please
cite their papers (see the
[upstream README](docs/UPSTREAM_README.md#citation)) if you use this.

The code is Apache-2.0, as it is upstream (see [LICENSE](LICENSE)). The
changes in this fork are under the same license, and the files that differ
from upstream are listed above. The model weights aren't part of this repo
and stay under NVIDIA's
[Open Model License](licenses/license_weights.txt). Third-party licenses are
in [licenses/](licenses/).

This fork isn't affiliated with or endorsed by NVIDIA.
