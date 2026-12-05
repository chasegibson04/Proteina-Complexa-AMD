# Proteina-Complexa for AMD GPUs and CPU

I added AMD GPU and CPU support to NVIDIA's
[Proteina-Complexa](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa)
to run it on my RX 6800. This fork uses NVIDIA's released models to design
protein binders for protein and small-molecule targets.

DirectML under WSL2 and CPU inference have been tested end to end with the
ligand model. The installer also has a ROCm option, but I haven't tested it
on ROCm hardware. CUDA remains the default install option.

| Backend | Status in this fork |
|---|---|
| DirectML | Tested on an RX 6800 (16 GB) under Windows + WSL2, with PyTorch 2.4.1 |
| CPU | Tested with PyTorch 2.4.1 and 2.7.0 |
| ROCm | Installer provided for native Linux; not tested on hardware |
| CUDA | Upstream path; not retested here |
| MPS | Device detection exists; no validated setup or end-to-end results here |

For the model, papers, and NVIDIA's results, see the
[upstream README](docs/UPSTREAM_README.md). The instructions below cover this fork.

## Install

Run these commands in a Linux shell. For DirectML, use WSL2 with Ubuntu 22.04
or 24.04 and an up-to-date Windows GPU driver. Microsoft's
[DirectML setup guide](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-wsl)
covers the Windows and WSL requirements. A separate Linux display driver isn't needed.

Keep the repo and weights on WSL's Linux filesystem, such as under `~`.
Loading the checkpoints from a Windows drive mounted under `/mnt` was much
slower in testing.

```bash
git clone https://github.com/chasegibson04/Proteina-Complexa-AMD.git
cd Proteina-Complexa-AMD

./env/build_uv_env.sh --minimal --backend directml
source .venv/bin/activate
python env/smoke_test.py --minimal --backend directml
```

Use `--backend cpu` in both commands for a CPU install. The other installer
options are `rocm` and `cuda`; omitting `--backend` selects CUDA.
The script uses [uv](https://docs.astral.sh/uv/), installs it if needed, and
creates a Python 3.12 environment in `.venv`.

`--minimal` installs the dependencies for generation without folding rewards.
For search with AF2/RF3 rewards or for refolding and evaluation, omit
`--minimal` and download the corresponding model weights. The full installer
uses CPU JAX on non-CUDA backends. It attempts to install tmol, but a tmol
installation failure is only reported as a warning. Foldseek, MMseqs2, DSSP,
and the `sc` binary are separate dependencies for the features that use them.

The DirectML environment is pinned to PyTorch 2.4.1. Avoid upgrading torch in
that environment; the CPU, ROCm, and CUDA installer options use PyTorch 2.7.0.

## Configure paths and download weights

From the repo root, create the local configuration:

```bash
complexa init
```

Edit `.env` before continuing. For the bundled ligand example, set:

- `LOCAL_CODE_PATH` to the absolute Linux path of this clone.
- `LOCAL_DATA_PATH` to this clone's `assets` directory, which contains `target_data`.
- `LOCAL_CHECKPOINT_PATH` to this clone's `ckpts` directory.
- `USE_V2_COMPLEXA_ARCH=False` for the released protein and ligand models.

The example pipeline reads its checkpoints from `./ckpts` directly. If you
store them elsewhere, also override `ckpt_path` and `autoencoder_ckpt_path`
in the generation command; changing `.env` alone won't change those YAML values.

```bash
complexa init uv
source env.sh
complexa download --complexa-ligand
complexa download --status
```

`--complexa-ligand` downloads the ligand model and its autoencoder, which are
the weights needed for the example below. Check that both
`ckpts/complexa_ligand.ckpt` and `ckpts/complexa_ligand_ae.ckpt` are present.
For other pipelines, use `--complexa` (protein) or `--complexa-ame` (AME).
`--all` downloads community models such as AF2 and RF3; it does **not**
download the Complexa models. `--everything` downloads both groups.

In each new shell, activate `.venv` and run `source env.sh` before using
`complexa`. Run the commands from the repo root.

## Generate ligand binders

This generates eight samples for the bundled `39_7V11_LIGAND` target, using
single-pass sampling without the RF3 reward:

```bash
complexa generate configs/search_ligand_binder_local_pipeline.yaml \
    ++run_name=ligand_test \
    ++generation.task_name=39_7V11_LIGAND \
    ++generation.search.algorithm=single-pass \
    ++generation.reward_model=null \
    ++generation.dataloader.dataset.nres.nsamples=8 \
    ++generation.dataloader.batch_size=8
```

Both `single-pass` and `reward_model=null` are needed for this minimal-install
example. The default ligand config uses best-of-N search and constructs an RF3
reward model. A larger batch size alone doesn't increase the number of samples.

Results are written under
`inference/search_ligand_binder_local_pipeline_39_7V11_LIGAND_ligand_test/`.
Check the backbone geometry after generation:

```bash
python -m script_utils.gpu_time.validate_backend_outputs \
    inference/search_ligand_binder_local_pipeline_39_7V11_LIGAND_ligand_test
```

The validator checks backbone bond lengths, CA spacing, compactness, and
non-adjacent CA clashes. It doesn't establish binding affinity or replace
refolding and evaluation. Use it on a directory containing only the binder
PDBs if the run also contains full complexes; it prefers `*_binder.pdb` files
when present.

Keep `USE_V2_COMPLEXA_ARCH=False` for the protein and ligand checkpoints.
The AME pipeline sets it to `True` through its config. A mismatched setting
can load without an error and produce collapsed structures because checkpoint
loading uses `strict=False`.

`complexa design` runs the full generate → filter → evaluate → analyze
pipeline. It needs the dependencies, weights, and external tools requested by
that pipeline. See the [inference guide](docs/INFERENCE.md) for those workflows.

## Select a device

The code detects the backend automatically. To select one explicitly:

```bash
export COMPLEXA_DEVICE=directml   # cpu, rocm, cuda, mps, or cuda:1
python -c "from proteinfoundation.utils.device_utils import log_device_banner; log_device_banner()"
```

An explicit request for an unavailable backend raises an error. Individual
DirectML operations may still run on the CPU through compatibility fallbacks.

## Test results and speed

The recorded comparison used the released ligand checkpoint, the bundled
`39_7V11_LIGAND` target, 100-residue binders, and 400 sampling steps.
Each slash-separated value below is one sample.

| Backend | Mean CA–CA distance (Å; expected about 3.80) | Backbone bonds outside tolerance | CA clashes |
|---|---|---|---|
| CPU | 3.807 / 3.798 / 3.796 | 0 of 299 per sample | 0 |
| DirectML, RX 6800 | 3.807 / 3.798 / 3.797 | 0 of 299 per sample | 0 |

These backbone measurements agree closely. They don't establish identical
coordinates or equivalent results across every target. Release checks also
included a fresh-clone install and generation on DirectML and CPU, plus
130 backend tests on each tested environment.

Generation time per sample, comparing an RX 6800 under WSL2 with a Xeon Gold
5218R using 32 CPU threads:

| Batch size | CPU | DirectML |
|---|---|---|
| 1 | 244 s | 477 s |
| 8 | 189 s | 134 s |

DirectML was slower at batch size 1 and faster at batch size 8. Use batches of
8 as a starting point on a 16 GB RX 6800; larger structures may need smaller
batches. These are generation timings, not install, download, or evaluation times.
More measurements and implementation details are in the [AMD/CPU guide](docs/AMD_GPU_AND_CPU.md).

## Changes from upstream

- [Device selection and DirectML fixes](src/proteinfoundation/utils/device_utils.py),
  with model, metric, and reward call sites adapted for non-CUDA devices.
- [DirectML support for Lightning](src/proteinfoundation/utils/lightning_backends.py).
- [Pure PyTorch scatter operations](src/proteinfoundation/utils/scatter_utils.py)
  for installs without `torch_scatter`.
- Backend options in the [installer](env/build_uv_env.sh) and
  [smoke test](env/smoke_test.py), plus LF line endings for scripts.

The DirectML fixes handle operations that crashed or returned incorrect values
in the tested environment, including float/bool multiplication, writes through
sliced views, `cdist`, and several linear algebra operations. The
[AMD/CPU guide](docs/AMD_GPU_AND_CPU.md#directml-workarounds) lists the workarounds.

Backend tests are in [tests/test_device_backends.py](tests/test_device_backends.py).
With pytest installed in the active environment:

```bash
COMPLEXA_DEVICE=cpu pytest tests/test_device_backends.py
COMPLEXA_DEVICE=directml pytest tests/test_device_backends.py
```

Training on non-CUDA devices hasn't been validated. The DirectML setup runs
in fp32. AF2 uses CPU JAX in the non-CUDA install, and full evaluation can be
much slower than generation. Generation results here don't validate every
optional reward or evaluation backend.

## Documentation

| Guide | Contents |
|---|---|
| [AMD GPU and CPU](docs/AMD_GPU_AND_CPU.md) | Backend setup, measurements, and DirectML workarounds |
| [Upstream README](docs/UPSTREAM_README.md) | NVIDIA's method, models, data, and citations |
| [Inference](docs/INFERENCE.md) | Pipelines, custom targets, and individual stages |
| [Configuration](docs/CONFIGURATION_GUIDE.md) | YAML settings and command-line overrides |
| [Evaluation](docs/EVALUATION_METRICS.md) | Refolding, metrics, and success criteria |
| [Training](docs/TRAINING.md) | Upstream training setup |
| [Agent skills](docs/AGENT_SKILLS.md) | Project workflow references and helpers |

## Credit and licenses

Proteina-Complexa and the released models are NVIDIA's work. Cite the
[original papers](docs/UPSTREAM_README.md#citation) when using the method.
This fork isn't affiliated with NVIDIA.

Code is covered by [Apache-2.0](licenses/license_code.txt). Model weights are
downloaded separately under the [NVIDIA Open Model License](licenses/license_weights.txt).
See [LICENSE](LICENSE) and [licenses/](licenses/) for the component, dataset,
and third-party license notices.
