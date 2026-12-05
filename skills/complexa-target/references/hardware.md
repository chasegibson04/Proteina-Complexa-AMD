# Proteina-Complexa Hardware Reference

Resource guidance for the full workflows described by the `complexa-*` skills.
The CUDA memory figures below are planning estimates, not measured minimums.
They include different workloads from the minimal generation example and
shouldn't be used to reject an AMD/CPU generation setup.

This fork has run 100-residue ligand generation at batch size 8 on a 16 GB
RX 6800 through DirectML under WSL2. CPU generation also passed release checks.
That result doesn't establish memory requirements for full evaluation, larger
targets, or AME. ROCm installation is provided but hasn't been tested on hardware.

## Full-workflow CUDA resource estimates

| Pipeline           | Config                                            | Estimated VRAM (GB) | Recommended VRAM (GB) | Example CUDA GPUs            | Single-GPU only |
|--------------------|---------------------------------------------------|--------------:|----------------------:|---------------------------|-----------------|
| Protein Binder     | `search_binder_local_pipeline.yaml`               |  24 (estimate) |  40 (estimate)       | H100, A100-80, L40S       | Yes             |
| Ligand Binder      | `search_ligand_binder_local_pipeline.yaml`        |  32 (estimate) |  48 (estimate)       | H100, A100-80, L40S       | Yes             |
| AME (motif+ligand) | `search_ame_local_pipeline.yaml`                  |  32 (estimate) |  48 (estimate)       | H100, A100-80, L40S       | Yes             |

Notes:
- All three inference pipelines are single-GPU (the `complexa generate` stage
  is one process per `gen_njobs` slot; jobs do not shard a single design
  across GPUs).
- AME requires `USE_V2_COMPLEXA_ARCH=True`, set via `env_vars:` in
  `configs/search_ame_local_pipeline.yaml` (no runtime VRAM impact).
- Multi-GPU hosts run multiple pipelines / stages in parallel by bumping
  `gen_njobs` / `eval_njobs` — each job takes one GPU.

## Evaluation resource estimates

| Backend             | Estimated VRAM (GB) | Extra packages / env             | Wall-clock per sample      |
|---------------------|--------------:|----------------------------------|----------------------------|
| ColabDesign / AF2   |            16 | JAX + ColabFold; `AF2_DIR`       | ~30–60 s (estimate)       |
| RoseTTAFold3 (rf3)  |            24 | `RF3_EXEC_PATH`, `RF3_CKPT_PATH` | ~60–180 s (estimate)      |
| ESMFold             |            16 | `fair-esm`, internet/cache OK    | ~5–15 s (estimate)        |

AF2 and RF3 are selected through `metric.binder_folding_method` (for example,
`colabdesign` or `rf3_latest`). ESMFold is a monomer backend, selected through
`metric.monomer_folding_models=[esmfold]`; it is not a binder folding option.

## Search settings that affect resource use

Select the algorithm with `++generation.search.algorithm=<value>`. Values use
hyphens; nested configuration keys use underscores. These names come from
`configs/pipeline/*/*_generate.yaml` and `src/proteinfoundation/search/search_factory.py`.

| Algorithm value | Candidate-budget keys under `generation.search` |
|-----------------|--------------------------------------------------|
| `single-pass` | No search expansion |
| `best-of-n` | `best_of_n.replicas` |
| `beam-search` | `beam_search.beam_width`, `beam_search.n_branch` |
| `fk-steering` | `fk_steering.beam_width`, `fk_steering.n_branch` |
| `mcts` | `mcts.n_simulations` |

For example, use `++generation.search.algorithm=best-of-n` with
`++generation.search.best_of_n.replicas=4`. More candidates increase work, but
wall-clock time and peak VRAM depend on batching, search checkpoints, the reward
backend, and hardware; candidate counts are not measured timing multipliers.

## CPU / RAM / disk

Defaults pulled from `configs/search_*_local_pipeline.yaml`:

| Pipeline           | `ncpus_` | `gen_njobs` | `eval_njobs` | RAM (rec.) | Output disk / 100 designs |
|--------------------|---------:|------------:|-------------:|-----------:|--------------------------:|
| Protein Binder     |       24 |           1 |            1 |  32 GB (estimate) | ~10–20 GB (estimate) |
| Ligand Binder      |       24 |           1 |            1 |  32 GB (estimate) | ~15–30 GB (estimate) |
| AME                |       24 |           1 |            1 |  32 GB (estimate) | ~20–50 GB (estimate) |

`keep_folding_outputs` defaults vary by pipeline. Keeping refolded structures
uses additional disk; set `++metric.keep_folding_outputs=false` when those files
aren't needed. Output size depends on the number of samples and redesigned sequences.

## When you hit OOM

Check the stage that ran out of memory, then adjust its settings:

- Reduce `++generation.dataloader.batch_size` (often the biggest VRAM lever).
- Reduce `++gen_njobs` (frees one inference process worth of memory).
- Reduce `++generation.args.nsteps` (less VRAM tied up in trajectory buffers
  when using search algorithms that retain steps).
- Reduce `++generation.search.beam_search.beam_width` /
  `++generation.search.beam_search.n_branch`.
- Set `++metric.keep_folding_outputs=false` to free fold-stage RAM/disk
  pressure (helps when an OOM lands during evaluation).
- Check that the folding backend supports the target type before switching it.
  AF2 and ESMFold do not replace ligand-aware refolding for ligand targets.
- For AME, use `USE_V2_COMPLEXA_ARCH=True` as set by its config. Protein and
  ligand checkpoints need `False`; a mismatch can silently corrupt generation.
- Multi-GPU host: set `CUDA_VISIBLE_DEVICES=<idx>` to pin the run to a single
  card and avoid PyTorch placing tensors on a busy peer GPU.
