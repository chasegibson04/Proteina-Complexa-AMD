# Agent workflow references

The repo includes five workflow skills in [`skills/`](../skills/). They cover
setup, target configuration, design, evaluation, and parameter sweeps. Each
contains a `SKILL.md`, references, and, where needed, helper scripts.

These are instructions for agents working with the `complexa` CLI. They don't
install dependencies or replace the pipeline configuration. The same files
can be read as workflow documentation.

| Skill | Workflow |
|---|---|
| [Setup](../skills/complexa-setup/SKILL.md) | Configure `.env`, download weights, and validate the environment |
| [Targets](../skills/complexa-target/SKILL.md) | Add or inspect protein and ligand targets |
| [Design](../skills/complexa-design/SKILL.md) | Generate, filter, evaluate, and analyze designs |
| [Evaluate PDBs](../skills/complexa-evaluate-pdbs/SKILL.md) | Evaluate an existing directory of PDB files |
| [Sweeps](../skills/complexa-sweep/SKILL.md) | Generate parameter combinations and run their pipeline configs |

For AMD or CPU use, follow the [main README](../README.md) and
[backend guide](AMD_GPU_AND_CPU.md) first. The skills also describe full
CUDA-based workflows; their hardware estimates and evaluation prerequisites
aren't requirements for the minimal ligand-generation example.

## Repository layout

`.claude/skills` is a symlink to `skills/`. On Windows, Git may check out a
symlink as a file containing its target path; the real files remain in `skills/`.
Agent discovery depends on the client and its configuration. The files are
also distributed as independent skills, so each one carries its required references.

Shared sources live in [`skills/_shared/`](../skills/_shared/):

| File | Purpose |
|---|---|
| [Preflight](../skills/_shared/scripts/preflight.sh) | Probe hardware, disk space, checkpoints, tools, and `.env` |
| [Run manifest](../skills/_shared/scripts/write_manifest.py) | Record commands, git revision, checkpoint hashes, and output paths |
| [Hardware reference](../skills/_shared/references/hardware.md) | Workflow resource estimates and memory guidance |
| [Shared-file sync](../skills/_shared/sync_shared.py) | Copy shared references into the skills that distribute them |

The inference, configuration, evaluation, search metadata, and sweep guides
in `docs/` are symlinks to their canonical sources in
`skills/_shared/references/`.

## Editing shared references

Edit the canonical file in `skills/_shared/`, then refresh its distributed
copies and check for drift:

```bash
python skills/_shared/sync_shared.py --write
python skills/_shared/sync_shared.py --check
```

The ownership map in that script controls which skills receive each file.
See the [skills README](../skills/README.md) for distribution details,
evaluation scope, and the validation process for changes to evaluation suites.
