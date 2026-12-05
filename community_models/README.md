# Community models

This directory holds the third-party code used by Complexa for structure
processing, sequence design, rewards, and refolding. Model weights are
downloaded separately. See the [main README](../README.md) for environment setup.

| Component | Use in Complexa | Source |
|---|---|---|
| ColabDesign | AF2 folding and design | [sokrypton/ColabDesign](https://github.com/sokrypton/ColabDesign) |
| OpenFold | Structure utilities and residue constants | [aqlaboratory/openfold](https://github.com/aqlaboratory/openfold) |
| ProteinMPNN | Protein sequence design | [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN) |
| LigandMPNN | Sequence design with ligand context | [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN) |
| Foundry / RF3 | Complex refolding and rewards, installed by the full environment builder | [RoseTTAFold3](https://github.com/baker-laboratory/RoseTTAFold3) |

ColabDesign needs the JAX/AF2 dependencies from the full install. RF3 is
installed through `rc-foundry[all]`; its presence isn't implied by a minimal
install. See the [backend guide](../docs/AMD_GPU_AND_CPU.md#rewards-and-evaluation)
for the tested AMD/CPU scope.

## Weights

Run downloads from the repo root after configuring `.env` and sourcing
`env.sh` as described in the main README.

```bash
complexa download                     # Interactive selection
complexa download --complexa          # Protein model and autoencoder
complexa download --complexa-ligand   # Ligand model and autoencoder
complexa download --complexa-ame      # AME model and autoencoder
complexa download --all               # Community models, excluding Complexa
complexa download --everything        # Complexa and community models
complexa download --status
```

For individual community models, the underlying script also accepts flags
such as `--pmpnn`, `--ligmpnn`, `--af2`, `--esm2`, and `--rf3`:

```bash
bash env/download_startup.sh --rf3
```

| Weights | Download location relative to the repo root |
|---|---|
| Complexa models and autoencoders | `ckpts/` |
| ProteinMPNN | `community_models/ProteinMPNN/ca_model_weights/` and `vanilla_model_weights/` |
| LigandMPNN | `community_models/LigandMPNN/model_params/` |
| AlphaFold2 | `community_models/ckpts/AF2/` |
| ESM2 | `community_models/ckpts/ESM2/` |
| RoseTTAFold3 | `community_models/ckpts/RF3/` |

The download script skips files already present. Set `AF2_DIR`, `ESM_DIR`,
`RF3_CKPT_PATH`, and `RF3_EXEC_PATH` in `.env` to match the models used by
your pipeline. Downloading weights doesn't install their Python dependencies.

## Imports and maintenance

The package source mappings in [`pyproject.toml`](../pyproject.toml) expose
vendored modules under their expected import names, such as
`openfold.np.residue_constants`. LigandMPNN also includes its own OpenFold copy.
Check those mappings and the affected pipeline when updating vendored code.

Each component retains its own license. Consult the package license files
and [third-party notices](../licenses/license_third_party.txt); Complexa's
model weights have a [separate license](../licenses/license_weights.txt).
