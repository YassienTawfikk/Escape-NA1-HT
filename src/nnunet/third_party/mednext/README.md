# MedNeXt network code (copied from the authors' repository, unchanged)

The three network files of MedNeXt, used by `src/nnunet/nnUNetTrainer_MedNeXt.py`.

| | |
|---|---|
| Paper | Roy et al., "MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation", MICCAI 2023 [CHECK the reference details before citing] |
| Repository | https://github.com/MIC-DKFZ/MedNeXt |
| Commit | `0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba` (2 November 2024, the latest on 13 November 2026) |
| Licence | Apache License 2.0; the repository's `LICENSE` file is copied here as `LICENSE` |
| Changes | None. The three files are byte-for-byte copies |

| File here (`nnunet_mednext/network_architecture/mednextv1/`) | SHA-256 |
|---|---|
| `blocks.py` | `2af27e80a743c84020df50c775e56f83a97a9f4be9d3e461c53b023f2a7da2fe` |
| `MedNextV1.py` | `c6cdc72029a145d6e4d7bff40c8c3bc6d2c62f212853aa95b889d16562a4fcca` |
| `create_mednext_v1.py` | `374008990583498b07d157f485a6e9032697bb1a0aa4e167090e12eda9b8b09d` |

The same paths and hashes are in the repository at that commit. The trainer refuses to build the network when an installed file has another hash.

The three `__init__.py` files are not from the repository. They only make the folders importable under the authors' package name, `nnunet_mednext`, which the files use to import each other. The repository's own `nnunet_mednext/__init__.py` imports parts of the authors' nnU-Net v1 fork that are not copied here.

## Why copied files and not a pip package

The repository installs as the pip package `mednextv1`, a full fork of nnU-Net v1. It declares requirements that are not in `requirements-cluster.txt` (`medpy`). Installed with `--no-deps`, `pip check` then reports "mednextv1 requires medpy", and `preprocessing/slurm/00-setup-env.sbatch` runs `pip check`. Only the network is needed, so only the network files are here.

`src/nnunet/install-architectures.sh` copies the `nnunet_mednext` folder into the venv's site-packages. No pip package is installed or changed.
