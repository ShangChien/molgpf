# MolGPF (`MolGPF-118`)

[![arXiv](https://img.shields.io/badge/arXiv-2612.00782-b31b1b.svg)](https://arxiv.org/abs/2612.00782)
[![PyPI version](https://img.shields.io/pypi/v/molgpf.svg)](https://pypi.org/project/molgpf/)
[![Weights](https://img.shields.io/github/v/release/ShangChien/molgpf?label=weights)](https://github.com/ShangChien/molgpf/releases/tag/v1.1.0)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://pypi.org/project/molgpf/)
[![License: LGPL v3](https://img.shields.io/badge/License-LGPL_v3-blue.svg)](LICENSE)

**MolGPF: A Periodic-Table-Wide Generative Pre-trained Flow Model for 3D Molecules**

`MolGPF` (*Molecular Generative Pre-trained Flow*) is a standalone, pure-PyTorch (DGL-free) $SE(3)$-equivariant continuous--discrete flow-matching foundation model spanning the full 118-element periodic table (`Z=1..118`), 11 formal-charge states (`-4..+6`), and 6 explicit bond classes including organometallic coordinate (`DATIVE L->M`) bonds.

![MolGPF Architecture](https://raw.githubusercontent.com/ShangChien/molgpf/main/assets/fig1_molgpf_architecture.png)

## Pre-trained Model Zoo (GitHub Releases [`v1.1.0`](https://github.com/ShangChien/molgpf/releases/tag/v1.1.0))

All official weights are distributed in pickle-free `.safetensors` format with SHA-256 verification and are downloaded automatically on first use by `MolGPFModel.from_pretrained(...)` or `molgpf download`:

| Model ID | Aliases | Type | Params | File Size | Download | Description |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **`molgpf-small-118`** | `small` | Foundation (FP32) | `4.23M` | `16.2 MB` | [safetensors](https://github.com/ShangChien/molgpf/releases/download/v1.1.0/molgpf-small-118.safetensors) | 6-layer periodic-table base (`36.1 mol/s` on `1×A800`) |
| **`molgpf-base-118`** | `base` | Foundation (FP32) | `12.74M` | `48.7 MB` | [safetensors](https://github.com/ShangChien/molgpf/releases/download/v1.1.0/molgpf-base-118.safetensors) | 9-layer periodic-table base (`18.8 mol/s` on `1×A800`) |
| **`molgpf-large-118`** | `large` | Foundation (FP32) | `40.19M` | `153.4 MB` | [safetensors](https://github.com/ShangChien/molgpf/releases/download/v1.1.0/molgpf-large-118.safetensors) | 12-layer flagship base (`10.3 mol/s` on `1×A800`) |
| **`molgpf-large-tmqm-lora`** | `tmqm-lora` | LoRA Delta (BF16) | `+15.6M` (`r=16`) | `27.1 MB` | [safetensors](https://github.com/ShangChien/molgpf/releases/download/v1.1.0/molgpf-large-tmqm-lora.safetensors) | `tmQM` 4-property transition-metal adapter (auto-loads `molgpf-large-118`) |
| **`molgpf-large-qm9-lora`** | `qm9-lora` | LoRA Delta (BF16) | `+15.6M` (`r=16`) | `30.3 MB` | [safetensors](https://github.com/ShangChien/molgpf/releases/download/v1.1.0/molgpf-large-qm9-lora.safetensors) | `QM9` 6-property rapid LoRA adapter (auto-loads `molgpf-large-118`) |
| **`molgpf-base-qm9-k6-sft`** | `qm9-sft` | Full SFT (FP32) | `18.65M` | `71.3 MB` | [safetensors](https://github.com/ShangChien/molgpf/releases/download/v1.1.0/molgpf-base-qm9-k6-sft.safetensors) | Unified `1×K=6` `QM9` conditional SFT (single & 2-property joint control) |

Checksums are published in [`SHA256SUMS.txt`](https://github.com/ShangChien/molgpf/releases/download/v1.1.0/SHA256SUMS.txt).

## Benchmarks

### Multi-Domain Scaling Law (`180M` Samples Each; Clean `1×A800` Calibrated)

| Model | Layers | Params | Clean `1×A800` Heun-25 | Val Loss (`14,891` mols) | `tmQM` Val Loss | `All Euler-100` Valid / Conn. | `Open-118 H25` Valid / Conn. |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`MolGPF-Small`** | `6` | `4.23M` | **`36.1 mol/s`** | `1.2353` | `1.2024` | **`96.2% / 90.8%`** | `88.5% / 78.9%` |
| **`MolGPF-Base`** | `9` | `12.74M` | `18.8 mol/s` | `1.1890` | `1.1112` | `95.3% / 90.9%` | **`89.3% / 79.7%`** |
| **`MolGPF-Large`** | `12` | **`40.19M`** | `10.3 mol/s` | **`1.1546`** | **`1.0456`** | `94.7% / 89.6%` | `87.9% / 79.1%` |

### Zero-Leakage Conditional Adaptation (`tmQM` Transition Metals & Official `PropMolFlow` `QM9`)

| Benchmark | Method (`Solver / CFG`) | Clean `A800` GPU-h | Valid / Conn. | Key Quantum Control Result |
| :--- | :--- | :---: | :---: | :--- |
| **`tmQM`** (`4` DFT props, `44` elem) | `MolGPF-Large` From-Scratch (`H25`) | `4.07 h` | `5.5% / 1.6%` | Catastrophic collapse (`94.5%` invalid) |
| **`tmQM`** (`4` DFT props, `44` elem) | **`MolGPF-Large + LoRA`** (`E100`, `1.5`) | **`4.78 h`** | **`76.8% / 62.9%`** | **`74.5%`** valid TM complexes (`39.3×` conn.); HL gap `0.791 eV` (`-57.6%`) |
| **`QM9`** (`6` props, rapid LoRA) | **`MolGPF-Base / Large + LoRA`** | **`2.60–3.37 h`** | **`98.4% / 98.0%`** | `46×–60×` cheaper than `PropMolFlow` (`156 h`); beats `EDM`/`GeoLDM` on $\mu$ (`1.08 D`) |
| **`QM9`** (`N=1,000` official `rQM9`) | **`MolGPF-Base 1×K=6 SFT`** (`E100`, `N=1`) | `6.12 h` | `95.4% / 94.7%` | 1 unified model beats `EDM` on 4/6 props + **2-prop joint control** (`-42.7%` to `-49.9%` z-MAE) |
| **`QM9`** (`N=1,000` official `rQM9`) | **`MolGPF 6×K=1 Specialist SFT`** (`E100`, `N=1`) | `12.22 h` | `93.9% / 92.6%` | Pure `N=1` (`1.87 / 499 / 320 / 443 / 0.93 / 0.96`) **beats `EDM` & `GeoLDM` on all 6 props** |
| **`QM9`** (`N=1,000` official `rQM9`) | **`MolGPF-Base 1×K=6 + Bo8`** (Zero-Leak) | **`6.46 h`** | **`100% / 100%`** | **1 unified model beats 6-model `PropMolFlow` by `44.7%–59.3%`** (`24.1×` cheaper) |
| **`QM9`** (`N=1,000` official `rQM9`) | **`MolGPF 6×K=1 Specialist + Bo8`** (Zero-Leak) | `12.56 h` | **`100% / 100%`** | **`0.61 / 181 / 116 / 140 / 0.24 / 0.28`** (**beats `PropMolFlow` by `53.3%–61.2%`**, `12.4×` cheaper) |

## Installation

```bash
pip install molgpf
```

Or install from source:

```bash
git clone https://github.com/ShangChien/molgpf.git
cd molgpf
pip install -e .
```

## Quick Start

### 1. Command-Line Interface

```bash
# List all official models
molgpf list

# Sample 16 3D transition-metal complexes using MolGPF-Large (auto-downloads weights)
molgpf sample --model molgpf-large-118 --domain tmqm -n 16 --solver heun --steps 25 -o tmqm_samples.sdf

# Property-conditional tmQM generation with LoRA (HOMO-LUMO gap = 3.2 eV)
molgpf sample --model molgpf-large-tmqm-lora --prop hl_gap=3.2 --cfg-scale 1.5 -n 16 -o tmqm_gap32.sdf

# Joint two-property QM9 generation with unified 1xK=6 SFT (alpha=80 Bohr^3, mu=4.0 D)
molgpf sample --model molgpf-base-qm9-k6-sft --prop alpha=80 --prop mu=4.0 \
  --cfg-scale 1.6 --xyz-cfg-scale 1.25 --decouple-sc-cfg --solver euler --steps 100 --grid-type uniform \
  -n 16 -o qm9_joint.sdf
```

> **Cache & Mirror Configuration**: Downloaded checkpoints are cached in `~/.cache/molgpf/v1.1.0` (override via `MOLGPF_CACHE_DIR`). If GitHub Releases are slow in your network, set `MOLGPF_MIRROR_URL` to a GitHub release proxy prefix or download files manually and pass the local `.safetensors` path to `from_pretrained(...)`.

### 2. Python API — Unconditional Periodic-Table & Domain Sampling

```python
from molgpf import MolGPFModel

# Auto-downloads and SHA-256 verifies molgpf-large-118.safetensors on first call
model, meta = MolGPFModel.from_pretrained("molgpf-large-118", device="cuda")

# Sample empirical molecule sizes for transition-metal complexes (tmQM)
n_atoms = MolGPFModel.sample_empirical_sizes(meta, n_mols=16, domain="tmqm", seed=42)
samples = model.sample(
    n_atoms,
    n_steps=25,
    solver="heun",
    grid_type="quadratic_end",
    allowed_elements=meta["per_source_active_elements"]["tmqm"],
)

# Each entry contains 3D coordinates, atom/charge/bond tensors, diagnostics, and an RDKit Mol
valid_mols = [s["rdkit_mol"] for s in samples if s["rdkit_mol"] is not None]
```

### 3. Python API — Conditional Organometallic Design (`tmQM` LoRA)

```python
from molgpf import MolGPFModel

# Automatically loads molgpf-large-118 + injects and merges the tmQM LoRA & conditioner
model, meta = MolGPFModel.from_pretrained("molgpf-large-tmqm-lora", device="cuda", merge_lora=True)

n_atoms = MolGPFModel.sample_empirical_sizes(meta, n_mols=16, domain="tmqm", seed=7)
cond_vals, cond_mask = MolGPFModel.encode_property_targets(
    meta,
    {"hl_gap": 3.2},  # units: eV (meta["prop_units"])
    batch_size=len(n_atoms),
    device="cuda",
)
samples = model.sample(
    n_atoms,
    n_steps=100,
    solver="euler",
    grid_type="uniform",
    allowed_elements=meta["allowed_elements"],
    allowed_charges=meta["allowed_charges"],
    cond_values=cond_vals,
    cond_active_mask=cond_mask,
    cfg_scale=1.5,
)
```

### 4. Python API — Unified Multi-Property `QM9` Control (`1×K=6` SFT)

```python
from molgpf import MolGPFModel

model, meta = MolGPFModel.from_pretrained("molgpf-base-qm9-k6-sft", device="cuda")

n_atoms = MolGPFModel.sample_empirical_sizes(meta, n_mols=16, domain="qm9", seed=42)
cond_vals, cond_mask = MolGPFModel.encode_property_targets(
    meta,
    {"alpha": 82.0, "mu": 4.2},  # Bohr^3 and Debye; gap/homo/lumo are in Hartree
    batch_size=len(n_atoms),
    device="cuda",
)
samples = model.sample(
    n_atoms,
    n_steps=100,
    solver="euler",
    grid_type="uniform",
    allowed_elements=meta["allowed_elements"],
    allowed_charges=meta["allowed_charges"],
    cond_values=cond_vals,
    cond_active_mask=cond_mask,
    cfg_scale=1.60,
    xyz_cfg_scale=1.25,
    decouple_sc_cfg=True,
)
```

## Reproducing Corpus Construction & Training

All five pre-training datasets (`QM9`, `OE62`, `PCQM4Mv2`, `GEOM-Drugs`, `tmQM`) are fetched from their public upstream sources via `scripts/build_molgpf_corpus.py`:

```bash
# 1. Build the 4.86M-conformer Flat-CSR 118-element corpus
python scripts/build_molgpf_corpus.py --output-dir work/corpus_118 --work-dir work/corpus_tmp

# 2. Multi-GPU DDP pre-training (e.g., 8 GPUs)
torchrun --standalone --nproc_per_node=8 scripts/train_molgpf_pretrain.py \
  --corpus-dir work/corpus_118 --output-dir outputs/molgpf_large \
  --preset flagship --target-samples 180000000 \
  --source-weights '{"oe62":3.0,"tmqm":4.0,"qm9":1.5}'

# 3. Run unit tests
pytest -q
```

## Repository Structure

- `src/molgpf/`: Standalone pure-PyTorch $SE(3)$-GVP flow foundation package (`MolGPFModel`, `MolGPFConfig`, `MolGPFConditioner`, `ToggleableLoRALinear`, `hub`, `cli`).
- `scripts/`: 5-source open-data corpus builder (`4.86M` conformers), distributed pre-training, multi-checkpoint evaluation, `tmQM`/`QM9` LoRA and SFT benchmarks, and release weight exporter.
- `results/`: Verified pre-training curves, corpus metadata, precision audit, Scaling Law summaries, and downstream transfer metrics.
- `docs/`: Technical architecture specification (`docs/architecture.md`).
- `tests/`: Unit test suite (`pytest -q`).

## Related Repositories

- **[`molgpao`](https://github.com/ShangChien/molgpao)**: Standalone `MolGPAO` speculative autoregressive octree 3D generator & paper ([arXiv:2611.33985](https://arxiv.org/abs/2611.33985), `pip install molgpao`).
- **[`ai-loom`](https://github.com/ShangChien/loom)**: Cross-paradigm `Loom` 3D molecular weaving & Grounded RSI platform & paper (`pip install ai-loom`).
- **[`molgen-rs`](https://github.com/ShangChien/molgen-rs)**: Unified client-side Rust + `wgpu` (`molgpf-rs`, `molgpao-rs`, `dpa4-rs`, `hyff-rs`, `loom-rs`, unified CLI & single-bundle WebGPU WASM).

## Citation

If you use `MolGPF` code or weights in your research, please cite [arXiv:2612.00782](https://arxiv.org/abs/2612.00782):

```bibtex
@article{chen2026molgpf,
  title   = {MolGPF: A Periodic-Table-Wide Generative Pre-trained Flow Model for 3D Molecules},
  author  = {Chen, Shangqian and Zhao, Guojiang and Wang, Jiawen and Wang, Jiankun and Wang, Hongshuai and Gao, Zhifeng and Zhang, Linfeng},
  journal = {arXiv preprint arXiv:2612.00782},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.00782}
}
```

## License

Copyright (c) 2026 Shangqian Chen, Guojiang Zhao, Jiawen Wang, Jiankun Wang, Hongshuai Wang, Zhifeng Gao, Linfeng Zhang.

Code and released model weights are licensed under the [GNU Lesser General Public License v3.0 (LGPL-3.0)](LICENSE) (incorporating the base terms in [licenses/GPL-3.0.txt](licenses/GPL-3.0.txt)). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream dataset licenses and acknowledgments.
