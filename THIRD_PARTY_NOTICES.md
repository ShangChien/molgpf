# Third-Party Notices and Upstream Data Licenses

MolGPF is distributed under the [GNU Lesser General Public License v3.0 (LGPL-3.0)](LICENSE) (see also [licenses/GPL-3.0.txt](licenses/GPL-3.0.txt)).

## Upstream Pre-training Datasets

The unified 4.86M-conformer periodic-table 3D corpus used to pre-train MolGPF is assembled from five publicly available quantum chemistry and molecular conformer datasets via `scripts/build_molgpf_corpus.py`. Users who rebuild the corpus or use the released weights should also cite and respect the respective upstream datasets:

| Dataset | Reference | License |
| :--- | :--- | :--- |
| **QM9** | Ramakrishnan et al., *Scientific Data* 1, 140022 (2014) | CC0 1.0 Public Domain |
| **OE62** | Stuke et al., *Scientific Data* 7, 58 (2020) | CC BY 4.0 |
| **PCQM4Mv2** | Nakata & Shimazaki (PubChemQC) / Hu et al. (OGB-LSC, 2021) | CC BY 4.0 |
| **GEOM-Drugs** | Axelrod & Gómez-Bombarelli, *Scientific Data* 9, 185 (2022) | CC0 1.0 / MIT |
| **tmQM** | Balcells & Skjelstad, *J. Chem. Inf. Model.* 60, 6135–6146 (2020) | MIT License |

## Architectural Inspirations & Acknowledgments

The pure-PyTorch implementation in `src/molgpf/` is written from scratch with zero DGL dependency and builds on foundational concepts from:

- **Geometric Vector Perceptrons (GVP)**: Jing et al., *ICLR* 2021.
- **Flow Matching & Discrete Flow Matching (CTMC)**: Lipman et al., *ICLR* 2023; Campbell et al., *ICML* 2024.
- **FlowMol / FlowMol3 & PropMolFlow**: Dunn & Koes (2024, 2025); Zeng et al. (2026).
- **Uni-3DAR Element Indexing**: Lu et al. (2025) (`Z = 1..118` slot alignment).

External benchmark evaluators such as the PropMolFlow `GVPRegressor` are **not** bundled in this repository or its weight releases; scripts referencing them require users to obtain PropMolFlow separately under its original license.
