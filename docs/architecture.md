# MolGPF Architecture & Model Specifications

`MolGPF` (*Molecular Generative Pre-trained Flow*) is a pure-PyTorch (DGL-free) $SE(3)$-equivariant continuous--discrete flow-matching foundation model spanning the complete 118-element periodic table.

## 1. Unified 118-Element 3D Graph Representation

Every all-atom 3D molecule (with explicit hydrogens) is represented as $\mathcal{M} = (\mathbf{X}, \mathbf{A}, \mathbf{C}, \mathbf{E})$:

- **Coordinates $\mathbf{X} \in \mathbb{R}^{N \times 3}$**: Zero-center-of-mass (zero-COM) Cartesian coordinates aligned with size-adaptive priors $\sigma(N) = 1.15\,(N/25)^{1/3}$ via proper $SO(3)$ Kabsch alignment ($\det \mathbf{R} = +1$, preserving enantiomers).
- **Atom Types $\mathbf{A} \in \{0,\dots,117\}^N$**: Full periodic table `H` (`Z=1`) through `Og` (`Z=118`), with dedicated absorbing mask index `ATOM_MASK_IDX = 118`.
- **Formal Charges $\mathbf{C} \in \{0,\dots,10\}^N$**: 11 states `{-4, -3, -2, -1, 0, +1, +2, +3, +4, +5, +6}` with mask index `CHARGE_MASK_IDX = 11`.
- **Explicit Bond Graph $\mathbf{E} \in \{0,\dots,5\}^{N(N-1)/2}$**: Upper-triangular bond types `("NONE", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "COORDINATE")` with mask index `BOND_MASK_IDX = 6`. In `tensors_to_rdkit_mol`, undirected `COORDINATE` edges are oriented as RDKit `DATIVE` (`L -> M`) bonds.

## 2. Physics-Informed Periodic-Table Bilinear Readout

To share representations across chemically related elements (especially heavy main-group and $3d/4d/5d$ transition metals), MolGPF embeds a frozen `(119, 34)` periodic-table descriptor tensor $\mathbf{\Phi}_{\text{PT}}$ encoding normalized atomic number, period (`1..7`), IUPAC group (`0..18`), block (`s/p/d/f`), covalent radius, van der Waals radius, and valence electron count:

- Input node embeddings concatenate discrete tokens and $\mathbf{\Phi}_{\text{PT}}$.
- Self-conditioning feeds soft periodic expectations $\hat{\mathbf{p}}_a \mathbf{\Phi}_{\text{PT}}$.
- Atom logits use a factorized bilinear residual head: $\mathbf{z}_a = \mathrm{MLP}(\mathbf{h}) + (\mathbf{W}_{\text{PT}}\mathbf{h})\mathbf{\Phi}_{\text{PT}}^\top$.

## 3. Scaling Law Model Presets

| Model Name | Code Preset | Layers (`L`) | Scalar / Edge (`s / e`) | Vector / Cross-Prod (`v / cp`) | Parameters |
| :--- | :--- | :---: | :---: | :---: | ---: |
| **`MolGPF-Small`** | `small` | `6` | `224 / 128` | `16 / 4` | `4.23M` |
| **`MolGPF-Base`** | `standard` | `9` | `320 / 192` | `24 / 6` | `12.74M` |
| **`MolGPF-Large`** | `flagship` | `12` | `512 / 256` | `32 / 8` | `40.19M` |

## 4. Mixed-Precision FP32 Geometry Whitelist & Finite-Step Solver

- **FP32 Geometry Guard**: Pairwise displacements, Euclidean norms, radial basis functions (`rbf_dmax = 20.0 Å`), cross products, COM removal, Kabsch SVD, and per-molecule loss reductions execute inside `torch.autocast(enabled=False)` in FP32, while scalar MLP projections use BF16 AMP with `cache_enabled=False` for safe two-pass self-conditioning.
- **Overshoot-Free $\alpha$-Space Heun-25 + Annealed CTMC**: Finite-step convex coordinate updates with $w_x = \mathrm{clamp}((\alpha_s - \alpha_t)/(1-\alpha_t), 0, 1)$ and $(1-\alpha_s)$-annealed remasking guarantee `0.0%` residual `[MASK]` tokens in 25 steps.

## 5. Downstream Adaptation Buses

- **Conditioner (`MolGPFConditioner`)**: Gaussian RBF + Fourier property encoding feeding unclamped `AdaLN-Zero` modulations on nodes, edges, and equivariant vectors, supporting classifier-free guidance (`cfg_scale`, `xyz_cfg_scale`, `decouple_sc_cfg`).
- **Toggleable LoRA (`ToggleableLoRALinear`)**: Rank-$r$ adapters injected across GVP scalar/gate projections, edge updates, and output heads; supports zero-overhead permanent merging (`merge_lora()`) and shared-backbone KL reference passes (`disable_lora()`).
