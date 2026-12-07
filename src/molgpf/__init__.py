"""MolGPF: Molecular Generative Pre-trained Flow (Periodic-Table-Wide 118-Element 3D Foundation Model)."""

from .conditioner import LoomConditioner, MolGPFConditioner
from .constants import (
    ATOM_MASK_IDX,
    ATOM_TO_IDX,
    BOND_MASK_IDX,
    CHARGE_MASK_IDX,
    CHARGE_TO_IDX,
    FLOWMOL_ATOM_TYPES,
    FLOWMOL_BOND_TYPES,
    FLOWMOL_FORMAL_CHARGES,
    LEGACY_5_BOND_TYPES,
    LEGACY_6_FORMAL_CHARGES,
    N_ATOM_TYPES,
    N_BOND_TYPES,
    N_CHARGES,
    ORGANIC_16_ATOM_TYPES,
    PERIODIC_FEATURE_DIM,
    build_allowed_charge_mask,
    build_allowed_element_mask,
    build_periodic_feature_tensor,
    evaluate_sampled_molecules,
    mol_to_sparse_record,
    tensors_to_rdkit_mol,
)
from .data import (
    DynamicEdgeBudgetBatchSampler,
    FlatMoleculeCorpus,
    FlowMolBatch,
    build_complete_graph_batch,
    collate_flowmol_batch,
    write_flat_corpus,
)
from .gvp import (
    EdgeUpdate,
    GVP,
    GVPConv,
    ToggleableLoRALinear,
    compute_edge_geometry_fp32,
    disable_lora,
    inject_flowmol_lora,
)
from .hub import (
    DEFAULT_RELEASE_BASE_URL,
    DEFAULT_RELEASE_REPO,
    DEFAULT_RELEASE_TAG,
    MODEL_ALIASES,
    PRETRAINED_MODELS,
    ModelSpec,
    download_pretrained,
    get_cache_dir,
    list_pretrained_models,
    resolve_model_name,
)
from .model import FlowMolConfig, FlowMolModel, MolGPFConfig, MolGPFModel
from .priors import (
    apply_train_geometry_distortion_fp32,
    coord_prior_std_for_size,
    proper_kabsch_align_fp32,
    remove_com_fp32,
    sample_aligned_coord_prior_np,
)
from .scheduler import FlowInterpolantScheduler, build_inference_tspan, sample_train_timesteps
InterpolantScheduler = FlowInterpolantScheduler

# Clean MolGPF aliases
MOLGPF_ATOM_TYPES = FLOWMOL_ATOM_TYPES
MOLGPF_FORMAL_CHARGES = FLOWMOL_FORMAL_CHARGES
MOLGPF_BOND_TYPES = FLOWMOL_BOND_TYPES
MolGPFBatch = FlowMolBatch
inject_molgpf_lora = inject_flowmol_lora
collate_molgpf_batch = collate_flowmol_batch

__version__ = "1.1.2"

__all__ = [
    "MolGPFConfig",
    "MolGPFModel",
    "MolGPFBatch",
    "MolGPFConditioner",
    "ModelSpec",
    "PRETRAINED_MODELS",
    "MODEL_ALIASES",
    "DEFAULT_RELEASE_REPO",
    "DEFAULT_RELEASE_TAG",
    "DEFAULT_RELEASE_BASE_URL",
    "list_pretrained_models",
    "resolve_model_name",
    "get_cache_dir",
    "download_pretrained",
    "MOLGPF_ATOM_TYPES",
    "MOLGPF_FORMAL_CHARGES",
    "MOLGPF_BOND_TYPES",
    "inject_molgpf_lora",
    "collate_molgpf_batch",
    "ToggleableLoRALinear",
    "disable_lora",
    "FlatMoleculeCorpus",
    "DynamicEdgeBudgetBatchSampler",
    "FlowInterpolantScheduler",
    "InterpolantScheduler",
    "evaluate_sampled_molecules",
    "mol_to_sparse_record",
    "tensors_to_rdkit_mol",
    # Backward-compatible aliases
    "FlowMolConfig",
    "FlowMolModel",
    "FlowMolBatch",
    "LoomConditioner",
    "FLOWMOL_ATOM_TYPES",
    "FLOWMOL_FORMAL_CHARGES",
    "FLOWMOL_BOND_TYPES",
    "LEGACY_5_BOND_TYPES",
    "LEGACY_6_FORMAL_CHARGES",
    "inject_flowmol_lora",
    "collate_flowmol_batch",
]
