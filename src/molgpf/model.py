"""Standalone DGL-free SE(3)-equivariant full-periodic-table FlowMol 3D foundation model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .constants import (
    FLOWMOL_ATOM_TYPES,
    FLOWMOL_FORMAL_CHARGES,
    N_BOND_TYPES,
    N_CHARGES,
    PERIODIC_FEATURE_DIM,
    build_allowed_charge_mask,
    build_allowed_element_mask,
    build_periodic_feature_tensor,
    tensors_to_rdkit_mol,
)
from .data import FlowMolBatch, build_complete_graph_batch
from .gvp import (
    EdgeUpdate,
    GVPConv,
    NodePositionUpdate,
    ToggleableLoRALinear,
    _rbf_fp32,
    compute_edge_geometry_fp32,
    inject_flowmol_lora,
)
from .hub import PRETRAINED_MODELS, download_pretrained, resolve_model_name
from .priors import apply_train_geometry_distortion_fp32, remove_com_fp32
from .scheduler import FlowInterpolantScheduler, build_inference_tspan, sample_train_timesteps


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert numpy / Path values into JSON-serializable primitives."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _load_checkpoint_tensors_and_meta(
    path: Path,
    *,
    use_ema: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load tensors + metadata from either `.safetensors` (pickle-free) or legacy `.pt` files."""
    if path.suffix.lower() == ".safetensors":
        from safetensors import safe_open

        tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            raw_meta = f.metadata() or {}
            meta_json = raw_meta.get("molgpf_meta", "{}")
            meta: Dict[str, Any] = json.loads(meta_json)
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        return tensors, meta

    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(ck).__name__}")

    if "delta_state_dict" in ck:
        state = ck["delta_state_dict"]
    elif use_ema and ck.get("ema_state_dict") is not None:
        state = ck["ema_state_dict"]
    elif ck.get("model_state_dict") is not None:
        state = ck["model_state_dict"]
    elif ck.get("state_dict") is not None:
        state = ck["state_dict"]
    else:
        raise KeyError(
            f"Checkpoint {path} does not contain any recognized weight dict "
            "(ema_state_dict / model_state_dict / state_dict / delta_state_dict)."
        )

    skip_keys = {"model_state_dict", "ema_state_dict", "state_dict", "delta_state_dict", "optimizer_state_dict"}
    meta = {k: v for k, v in ck.items() if k not in skip_keys}
    return state, meta


def _infer_conditioner_kwargs(meta: Dict[str, Any], state_keys: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Infer `attach_conditioner` kwargs from checkpoint metadata and/or tensor keys."""
    if meta.get("conditioner_kwargs"):
        return dict(meta["conditioner_kwargs"])
    has_cond = any(k.startswith("conditioner.") for k in state_keys)
    if not has_cond:
        return None
    prop_names = meta.get("prop_names") or meta.get("props") or []
    num_props = int(len(prop_names)) if prop_names else int(meta.get("num_props", 1))
    use_edge = any(k.startswith("conditioner.edge_adaln.") for k in state_keys)
    use_vec = any(k.startswith("conditioner.vec_adaln.") for k in state_keys)
    use_size = any(k.startswith("conditioner.size_encoder.") for k in state_keys)
    use_time = any(k.startswith("conditioner.time_encoder.") for k in state_keys)
    kw: Dict[str, Any] = {
        "num_props": num_props,
        "use_edge_modulation": use_edge,
        "use_vec_modulation": use_vec,
        "use_size_context": use_size,
        "use_time_context": use_time,
    }
    if "size_mean" in meta:
        kw["size_mean"] = float(meta["size_mean"])
    if "size_std" in meta:
        kw["size_std"] = float(meta["size_std"])
    return kw


def _infer_lora_config(meta: Dict[str, Any], state_keys: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Infer `inject_flowmol_lora` kwargs from checkpoint metadata and/or tensor keys."""
    if meta.get("lora_config"):
        return dict(meta["lora_config"])
    has_lora = bool(meta.get("use_lora") or meta.get("is_lora_delta") or any(".lora_A" in k for k in state_keys))
    if not has_lora:
        return None
    include_edge = any("edge_update.edge_update_fn." in k and ".lora_A" in k for k in state_keys)
    include_heads = any(
        (k.startswith("node_output_head.") or k.startswith("to_edge_logits.")) and ".lora_A" in k
        for k in state_keys
    )
    return {
        "rank": int(meta.get("lora_rank", 16)),
        "alpha": float(meta.get("lora_alpha", 32.0)),
        "dropout": float(meta.get("lora_dropout", 0.0)),
        "include_edge_updates": bool(meta.get("include_edge_updates", include_edge)),
        "include_heads": bool(meta.get("include_heads", include_heads)),
    }


@dataclass
class FlowMolConfig:
    """Architecture and flow-matching hyperparameters for full-atom general FlowMol pretraining."""

    atom_types: Tuple[str, ...] = FLOWMOL_ATOM_TYPES
    formal_charges: Tuple[int, ...] = FLOWMOL_FORMAL_CHARGES
    n_charges: int = N_CHARGES
    n_bond_types: int = N_BOND_TYPES

    # Backbone dimensions
    n_hidden_scalars: int = 320
    n_hidden_edge_feats: int = 192
    n_vec_channels: int = 24
    n_cp_feats: int = 6
    n_molecule_updates: int = 9
    convs_per_update: int = 1
    n_message_gvps: int = 3
    n_update_gvps: int = 3
    n_pos_update_gvps: int = 3
    use_dst_feats: bool = False
    separate_mol_updaters: bool = True
    update_edge_w_distance: bool = True
    message_norm: float | str = 100.0
    rbf_dim: int = 32
    rbf_dmax: float = 20.0
    time_emb_dim: int = 64
    dropout: float = 0.0

    # Full-periodic-table & FlowMol3 mechanisms
    use_periodic_features: bool = True
    self_conditioning: bool = True
    self_conditioning_prob: float = 0.5
    geometry_distortion_prob: float = 0.25
    geometry_distortion_max: float = 0.20
    geometry_distortion_min_t: float = 0.30

    # Schedule, prior, & per-molecule loss weights
    schedule_type: str = "cosine"
    nu_x: float = 1.0
    nu_a: float = 2.0
    nu_c: float = 2.0
    nu_e: float = 1.5
    timestep_sampling: str = "poly_mix"
    time_scaled_loss: bool = False
    loss_weight_x: float = 3.0
    loss_weight_a: float = 0.4
    loss_weight_c: float = 1.0
    loss_weight_e: float = 2.0
    prior_std: float = 1.15
    size_scale_prior: bool = True

    # Memory / training controls
    grad_checkpointing: bool = False

    @property
    def n_atom_types(self) -> int:
        return len(self.atom_types)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["atom_types"] = list(self.atom_types)
        d["formal_charges"] = list(self.formal_charges)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FlowMolConfig":
        kw = dict(data)
        if "atom_types" in kw:
            kw["atom_types"] = tuple(kw["atom_types"])
        if "formal_charges" in kw:
            kw["formal_charges"] = tuple(int(q) for q in kw["formal_charges"])
            kw["n_charges"] = len(kw["formal_charges"])
        elif kw.get("n_charges") == 6:
            kw["formal_charges"] = (-2, -1, 0, 1, 2, 3)
        return cls(**kw)

    @classmethod
    def preset(cls, name: str, **overrides: Any) -> "FlowMolConfig":
        name_l = name.lower()
        if name_l == "tiny":
            base = dict(
                n_hidden_scalars=64,
                n_hidden_edge_feats=32,
                n_vec_channels=8,
                n_cp_feats=2,
                n_molecule_updates=2,
                convs_per_update=1,
                n_message_gvps=2,
                n_update_gvps=2,
                n_pos_update_gvps=2,
                rbf_dim=16,
                rbf_dmax=20.0,
            )
        elif name_l == "small":
            # ~4.23M parameters (FlowMol / FlowMol3 ~4.2M baseline scale; 3-tier Scaling Law anchor)
            base = dict(
                n_hidden_scalars=224,
                n_hidden_edge_feats=128,
                n_vec_channels=16,
                n_cp_feats=4,
                n_molecule_updates=6,
                convs_per_update=1,
                n_message_gvps=3,
                n_update_gvps=3,
                n_pos_update_gvps=3,
                rbf_dim=32,
                rbf_dmax=20.0,
            )
        elif name_l in ("base", "standard"):
            # ~12.74M parameters (~3.0x small; MolGPF-Base mid-tier backbone)
            base = dict(
                n_hidden_scalars=320,
                n_hidden_edge_feats=192,
                n_vec_channels=24,
                n_cp_feats=6,
                n_molecule_updates=9,
                convs_per_update=1,
                n_message_gvps=3,
                n_update_gvps=3,
                n_pos_update_gvps=3,
                rbf_dim=32,
                rbf_dmax=20.0,
            )
        elif name_l in ("large", "flagship"):
            # ~40.19M parameters (~3.15x base, ~9.5x small; MolGPF-Large flagship backbone)
            base = dict(
                n_hidden_scalars=512,
                n_hidden_edge_feats=256,
                n_vec_channels=32,
                n_cp_feats=8,
                n_molecule_updates=12,
                convs_per_update=1,
                n_message_gvps=3,
                n_update_gvps=3,
                n_pos_update_gvps=3,
                rbf_dim=48,
                rbf_dmax=20.0,
            )
        else:
            raise ValueError(f"Unknown MolGPF preset '{name}'. Expected tiny|small|base|large (or standard|flagship).")
        base.update(overrides)
        return cls(**base)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = int(dim)
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=t.device.type, enabled=False):
            tf = t.float().unsqueeze(-1)
            ang = tf * self.freqs.unsqueeze(0)
            emb = torch.cat([tf, torch.sin(ang), torch.cos(ang)], dim=-1)
        return emb


class _MoleculeUpdateBlock(nn.Module):
    """Single checkpointable molecule update block (K GVPConvs + PositionUpdate + EdgeUpdate)."""

    def __init__(
        self,
        convs: Sequence[GVPConv],
        pos_updater: NodePositionUpdate,
        edge_updater: EdgeUpdate,
        rbf_dmax: float,
        rbf_dim: int,
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList(convs)
        self.pos_updater = pos_updater
        self.edge_updater = edge_updater
        self.rbf_dmax = float(rbf_dmax)
        self.rbf_dim = int(rbf_dim)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        v: torch.Tensor,
        e: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        unit_diff: torch.Tensor,
        rbf: torch.Tensor,
        mod_scale: Optional[torch.Tensor] = None,
        mod_shift: Optional[torch.Tensor] = None,
        edge_mod_scale: Optional[torch.Tensor] = None,
        edge_mod_shift: Optional[torch.Tensor] = None,
        vec_mod_conv: Optional[torch.Tensor] = None,
        vec_mod_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if mod_scale is not None and mod_shift is not None:
            h = h * mod_scale.to(h.dtype) + mod_shift.to(h.dtype)
        if edge_mod_scale is not None and edge_mod_shift is not None:
            e = e * edge_mod_scale.to(e.dtype) + edge_mod_shift.to(e.dtype)
        if vec_mod_conv is not None:
            with torch.autocast(device_type=v.device.type, enabled=False):
                v = v.float() * vec_mod_conv.float().unsqueeze(-1)
        for conv in self.convs:
            h, v = conv(h, v, e, src, dst, unit_diff, rbf)
        if vec_mod_pos is not None:
            with torch.autocast(device_type=v.device.type, enabled=False):
                v = v.float() * vec_mod_pos.float().unsqueeze(-1)
        x = self.pos_updater(h, x, v)
        unit_diff, _, rbf = compute_edge_geometry_fp32(x, src, dst, rbf_dmax=self.rbf_dmax, rbf_dim=self.rbf_dim)
        e = self.edge_updater(h, e, src, dst, rbf)
        return h, x, v, e, unit_diff, rbf


class FlowMolModel(nn.Module):
    """DGL-free SE(3)-equivariant full-periodic-table CTMC + continuous coordinate Flow Matching model."""

    def __init__(self, config: FlowMolConfig) -> None:
        super().__init__()
        self.config = config
        self.n_atom_types = config.n_atom_types
        self.n_charges = config.n_charges
        self.n_bond_types = config.n_bond_types
        self.atom_mask_idx = self.n_atom_types
        self.charge_mask_idx = self.n_charges
        self.bond_mask_idx = self.n_bond_types

        self.scheduler = FlowInterpolantScheduler(
            schedule_type=config.schedule_type,
            nu_params={"x": config.nu_x, "a": config.nu_a, "c": config.nu_c, "e": config.nu_e},
        )
        self.time_embedder = SinusoidalTimeEmbedding(config.time_emb_dim)

        # Frozen periodic-table physical invariant table: (n_atom_types + 1, 34) with row[-1] = 0 for [MASK]
        self.register_buffer(
            "periodic_table_feats",
            build_periodic_feature_tensor(config.atom_types),
            persistent=True,
        )

        time_out_dim = 1 + 2 * (config.time_emb_dim // 2)
        node_in_dim = (self.n_atom_types + 1) + (self.n_charges + 1) + time_out_dim
        if config.use_periodic_features:
            node_in_dim += PERIODIC_FEATURE_DIM

        edge_in_dim = self.n_bond_types + 1
        if config.self_conditioning:
            node_in_dim += self.n_atom_types + self.n_charges
            if config.use_periodic_features:
                node_in_dim += PERIODIC_FEATURE_DIM
            edge_in_dim += self.n_bond_types + config.rbf_dim
            self.sc_vec_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self.register_parameter("sc_vec_scale", None)

        self.scalar_embedding = nn.Sequential(
            nn.Linear(node_in_dim, config.n_hidden_scalars),
            nn.SiLU(),
            nn.Linear(config.n_hidden_scalars, config.n_hidden_scalars),
            nn.SiLU(),
            nn.LayerNorm(config.n_hidden_scalars),
        )
        # Zero-initialized Stage 5 fragment/anchor conditioning hook: [is_fixed_node, is_growth_site]
        self.fragment_cond_proj = nn.Linear(2, config.n_hidden_scalars, bias=False)
        nn.init.zeros_(self.fragment_cond_proj.weight)

        self.edge_embedding = nn.Sequential(
            nn.Linear(edge_in_dim, config.n_hidden_edge_feats),
            nn.SiLU(),
            nn.Linear(config.n_hidden_edge_feats, config.n_hidden_edge_feats),
            nn.SiLU(),
            nn.LayerNorm(config.n_hidden_edge_feats),
        )

        shared_pos = None if config.separate_mol_updaters else NodePositionUpdate(
            config.n_hidden_scalars,
            config.n_vec_channels,
            n_gvps=config.n_pos_update_gvps,
            n_cp_feats=config.n_cp_feats,
        )
        shared_edge = None if config.separate_mol_updaters else EdgeUpdate(
            config.n_hidden_scalars,
            config.n_hidden_edge_feats,
            update_edge_w_distance=config.update_edge_w_distance,
            rbf_dim=config.rbf_dim,
        )

        blocks: List[_MoleculeUpdateBlock] = []
        for _ in range(config.n_molecule_updates):
            convs = [
                GVPConv(
                    scalar_size=config.n_hidden_scalars,
                    vector_size=config.n_vec_channels,
                    n_cp_feats=config.n_cp_feats,
                    n_message_gvps=config.n_message_gvps,
                    n_update_gvps=config.n_update_gvps,
                    use_dst_feats=config.use_dst_feats,
                    rbf_dim=config.rbf_dim,
                    edge_feat_size=config.n_hidden_edge_feats,
                    message_norm=config.message_norm,
                    dropout=config.dropout,
                )
                for _ in range(config.convs_per_update)
            ]
            pos_upd = shared_pos if shared_pos is not None else NodePositionUpdate(
                config.n_hidden_scalars,
                config.n_vec_channels,
                n_gvps=config.n_pos_update_gvps,
                n_cp_feats=config.n_cp_feats,
            )
            edge_upd = shared_edge if shared_edge is not None else EdgeUpdate(
                config.n_hidden_scalars,
                config.n_hidden_edge_feats,
                update_edge_w_distance=config.update_edge_w_distance,
                rbf_dim=config.rbf_dim,
            )
            blocks.append(_MoleculeUpdateBlock(convs, pos_upd, edge_upd, config.rbf_dmax, config.rbf_dim))
        self.blocks = nn.ModuleList(blocks)

        self.node_output_head = nn.Sequential(
            nn.Linear(config.n_hidden_scalars, config.n_hidden_scalars),
            nn.SiLU(),
            nn.Linear(config.n_hidden_scalars, self.n_atom_types + self.n_charges),
        )
        # Factored Periodic-Table bilinear residual head so rare/unseen elements generalize via
        # shared covalent-radius / group / period / s-p-d-f block structure
        if config.use_periodic_features:
            self.periodic_logit_proj: Optional[nn.Linear] = nn.Linear(
                config.n_hidden_scalars, PERIODIC_FEATURE_DIM, bias=False
            )
            nn.init.normal_(self.periodic_logit_proj.weight, mean=0.0, std=0.02)
        else:
            self.periodic_logit_proj = None

        self.to_edge_logits = nn.Sequential(
            nn.Linear(config.n_hidden_edge_feats, config.n_hidden_edge_feats),
            nn.SiLU(),
            nn.Linear(config.n_hidden_edge_feats, self.n_bond_types),
        )

        self.conditioner: Optional[nn.Module] = None
        self._conditioner_kwargs: Optional[Dict[str, Any]] = None

    def attach_conditioner(
        self,
        num_props: int = 1,
        *,
        conditioner: Optional[nn.Module] = None,
        use_edge_modulation: bool = False,
        use_vec_modulation: bool = False,
        **kwargs: Any,
    ) -> nn.Module:
        """Attach an optional zero-initialized property conditioner (`conditioner` or default AdaLN conditioner)."""
        if conditioner is not None:
            self.conditioner = conditioner
            return conditioner
        from .conditioner import MolGPFConditioner as LoomConditioner

        cond_kw = dict(kwargs)
        if use_edge_modulation and "edge_dim" not in cond_kw:
            cond_kw["edge_dim"] = int(self.config.n_hidden_edge_feats)
        if use_vec_modulation and "vec_dim" not in cond_kw:
            cond_kw["vec_dim"] = int(self.config.n_vec_channels)
        cond = LoomConditioner(
            emb_dim=self.config.n_hidden_scalars,
            num_props=int(num_props),
            num_layers=self.config.n_molecule_updates,
            **cond_kw,
        )
        # FlowMolModel uses AdaLN-Zero node/edge modulation (not AR root prefix); freeze unused
        # root_proj/root_gate so DDP find_unused_parameters=False works out of the box.
        if hasattr(cond, "root_proj") and cond.root_proj is not None:
            cond.root_proj.requires_grad_(False)
        if hasattr(cond, "root_gate") and cond.root_gate is not None:
            cond.root_gate.requires_grad_(False)
        dev = next(self.parameters()).device
        self.conditioner = cond.to(dev)
        self._conditioner_kwargs = {
            "num_props": int(num_props),
            "use_edge_modulation": bool(use_edge_modulation),
            "use_vec_modulation": bool(use_vec_modulation),
            **cond_kw,
        }
        return self.conditioner

    @torch.no_grad()
    def merge_lora(self) -> int:
        """Permanently merge all `ToggleableLoRALinear` adapters into base `nn.Linear` layers."""
        merged_count = 0
        for parent in self.modules():
            for child_name, child in list(parent._modules.items()):
                if isinstance(child, ToggleableLoRALinear):
                    parent._modules[child_name] = child.merge_into_base()
                    merged_count += 1
        return merged_count

    def load_lora_adapter(
        self,
        adapter_name_or_path: Path | str,
        *,
        device: Optional[str | torch.device] = None,
        strict: bool = True,
        merge: bool = False,
        cache_dir: Optional[Path | str] = None,
        force_download: bool = False,
    ) -> Dict[str, Any]:
        """Attach and load a LoRA + conditioner delta adapter onto this pretrained base model."""
        raw_ref = str(adapter_name_or_path)
        local_candidate = Path(raw_ref)
        if local_candidate.exists():
            adapter_path = local_candidate
        else:
            canonical = resolve_model_name(raw_ref)
            if canonical is None:
                raise FileNotFoundError(
                    f"Adapter '{raw_ref}' not found as a local file or official MolGPF release model."
                )
            adapter_path = download_pretrained(
                canonical,
                cache_dir=cache_dir,
                force_download=force_download,
            )

        delta_state, adapter_meta = _load_checkpoint_tensors_and_meta(adapter_path, use_ema=True)
        dev = torch.device(device) if device is not None else next(self.parameters()).device

        cond_kw = _infer_conditioner_kwargs(adapter_meta, list(delta_state.keys()))
        if cond_kw is not None:
            self.attach_conditioner(**cond_kw)

        lora_cfg = _infer_lora_config(adapter_meta, list(delta_state.keys()))
        has_existing_lora = any(isinstance(m, ToggleableLoRALinear) for m in self.modules())
        if lora_cfg is not None and not has_existing_lora:
            inject_flowmol_lora(self, **lora_cfg)

        incompatible = self.load_state_dict(delta_state, strict=False)
        if strict and incompatible.unexpected_keys:
            raise RuntimeError(
                f"Unexpected keys when loading LoRA adapter {adapter_path}: {incompatible.unexpected_keys[:10]}"
            )
        if strict:
            expected_delta_missing = [
                k for k in incompatible.missing_keys if (".lora_" in k or k.startswith("conditioner."))
            ]
            if expected_delta_missing:
                raise RuntimeError(
                    f"Missing adapter/conditioner keys when loading {adapter_path}: {expected_delta_missing[:10]}"
                )

        if merge:
            self.merge_lora()
        self.to(dev).eval()
        return adapter_meta

    def save_pretrained(
        self,
        checkpoint_path: Path | str,
        *,
        step: int = 0,
        samples_seen: int = 0,
        corpus_meta: Optional[Dict[str, Any]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save standalone weights + metadata atomically (`.safetensors` pickle-free or `.pt`)."""
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = corpus_meta or {}
        metadata_payload: Dict[str, Any] = {
            "format": "flowmol_foundation_v1",
            "step": int(step),
            "samples_seen": int(samples_seen),
            "config": self.config.to_dict(),
            "active_elements": [k for k, v in meta.get("element_counts", {}).items() if int(v) > 0],
            "active_charges": [int(k) for k, v in meta.get("charge_counts", {}).items() if int(v) > 0],
            "n_atoms_hist": meta.get("n_atoms_hist", {}),
            "per_source_n_atoms_hist": meta.get("per_source_n_atoms_hist", {}),
            "per_source_active_elements": meta.get("per_source_active_elements", {}),
            "source_counts": meta.get("source_counts", {}),
        }
        if self._conditioner_kwargs is not None:
            metadata_payload["conditioner_kwargs"] = dict(self._conditioner_kwargs)
        if extra:
            metadata_payload.update(extra)

        tmp = path.with_suffix(path.suffix + ".tmp")
        if path.suffix.lower() == ".safetensors":
            from safetensors.torch import save_file

            tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
            header_meta = {"molgpf_meta": json.dumps(_json_sanitize(metadata_payload), separators=(",", ":"))}
            save_file(tensors, str(tmp), metadata=header_meta)
        else:
            payload = dict(metadata_payload)
            payload["model_state_dict"] = self.state_dict()
            torch.save(payload, tmp)
        tmp.replace(path)
        return path

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: Path | str,
        *,
        device: str | torch.device = "cpu",
        use_ema: bool = True,
        strict: bool = True,
        base_model: Optional[Path | str] = None,
        merge_lora: bool = False,
        cache_dir: Optional[Path | str] = None,
        force_download: bool = False,
    ) -> Tuple["FlowMolModel", Dict[str, Any]]:
        """Load a MolGPF base, SFT, or LoRA model from a local path or official release name.

        Supports:
          - Official release names / aliases (auto-downloaded from GitHub Releases and SHA-256 verified):
            ``'molgpf-small-118'``, ``'molgpf-base-118'``, ``'molgpf-large-118'``,
            ``'molgpf-large-tmqm-lora'``, ``'molgpf-large-qm9-lora'``, ``'molgpf-base-qm9-k6-sft'``.
          - Local ``.safetensors`` files (pickle-free, recommended).
          - Legacy ``.pt`` checkpoints (foundation, QM9 SFT, full LoRA, and LoRA delta).
        """
        raw_ref = str(checkpoint_path)
        local_candidate = Path(raw_ref)
        spec_base_model: Optional[str] = None
        if local_candidate.exists():
            resolved_path = local_candidate
        else:
            canonical = resolve_model_name(raw_ref)
            if canonical is None:
                raise FileNotFoundError(
                    f"Checkpoint '{raw_ref}' does not exist locally and is not an official MolGPF model name. "
                    f"Known models: {', '.join(PRETRAINED_MODELS.keys())}"
                )
            spec = PRETRAINED_MODELS[canonical]
            spec_base_model = spec.base_model
            resolved_path = download_pretrained(
                canonical,
                cache_dir=cache_dir,
                force_download=force_download,
            )

        state, meta = _load_checkpoint_tensors_and_meta(resolved_path, use_ema=use_ema)

        # Delta-only LoRA checkpoint: load base model first, then apply adapter
        is_delta = bool(meta.get("is_lora_delta") or meta.get("format") == "molgpf_lora_adapter_v1")
        if is_delta:
            base_ref = base_model or meta.get("base_model") or spec_base_model or "molgpf-large-118"
            model, base_meta = cls.from_pretrained(
                base_ref,
                device="cpu",
                use_ema=True,
                strict=strict,
                cache_dir=cache_dir,
                force_download=force_download,
            )
            adapter_meta = model.load_lora_adapter(
                resolved_path,
                device=device,
                strict=strict,
                merge=merge_lora,
            )
            merged_meta = dict(base_meta)
            merged_meta.update(adapter_meta)
            merged_meta["base_model"] = str(base_ref)
            return model, merged_meta

        cfg = FlowMolConfig.from_dict(meta["config"])
        model = cls(cfg)

        cond_kw = _infer_conditioner_kwargs(meta, list(state.keys()))
        if cond_kw is not None:
            model.attach_conditioner(**cond_kw)

        lora_cfg = _infer_lora_config(meta, list(state.keys()))
        if lora_cfg is not None:
            inject_flowmol_lora(model, **lora_cfg)

        model.load_state_dict(state, strict=strict)
        if merge_lora and lora_cfg is not None:
            model.merge_lora()
        model = model.to(device).eval()
        return model, meta

    @staticmethod
    def encode_property_targets(
        meta: Dict[str, Any],
        targets: Mapping[str, float | Sequence[float]],
        *,
        batch_size: int,
        device: str | torch.device = "cpu",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert human-readable property targets (e.g. ``{'hl_gap': 3.5}``) into standardized ``(cond_values, cond_active_mask)``."""
        prop_names = list(meta.get("prop_names") or meta.get("props") or [])
        if not prop_names:
            raise ValueError("Checkpoint metadata does not define 'prop_names'/'props' for conditional generation.")
        y_mean = np.asarray(meta["y_mean"], dtype=np.float32)
        y_std = np.asarray(meta["y_std"], dtype=np.float32)
        num_props = len(prop_names)
        name_to_idx = {name: i for i, name in enumerate(prop_names)}

        cond_vals = torch.zeros((int(batch_size), num_props), dtype=torch.float32, device=device)
        cond_mask = torch.zeros((int(batch_size), num_props), dtype=torch.bool, device=device)

        for prop, val in targets.items():
            if prop not in name_to_idx:
                raise KeyError(f"Unknown property '{prop}'. Supported properties for this model: {prop_names}")
            idx = name_to_idx[prop]
            if isinstance(val, (list, tuple, np.ndarray, torch.Tensor)):
                arr = torch.as_tensor(val, dtype=torch.float32, device=device)
                if arr.shape != (int(batch_size),):
                    raise ValueError(f"Property '{prop}' sequence length {tuple(arr.shape)} != batch_size {batch_size}")
            else:
                arr = torch.full((int(batch_size),), float(val), dtype=torch.float32, device=device)
            z = (arr - float(y_mean[idx])) / max(float(y_std[idx]), 1e-8)
            cond_vals[:, idx] = z
            cond_mask[:, idx] = True
        return cond_vals, cond_mask

    @staticmethod
    def sample_empirical_sizes(
        meta: Dict[str, Any],
        n_mols: int,
        *,
        domain: Optional[str] = None,
        seed: int = 42,
        default_size: int = 30,
    ) -> List[int]:
        """Sample molecule sizes `N` from empirical `n_atoms_hist` (overall or domain-specific e.g. `'tmqm'`)."""
        hist: Dict[Any, Any] = {}
        if domain and domain != "all":
            hist = (meta.get("per_source_n_atoms_hist") or {}).get(domain, {})
        if not hist:
            hist = meta.get("n_atoms_hist") or {}
        if not hist:
            return [int(default_size)] * int(n_mols)
        keys = np.asarray([int(k) for k in hist.keys()], dtype=np.int64)
        vals = np.asarray([float(v) for v in hist.values()], dtype=np.float64)
        probs = vals / vals.sum()
        rng = np.random.default_rng(int(seed))
        return [int(x) for x in rng.choice(keys, size=int(n_mols), replace=True, p=probs).tolist()]

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": int(total), "trainable": int(trainable)}

    def forward(
        self,
        batch: FlowMolBatch,
        x_t: torch.Tensor,
        a_t_idx: torch.Tensor,
        c_t_idx: torch.Tensor,
        e_t_upper_idx: torch.Tensor,
        t: torch.Tensor,
        *,
        sc_dict: Optional[Dict[str, torch.Tensor]] = None,
        cond_values: Optional[torch.Tensor] = None,
        cond_active_mask: Optional[torch.Tensor] = None,
        node_cond_flags: Optional[torch.Tensor] = None,
        remove_com: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Predict clean endpoint `{'x': (N,3) fp32, 'a': (N,A), 'c': (N,C), 'e': (E_up,B)}`."""
        device = x_t.device
        n_nodes = x_t.shape[0]
        n_edges = batch.src.shape[0]

        a_oh = F.one_hot(a_t_idx, num_classes=self.n_atom_types + 1).float()
        c_oh = F.one_hot(c_t_idx, num_classes=self.n_charges + 1).float()
        t_emb = self.time_embedder(t)[batch.node_batch_idx]

        e_up_oh = F.one_hot(e_t_upper_idx, num_classes=self.n_bond_types + 1).float()
        e_dir_oh = torch.empty((n_edges, self.n_bond_types + 1), dtype=torch.float32, device=device)
        e_dir_oh[batch.upper_edge_mask] = e_up_oh
        e_dir_oh[~batch.upper_edge_mask] = e_up_oh

        node_parts = [a_oh, c_oh, t_emb]
        if self.config.use_periodic_features:
            node_parts.append(self.periodic_table_feats[a_t_idx])
        edge_parts = [e_dir_oh]

        v = torch.zeros((n_nodes, self.config.n_vec_channels, 3), dtype=torch.float32, device=device)

        if self.config.self_conditioning:
            if sc_dict is not None:
                a_sc = sc_dict["a"].float()
                c_sc = sc_dict["c"].float()
                e_sc_up = sc_dict["e"].float()
                e_sc_dir = torch.empty((n_edges, self.n_bond_types), dtype=torch.float32, device=device)
                e_sc_dir[batch.upper_edge_mask] = e_sc_up
                e_sc_dir[~batch.upper_edge_mask] = e_sc_up

                x_sc = sc_dict["x"].float()
                with torch.autocast(device_type=device.type, enabled=False):
                    sc_diff = x_sc[batch.src] - x_sc[batch.dst]
                    sc_dist = torch.sqrt(torch.sum(sc_diff * sc_diff, dim=-1).clamp_min(1e-8))
                    rbf_sc = _rbf_fp32(sc_dist, d_min=0.0, d_max=self.config.rbf_dmax, d_count=self.config.rbf_dim)
                    if self.sc_vec_scale is not None:
                        v[:, 0, :] = self.sc_vec_scale.float() * (x_sc - x_t.float())
                    phys_sc = (
                        a_sc @ self.periodic_table_feats[: self.n_atom_types].float()
                        if self.config.use_periodic_features
                        else None
                    )
            else:
                a_sc = torch.zeros((n_nodes, self.n_atom_types), dtype=torch.float32, device=device)
                c_sc = torch.zeros((n_nodes, self.n_charges), dtype=torch.float32, device=device)
                e_sc_dir = torch.zeros((n_edges, self.n_bond_types), dtype=torch.float32, device=device)
                rbf_sc = torch.zeros((n_edges, self.config.rbf_dim), dtype=torch.float32, device=device)
                phys_sc = (
                    torch.zeros((n_nodes, PERIODIC_FEATURE_DIM), dtype=torch.float32, device=device)
                    if self.config.use_periodic_features
                    else None
                )
                if self.sc_vec_scale is not None:
                    v[:, 0, :] = self.sc_vec_scale.float() * 0.0
            node_parts.extend([a_sc, c_sc])
            if phys_sc is not None:
                node_parts.append(phys_sc)
            edge_parts.extend([e_sc_dir, rbf_sc])

        h = self.scalar_embedding(torch.cat(node_parts, dim=-1))
        if node_cond_flags is not None:
            h = h + self.fragment_cond_proj(node_cond_flags.to(h.dtype))
        else:
            # Keep fragment_cond_proj connected with exact zero contribution for DDP safety
            h = h + (self.fragment_cond_proj.weight.sum() * 0.0).to(h.dtype)

        e = self.edge_embedding(torch.cat(edge_parts, dim=-1))
        x = x_t.float()

        unit_diff, _, rbf = compute_edge_geometry_fp32(
            x, batch.src, batch.dst, rbf_dmax=self.config.rbf_dmax, rbf_dim=self.config.rbf_dim
        )

        layer_mods: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        out_mod: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        edge_layer_mods: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        edge_out_mod: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        vec_layer_mods: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        if self.conditioner is not None and cond_values is not None and cond_active_mask is not None:
            enc_kw: Dict[str, Any] = {}
            if getattr(self.conditioner, "use_size_context", False):
                enc_kw["n_atoms"] = batch.n_atoms
            if getattr(self.conditioner, "use_time_context", False):
                enc_kw["t"] = t
            global_c, _ = self.conditioner.encode_condition(cond_values, cond_active_mask, **enc_kw)
            layer_mods, out_mod = self.conditioner.precompute_modulations(global_c, h.dtype)
            if hasattr(self.conditioner, "precompute_edge_modulations"):
                edge_res = self.conditioner.precompute_edge_modulations(global_c, e.dtype)
                if edge_res is not None:
                    edge_layer_mods, edge_out_mod = edge_res
            if hasattr(self.conditioner, "precompute_vec_modulations"):
                vec_layer_mods = self.conditioner.precompute_vec_modulations(global_c)

        use_ckpt = self.config.grad_checkpointing and self.training and torch.is_grad_enabled()
        for blk_idx, block in enumerate(self.blocks):
            ms = layer_mods[blk_idx][0][batch.node_batch_idx] if layer_mods is not None else None
            mb = layer_mods[blk_idx][1][batch.node_batch_idx] if layer_mods is not None else None
            ems = edge_layer_mods[blk_idx][0][batch.edge_batch_idx] if edge_layer_mods is not None else None
            emb = edge_layer_mods[blk_idx][1][batch.edge_batch_idx] if edge_layer_mods is not None else None
            vmc = vec_layer_mods[blk_idx][0][batch.node_batch_idx] if vec_layer_mods is not None else None
            vmp = vec_layer_mods[blk_idx][1][batch.node_batch_idx] if vec_layer_mods is not None else None
            if use_ckpt:
                h, x, v, e, unit_diff, rbf = grad_ckpt(
                    block,
                    h, x, v, e, batch.src, batch.dst, unit_diff, rbf, ms, mb, ems, emb, vmc, vmp,
                    use_reentrant=False,
                )
            else:
                h, x, v, e, unit_diff, rbf = block(
                    h, x, v, e, batch.src, batch.dst, unit_diff, rbf, ms, mb, ems, emb, vmc, vmp
                )

        if out_mod is not None:
            h = h * out_mod[0][batch.node_batch_idx].to(h.dtype) + out_mod[1][batch.node_batch_idx].to(h.dtype)

        node_logits = self.node_output_head(h)
        atom_logits = node_logits[:, : self.n_atom_types]
        charge_logits = node_logits[:, self.n_atom_types :]
        if self.periodic_logit_proj is not None:
            p_lat = self.periodic_logit_proj(h).float()
            atom_logits = atom_logits.float() + p_lat @ self.periodic_table_feats[: self.n_atom_types].float().T

        ue_feats = e[batch.upper_edge_mask]
        le_feats = e[~batch.upper_edge_mask]
        e_pair = ue_feats + le_feats
        if edge_out_mod is not None:
            e_pair = (
                e_pair * edge_out_mod[0][batch.upper_edge_batch_idx].to(e_pair.dtype)
                + edge_out_mod[1][batch.upper_edge_batch_idx].to(e_pair.dtype)
            )
        edge_logits = self.to_edge_logits(e_pair)

        if remove_com:
            x = remove_com_fp32(x, batch.node_batch_idx, batch.batch_size, batch.n_atoms)

        return {
            "x": x,
            "a": atom_logits,
            "c": charge_logits,
            "e": edge_logits,
        }

    def sample_conditional_path(
        self,
        batch: FlowMolBatch,
        t: torch.Tensor,
        *,
        apply_distortion: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample `(x_t, a_t_idx, c_t_idx, e_t_upper_idx)` at time `t` strictly in FP32."""
        assert batch.x_1 is not None and batch.a_1 is not None and batch.c_1 is not None and batch.e_1_upper is not None
        device = batch.x_1.device
        with torch.autocast(device_type=device.type, enabled=False):
            alpha_t = self.scheduler.alpha_t(t)
            ax = alpha_t[:, 0][batch.node_batch_idx].unsqueeze(-1)
            x_t = (1.0 - ax) * batch.x_0.float() + ax * batch.x_1.float()
            x_t = remove_com_fp32(x_t, batch.node_batch_idx, batch.batch_size, batch.n_atoms)

            if apply_distortion and self.training:
                x_t = apply_train_geometry_distortion_fp32(
                    x_t,
                    t,
                    batch.node_batch_idx,
                    batch.batch_size,
                    prob=self.config.geometry_distortion_prob,
                    max_distortion=self.config.geometry_distortion_max,
                    min_t=self.config.geometry_distortion_min_t,
                )

            aa = alpha_t[:, 1][batch.node_batch_idx]
            ac = alpha_t[:, 2][batch.node_batch_idx]
            ae = alpha_t[:, 3][batch.upper_edge_batch_idx]

            a_t = torch.where(torch.rand_like(aa) < (1.0 - aa), torch.full_like(batch.a_1, self.atom_mask_idx), batch.a_1)
            c_t = torch.where(torch.rand_like(ac) < (1.0 - ac), torch.full_like(batch.c_1, self.charge_mask_idx), batch.c_1)
            e_t = torch.where(
                torch.rand_like(ae) < (1.0 - ae),
                torch.full_like(batch.e_1_upper, self.bond_mask_idx),
                batch.e_1_upper,
            )
        return x_t, a_t, c_t, e_t

    def compute_loss(
        self,
        batch: FlowMolBatch,
        *,
        t: Optional[torch.Tensor] = None,
        use_self_conditioning: Optional[bool] = None,
        apply_distortion: Optional[bool] = None,
        cond_values: Optional[torch.Tensor] = None,
        cond_active_mask: Optional[torch.Tensor] = None,
        node_cond_flags: Optional[torch.Tensor] = None,
        return_per_molecule: bool = False,
        return_pred: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute per-molecule-balanced FlowMol endpoint + CTMC masked loss strictly in FP32."""
        assert batch.x_1 is not None and batch.a_1 is not None and batch.c_1 is not None and batch.e_1_upper is not None
        device = batch.x_1.device
        bsz = batch.batch_size
        if t is None:
            t = sample_train_timesteps(bsz, device, mode=self.config.timestep_sampling)

        do_distort = self.training if apply_distortion is None else bool(apply_distortion)
        x_t, a_t, c_t, e_t = self.sample_conditional_path(batch, t, apply_distortion=do_distort)

        sc_dict: Optional[Dict[str, torch.Tensor]] = None
        if self.config.self_conditioning:
            if use_self_conditioning is None:
                do_sc = self.training and (torch.rand((), device=device).item() < self.config.self_conditioning_prob)
            else:
                do_sc = bool(use_self_conditioning)
            if do_sc:
                # Disable autocast weight caching inside no_grad() and clear cache afterwards so the
                # subsequent grad-enabled forward() never reuses requires_grad=False cached BF16 weights!
                ac_on = bool(torch.is_autocast_enabled(device.type))
                ac_dtype = torch.get_autocast_dtype(device.type) if ac_on else torch.bfloat16
                with torch.no_grad(), torch.autocast(
                    device_type=device.type, dtype=ac_dtype, enabled=ac_on, cache_enabled=False
                ):
                    prev = self.forward(
                        batch,
                        x_t,
                        a_t,
                        c_t,
                        e_t,
                        t,
                        sc_dict=None,
                        cond_values=cond_values,
                        cond_active_mask=cond_active_mask,
                        node_cond_flags=node_cond_flags,
                        remove_com=True,
                    )
                    sc_dict = {
                        "x": prev["x"].detach(),
                        "a": F.softmax(prev["a"].float(), dim=-1).detach(),
                        "c": F.softmax(prev["c"].float(), dim=-1).detach(),
                        "e": F.softmax(prev["e"].float(), dim=-1).detach(),
                    }
                if ac_on:
                    torch.clear_autocast_cache()

        pred = self.forward(
            batch,
            x_t,
            a_t,
            c_t,
            e_t,
            t,
            sc_dict=sc_dict,
            cond_values=cond_values,
            cond_active_mask=cond_active_mask,
            node_cond_flags=node_cond_flags,
            remove_com=True,
        )

        # Strictly FP32 per-molecule loss reductions (prevents O(N^2) large-molecule dominance)
        with torch.autocast(device_type=device.type, enabled=False):
            tw = self.scheduler.loss_weights(t) if self.config.time_scaled_loss else None

            x_err = F.mse_loss(pred["x"].float(), batch.x_1.float(), reduction="none").mean(dim=-1)
            x_sum_mol = torch.zeros((bsz,), dtype=torch.float32, device=device)
            x_sum_mol.index_add_(0, batch.node_batch_idx, x_err)
            per_mol_x = x_sum_mol / batch.n_atoms.float().clamp_min(1.0)
            if tw is not None:
                per_mol_x = per_mol_x * tw[:, 0]

            def _per_mol_masked_ce(
                logits: torch.Tensor,
                target: torch.Tensor,
                cur_state: torch.Tensor,
                mask_idx: int,
                item_batch_idx: torch.Tensor,
                mol_time_w: Optional[torch.Tensor],
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                masked = cur_state == mask_idx
                n_masked = masked.sum()
                frac = n_masked.float() / max(float(target.numel()), 1.0)
                if n_masked.item() == 0:
                    zero_vec = torch.zeros((bsz,), dtype=torch.float32, device=device) + (logits.float().sum() * 0.0)
                    return zero_vec, frac
                ce = F.cross_entropy(logits[masked].float(), target[masked], reduction="none")
                b_m = item_batch_idx[masked]
                sum_m = torch.zeros((bsz,), dtype=torch.float32, device=device)
                cnt_m = torch.zeros((bsz,), dtype=torch.float32, device=device)
                sum_m.index_add_(0, b_m, ce)
                cnt_m.index_add_(0, b_m, torch.ones_like(ce))
                # Molecules with 0 masked slots at high t contribute 0 cleanly
                per_m = torch.where(cnt_m > 0, sum_m / cnt_m.clamp_min(1.0), torch.zeros_like(sum_m))
                if mol_time_w is not None:
                    per_m = per_m * mol_time_w
                # Keep all logits connected for DDP safety even when only a subset was masked
                per_m = per_m + (logits.float().sum() * 0.0)
                return per_m, frac

            per_mol_a, frac_a = _per_mol_masked_ce(
                pred["a"], batch.a_1, a_t, self.atom_mask_idx, batch.node_batch_idx, tw[:, 1] if tw is not None else None
            )
            per_mol_c, frac_c = _per_mol_masked_ce(
                pred["c"], batch.c_1, c_t, self.charge_mask_idx, batch.node_batch_idx, tw[:, 2] if tw is not None else None
            )
            per_mol_e, frac_e = _per_mol_masked_ce(
                pred["e"], batch.e_1_upper, e_t, self.bond_mask_idx, batch.upper_edge_batch_idx, tw[:, 3] if tw is not None else None
            )

            per_mol_total = (
                self.config.loss_weight_x * per_mol_x
                + self.config.loss_weight_a * per_mol_a
                + self.config.loss_weight_c * per_mol_c
                + self.config.loss_weight_e * per_mol_e
            )
            loss_x = per_mol_x.mean()
            loss_a = per_mol_a.mean()
            loss_c = per_mol_c.mean()
            loss_e = per_mol_e.mean()
            total_loss = per_mol_total.mean()

        metrics: Dict[str, Any] = {
            "loss_total": total_loss.detach(),
            "loss_x": loss_x.detach(),
            "loss_a": loss_a.detach(),
            "loss_c": loss_c.detach(),
            "loss_e": loss_e.detach(),
            "mask_frac_a": frac_a.detach(),
            "mask_frac_e": frac_e.detach(),
        }
        if return_pred:
            metrics["_pred"] = pred
            metrics["_t"] = t
        if return_per_molecule:
            metrics["per_molecule_generation_loss"] = per_mol_total
            return per_mol_total, metrics
        return total_loss, metrics

    @staticmethod
    def _ctmc_transition_rates(
        alpha_t: torch.Tensor,
        alpha_s: torch.Tensor,
        dt: torch.Tensor,
        stochasticity: float,
        last_step: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact finite-interval unmask & annealed remask probabilities in `[0, 1]`."""
        if last_step:
            one = torch.ones_like(alpha_t, dtype=torch.float32)
            zero = torch.zeros_like(alpha_t, dtype=torch.float32)
            return one, zero
        d_alpha = (alpha_s - alpha_t).clamp_min(0.0)
        rem_s = (1.0 - alpha_s).clamp(0.0, 1.0)
        denom = (1.0 - alpha_t).clamp_min(1e-5)
        churn = dt * float(stochasticity) * rem_s
        unmask_prob = ((d_alpha + churn * alpha_t) / denom).clamp(0.0, 1.0)
        remask_prob = churn.clamp(0.0, 1.0)
        return unmask_prob, remask_prob

    @classmethod
    def _campbell_ctmc_step(
        cls,
        probs: torch.Tensor,
        xt: torch.Tensor,
        *,
        alpha_t: torch.Tensor,
        alpha_s: torch.Tensor,
        dt: torch.Tensor,
        mask_idx: int,
        stochasticity: float,
        temperature: float,
        last_step: bool,
    ) -> torch.Tensor:
        """Exact finite-step Campbell CTMC jump with `(1 - alpha_s)`-annealed remasking."""
        p_f = probs.float().clamp_min(1e-9)
        if temperature > 0.0 and abs(temperature - 1.0) > 1e-6:
            p_sharp = F.softmax(torch.log(p_f) / float(temperature), dim=-1)
        else:
            p_sharp = p_f / p_f.sum(dim=-1, keepdim=True)

        if last_step:
            x1_draw = p_sharp.argmax(dim=-1) if temperature <= 0.1 else Categorical(probs=p_sharp).sample()
            return torch.where(xt == mask_idx, x1_draw, xt)

        unmask_prob, remask_prob = cls._ctmc_transition_rates(alpha_t, alpha_s, dt, stochasticity, last_step=False)
        x1_draw = Categorical(probs=p_sharp).sample()

        u1 = torch.rand((xt.shape[0],), device=xt.device, dtype=torch.float32)
        u2 = torch.rand((xt.shape[0],), device=xt.device, dtype=torch.float32)
        will_unmask = (u1 < unmask_prob) & (xt == mask_idx)
        will_mask = (u2 < remask_prob) & (xt != mask_idx)

        out = xt.clone()
        out[will_mask] = mask_idx
        out[will_unmask] = x1_draw[will_unmask]
        return out

    def sde_ctmc_step_logprob(
        self,
        batch: FlowMolBatch,
        x_t: torch.Tensor,
        a_t: torch.Tensor,
        c_t: torch.Tensor,
        e_t: torch.Tensor,
        x_s: torch.Tensor,
        a_s: torch.Tensor,
        c_s: torch.Tensor,
        e_s: torch.Tensor,
        *,
        t_val: float,
        s_val: float,
        sde_noise_scale: float = 0.25,
        stochasticity: float = 8.0,
        cat_temperature: float = 1.0,
        sc_dict: Optional[Dict[str, torch.Tensor]] = None,
        cond_values: Optional[torch.Tensor] = None,
        cond_active_mask: Optional[torch.Tensor] = None,
        node_cond_flags: Optional[torch.Tensor] = None,
        free_node_mask: Optional[torch.Tensor] = None,
        free_edge_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Joint per-molecule `(B,)` step log-probability for Stage 4 `Hybrid Flow-GRPO` strictly in FP32."""
        dev = x_t.device
        bsz = batch.batch_size
        t_vec = torch.full((bsz,), float(t_val), dtype=torch.float32, device=dev)
        s_vec = torch.full((bsz,), float(s_val), dtype=torch.float32, device=dev)
        out = self.forward(
            batch,
            x_t,
            a_t,
            c_t,
            e_t,
            t_vec,
            sc_dict=sc_dict,
            cond_values=cond_values,
            cond_active_mask=cond_active_mask,
            node_cond_flags=node_cond_flags,
            remove_com=True,
        )

        with torch.autocast(device_type=dev.type, enabled=False):
            dt = torch.tensor(max(float(s_val - t_val), 1e-6), dtype=torch.float32, device=dev)
            last_step = float(s_val) >= 0.9999
            al_t = self.scheduler.alpha_t(t_vec[:1])[0]
            al_s = self.scheduler.alpha_t(s_vec[:1])[0]

            # 1. Zero-COM Gaussian SDE log-density on R^{3(N_free - 1)}
            wx = ((al_s[0] - al_t[0]) / (1.0 - al_t[0]).clamp_min(1e-5)).clamp(0.0, 1.0)
            mu_x = remove_com_fp32(
                x_t.float() + wx * (out["x"].float() - x_t.float()),
                batch.node_batch_idx,
                bsz,
                batch.n_atoms,
            )
            var = max((float(sde_noise_scale) ** 2) * float(dt.item()), 1e-6)
            sq_err = ((x_s.float() - mu_x) ** 2).sum(dim=-1)
            if free_node_mask is not None:
                sq_err = sq_err * free_node_mask.float()
                n_free = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                n_free.index_add_(0, batch.node_batch_idx, free_node_mask.float())
                dof = 3.0 * n_free.clamp_min(1.0)
            else:
                dof = 3.0 * (batch.n_atoms.float() - 1.0).clamp_min(1.0)
            mol_sq = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            mol_sq.index_add_(0, batch.node_batch_idx, sq_err)
            lp_x = -0.5 * (dof * math.log(2.0 * math.pi * var) + mol_sq / var)

            # 2. Exact CTMC discrete transition log-probabilities
            def _ctmc_lp(
                logits: torch.Tensor,
                cur_idx: torch.Tensor,
                nxt_idx: torch.Tensor,
                feat_i: int,
                mask_id: int,
                b_idx: torch.Tensor,
                free_m: Optional[torch.Tensor],
            ) -> torch.Tensor:
                scaled_logits = logits.float() / max(float(cat_temperature), 1e-4)
                log_p1 = F.log_softmax(scaled_logits, dim=-1)
                p_un, p_re = self._ctmc_transition_rates(al_t[feat_i], al_s[feat_i], dt, stochasticity, last_step)
                p_un_c = p_un.clamp(1e-7, 1.0 - 1e-7) if not last_step else torch.tensor(1.0 - 1e-7, device=dev)
                p_re_c = p_re.clamp(1e-7, 1.0 - 1e-7) if not last_step else torch.tensor(1e-7, device=dev)

                was_mask = cur_idx == mask_id
                now_mask = nxt_idx == mask_id
                safe_nxt = nxt_idx.clamp(0, logits.shape[-1] - 1)
                lp_unmask_to_k = torch.log(p_un_c) + log_p1.gather(-1, safe_nxt.unsqueeze(-1)).squeeze(-1)
                lp_stay_mask = torch.log((1.0 - p_un_c).clamp_min(1e-7)).expand_as(lp_unmask_to_k)
                lp_remask = torch.log(p_re_c).expand_as(lp_unmask_to_k)
                lp_stay_unmasked = torch.log((1.0 - p_re_c).clamp_min(1e-7)).expand_as(lp_unmask_to_k)

                from_mask = torch.where(now_mask, lp_stay_mask, lp_unmask_to_k)
                from_unmask = torch.where(now_mask, lp_remask, lp_stay_unmasked)
                item_lp = torch.where(was_mask, from_mask, from_unmask)
                if free_m is not None:
                    item_lp = item_lp * free_m.float()
                mol_lp = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                mol_lp.index_add_(0, b_idx, item_lp)
                return mol_lp

            lp_a = _ctmc_lp(out["a"], a_t, a_s, 1, self.atom_mask_idx, batch.node_batch_idx, free_node_mask)
            lp_c = _ctmc_lp(out["c"], c_t, c_s, 2, self.charge_mask_idx, batch.node_batch_idx, free_node_mask)
            lp_e = _ctmc_lp(out["e"], e_t, e_s, 3, self.bond_mask_idx, batch.upper_edge_batch_idx, free_edge_mask)
            return lp_x + lp_a + lp_c + lp_e

    @torch.no_grad()
    def sample(
        self,
        n_atoms_list: Sequence[int],
        *,
        device: Optional[torch.device] = None,
        n_steps: int = 100,
        solver: str = "euler",
        grid_type: str = "uniform",
        stochasticity: float = 10.0,
        cat_temperature: float = 0.05,
        allowed_elements: Optional[Sequence[str]] = None,
        allowed_charges: Optional[Sequence[int]] = None,
        allowed_bond_types: Optional[Sequence[int]] = None,
        cond_values: Optional[torch.Tensor] = None,
        cond_active_mask: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0,
        xyz_cfg_scale: float = 1.0,
        decouple_sc_cfg: bool = False,
        use_bf16: bool = True,
        seed: Optional[int] = None,
        build_rdkit: bool = True,
    ) -> List[Dict[str, Any]]:
        """Sample 3D all-atom molecules via overshoot-free alpha-space Euler/Heun + Self-Conditioned CTMC."""
        was_training = self.training
        self.eval()
        dev = device if device is not None else next(self.parameters()).device
        amp_enabled = bool(use_bf16 and dev.type == "cuda")

        elem_mask = build_allowed_element_mask(allowed_elements, self.config.atom_types, device=dev)
        chg_mask = build_allowed_charge_mask(allowed_charges, self.config.formal_charges, device=dev)
        bond_mask: Optional[torch.Tensor] = None
        if allowed_bond_types is not None:
            allowed_bset = {int(b) for b in allowed_bond_types}
            bond_mask = torch.tensor(
                [b in allowed_bset for b in range(self.n_bond_types)], dtype=torch.bool, device=dev
            )
        use_cfg = (
            self.conditioner is not None
            and cond_values is not None
            and cond_active_mask is not None
            and bool(cond_active_mask.any().item())
            and (abs(cfg_scale - 1.0) > 1e-5 or abs(xyz_cfg_scale - 1.0) > 1e-5)
        )
        null_mask = torch.zeros_like(cond_active_mask, dtype=torch.bool) if use_cfg and cond_active_mask is not None else None

        devices = [dev.index] if (dev.type == "cuda" and dev.index is not None) else []
        try:
            with torch.random.fork_rng(devices=devices, enabled=(seed is not None)):
                if seed is not None:
                    torch.manual_seed(int(seed))

                batch = build_complete_graph_batch(
                    n_atoms_list,
                    dev,
                    prior_std=self.config.prior_std,
                    size_scale_prior=self.config.size_scale_prior,
                )
                n_nodes = batch.x_0.shape[0]
                n_up = int(batch.upper_edge_mask.sum().item())

                x_t = batch.x_0.clone()
                a_t = torch.full((n_nodes,), self.atom_mask_idx, dtype=torch.long, device=dev)
                c_t = torch.full((n_nodes,), self.charge_mask_idx, dtype=torch.long, device=dev)
                e_t = torch.full((n_up,), self.bond_mask_idx, dtype=torch.long, device=dev)

                tspan = build_inference_tspan(n_steps, dev, grid_type=grid_type)
                alphas = self.scheduler.alpha_t(tspan)  # (n_steps + 1, 4)

                sc_dict: Optional[Dict[str, torch.Tensor]] = None
                sc_dict_u: Optional[Dict[str, torch.Tensor]] = None

                def _raw_to_sc(o: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
                    al = o["a"].float()
                    cl = o["c"].float()
                    el = o["e"].float()
                    if elem_mask is not None:
                        al = al.masked_fill(~elem_mask.unsqueeze(0), -1e9)
                    if chg_mask is not None:
                        cl = cl.masked_fill(~chg_mask.unsqueeze(0), -1e9)
                    if bond_mask is not None:
                        el = el.masked_fill(~bond_mask.unsqueeze(0), -1e9)
                    return {
                        "x": o["x"].float(),
                        "a": F.softmax(al, dim=-1),
                        "c": F.softmax(cl, dim=-1),
                        "e": F.softmax(el, dim=-1),
                    }

                def _predict(x_in, a_in, c_in, e_in, t_val, sc_in, sc_u_in=None):
                    t_vec = torch.full((batch.batch_size,), float(t_val.item()), dtype=torch.float32, device=dev)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        out = self.forward(
                            batch,
                            x_in,
                            a_in,
                            c_in,
                            e_in,
                            t_vec,
                            sc_dict=sc_in,
                            cond_values=cond_values,
                            cond_active_mask=cond_active_mask,
                            remove_com=True,
                        )
                        if use_cfg:
                            out_u = self.forward(
                                batch,
                                x_in,
                                a_in,
                                c_in,
                                e_in,
                                t_vec,
                                sc_dict=(sc_u_in if decouple_sc_cfg else sc_in),
                                cond_values=cond_values,
                                cond_active_mask=null_mask,
                                remove_com=True,
                            )
                        else:
                            out_u = None

                    if out_u is not None:
                        x_hat = remove_com_fp32(
                            out_u["x"].float() + float(xyz_cfg_scale) * (out["x"].float() - out_u["x"].float()),
                            batch.node_batch_idx,
                            batch.batch_size,
                            batch.n_atoms,
                        )
                        a_logits = out_u["a"].float() + float(cfg_scale) * (out["a"].float() - out_u["a"].float())
                        c_logits = out_u["c"].float() + float(cfg_scale) * (out["c"].float() - out_u["c"].float())
                        e_logits = out_u["e"].float() + float(cfg_scale) * (out["e"].float() - out_u["e"].float())
                    else:
                        x_hat = out["x"].float()
                        a_logits = out["a"].float()
                        c_logits = out["c"].float()
                        e_logits = out["e"].float()

                    if elem_mask is not None:
                        a_logits = a_logits.masked_fill(~elem_mask.unsqueeze(0), -1e9)
                    if chg_mask is not None:
                        c_logits = c_logits.masked_fill(~chg_mask.unsqueeze(0), -1e9)
                    if bond_mask is not None:
                        e_logits = e_logits.masked_fill(~bond_mask.unsqueeze(0), -1e9)
                    combined = {
                        "x": x_hat,
                        "a": F.softmax(a_logits, dim=-1),
                        "c": F.softmax(c_logits, dim=-1),
                        "e": F.softmax(e_logits, dim=-1),
                    }
                    if decouple_sc_cfg and out_u is not None:
                        return combined, _raw_to_sc(out), _raw_to_sc(out_u)
                    return combined, combined, combined

                for step_idx in range(n_steps):
                    t_i = tspan[step_idx]
                    s_i = tspan[step_idx + 1]
                    dt = s_i - t_i
                    last_step = step_idx == (n_steps - 1)

                    pred1, sc1_c, sc1_u = _predict(x_t, a_t, c_t, e_t, t_i, sc_dict, sc_dict_u)

                    a_next = self._campbell_ctmc_step(
                        pred1["a"], a_t,
                        alpha_t=alphas[step_idx, 1], alpha_s=alphas[step_idx + 1, 1],
                        dt=dt, mask_idx=self.atom_mask_idx,
                        stochasticity=stochasticity, temperature=cat_temperature, last_step=last_step,
                    )
                    c_next = self._campbell_ctmc_step(
                        pred1["c"], c_t,
                        alpha_t=alphas[step_idx, 2], alpha_s=alphas[step_idx + 1, 2],
                        dt=dt, mask_idx=self.charge_mask_idx,
                        stochasticity=stochasticity, temperature=cat_temperature, last_step=last_step,
                    )
                    e_next = self._campbell_ctmc_step(
                        pred1["e"], e_t,
                        alpha_t=alphas[step_idx, 3], alpha_s=alphas[step_idx + 1, 3],
                        dt=dt, mask_idx=self.bond_mask_idx,
                        stochasticity=stochasticity, temperature=cat_temperature, last_step=last_step,
                    )

                    # Overshoot-free exact finite-step alpha-space coordinate integration
                    if last_step:
                        x_next = remove_com_fp32(pred1["x"], batch.node_batch_idx, batch.batch_size, batch.n_atoms)
                        sc_next, sc_u_next = sc1_c, sc1_u
                    else:
                        ax_t = alphas[step_idx, 0]
                        ax_s = alphas[step_idx + 1, 0]
                        wx = ((ax_s - ax_t) / (1.0 - ax_t).clamp_min(1e-5)).clamp(0.0, 1.0)
                        x_euler = remove_com_fp32(
                            x_t + wx * (pred1["x"] - x_t), batch.node_batch_idx, batch.batch_size, batch.n_atoms
                        )
                        if solver == "heun":
                            pred2, sc2_c, sc2_u = _predict(
                                x_euler,
                                a_next,
                                c_next,
                                e_next,
                                s_i,
                                sc1_c if self.config.self_conditioning else None,
                                sc1_u if self.config.self_conditioning else None,
                            )
                            x_bar = 0.5 * (pred1["x"] + pred2["x"])
                            x_next = remove_com_fp32(
                                x_t + wx * (x_bar - x_t), batch.node_batch_idx, batch.batch_size, batch.n_atoms
                            )
                            sc_next, sc_u_next = sc2_c, sc2_u
                        else:
                            x_next = x_euler
                            sc_next, sc_u_next = sc1_c, sc1_u

                    x_t, a_t, c_t, e_t = x_next, a_next, c_next, e_next
                    sc_dict = sc_next if self.config.self_conditioning else None
                    sc_dict_u = sc_u_next if self.config.self_conditioning else None

                node_splits = batch.n_atoms.cpu().tolist()
                edge_splits = [na * (na - 1) // 2 for na in node_splits]
                xs = torch.split(x_t.cpu(), node_splits)
                as_ = torch.split(a_t.cpu(), node_splits)
                cs = torch.split(c_t.cpu(), node_splits)
                es = torch.split(e_t.cpu(), edge_splits)

                results: List[Dict[str, Any]] = []
                for pos_i, a_i, c_i, e_i in zip(xs, as_, cs, es):
                    item: Dict[str, Any] = {
                        "positions": pos_i.numpy(),
                        "atom_types": a_i.numpy(),
                        "charges": c_i.numpy(),
                        "upper_bond_types": e_i.numpy(),
                    }
                    if build_rdkit:
                        mol, diag = tensors_to_rdkit_mol(
                            pos_i,
                            a_i,
                            c_i,
                            e_i,
                            atom_vocab=self.config.atom_types,
                            charge_vocab=self.config.formal_charges,
                            sanitize=True,
                        )
                        item["rdkit_mol"] = mol
                        item["diag"] = diag
                    results.append(item)
                return results
        finally:
            self.train(was_training)


# First-class MolGPF public aliases (100% checkpoint-compatible with flowmol_foundation_v1)
MolGPFConfig = FlowMolConfig
MolGPFModel = FlowMolModel
