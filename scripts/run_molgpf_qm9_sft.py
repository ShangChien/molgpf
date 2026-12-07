"""Long-horizon Full-Parameter QM9 Conditional SFT & Official GVPRegressor Benchmark for MolGPF.

Implements the 3-Step Zero-Leakage QM9 SFT Roadmap on 2x NVIDIA A800-SXM4-80GB:
  1. `prepare`:
     - Builds `rqm9_train_v0_cache.pt` strictly from PropMolFlow's `train_rQM_v0.npy` minus
       `problematic_indices_v0.npy` (verified 0 index overlap with `gvp_rQM_v0.npy`), applying
       PropMolFlow's `rQM9` bond/charge cleanup while preserving exact 3D DFT coordinates.
     - Splits into `train` (~48.4k) + `dev` (1,500) + disjoint `holdout` (1,000, 0 overlap with
       both `train_rQM_v0` and `gvp_rQM_v0`), and verifies official `GVPRegressor` calibration
       before training starts.
  2. `train_sft`:
     - Two-Stage Full-Parameter Conditional SFT (DDP across GPUs, `find_unused_parameters=False`):
       * Attaches upgraded `MolGPFConditioner` with Node + Edge AdaLN-Zero (`use_edge_modulation=True`)
         and normalized `(y, N_atoms)` size-residualized context (`use_size_context=True`).
       * Reduces coordinate training distortion (`geometry_distortion_max=0.05`, `prob=0.15`) to
         preserve 0.02 A DFT equilibrium bond-length precision.
       * Stage 1 (`1 .. warmup_cond_steps`): freezes backbone, warms up `MolGPFConditioner`.
       * Stage 2 (`warmup_cond_steps+1 .. steps`): unfreezes 100% of `MolGPF` backbone (including
         all SE(3) GVP vector matrices `wh, wcp, wu` and `NodePositionUpdate`) with 2-group AdamW,
         cosine LR decay, and full-model FP32 EMA.
       * Supports both unified `1 x K=6` multi-property training and `--focus-prop <prop>` (`K=1`)
         continual specialist polish from a converged `1 x K=6` SFT checkpoint (`--resume-sft-ckpt`).
       * Evaluates EMA weights every `--eval-every` steps on `dev` prompts using the 6 official
         frozen PropMolFlow `GVPRegressor` checkpoints and saves `best_dev_ema.pt`.
  3. `eval_full`:
     - Tunes `(cfg_scale, xyz_cfg_scale)` strictly on `dev` (when `--tune-cfg` is enabled), then
       evaluates `N = 1,000` official PropMolFlow test prompts per property
       (`sampling_input/in_distribution_sampling/train_half_sampled_{values,no_atoms}_{prop}.npy`)
       plus 2-property simultaneous joint conditional generation (`--eval-joint`).
"""

from __future__ import annotations

import argparse
import csv
from datetime import timedelta
import glob
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
DEFAULT_PMF_ROOT = Path(os.environ.get("PROPMOLFLOW_ROOT", "external/PropMolFlow"))

for _cand in (SRC_ROOT, REPO_ROOT, DEFAULT_PMF_ROOT):
    _cstr = str(_cand)
    if _cand.exists() and _cstr not in sys.path:
        sys.path.insert(0, _cstr)

from molgpf.constants import ATOM_TO_IDX, CHARGE_TO_IDX, mol_to_sparse_record  # noqa: E402
from molgpf.data import FlowMolBatch, collate_flowmol_batch  # noqa: E402
from molgpf.gvp import EdgeUpdate, GVPConv, compute_edge_geometry_fp32  # noqa: E402
from molgpf.model import FlowMolConfig, FlowMolModel  # noqa: E402
from molgpf.priors import remove_com_fp32, sample_aligned_coord_prior_np  # noqa: E402

QM9_PROPS: Tuple[str, ...] = ("alpha", "gap", "homo", "lumo", "mu", "cv")
EV_PROPS = frozenset({"gap", "homo", "lumo"})
HA_TO_MEV: float = 27211.386245988
QM9_ALLOWED_ELEMENTS: Tuple[str, ...] = ("H", "C", "N", "O", "F")
QM9_ALLOWED_CHARGES: Tuple[int, ...] = (-2, -1, 0, 1, 2, 3)
QM9_ALLOWED_BONDS: Tuple[int, ...] = (0, 1, 2, 3, 4)

PUBLISHED_PMF_MAE: Dict[str, float] = {
    "alpha": 1.3115,
    "gap": 390.98,
    "homo": 253.99,
    "lumo": 314.52,
    "mu": 0.6202,
    "cv": 0.6259,
}
AUDIT_PMF_MAE: Dict[str, float] = {
    "alpha": 1.2688,
    "gap": 367.22,
    "homo": 256.43,
    "lumo": 322.82,
    "mu": 0.6189,
    "cv": 0.6004,
}


def _eval_unit_scale(prop: str) -> float:
    return HA_TO_MEV if prop in EV_PROPS else 1.0


def _install_pl_shim_if_needed() -> None:
    try:
        import pytorch_lightning  # noqa: F401
        return
    except ImportError:
        pass
    pl = types.ModuleType("pytorch_lightning")

    class _LightningModule(torch.nn.Module):
        def save_hyperparameters(self, *args: Any, **kwargs: Any) -> None:
            pass

    pl.LightningModule = _LightningModule
    sys.modules["pytorch_lightning"] = pl


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------


def init_dist() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dev = torch.device(f"cuda:{local_rank}")
            dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(minutes=90))
        else:
            dev = torch.device("cpu")
            dist.init_process_group(backend="gloo", init_method="env://", timeout=timedelta(minutes=90))
        return rank, world, local_rank, dev
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def cleanup_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier_safe() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


class TrainSplitQuantumGVP(nn.Module):
    """Differentiable SE(3)-invariant 6-property GVP surrogate trained ONLY on `train_rQM_v0` (0 oracle leakage)."""

    def __init__(
        self,
        n_scalars: int = 256,
        n_edge_feats: int = 128,
        n_vec_channels: int = 16,
        n_layers: int = 6,
        rbf_dim: int = 32,
        rbf_dmax: float = 14.0,
        out_dim: int = 6,
    ) -> None:
        super().__init__()
        self.n_scalars = int(n_scalars)
        self.n_edge_feats = int(n_edge_feats)
        self.n_vec_channels = int(n_vec_channels)
        self.n_layers = int(n_layers)
        self.rbf_dim = int(rbf_dim)
        self.rbf_dmax = float(rbf_dmax)
        self.out_dim = int(out_dim)

        self.node_in = nn.Sequential(
            nn.Linear(5 + 6, n_scalars),
            nn.SiLU(),
            nn.Linear(n_scalars, n_scalars),
            nn.LayerNorm(n_scalars),
        )
        self.edge_in = nn.Sequential(
            nn.Linear(5, n_edge_feats),
            nn.SiLU(),
            nn.Linear(n_edge_feats, n_edge_feats),
            nn.LayerNorm(n_edge_feats),
        )
        self.convs = nn.ModuleList(
            [
                GVPConv(
                    scalar_size=n_scalars,
                    vector_size=n_vec_channels,
                    n_cp_feats=4,
                    n_message_gvps=2,
                    n_update_gvps=2,
                    rbf_dim=rbf_dim,
                    edge_feat_size=n_edge_feats,
                    message_norm=20.0,
                )
                for _ in range(n_layers)
            ]
        )
        self.edge_upds = nn.ModuleList(
            [
                EdgeUpdate(n_scalars, n_edge_feats, update_edge_w_distance=True, rbf_dim=rbf_dim)
                for _ in range(n_layers)
            ]
        )
        read_in = n_scalars * 2 + n_vec_channels + 1
        self.readout = nn.Sequential(
            nn.Linear(read_in, n_scalars),
            nn.LayerNorm(n_scalars),
            nn.SiLU(),
            nn.Linear(n_scalars, n_scalars // 2),
            nn.SiLU(),
            nn.Linear(n_scalars // 2, out_dim),
        )

    def forward(
        self,
        batch: FlowMolBatch,
        x: torch.Tensor,
        p_a: torch.Tensor,
        p_c: torch.Tensor,
        p_e_up: torch.Tensor,
    ) -> torch.Tensor:
        dev = x.device
        bsz = batch.batch_size
        n_nodes = x.shape[0]
        n_edges = batch.src.shape[0]

        h = self.node_in(torch.cat([p_a.float(), p_c.float()], dim=-1))
        e_dir = torch.empty((n_edges, 5), dtype=torch.float32, device=dev)
        e_dir[batch.upper_edge_mask] = p_e_up.float()
        e_dir[~batch.upper_edge_mask] = p_e_up.float()
        e = self.edge_in(e_dir)
        v = torch.zeros((n_nodes, self.n_vec_channels, 3), dtype=torch.float32, device=dev)

        unit_diff, _, rbf = compute_edge_geometry_fp32(
            x.float(), batch.src, batch.dst, rbf_dmax=self.rbf_dmax, rbf_dim=self.rbf_dim
        )
        for conv, e_upd in zip(self.convs, self.edge_upds):
            h, v = conv(h, v, e, batch.src, batch.dst, unit_diff, rbf)
            e = e_upd(h, e, batch.src, batch.dst, rbf)

        with torch.autocast(device_type=dev.type, enabled=False):
            hf = h.float()
            vf = v.float()
            h_sum = torch.zeros((bsz, self.n_scalars), dtype=torch.float32, device=dev)
            h_sum.index_add_(0, batch.node_batch_idx, hf)
            na_f = batch.n_atoms.float().clamp_min(1.0).unsqueeze(-1)
            h_mean = h_sum / na_f

            v_sum = torch.zeros((bsz, self.n_vec_channels, 3), dtype=torch.float32, device=dev)
            v_sum.index_add_(0, batch.node_batch_idx, vf)
            v_norm = torch.sqrt((v_sum * v_sum).sum(dim=-1) + 1e-8)

            mol_feat = torch.cat([h_mean, h_sum / 18.0, v_norm, (na_f - 18.0) / 5.0], dim=-1)
            return self.readout(mol_feat)


class _LossWrapper(nn.Module):
    """Thin DDP-callable wrapper supporting optional Straight-Through Quantum-Consistency endpoint loss."""

    def __init__(
        self,
        model: FlowMolModel,
        qalign_model: Optional[TrainSplitQuantumGVP] = None,
        qalign_weight: float = 0.0,
        qalign_temp: float = 0.5,
        qalign_min_t: float = 0.15,
    ) -> None:
        super().__init__()
        self.model = model
        self.qalign_model = qalign_model
        self.qalign_weight = float(qalign_weight)
        self.qalign_temp = float(qalign_temp)
        self.qalign_min_t = float(qalign_min_t)
        self.register_buffer(
            "qm9_atom_idx",
            torch.tensor([ATOM_TO_IDX[s] for s in QM9_ALLOWED_ELEMENTS], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "qm9_chg_idx",
            torch.tensor([CHARGE_TO_IDX[q] for q in QM9_ALLOWED_CHARGES], dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        batch: FlowMolBatch,
        cond_values: torch.Tensor,
        cond_active_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        use_qc = self.qalign_model is not None and self.qalign_weight > 0.0
        loss_fm, metrics = self.model.compute_loss(
            batch,
            cond_values=cond_values,
            cond_active_mask=cond_active_mask,
            return_pred=use_qc,
        )
        if not use_qc:
            return loss_fm, metrics

        pred = metrics.pop("_pred")
        t_vec = metrics.pop("_t")
        assert self.qalign_model is not None
        with torch.autocast(device_type=pred["x"].device.type, enabled=False):
            a_q = pred["a"].float().index_select(-1, self.qm9_atom_idx)
            c_q = pred["c"].float().index_select(-1, self.qm9_chg_idx)
            e_q = pred["e"].float()[:, :5]

            tau = max(self.qalign_temp, 1e-3)
            pa_s = torch.softmax(a_q / tau, dim=-1)
            pc_s = torch.softmax(c_q / tau, dim=-1)
            pe_s = torch.softmax(e_q / tau, dim=-1)

            pa = torch.nn.functional.one_hot(a_q.argmax(dim=-1), num_classes=5).float() + (pa_s - pa_s.detach())
            pc = torch.nn.functional.one_hot(c_q.argmax(dim=-1), num_classes=6).float() + (pc_s - pc_s.detach())
            pe = torch.nn.functional.one_hot(e_q.argmax(dim=-1), num_classes=5).float() + (pe_s - pe_s.detach())

            y_hat = self.qalign_model(batch, pred["x"].float(), pa, pc, pe)
            err = torch.nn.functional.smooth_l1_loss(
                y_hat, cond_values.float(), reduction="none", beta=0.15
            )
            act_f = cond_active_mask.float()
            n_act = act_f.sum(dim=-1)
            per_mol_qc = (err * act_f).sum(dim=-1) / n_act.clamp_min(1.0)
            has_cond = (n_act > 0).float()
            w_t = (t_vec.float() >= self.qalign_min_t).float() * has_cond
            loss_qc = (per_mol_qc * w_t).sum() / has_cond.sum().clamp_min(1.0) + (y_hat.sum() * 0.0)
            total_loss = loss_fm + self.qalign_weight * loss_qc

        metrics["loss_fm"] = loss_fm.detach()
        metrics["loss_qc"] = loss_qc.detach()
        metrics["loss_total"] = total_loss.detach()
        return total_loss, metrics


# ---------------------------------------------------------------------------
# Official PropMolFlow GVPRegressor Evaluator
# ---------------------------------------------------------------------------


class DirectGVPPredictor:
    """Zero-Lightning wrapper around PropMolFlow's official frozen `GVPRegressor` checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path,
        atom_map: Sequence[str],
        norm_params: Dict[str, Any],
        property_name: str,
        device: torch.device | str,
    ) -> None:
        _install_pl_shim_if_needed()
        import dgl
        from propmolflow.data_processing.dataset import collate
        from propmolflow.data_processing.geom import MoleculeFeaturizer
        from propmolflow.models.ctmc_vector_field import PROPERTY_MAP
        from propmolflow.property_regressor.gvp_regressor import GVPRegressor

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model_cfg = dict(ckpt["hyper_parameters"]["model_config"])
        sd = {k[6:]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
        self.model = GVPRegressor(**model_cfg)
        self.model.load_state_dict(sd, strict=True)
        self.device = torch.device(device)
        self.model = self.model.to(self.device).eval()
        self.dgl = dgl
        self.collate = collate
        self.featurizer = MoleculeFeaturizer(list(atom_map))
        self.norm_params = norm_params
        self.property_idx = int(PROPERTY_MAP[property_name])

    def mol_to_graph(self, mol: Chem.Mol) -> Any:
        try:
            positions, atom_types, atom_charges, bond_types, bond_idxs, _, _, failed_idxs = (
                self.featurizer.featurize_molecules([mol])
            )
            if len(failed_idxs) > 0:
                return None
            pos = positions[0].to(torch.float32)
            pos = pos - pos.mean(dim=0, keepdim=True)
            at = atom_types[0].to(torch.float32)
            ac = atom_charges[0].long()
            if int(ac.min().item()) < -2 or int(ac.max().item()) > 3:
                return None
            bt = bond_types[0].to(torch.int64)
            bi = bond_idxs[0].long()

            n_atoms = int(pos.shape[0])
            adj = torch.zeros((n_atoms, n_atoms), dtype=torch.int64)
            if bi.numel() > 0:
                adj[bi[:, 0], bi[:, 1]] = bt

            ue = torch.triu_indices(n_atoms, n_atoms, offset=1)
            ul = adj[ue[0], ue[1]]
            if ul.numel() > 0 and (int(ul.min().item()) < 0 or int(ul.max().item()) >= 5):
                return None
            le = torch.stack((ue[1], ue[0]))
            edges = torch.cat((ue, le), dim=1)
            el = torch.nn.functional.one_hot(torch.cat((ul, ul)), num_classes=5).to(torch.float32)
            ac_oh = torch.nn.functional.one_hot(ac + 2, num_classes=6).to(torch.float32)

            g = self.dgl.graph((edges[0], edges[1]), num_nodes=n_atoms)
            g.ndata["x_1_true"] = pos
            g.ndata["a_1_true"] = at
            g.ndata["c_1_true"] = ac_oh
            g.edata["e_1_true"] = el
            return g
        except Exception:
            return None

    @torch.no_grad()
    def predict_graphs(self, graphs: Sequence[Any], batch_size: int = 128) -> Optional[torch.Tensor]:
        if not graphs:
            return None
        self.model.eval()
        preds: List[torch.Tensor] = []
        mean_v = self.norm_params["mean"][self.property_idx].to(self.device)
        std_v = self.norm_params["std"][self.property_idx].to(self.device)
        for start in range(0, len(graphs), batch_size):
            bg = self.collate(list(graphs[start : start + batch_size])).to(self.device)
            p = self.model(bg) * std_v + mean_v
            preds.append(p.view(-1).cpu())
        return torch.cat(preds, dim=0) if preds else None


class OfficialGVPSuite:
    """Loads all 6 official PropMolFlow `GVPRegressor` checkpoints."""

    def __init__(self, propmolflow_root: Path, device: torch.device | str = "cuda:0") -> None:
        import yaml

        self.root = Path(propmolflow_root)
        norm_path = self.root / "data" / "qm9" / "train_data_property_normalization.pt"
        cfg_path = self.root / "propmolflow" / "property_regressor" / "configs" / "test.yaml"
        norm_params = torch.load(norm_path, map_location="cpu", weights_only=False)
        atom_map = yaml.safe_load(cfg_path.read_text())["dataset"]["atom_map"]

        self.predictors: Dict[str, DirectGVPPredictor] = {}
        self.ckpt_names: Dict[str, str] = {}
        for prop in QM9_PROPS:
            ck_dir = self.root / "propmolflow" / "property_regressor" / "model_output" / prop / "checkpoints"
            cks = sorted(glob.glob(str(ck_dir / "*.ckpt")))
            if not cks:
                raise FileNotFoundError(f"Missing GVPRegressor checkpoint in {ck_dir}")
            ck_path = Path(cks[-1])
            self.predictors[prop] = DirectGVPPredictor(
                ck_path, atom_map=atom_map, norm_params=norm_params, property_name=prop, device=device
            )
            self.ckpt_names[prop] = ck_path.name

    def evaluate_mols(
        self,
        prop: str,
        mols: Sequence[Optional[Chem.Mol]],
        targets_raw: np.ndarray,
    ) -> Dict[str, Any]:
        pred_obj = self.predictors[prop]
        graphs: List[Any] = []
        valid_indices: List[int] = []
        for idx, m in enumerate(mols):
            if m is None:
                continue
            g = pred_obj.mol_to_graph(m)
            if g is not None:
                graphs.append(g)
                valid_indices.append(idx)

        scale = _eval_unit_scale(prop)
        if not graphs:
            return {
                "n_evaluable": 0,
                "mae": float("nan"),
                "rmse": float("nan"),
                "pearson_r": float("nan"),
                "slope": float("nan"),
            }
        preds_ha = pred_obj.predict_graphs(graphs)
        assert preds_ha is not None
        preds = preds_ha.numpy().astype(np.float64) * scale
        targs = np.asarray([targets_raw[i] for i in valid_indices], dtype=np.float64) * scale
        err = preds - targs
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err * err)))
        if len(preds) >= 4 and float(np.std(preds)) > 1e-8 and float(np.std(targs)) > 1e-8:
            corr = float(np.corrcoef(targs, preds)[0, 1])
            slope = float(np.polyfit(targs, preds, 1)[0])
        else:
            corr = float("nan")
            slope = float("nan")
        return {
            "n_evaluable": len(valid_indices),
            "mae": mae,
            "rmse": rmse,
            "pearson_r": corr,
            "slope": slope,
            "preds_eval": preds,
            "targets_eval": targs,
            "valid_indices": valid_indices,
        }


# ---------------------------------------------------------------------------
# Stage 1: Zero-Leakage rQM9 Data Preparation & Holdout Sanity Check
# ---------------------------------------------------------------------------


def _fix_rqm9_mol(m0: Optional[Chem.Mol]) -> Optional[Chem.Mol]:
    """Clean raw gdb9.sdf bond orders & formal charges while preserving exact 3D DFT coordinates."""
    if m0 is None:
        return None
    try:
        from propmolflow.sdf_data_fix.utils import (
            adjust_formal_charges_neutralize,
            fix_carbon_valency,
            fix_nitrogen_valency,
            zero_formal_charges,
        )
        has_pmf_utils = True
    except Exception:
        has_pmf_utils = False

    if has_pmf_utils:
        for mode in (0, 1, 2):
            try:
                m = Chem.Mol(m0)
                if mode == 0:
                    m = zero_formal_charges(m)
                    rdDetermineBonds.DetermineBonds(m)
                    m, _ = adjust_formal_charges_neutralize(m)
                elif mode == 1:
                    m = zero_formal_charges(m)
                    m, _ = adjust_formal_charges_neutralize(m)
                else:
                    m = zero_formal_charges(m)
                    m = fix_nitrogen_valency(m)
                    m = fix_carbon_valency(m)
                    m, _ = adjust_formal_charges_neutralize(m)
                Chem.SanitizeMol(m)
                return m
            except Exception:
                continue
    try:
        m = Chem.Mol(m0)
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None


def run_prepare(args: argparse.Namespace) -> None:
    out_path = Path(args.cache_path)
    if out_path.exists() and not args.overwrite_cache:
        print(f"[prepare] Cache already exists at {out_path}; skipping.", flush=True)
        return

    t0 = time.perf_counter()
    pmf_root = Path(args.propmolflow_root)
    raw_dir = pmf_root / "data" / "qm9_raw"
    sdf_path = Path(args.sdf_path)
    csv_path = raw_dir / "gdb9.sdf.csv"
    if not csv_path.exists():
        csv_path = sdf_path.parent / "gdb9.sdf.csv"

    train_idx = set(int(x) for x in np.load(raw_dir / "train_rQM_v0.npy").tolist())
    gvp_idx = set(int(x) for x in np.load(raw_dir / "gvp_rQM_v0.npy").tolist())
    prob_idx = set(int(x) for x in np.load(raw_dir / "problematic_indices_v0.npy").tolist())
    assert len(train_idx & gvp_idx) == 0, "FATAL: train_rQM_v0 and gvp_rQM_v0 overlap!"

    y_all: List[Optional[np.ndarray]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                vals = np.array([float(row[p]) for p in QM9_PROPS], dtype=np.float32)
                y_all.append(vals if np.all(np.isfinite(vals)) else None)
            except Exception:
                y_all.append(None)

    n_total = len(y_all)
    gen_allowed = sorted(i for i in (train_idx - prob_idx) if i < n_total and y_all[i] is not None)
    if args.max_mols > 0:
        gen_allowed = gen_allowed[: int(args.max_mols)]
    holdout_pool = sorted(
        i for i in (set(range(n_total)) - train_idx - gvp_idx - prob_idx) if y_all[i] is not None
    )
    rng = np.random.default_rng(args.seed)
    holdout_n = min(1000 if args.max_mols <= 0 else min(args.max_mols, 100), len(holdout_pool))
    holdout_sel = sorted(rng.choice(holdout_pool, size=holdout_n, replace=False).tolist()) if holdout_n > 0 else []
    assert len(set(gen_allowed) & gvp_idx) == 0
    assert len(set(holdout_sel) & gvp_idx) == 0
    assert len(set(gen_allowed) & set(holdout_sel)) == 0

    print(
        f"[prepare] Parsing {len(gen_allowed)} train_rQM_v0 mols + {len(holdout_sel)} disjoint holdout mols "
        f"(0 overlap with {len(gvp_idx)} gvp_rQM_v0 mols)...",
        flush=True,
    )
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    allowed_elem_set = set(QM9_ALLOWED_ELEMENTS)
    allowed_chg_set = set(QM9_ALLOWED_CHARGES)

    gen_records: List[Dict[str, Any]] = []
    gen_ys: List[np.ndarray] = []
    gen_gids: List[int] = []
    skipped = 0

    for gid in gen_allowed:
        mol = _fix_rqm9_mol(suppl[gid])
        if mol is None:
            skipped += 1
            continue
        if any(a.GetSymbol() not in allowed_elem_set for a in mol.GetAtoms()):
            skipped += 1
            continue
        if any(int(a.GetFormalCharge()) not in allowed_chg_set for a in mol.GetAtoms()):
            skipped += 1
            continue
        rec = mol_to_sparse_record(mol, max_atoms=29)
        if rec is None or (rec["bond_type"] >= 5).any():
            skipped += 1
            continue
        gen_records.append(rec)
        gen_ys.append(y_all[gid])  # type: ignore[arg-type]
        gen_gids.append(gid)

    perm = rng.permutation(len(gen_records))
    dev_n = min(int(args.dev_size), max(len(gen_records) // 10, 1))
    dev_idx = perm[:dev_n].tolist()
    trn_idx = perm[dev_n:].tolist()

    y_mat = np.stack(gen_ys, axis=0).astype(np.float32)
    n_atoms_arr = np.asarray([int(r["pos"].shape[0]) for r in gen_records], dtype=np.int64)

    y_trn = y_mat[trn_idx]
    y_mean = y_trn.mean(axis=0).astype(np.float32)
    y_std = np.clip(y_trn.std(axis=0), 1e-6, None).astype(np.float32)
    size_mean = float(n_atoms_arr[trn_idx].mean())
    size_std = float(max(n_atoms_arr[trn_idx].std(), 1.0))

    holdout_mols: List[Optional[Chem.Mol]] = []
    holdout_ys: List[np.ndarray] = []
    for gid in holdout_sel:
        m = _fix_rqm9_mol(suppl[gid])
        if m is not None:
            holdout_mols.append(m)
            holdout_ys.append(y_all[gid])  # type: ignore[arg-type]

    gvp_sanity: Dict[str, Any] = {}
    if not args.skip_gvp_sanity and len(holdout_mols) >= 10:
        holdout_y_mat = np.stack(holdout_ys, axis=0).astype(np.float32)
        dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        suite = OfficialGVPSuite(pmf_root, device=dev_str)
        shuf_perm = rng.permutation(len(holdout_mols))
        for p_i, prop in enumerate(QM9_PROPS):
            gt_res = suite.evaluate_mols(prop, holdout_mols, holdout_y_mat[:, p_i])
            rnd_res = suite.evaluate_mols(prop, holdout_mols, holdout_y_mat[shuf_perm, p_i])
            gvp_sanity[prop] = {
                "n_evaluable": gt_res["n_evaluable"],
                "gt_mae": round(gt_res["mae"], 4),
                "gt_pearson_r": round(gt_res["pearson_r"], 4),
                "random_mae": round(rnd_res["mae"], 4),
            }
            print(
                f"[prepare GVP sanity] {prop:>5}: GT_MAE={gt_res['mae']:.4f} (r={gt_res['pearson_r']:.4f}) "
                f"vs Random_MAE={rnd_res['mae']:.4f} (n={gt_res['n_evaluable']})",
                flush=True,
            )
        assert gvp_sanity["gap"]["gt_mae"] < 200.0, f"Unexpected GVP gap MAE: {gvp_sanity['gap']}"
        assert gvp_sanity["alpha"]["gt_mae"] < 1.5, f"Unexpected GVP alpha MAE: {gvp_sanity['alpha']}"

    audit = {
        "total_gdb9_rows": n_total,
        "train_rQM_v0_count": len(train_idx),
        "gvp_rQM_v0_count": len(gvp_idx),
        "problematic_v0_count": len(prob_idx),
        "overlap_train_gvp": len(set(gen_gids) & gvp_idx),
        "kept_generator_mols": len(gen_records),
        "skipped_generator_mols": skipped,
        "train_split_size": len(trn_idx),
        "dev_split_size": len(dev_idx),
        "holdout_sanity_size": len(holdout_mols),
        "props": list(QM9_PROPS),
        "y_mean_raw": y_mean.tolist(),
        "y_std_raw": y_std.tolist(),
        "size_mean": round(size_mean, 4),
        "size_std": round(size_std, 4),
        "gvp_holdout_sanity": gvp_sanity,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    payload = {
        "records": gen_records,
        "y_raw": y_mat,
        "gdb9_ids": np.asarray(gen_gids, dtype=np.int64),
        "n_atoms": n_atoms_arr,
        "splits": {
            "train": trn_idx,
            "dev": dev_idx,
        },
        "props": list(QM9_PROPS),
        "y_mean": y_mean,
        "y_std": y_std,
        "size_mean": size_mean,
        "size_std": size_std,
        "audit": audit,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    (out_path.parent / "prepare_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"[prepare] Saved {out_path} ({len(trn_idx)} train / {len(dev_idx)} dev) in {audit['elapsed_sec']}s", flush=True)


# ---------------------------------------------------------------------------
# Multi-worker Proper-Kabsch SFT Stream
# ---------------------------------------------------------------------------


class QM9SFTIterableDataset(IterableDataset):
    """Infinite Proper-Kabsch-aligned conditional batch stream for multi-worker DataLoader."""

    def __init__(
        self,
        records: Sequence[Dict[str, np.ndarray]],
        y_norm: np.ndarray,
        indices: Sequence[int],
        *,
        batch_size: int,
        prior_std: float = 1.15,
        size_scale_prior: bool = True,
        uncond_prob: float = 0.12,
        single_prop_prob: float = 0.68,
        pair_prop_prob: float = 0.12,
        focus_prop_idx: Optional[int] = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 20261124,
    ) -> None:
        super().__init__()
        self.records = [records[i] for i in indices]
        self.y_norm = np.asarray(y_norm[indices], dtype=np.float32)
        self.batch_size = int(batch_size)
        self.prior_std = float(prior_std)
        self.size_scale_prior = bool(size_scale_prior)
        self.uncond_prob = float(uncond_prob)
        self.single_prop_prob = float(single_prop_prob)
        self.pair_prop_prob = float(pair_prop_prob)
        self.focus_prop_idx = focus_prop_idx
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)

    def __iter__(self):
        winfo = get_worker_info()
        wid = winfo.id if winfo is not None else 0
        rng = np.random.default_rng(self.seed + self.rank * 100_003 + wid * 7_919)
        n = len(self.records)
        k_props = int(self.y_norm.shape[1])

        while True:
            sel = rng.integers(0, n, size=self.batch_size)
            items: List[Dict[str, torch.Tensor]] = []
            for idx in sel.tolist():
                rec = self.records[idx]
                pos = rec["pos"].astype(np.float32, copy=False)
                x0 = sample_aligned_coord_prior_np(
                    pos,
                    rng=rng,
                    prior_std=self.prior_std,
                    size_scale_prior=self.size_scale_prior,
                )
                na = int(pos.shape[0])
                e_up = np.zeros(na * (na - 1) // 2, dtype=np.int64)
                if rec["bond_type"].size > 0:
                    bu = rec["bond_u"].astype(np.int64)
                    bv = rec["bond_v"].astype(np.int64)
                    flat = bu * na - (bu * (bu + 1)) // 2 + (bv - bu - 1)
                    e_up[flat] = rec["bond_type"].astype(np.int64)
                items.append(
                    {
                        "n_atoms": na,
                        "x_0": x0,
                        "x_1": pos.copy(),
                        "a_1": rec["atom_type"].astype(np.int64),
                        "c_1": rec["charge"].astype(np.int64),
                        "e_1_upper": e_up,
                    }
                )

            batch = collate_flowmol_batch(items)
            vals = torch.from_numpy(self.y_norm[sel].copy())
            mask = torch.zeros((self.batch_size, k_props), dtype=torch.bool)
            for row_i in range(self.batch_size):
                u = float(rng.random())
                if u < self.uncond_prob:
                    pass
                elif self.focus_prop_idx is not None:
                    mask[row_i, int(self.focus_prop_idx)] = True
                elif u < self.uncond_prob + self.single_prop_prob:
                    mask[row_i, int(rng.integers(0, k_props))] = True
                elif u < self.uncond_prob + self.single_prop_prob + self.pair_prop_prob:
                    cols = rng.choice(k_props, size=2, replace=False)
                    mask[row_i, cols] = True
                else:
                    n_act = int(rng.integers(3, k_props + 1))
                    cols = rng.choice(k_props, size=n_act, replace=False)
                    mask[row_i, cols] = True
            yield batch, vals, mask


# ---------------------------------------------------------------------------
# Sampling & GVPRegressor Evaluation Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_single_property_prompts(
    model: FlowMolModel,
    gvp_suite: OfficialGVPSuite,
    *,
    prop: str,
    targets_raw: np.ndarray,
    natoms_arr: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    device: torch.device,
    solver: str = "heun",
    n_steps: int = 35,
    grid_type: str = "quadratic_end",
    stochasticity: float = 8.0,
    cat_temperature: float = 0.05,
    cfg_scale: float = 1.75,
    xyz_cfg_scale: float = 1.30,
    batch_size: int = 250,
    seed: int = 20261124,
    unconditional_override: bool = False,
) -> Dict[str, Any]:
    p_idx = QM9_PROPS.index(prop)
    n_total = len(targets_raw)
    k_props = len(QM9_PROPS)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    all_mols: List[Optional[Chem.Mol]] = []
    conn_neutral_mols: List[Optional[Chem.Mol]] = []
    n_valid = 0
    n_conn = 0
    n_conn_neutral = 0
    unique_smiles: set[str] = set()

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        b_len = end - start
        sizes = [int(x) for x in natoms_arr[start:end].tolist()]
        cond_vals = torch.zeros((b_len, k_props), dtype=torch.float32, device=device)
        z = (targets_raw[start:end].astype(np.float32) - float(y_mean[p_idx])) / float(y_std[p_idx])
        cond_vals[:, p_idx] = torch.from_numpy(z).to(device)
        cond_mask = torch.zeros((b_len, k_props), dtype=torch.bool, device=device)
        if not unconditional_override:
            cond_mask[:, p_idx] = True

        samples = model.sample(
            sizes,
            device=device,
            n_steps=n_steps,
            solver=solver,
            grid_type=grid_type,
            stochasticity=stochasticity,
            cat_temperature=cat_temperature,
            allowed_elements=QM9_ALLOWED_ELEMENTS,
            allowed_charges=QM9_ALLOWED_CHARGES,
            allowed_bond_types=QM9_ALLOWED_BONDS,
            cond_values=cond_vals,
            cond_active_mask=cond_mask,
            cfg_scale=1.0 if unconditional_override else cfg_scale,
            xyz_cfg_scale=1.0 if unconditional_override else xyz_cfg_scale,
            decouple_sc_cfg=True,
            use_bf16=True,
            seed=seed + p_idx * 10_000 + start,
            build_rdkit=True,
        )
        for item in samples:
            mol = item["rdkit_mol"]
            diag = item["diag"]
            if mol is not None and diag.get("valid", False):
                n_valid += 1
                all_mols.append(mol)
                try:
                    unique_smiles.add(Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False))
                except Exception:
                    pass
                is_conn = bool(diag.get("connected", False))
                if is_conn:
                    n_conn += 1
                net_q = int(Chem.GetFormalCharge(mol))
                if is_conn and net_q == 0:
                    n_conn_neutral += 1
                    conn_neutral_mols.append(mol)
                else:
                    conn_neutral_mols.append(None)
            else:
                all_mols.append(None)
                conn_neutral_mols.append(None)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0

    gvp_all = gvp_suite.evaluate_mols(prop, all_mols, targets_raw)
    gvp_cn = gvp_suite.evaluate_mols(prop, conn_neutral_mols, targets_raw)

    return {
        "prop": prop,
        "n_prompts": n_total,
        "solver": solver,
        "n_steps": n_steps,
        "cfg_scale": 0.0 if unconditional_override else cfg_scale,
        "xyz_cfg_scale": 0.0 if unconditional_override else xyz_cfg_scale,
        "valid_pct": round(100.0 * n_valid / max(n_total, 1), 2),
        "connected_pct": round(100.0 * n_conn / max(n_total, 1), 2),
        "connected_neutral_pct": round(100.0 * n_conn_neutral / max(n_total, 1), 2),
        "uniqueness_pct": round(100.0 * len(unique_smiles) / max(n_valid, 1), 2),
        "mae": round(gvp_all["mae"], 4),
        "rmse": round(gvp_all["rmse"], 4),
        "pearson_r": round(gvp_all["pearson_r"], 4),
        "slope": round(gvp_all["slope"], 4),
        "n_evaluable": gvp_all["n_evaluable"],
        "conn_neutral_mae": round(gvp_cn["mae"], 4),
        "conn_neutral_pearson_r": round(gvp_cn["pearson_r"], 4),
        "mol_per_sec": round(float(n_total) / max(wall_s, 1e-6), 2),
        "wall_sec": round(wall_s, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }


@torch.no_grad()
def evaluate_joint_two_property_prompts(
    model: FlowMolModel,
    gvp_suite: OfficialGVPSuite,
    *,
    prop_a: str,
    prop_b: str,
    targets_a_raw: np.ndarray,
    targets_b_raw: np.ndarray,
    natoms_arr: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    device: torch.device,
    solver: str = "heun",
    n_steps: int = 50,
    grid_type: str = "quadratic_end",
    stochasticity: float = 8.0,
    cfg_scale: float = 1.80,
    xyz_cfg_scale: float = 1.35,
    batch_size: int = 250,
    seed: int = 20261199,
) -> Dict[str, Any]:
    """Evaluate simultaneous 2-property generation (`mask[:, [ia, ib]] = True`) vs unconditional & single-prop."""
    ia = QM9_PROPS.index(prop_a)
    ib = QM9_PROPS.index(prop_b)
    n_total = len(targets_a_raw)
    k_props = len(QM9_PROPS)

    arms = {
        "joint_ab": (True, True),
        f"single_{prop_a}": (True, False),
        f"single_{prop_b}": (False, True),
        "uncond": (False, False),
    }
    out: Dict[str, Any] = {
        "pair": [prop_a, prop_b],
        "n_prompts": n_total,
        "solver": solver,
        "n_steps": n_steps,
        "cfg_scale": cfg_scale,
        "xyz_cfg_scale": xyz_cfg_scale,
        "arms": {},
    }
    for arm_i, (arm_name, (on_a, on_b)) in enumerate(arms.items()):
        mols: List[Optional[Chem.Mol]] = []
        n_valid = 0
        n_conn = 0
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            b_len = end - start
            sizes = [int(x) for x in natoms_arr[start:end].tolist()]
            cvals = torch.zeros((b_len, k_props), dtype=torch.float32, device=device)
            cvals[:, ia] = torch.from_numpy(
                ((targets_a_raw[start:end] - float(y_mean[ia])) / float(y_std[ia])).astype(np.float32)
            ).to(device)
            cvals[:, ib] = torch.from_numpy(
                ((targets_b_raw[start:end] - float(y_mean[ib])) / float(y_std[ib])).astype(np.float32)
            ).to(device)
            cmask = torch.zeros((b_len, k_props), dtype=torch.bool, device=device)
            if on_a:
                cmask[:, ia] = True
            if on_b:
                cmask[:, ib] = True

            samples = model.sample(
                sizes,
                device=device,
                n_steps=n_steps,
                solver=solver,
                grid_type=grid_type,
                stochasticity=stochasticity,
                cat_temperature=0.05,
                allowed_elements=QM9_ALLOWED_ELEMENTS,
                allowed_charges=QM9_ALLOWED_CHARGES,
                allowed_bond_types=QM9_ALLOWED_BONDS,
                cond_values=cvals,
                cond_active_mask=cmask,
                cfg_scale=cfg_scale if (on_a or on_b) else 1.0,
                xyz_cfg_scale=xyz_cfg_scale if (on_a or on_b) else 1.0,
                decouple_sc_cfg=True,
                use_bf16=True,
                seed=seed + arm_i * 1000 + start,
                build_rdkit=True,
            )
            for item in samples:
                m = item["rdkit_mol"]
                d = item["diag"]
                if m is not None and d.get("valid", False):
                    n_valid += 1
                    if d.get("connected", False):
                        n_conn += 1
                    mols.append(m)
                else:
                    mols.append(None)

        ra = gvp_suite.evaluate_mols(prop_a, mols, targets_a_raw)
        rb = gvp_suite.evaluate_mols(prop_b, mols, targets_b_raw)
        std_a_eval = float(y_std[ia]) * _eval_unit_scale(prop_a)
        std_b_eval = float(y_std[ib]) * _eval_unit_scale(prop_b)
        joint_z_mae = 0.5 * (ra["mae"] / max(std_a_eval, 1e-8) + rb["mae"] / max(std_b_eval, 1e-8))
        out["arms"][arm_name] = {
            "valid_pct": round(100.0 * n_valid / max(n_total, 1), 2),
            "connected_pct": round(100.0 * n_conn / max(n_total, 1), 2),
            f"{prop_a}_mae": round(ra["mae"], 4),
            f"{prop_a}_pearson_r": round(ra["pearson_r"], 4),
            f"{prop_b}_mae": round(rb["mae"], 4),
            f"{prop_b}_pearson_r": round(rb["pearson_r"], 4),
            "joint_normalized_z_mae": round(joint_z_mae, 4),
        }
    return out


# ---------------------------------------------------------------------------
# Checkpoint Building / Loading Helpers
# ---------------------------------------------------------------------------


def build_or_load_sft_model(
    args: argparse.Namespace,
    *,
    size_mean: float,
    size_std: float,
) -> Tuple[FlowMolModel, Dict[str, Any]]:
    cond_kwargs = {
        "num_props": len(QM9_PROPS),
        "use_edge_modulation": True,
        "use_vec_modulation": bool(args.use_vec_modulation),
        "use_size_context": True,
        "use_time_context": bool(args.use_time_context),
        "size_mean": float(size_mean),
        "size_std": float(size_std),
    }
    if args.resume_sft_ckpt:
        ck = torch.load(Path(args.resume_sft_ckpt), map_location="cpu", weights_only=False)
        cfg = FlowMolConfig.from_dict(ck["config"])
        cfg.geometry_distortion_max = float(args.geom_distort_max)
        cfg.geometry_distortion_prob = float(args.geom_distort_prob)
        if args.timestep_sampling:
            cfg.timestep_sampling = str(args.timestep_sampling)
        model = FlowMolModel(cfg)
        saved_cond_kw = dict(ck.get("conditioner_kwargs") or cond_kwargs)
        model.attach_conditioner(**saved_cond_kw)
        use_ema_init = bool(args.init_from_ema)
        state = (ck.get("ema_state_dict") or ck["model_state_dict"]) if use_ema_init else ck["model_state_dict"]
        model.load_state_dict(state, strict=True)
        return model, {"cond_kwargs": saved_cond_kw, "loaded_ckpt": ck}

    if not args.pretrained_ckpt:
        if args.preset_scratch:
            cfg = FlowMolConfig.preset(
                args.preset_scratch,
                geometry_distortion_max=float(args.geom_distort_max),
                geometry_distortion_prob=float(args.geom_distort_prob),
            )
            if args.timestep_sampling:
                cfg.timestep_sampling = str(args.timestep_sampling)
            model = FlowMolModel(cfg)
            model.attach_conditioner(**cond_kwargs)
            return model, {"cond_kwargs": cond_kwargs, "pretrained_meta": {}}
        raise ValueError("Either --pretrained-ckpt, --resume-sft-ckpt, or --preset-scratch must be provided!")

    model, meta = FlowMolModel.from_pretrained(Path(args.pretrained_ckpt), device="cpu", use_ema=True, strict=True)
    model.config.geometry_distortion_max = float(args.geom_distort_max)
    model.config.geometry_distortion_prob = float(args.geom_distort_prob)
    if args.timestep_sampling:
        model.config.timestep_sampling = str(args.timestep_sampling)
    model.attach_conditioner(**cond_kwargs)
    return model, {"cond_kwargs": cond_kwargs, "pretrained_meta": meta}


def load_trained_sft_checkpoint(ckpt_path: Path, device: torch.device, use_ema: bool = True) -> Tuple[FlowMolModel, Dict[str, Any]]:
    ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = FlowMolConfig.from_dict(ck["config"])
    model = FlowMolModel(cfg)
    model.attach_conditioner(**dict(ck["conditioner_kwargs"]))
    state = (ck.get("ema_state_dict") or ck["model_state_dict"]) if use_ema else ck["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    return model, ck


def set_trainable_stage(model: FlowMolModel, stage: str) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Configure parameter `requires_grad` for `stage1_cond_only` vs `stage2_full_sft`."""
    assert model.conditioner is not None
    unused_cond = {"conditioner.root_proj.weight", "conditioner.root_gate"}
    backbone_params: List[nn.Parameter] = []
    cond_params: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if name in unused_cond:
            p.requires_grad_(False)
            continue
        if name.startswith("conditioner."):
            p.requires_grad_(True)
            cond_params.append(p)
        else:
            if stage == "stage1_cond_only":
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                backbone_params.append(p)
    return backbone_params, cond_params


def save_sft_checkpoint(
    path: Path,
    *,
    raw_model: FlowMolModel,
    ema_state: Dict[str, torch.Tensor],
    cond_kwargs: Dict[str, Any],
    step: int,
    samples_seen: int,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": "molgpf_qm9_sft_v1",
        "step": int(step),
        "samples_seen": int(samples_seen),
        "config": raw_model.config.to_dict(),
        "conditioner_kwargs": cond_kwargs,
        "props": list(QM9_PROPS),
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "ema_state_dict": {k: v.detach().cpu() for k, v in ema_state.items()},
    }
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Stage 2: Two-Stage Full-Parameter Conditional SFT Loop
# ---------------------------------------------------------------------------


def run_train_sft(args: argparse.Namespace) -> None:
    rank, world, local_rank, device = init_dist()
    try:
        torch.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        random.seed(args.seed + rank)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        cache = torch.load(Path(args.cache_path), map_location="cpu", weights_only=False)
        records = cache["records"]
        y_raw = np.asarray(cache["y_raw"], dtype=np.float32)
        y_mean = np.asarray(cache["y_mean"], dtype=np.float32)
        y_std = np.asarray(cache["y_std"], dtype=np.float32)
        y_norm = (y_raw - y_mean[None, :]) / y_std[None, :]
        size_mean = float(cache["size_mean"])
        size_std = float(cache["size_std"])
        trn_idx = list(cache["splits"]["train"])
        dev_idx = list(cache["splits"]["dev"])

        focus_idx: Optional[int] = None
        if args.focus_prop:
            if args.focus_prop not in QM9_PROPS:
                raise ValueError(f"Unknown --focus-prop '{args.focus_prop}'. Choices: {QM9_PROPS}")
            focus_idx = QM9_PROPS.index(args.focus_prop)

        raw_model, build_info = build_or_load_sft_model(
            args, size_mean=size_mean, size_std=size_std
        )
        cond_kwargs = build_info["cond_kwargs"]
        raw_model = raw_model.to(device)

        warmup_cond_steps = 0 if args.resume_sft_ckpt else int(args.warmup_cond_steps)
        total_steps = int(args.steps)
        start_step = 1

        ema_state: Dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in raw_model.state_dict().items()
        }

        qalign_model: Optional[TrainSplitQuantumGVP] = None
        if args.qalign_ckpt and args.qalign_weight > 0.0:
            qck = torch.load(Path(args.qalign_ckpt), map_location="cpu", weights_only=False)
            qalign_model = TrainSplitQuantumGVP(**dict(qck["model_kwargs"]))
            qalign_model.load_state_dict(qck["ema_state_dict"], strict=True)
            qalign_model = qalign_model.to(device).eval()
            qalign_model.requires_grad_(False)
            if rank == 0:
                print(
                    f"[train_sft] Loaded frozen zero-leakage TrainSplitQuantumGVP from {args.qalign_ckpt} "
                    f"(weight={args.qalign_weight})",
                    flush=True,
                )

        def _make_stage_runner(stage_name: str):
            bb_p, cd_p = set_trainable_stage(raw_model, stage_name)
            wrapped = _LossWrapper(
                raw_model,
                qalign_model=qalign_model,
                qalign_weight=args.qalign_weight if stage_name == "stage2_full_sft" else 0.0,
                qalign_temp=args.qalign_temp,
                qalign_min_t=args.qalign_min_t,
            ).to(device)
            if world > 1:
                for p in raw_model.parameters():
                    dist.broadcast(p.data, src=0)
                for b in raw_model.buffers():
                    if b.is_floating_point():
                        dist.broadcast(b.data, src=0)
                ddp_m: nn.Module = DDP(
                    wrapped,
                    device_ids=[local_rank] if device.type == "cuda" else None,
                    find_unused_parameters=False,
                )
            else:
                ddp_m = wrapped

            if stage_name == "stage1_cond_only":
                opt = torch.optim.AdamW(cd_p, lr=args.lr_cond_warmup, betas=(0.9, 0.98), weight_decay=1e-2)
            else:
                groups = [
                    {"params": bb_p, "lr": args.lr_backbone, "weight_decay": args.weight_decay, "name": "backbone"},
                    {"params": cd_p, "lr": args.lr_cond, "weight_decay": 1e-2, "name": "conditioner"},
                ]
                opt = torch.optim.AdamW(groups, betas=(0.9, 0.98))
            return ddp_m, opt

        cur_stage = "stage1_cond_only" if start_step <= warmup_cond_steps else "stage2_full_sft"
        runner, optimizer = _make_stage_runner(cur_stage)
        counts = raw_model.count_parameters()
        if rank == 0:
            print(
                f"[train_sft] Run={args.run_name} | world={world} | device={device} | "
                f"total_params={counts['total']:,} | initial_stage={cur_stage} (trainable={counts['trainable']:,}) | "
                f"steps={total_steps} (cond_warmup={warmup_cond_steps}) | batch_per_gpu={args.batch_per_gpu} "
                f"(global_batch={args.batch_per_gpu * world}) | focus_prop={args.focus_prop or 'ALL_6'}",
                flush=True,
            )

        ds = QM9SFTIterableDataset(
            records,
            y_norm,
            trn_idx,
            batch_size=args.batch_per_gpu,
            prior_std=raw_model.config.prior_std,
            size_scale_prior=raw_model.config.size_scale_prior,
            uncond_prob=args.uncond_prob,
            single_prop_prob=args.single_prop_prob,
            pair_prop_prob=args.pair_prop_prob,
            focus_prop_idx=focus_idx,
            rank=rank,
            world_size=world,
            seed=args.seed,
        )
        loader = DataLoader(
            ds,
            batch_size=None,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            prefetch_factor=4 if args.num_workers > 0 else None,
            persistent_workers=(args.num_workers > 0),
        )
        batch_iter = iter(loader)

        gvp_suite: Optional[OfficialGVPSuite] = None
        if rank == 0 and not args.skip_inline_gvp:
            gvp_suite = OfficialGVPSuite(Path(args.propmolflow_root), device=device)

        dev_n_eval = min(int(args.inline_eval_n), len(dev_idx))
        dev_eval_sub = dev_idx[:dev_n_eval]
        dev_y_sub = y_raw[dev_eval_sub]
        dev_nat_sub = np.asarray([int(records[i]["pos"].shape[0]) for i in dev_eval_sub], dtype=np.int64)

        out_dir = Path(args.output_dir)
        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "train_log.jsonl"
        eval_history: List[Dict[str, Any]] = []
        best_score = float("inf")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        amp_on = bool(device.type == "cuda" and not args.no_bf16)
        t_run_start = time.perf_counter()
        t_win_start = t_run_start
        loss_acc = 0.0
        lx_acc = 0.0
        la_acc = 0.0
        le_acc = 0.0
        lqc_acc = 0.0
        gnorm_acc = 0.0
        acc_cnt = 0

        for step in range(start_step, total_steps + 1):
            if step == warmup_cond_steps + 1 and cur_stage != "stage2_full_sft":
                del runner, optimizer
                barrier_safe()
                cur_stage = "stage2_full_sft"
                runner, optimizer = _make_stage_runner(cur_stage)
                c2 = raw_model.count_parameters()
                if rank == 0:
                    print(
                        f"[train_sft] >>> Step {step}: Transitioned to Stage 2 Full-Parameter SFT! "
                        f"Trainable={c2['trainable']:,}/{c2['total']:,} (100% SE(3) GVP + Conditioner unfrozen)",
                        flush=True,
                    )

            # Update LR schedule
            if cur_stage == "stage1_cond_only":
                lr_mult = min(1.0, float(step) / max(float(min(300, warmup_cond_steps)), 1.0))
                optimizer.param_groups[0]["lr"] = args.lr_cond_warmup * lr_mult
            else:
                s2_step = step - warmup_cond_steps
                s2_total = max(total_steps - warmup_cond_steps, 1)
                s2_warm = min(500, max(s2_total // 20, 1))
                if s2_step <= s2_warm:
                    mult = float(s2_step) / float(s2_warm)
                else:
                    prog = float(s2_step - s2_warm) / max(float(s2_total - s2_warm), 1.0)
                    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
                    mult = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cosine
                for pg in optimizer.param_groups:
                    base_lr = args.lr_backbone if pg.get("name") == "backbone" else args.lr_cond
                    pg["lr"] = base_lr * mult

            batch_cpu, vals_cpu, mask_cpu = next(batch_iter)
            batch = batch_cpu.to(device, non_blocking=True)
            vals = vals_cpu.to(device, non_blocking=True)
            mask = mask_cpu.to(device, non_blocking=True)

            runner.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
                loss, metrics = runner(batch, vals, mask)

            if not torch.isfinite(loss):
                raise RuntimeError(f"[rank {rank}] Non-finite loss at step {step}: {loss.item()}")

            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
            optimizer.step()

            # EMA update
            with torch.no_grad():
                if cur_stage == "stage1_cond_only":
                    ema_decay = min(0.995, (1.0 + float(step)) / (10.0 + float(step)))
                else:
                    s2_st = float(step - warmup_cond_steps)
                    ema_decay = min(float(args.ema_decay), (50.0 + s2_st) / (250.0 + s2_st))
                one_minus = 1.0 - ema_decay
                for k, v in raw_model.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(ema_decay).add_(v.detach().float(), alpha=one_minus)
                    else:
                        ema_state[k].copy_(v.detach())

            loss_acc += float(metrics["loss_total"].item())
            lx_acc += float(metrics["loss_x"].item())
            la_acc += float(metrics["loss_a"].item())
            le_acc += float(metrics["loss_e"].item())
            if "loss_qc" in metrics:
                lqc_acc += float(metrics["loss_qc"].item())
            gnorm_acc += gnorm
            acc_cnt += 1

            if rank == 0 and (step % args.log_every == 0 or step == 1 or step == total_steps):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                dt_win = max(now - t_win_start, 1e-6)
                steps_per_s = float(acc_cnt) / dt_win
                mol_per_s = steps_per_s * float(args.batch_per_gpu * world)
                rem_h = float(total_steps - step) / max(steps_per_s, 1e-6) / 3600.0
                vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
                cur_lr = float(optimizer.param_groups[0]["lr"])
                rec_log = {
                    "step": step,
                    "stage": cur_stage,
                    "loss_total": round(loss_acc / acc_cnt, 4),
                    "loss_x": round(lx_acc / acc_cnt, 4),
                    "loss_a": round(la_acc / acc_cnt, 4),
                    "loss_e": round(le_acc / acc_cnt, 4),
                    "loss_qc": round(lqc_acc / acc_cnt, 4),
                    "grad_norm": round(gnorm_acc / acc_cnt, 3),
                    "lr0": round(cur_lr, 7),
                    "steps_per_sec": round(steps_per_s, 2),
                    "global_mol_per_sec": round(mol_per_s, 1),
                    "peak_vram_gb": round(vram_gb, 2),
                    "eta_hours": round(rem_h, 2),
                    "elapsed_min": round((now - t_run_start) / 60.0, 2),
                }
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec_log) + "\n")
                print(
                    f"[step {step:6d}/{total_steps}] {cur_stage[:6]} | "
                    f"loss={rec_log['loss_total']:.4f} (x={rec_log['loss_x']:.4f} a={rec_log['loss_a']:.4f} "
                    f"e={rec_log['loss_e']:.4f} qc={rec_log['loss_qc']:.4f}) | "
                    f"gn={rec_log['grad_norm']:.2f} lr={cur_lr:.2e} | {steps_per_s:.2f} st/s ({mol_per_s:.0f} mol/s) | "
                    f"VRAM={vram_gb:.1f}GB | ETA={rem_h:.2f}h",
                    flush=True,
                )
                loss_acc = lx_acc = la_acc = le_acc = lqc_acc = gnorm_acc = 0.0
                acc_cnt = 0
                t_win_start = time.perf_counter()

            # Periodic checkpoint + fast inline GVP evaluation on Rank 0
            if (args.eval_every > 0 and step % args.eval_every == 0) or step == total_steps:
                barrier_safe()
                if rank == 0:
                    samples_seen = step * args.batch_per_gpu * world
                    ckpt_step_path = out_dir / f"ckpt_step_{step:06d}_ema.pt"
                    save_sft_checkpoint(
                        ckpt_step_path,
                        raw_model=raw_model,
                        ema_state=ema_state,
                        cond_kwargs=cond_kwargs,
                        step=step,
                        samples_seen=samples_seen,
                        y_mean=y_mean,
                        y_std=y_std,
                        extra={"run_name": args.run_name, "focus_prop": args.focus_prop},
                    )
                    save_sft_checkpoint(
                        out_dir / "latest_ema.pt",
                        raw_model=raw_model,
                        ema_state=ema_state,
                        cond_kwargs=cond_kwargs,
                        step=step,
                        samples_seen=samples_seen,
                        y_mean=y_mean,
                        y_std=y_std,
                        extra={"run_name": args.run_name, "focus_prop": args.focus_prop},
                    )

                    if gvp_suite is not None and dev_n_eval > 0:
                        # Swap EMA weights in temporarily for evaluation
                        live_backup = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
                        raw_model.load_state_dict(
                            {k: v.to(device=live_backup[k].device, dtype=live_backup[k].dtype) for k, v in ema_state.items()},
                            strict=True,
                        )
                        raw_model.eval()
                        eval_props = [args.focus_prop] if args.focus_prop else list(QM9_PROPS)
                        prop_res: Dict[str, Any] = {}
                        norm_ratios: List[float] = []
                        for pr in eval_props:
                            p_i = QM9_PROPS.index(pr)
                            r_pr = evaluate_single_property_prompts(
                                raw_model,
                                gvp_suite,
                                prop=pr,
                                targets_raw=dev_y_sub[:, p_i],
                                natoms_arr=dev_nat_sub,
                                y_mean=y_mean,
                                y_std=y_std,
                                device=device,
                                solver=args.inline_solver,
                                n_steps=args.inline_eval_steps,
                                grid_type=args.inline_grid_type,
                                stochasticity=args.inline_stochasticity,
                                cfg_scale=args.inline_cfg_scale,
                                xyz_cfg_scale=args.inline_xyz_cfg_scale,
                                batch_size=min(250, dev_n_eval),
                                seed=args.seed + 500,
                            )
                            prop_res[pr] = r_pr
                            norm_ratios.append(r_pr["mae"] / PUBLISHED_PMF_MAE[pr])

                        raw_model.load_state_dict(live_backup, strict=True)
                        del live_backup

                        mean_pmf_ratio = float(np.mean(norm_ratios))
                        snap = {
                            "step": step,
                            "samples_seen": samples_seen,
                            "elapsed_hours": round((time.perf_counter() - t_run_start) / 3600.0, 3),
                            "mean_ratio_vs_pmf": round(mean_pmf_ratio, 4),
                            "per_prop": prop_res,
                        }
                        eval_history.append(snap)
                        (out_dir / "dev_eval_history.json").write_text(json.dumps(eval_history, indent=2) + "\n")
                        summary_parts = [
                            f"{pr}={prop_res[pr]['mae']:.3f}({prop_res[pr]['valid_pct']:.0f}%)" for pr in eval_props
                        ]
                        print(
                            f"[DEV GVP @ step {step:6d}] ratio_vs_PMF={mean_pmf_ratio:.3f} | "
                            + " | ".join(summary_parts),
                            flush=True,
                        )
                        if np.isfinite(mean_pmf_ratio) and mean_pmf_ratio < best_score:
                            best_score = mean_pmf_ratio
                            save_sft_checkpoint(
                                out_dir / "best_dev_ema.pt",
                                raw_model=raw_model,
                                ema_state=ema_state,
                                cond_kwargs=cond_kwargs,
                                step=step,
                                samples_seen=samples_seen,
                                y_mean=y_mean,
                                y_std=y_std,
                                extra={
                                    "run_name": args.run_name,
                                    "focus_prop": args.focus_prop,
                                    "best_dev_ratio_vs_pmf": round(mean_pmf_ratio, 4),
                                },
                            )
                    t_win_start = time.perf_counter()
                barrier_safe()

        if rank == 0:
            total_wall_h = (time.perf_counter() - t_run_start) / 3600.0
            gpu_h = total_wall_h * float(world)
            vram_peak = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
            train_meta = {
                "run_name": args.run_name,
                "world_size": world,
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "total_steps": total_steps,
                "warmup_cond_steps": warmup_cond_steps,
                "batch_per_gpu": args.batch_per_gpu,
                "global_batch_size": args.batch_per_gpu * world,
                "samples_seen": total_steps * args.batch_per_gpu * world,
                "focus_prop": args.focus_prop,
                "wall_hours": round(total_wall_h, 4),
                "total_a800_gpu_hours": round(gpu_h, 4),
                "peak_vram_gb": round(vram_peak, 3),
                "best_dev_ratio_vs_pmf": round(best_score, 4) if np.isfinite(best_score) else None,
                "dev_eval_history": eval_history,
            }
            (out_dir / "train_summary.json").write_text(json.dumps(train_meta, indent=2) + "\n")
            print(
                f"[train_sft DONE] {args.run_name}: wall={total_wall_h:.2f}h ({gpu_h:.2f} A800 GPU-h), "
                f"best_dev_ratio_vs_PMF={best_score:.4f}",
                flush=True,
            )
    finally:
        cleanup_dist()


# ---------------------------------------------------------------------------
# Stage 3: Full Official PropMolFlow Benchmark + 2-Property Joint Evaluation
# ---------------------------------------------------------------------------


def run_eval_full(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    pmf_root = Path(args.propmolflow_root)
    samp_dir = pmf_root / "sampling_input" / "in_distribution_sampling"

    model, ck = load_trained_sft_checkpoint(Path(args.sft_ckpt), device=device, use_ema=True)
    y_mean = np.asarray(ck["y_mean"], dtype=np.float32)
    y_std = np.asarray(ck["y_std"], dtype=np.float32)
    gvp_suite = OfficialGVPSuite(pmf_root, device=device)

    eval_props = [p.strip() for p in args.props.split(",") if p.strip()] if args.props else list(QM9_PROPS)

    # Optional: Tune (cfg_scale, xyz_cfg_scale) strictly on disjoint dev set (`rqm9_train_v0_cache.pt`)
    best_cfg_per_prop: Dict[str, Tuple[float, float]] = {
        p: (float(args.cfg_scale), float(args.xyz_cfg_scale)) for p in eval_props
    }
    dev_tuning_log: Dict[str, Any] = {}
    if args.tune_cfg:
        cache = torch.load(Path(args.cache_path), map_location="cpu", weights_only=False)
        records = cache["records"]
        y_raw = np.asarray(cache["y_raw"], dtype=np.float32)
        dev_idx = list(cache["splits"]["dev"])[: int(args.tune_dev_n)]
        dev_y = y_raw[dev_idx]
        dev_nat = np.asarray([int(records[i]["pos"].shape[0]) for i in dev_idx], dtype=np.int64)

        candidates = [
            (1.0, 1.0),
            (1.35, 1.15),
            (1.70, 1.30),
            (2.10, 1.50),
            (2.50, 1.75),
        ]
        for pr in eval_props:
            p_i = QM9_PROPS.index(pr)
            cand_rows = []
            best_m = float("inf")
            best_pair = (float(args.cfg_scale), float(args.xyz_cfg_scale))
            for c_s, x_s in candidates:
                r = evaluate_single_property_prompts(
                    model,
                    gvp_suite,
                    prop=pr,
                    targets_raw=dev_y[:, p_i],
                    natoms_arr=dev_nat,
                    y_mean=y_mean,
                    y_std=y_std,
                    device=device,
                    solver=args.solver,
                    n_steps=args.n_steps,
                    grid_type=args.grid_type,
                    stochasticity=args.stochasticity,
                    cat_temperature=args.cat_temperature,
                    cfg_scale=c_s,
                    xyz_cfg_scale=x_s,
                    batch_size=args.batch_size,
                    seed=args.seed + 777,
                )
                cand_rows.append(r)
                if r["valid_pct"] >= 94.0 and r["mae"] < best_m:
                    best_m = r["mae"]
                    best_pair = (c_s, x_s)
            best_cfg_per_prop[pr] = best_pair
            dev_tuning_log[pr] = {
                "selected_cfg": best_pair[0],
                "selected_xyz_cfg": best_pair[1],
                "selected_dev_mae": round(best_m, 4),
                "grid": cand_rows,
            }
            print(
                f"[tune_cfg dev] {pr:>5}: selected cfg={best_pair[0]} xyz_cfg={best_pair[1]} (dev MAE={best_m:.4f})",
                flush=True,
            )

    # Official PropMolFlow N = args.eval_n in-distribution benchmark evaluation
    qalign_eval_model: Optional[TrainSplitQuantumGVP] = None
    if int(args.best_of_k) > 1:
        if not args.qalign_ckpt:
            raise ValueError("--qalign-ckpt is required when --best-of-k > 1")
        qck = torch.load(Path(args.qalign_ckpt), map_location="cpu", weights_only=False)
        qalign_eval_model = TrainSplitQuantumGVP(**dict(qck["model_kwargs"]))
        qalign_eval_model.load_state_dict(qck["ema_state_dict"], strict=True)
        qalign_eval_model = qalign_eval_model.to(device).eval()

    official_results: Dict[str, Any] = {}
    for pr in eval_props:
        t_vals = np.load(samp_dir / f"train_half_sampled_values_{pr}.npy")[: int(args.eval_n)]
        n_atoms = np.load(samp_dir / f"train_half_sampled_no_atoms_{pr}.npy")[: int(args.eval_n)]
        c_s, x_s = best_cfg_per_prop[pr]
        if qalign_eval_model is not None and int(args.best_of_k) > 1:
            res = evaluate_best_of_k_prompts(
                model,
                qalign_eval_model,
                gvp_suite,
                prop=pr,
                targets_raw=t_vals,
                natoms_arr=n_atoms,
                y_mean=y_mean,
                y_std=y_std,
                best_of_k=int(args.best_of_k),
                device=device,
                solver=args.solver,
                n_steps=args.n_steps,
                grid_type=args.grid_type,
                stochasticity=args.stochasticity,
                cat_temperature=args.cat_temperature,
                cfg_scale=c_s,
                xyz_cfg_scale=x_s,
                prompt_batch_size=max(16, int(args.batch_size) // int(args.best_of_k)),
                seed=args.seed,
            )
        else:
            res = evaluate_single_property_prompts(
                model,
                gvp_suite,
                prop=pr,
                targets_raw=t_vals,
                natoms_arr=n_atoms,
                y_mean=y_mean,
                y_std=y_std,
                device=device,
                solver=args.solver,
                n_steps=args.n_steps,
                grid_type=args.grid_type,
                stochasticity=args.stochasticity,
                cat_temperature=args.cat_temperature,
                cfg_scale=c_s,
                xyz_cfg_scale=x_s,
                batch_size=args.batch_size,
                seed=args.seed,
                unconditional_override=args.unconditional_eval,
            )
        res["published_pmf_mae"] = PUBLISHED_PMF_MAE[pr]
        res["audit_pmf_mae"] = AUDIT_PMF_MAE[pr]
        res["delta_vs_published_pmf_pct"] = round(
            100.0 * (res["mae"] - PUBLISHED_PMF_MAE[pr]) / PUBLISHED_PMF_MAE[pr], 2
        )
        official_results[pr] = res
        print(
            f"[OFFICIAL N={args.eval_n} {pr:>5}] MAE={res['mae']:.4f} "
            f"(PMF pub={PUBLISHED_PMF_MAE[pr]:.4f}, audit={AUDIT_PMF_MAE[pr]:.4f}, "
            f"delta={res['delta_vs_published_pmf_pct']:+.1f}%) | "
            f"Valid={res['valid_pct']:.1f}% Conn={res['connected_pct']:.1f}% "
            f"ConnNeut={res['connected_neutral_pct']:.1f}% r={res['pearson_r']:.4f} | "
            f"cfg=({c_s},{x_s}) {res['mol_per_sec']:.1f} mol/s",
            flush=True,
        )

    joint_results: Dict[str, Any] = {}
    if args.eval_joint:
        cache = torch.load(Path(args.cache_path), map_location="cpu", weights_only=False)
        records = cache["records"]
        y_raw = np.asarray(cache["y_raw"], dtype=np.float32)
        # Use held-out dev split prompts (never seen in generator training) for paired (y_a, y_b, N_atoms) targets
        j_idx = list(cache["splits"]["dev"])[: int(args.joint_n)]
        j_y = y_raw[j_idx]
        j_nat = np.asarray([int(records[i]["pos"].shape[0]) for i in j_idx], dtype=np.int64)
        for pa, pb in [("gap", "mu"), ("homo", "lumo"), ("alpha", "cv")]:
            ia = QM9_PROPS.index(pa)
            ib = QM9_PROPS.index(pb)
            jr = evaluate_joint_two_property_prompts(
                model,
                gvp_suite,
                prop_a=pa,
                prop_b=pb,
                targets_a_raw=j_y[:, ia],
                targets_b_raw=j_y[:, ib],
                natoms_arr=j_nat,
                y_mean=y_mean,
                y_std=y_std,
                device=device,
                solver=args.solver,
                n_steps=args.n_steps,
                grid_type=args.grid_type,
                stochasticity=args.stochasticity,
                cfg_scale=args.cfg_scale,
                xyz_cfg_scale=args.xyz_cfg_scale,
                batch_size=args.batch_size,
                seed=args.seed + 9000,
            )
            joint_results[f"{pa}_{pb}"] = jr
            ja = jr["arms"]["joint_ab"]
            ua = jr["arms"]["uncond"]
            print(
                f"[JOINT {pa}+{pb} N={len(j_idx)}] Valid={ja['valid_pct']:.1f}% | "
                f"{pa}_MAE={ja[f'{pa}_mae']:.3f} (uncond {ua[f'{pa}_mae']:.3f}) | "
                f"{pb}_MAE={ja[f'{pb}_mae']:.3f} (uncond {ua[f'{pb}_mae']:.3f}) | "
                f"z_MAE={ja['joint_normalized_z_mae']:.3f} (uncond {ua['joint_normalized_z_mae']:.3f})",
                flush=True,
            )

    summary_payload = {
        "sft_ckpt": str(args.sft_ckpt),
        "ckpt_step": ck.get("step"),
        "ckpt_samples_seen": ck.get("samples_seen"),
        "eval_n": int(args.eval_n),
        "solver": args.solver,
        "n_steps": int(args.n_steps),
        "stochasticity": float(args.stochasticity),
        "cat_temperature": float(args.cat_temperature),
        "selected_cfg_per_prop": {k: list(v) for k, v in best_cfg_per_prop.items()},
        "official_single_property": official_results,
        "joint_two_property": joint_results,
        "dev_cfg_tuning": dev_tuning_log,
    }
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary_payload, indent=2) + "\n")
    print(f"[eval_full] Saved complete evaluation JSON to {out_json}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2.5: Zero-Leakage Train-Split Quantum GVP Surrogate (`train_rQM_v0` ONLY)
# ---------------------------------------------------------------------------


def run_train_qalign_gvp(args: argparse.Namespace) -> None:
    """Train a 6-property differentiable GVP surrogate STRICTLY on `cache['splits']['train']` (`train_rQM_v0`)."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cache = torch.load(Path(args.cache_path), map_location="cpu", weights_only=False)
    records = cache["records"]
    y_raw = np.asarray(cache["y_raw"], dtype=np.float32)
    y_mean = np.asarray(cache["y_mean"], dtype=np.float32)
    y_std = np.asarray(cache["y_std"], dtype=np.float32)
    y_norm = (y_raw - y_mean[None, :]) / y_std[None, :]
    trn_idx = list(cache["splits"]["train"])
    dev_idx = list(cache["splits"]["dev"])

    atom_lut = {ATOM_TO_IDX[s]: i for i, s in enumerate(QM9_ALLOWED_ELEMENTS)}
    chg_lut = {CHARGE_TO_IDX[q]: i for i, q in enumerate(QM9_ALLOWED_CHARGES)}

    def _collate_qalign(idx_list: Sequence[int], jitter_std: float = 0.0, rng: Optional[np.random.Generator] = None):
        items: List[Dict[str, Any]] = []
        pa_parts: List[torch.Tensor] = []
        pc_parts: List[torch.Tensor] = []
        pe_parts: List[torch.Tensor] = []
        for idx in idx_list:
            rec = records[idx]
            pos = rec["pos"].astype(np.float32, copy=True)
            if jitter_std > 0.0 and rng is not None:
                pos = pos + rng.normal(0.0, jitter_std, size=pos.shape).astype(np.float32)
                pos = pos - pos.mean(axis=0, keepdims=True)
            na = int(pos.shape[0])
            e_up = np.zeros(na * (na - 1) // 2, dtype=np.int64)
            if rec["bond_type"].size > 0:
                bu = rec["bond_u"].astype(np.int64)
                bv = rec["bond_v"].astype(np.int64)
                flat = bu * na - (bu * (bu + 1)) // 2 + (bv - bu - 1)
                e_up[flat] = rec["bond_type"].astype(np.int64)
            items.append(
                {
                    "n_atoms": na,
                    "x_0": pos,
                    "x_1": pos,
                    "a_1": rec["atom_type"].astype(np.int64),
                    "c_1": rec["charge"].astype(np.int64),
                    "e_1_upper": e_up,
                }
            )
            a_loc = torch.tensor([atom_lut[int(x)] for x in rec["atom_type"].tolist()], dtype=torch.long)
            c_loc = torch.tensor([chg_lut[int(x)] for x in rec["charge"].tolist()], dtype=torch.long)
            pa_parts.append(torch.nn.functional.one_hot(a_loc, num_classes=5).float())
            pc_parts.append(torch.nn.functional.one_hot(c_loc, num_classes=6).float())
            pe_parts.append(torch.nn.functional.one_hot(torch.from_numpy(e_up), num_classes=5).float())
        batch = collate_flowmol_batch(items).to(device)
        pa = torch.cat(pa_parts, dim=0).to(device)
        pc = torch.cat(pc_parts, dim=0).to(device)
        pe = torch.cat(pe_parts, dim=0).to(device)
        yv = torch.from_numpy(y_norm[list(idx_list)].copy()).to(device)
        return batch, batch.x_1.float(), pa, pc, pe, yv

    model_kwargs = {
        "n_scalars": 256,
        "n_edge_feats": 128,
        "n_vec_channels": 16,
        "n_layers": 6,
        "rbf_dim": 32,
        "rbf_dmax": 14.0,
        "out_dim": len(QM9_PROPS),
    }
    model = TrainSplitQuantumGVP(**model_kwargs).to(device)
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.98), weight_decay=1e-4)

    total_steps = int(args.qalign_train_steps)
    bsz = int(args.batch_per_gpu)
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    print(
        f"[train_qalign_gvp] Training zero-leakage 6-prop GVP on {len(trn_idx)} train_rQM_v0 mols "
        f"({sum(p.numel() for p in model.parameters()):,} params, steps={total_steps}, batch={bsz})...",
        flush=True,
    )

    for st in range(1, total_steps + 1):
        prog = float(st) / max(float(total_steps), 1.0)
        lr = 1e-5 + (4e-4 - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr

        sel = rng.choice(trn_idx, size=min(bsz, len(trn_idx)), replace=len(trn_idx) < bsz).tolist()
        jit = 0.025 if rng.random() < 0.30 else 0.0
        batch, x_in, pa, pc, pe, y_t = _collate_qalign(sel, jitter_std=jit, rng=rng)
        model.train()
        opt.zero_grad(set_to_none=True)
        y_p = model(batch, x_in, pa, pc, pe)
        loss = torch.nn.functional.smooth_l1_loss(y_p, y_t, beta=0.10)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        decay = min(0.998, (10.0 + float(st)) / (50.0 + float(st)))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema_sd[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)

        if st % max(total_steps // 8, 1) == 0 or st == total_steps:
            print(
                f"[qalign_gvp {st:5d}/{total_steps}] loss={loss.item():.4f} lr={lr:.2e} "
                f"elapsed={(time.perf_counter()-t0)/60.0:.2f}m",
                flush=True,
            )

    # Evaluate EMA on dev split
    model.load_state_dict({k: v.to(device) for k, v in ema_sd.items()}, strict=True)
    model.eval()
    preds_list = []
    with torch.no_grad():
        for s_i in range(0, len(dev_idx), 250):
            sub = dev_idx[s_i : s_i + 250]
            b_d, x_d, pa_d, pc_d, pe_d, _ = _collate_qalign(sub, jitter_std=0.0, rng=None)
            preds_list.append(model(b_d, x_d, pa_d, pc_d, pe_d).cpu().numpy())
    pred_norm = np.concatenate(preds_list, axis=0)
    pred_raw = pred_norm * y_std[None, :] + y_mean[None, :]
    targ_raw = y_raw[dev_idx]
    dev_metrics: Dict[str, Any] = {}
    for p_i, pr in enumerate(QM9_PROPS):
        sc = _eval_unit_scale(pr)
        mae_v = float(np.mean(np.abs(pred_raw[:, p_i] - targ_raw[:, p_i])) * sc)
        r_v = float(np.corrcoef(pred_raw[:, p_i], targ_raw[:, p_i])[0, 1]) if len(dev_idx) >= 4 else float("nan")
        dev_metrics[pr] = {"dev_mae": round(mae_v, 4), "dev_pearson_r": round(r_v, 4)}
        print(f"[qalign_gvp DEV] {pr:>5}: MAE={mae_v:.4f} (r={r_v:.4f})", flush=True)

    out_p = Path(args.qalign_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "train_split_qalign_gvp_v1",
            "source_split": "train_rQM_v0_only_zero_gvp_overlap",
            "steps": total_steps,
            "model_kwargs": model_kwargs,
            "y_mean": y_mean.tolist(),
            "y_std": y_std.tolist(),
            "dev_metrics": dev_metrics,
            "ema_state_dict": {k: v.cpu() for k, v in ema_sd.items()},
        },
        out_p,
    )
    print(f"[train_qalign_gvp] Saved zero-leakage surrogate to {out_p} in {time.perf_counter()-t0:.1f}s", flush=True)


@torch.no_grad()
def evaluate_best_of_k_prompts(
    model: FlowMolModel,
    qalign_model: TrainSplitQuantumGVP,
    gvp_suite: OfficialGVPSuite,
    *,
    prop: str,
    targets_raw: np.ndarray,
    natoms_arr: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    best_of_k: int,
    device: torch.device,
    solver: str = "euler",
    n_steps: int = 100,
    grid_type: str = "uniform",
    stochasticity: float = 10.0,
    cat_temperature: float = 0.05,
    cfg_scale: float = 1.35,
    xyz_cfg_scale: float = 1.15,
    prompt_batch_size: int = 64,
    seed: int = 20261124,
) -> Dict[str, Any]:
    """Sample `best_of_k` candidates/prompt, select 1 strictly via zero-leakage `TrainSplitQuantumGVP`, score via official `GVPRegressor`."""
    p_idx = QM9_PROPS.index(prop)
    n_total = len(targets_raw)
    k_props = len(QM9_PROPS)
    k_cand = int(best_of_k)
    atom_lut = {ATOM_TO_IDX[s]: i for i, s in enumerate(QM9_ALLOWED_ELEMENTS)}
    chg_lut = {CHARGE_TO_IDX[q]: i for i, q in enumerate(QM9_ALLOWED_CHARGES)}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    selected_mols: List[Optional[Chem.Mol]] = []
    conn_neutral_mols: List[Optional[Chem.Mol]] = []
    n_valid = 0
    n_conn = 0
    n_conn_neutral = 0
    unique_smiles: set[str] = set()

    for start in range(0, n_total, prompt_batch_size):
        end = min(start + prompt_batch_size, n_total)
        b_prompts = end - start
        rep_sizes = [int(x) for x in np.repeat(natoms_arr[start:end], k_cand).tolist()]
        z_prompt = (targets_raw[start:end].astype(np.float32) - float(y_mean[p_idx])) / float(y_std[p_idx])
        z_rep = np.repeat(z_prompt, k_cand)

        cond_vals = torch.zeros((b_prompts * k_cand, k_props), dtype=torch.float32, device=device)
        cond_vals[:, p_idx] = torch.from_numpy(z_rep).to(device)
        cond_mask = torch.zeros((b_prompts * k_cand, k_props), dtype=torch.bool, device=device)
        cond_mask[:, p_idx] = True

        samples = model.sample(
            rep_sizes,
            device=device,
            n_steps=n_steps,
            solver=solver,
            grid_type=grid_type,
            stochasticity=stochasticity,
            cat_temperature=cat_temperature,
            allowed_elements=QM9_ALLOWED_ELEMENTS,
            allowed_charges=QM9_ALLOWED_CHARGES,
            allowed_bond_types=QM9_ALLOWED_BONDS,
            cond_values=cond_vals,
            cond_active_mask=cond_mask,
            cfg_scale=cfg_scale,
            xyz_cfg_scale=xyz_cfg_scale,
            decouple_sc_cfg=True,
            use_bf16=True,
            seed=seed + p_idx * 100_000 + start * 37,
            build_rdkit=True,
        )

        # Score all valid candidates in one batched forward pass of zero-leakage `qalign_model`
        valid_flat_idx: List[int] = []
        q_items: List[Dict[str, Any]] = []
        pa_parts: List[torch.Tensor] = []
        pc_parts: List[torch.Tensor] = []
        pe_parts: List[torch.Tensor] = []
        for f_i, item in enumerate(samples):
            mol = item["rdkit_mol"]
            diag = item["diag"]
            if mol is None or not diag.get("valid", False):
                continue
            pos = np.asarray(item["positions"], dtype=np.float32)
            pos = pos - pos.mean(axis=0, keepdims=True)
            a_arr = np.asarray(item["atom_types"], dtype=np.int64)
            c_arr = np.asarray(item["charges"], dtype=np.int64)
            e_up = np.asarray(item["upper_bond_types"], dtype=np.int64)
            if any(int(x) not in atom_lut for x in a_arr.tolist()):
                continue
            if any(int(x) not in chg_lut for x in c_arr.tolist()):
                continue
            if e_up.size > 0 and (int(e_up.min()) < 0 or int(e_up.max()) >= 5):
                continue
            na = int(pos.shape[0])
            q_items.append(
                {
                    "n_atoms": na,
                    "x_0": pos,
                    "x_1": pos,
                    "a_1": a_arr,
                    "c_1": c_arr,
                    "e_1_upper": e_up,
                }
            )
            pa_parts.append(
                torch.nn.functional.one_hot(
                    torch.tensor([atom_lut[int(x)] for x in a_arr.tolist()], dtype=torch.long), num_classes=5
                ).float()
            )
            pc_parts.append(
                torch.nn.functional.one_hot(
                    torch.tensor([chg_lut[int(x)] for x in c_arr.tolist()], dtype=torch.long), num_classes=6
                ).float()
            )
            pe_parts.append(torch.nn.functional.one_hot(torch.from_numpy(e_up), num_classes=5).float())
            valid_flat_idx.append(f_i)

        cand_scores: Dict[int, float] = {}
        if q_items:
            qb = collate_flowmol_batch(q_items).to(device)
            pa_t = torch.cat(pa_parts, dim=0).to(device)
            pc_t = torch.cat(pc_parts, dim=0).to(device)
            pe_t = torch.cat(pe_parts, dim=0).to(device)
            y_pred_z = qalign_model(qb, qb.x_1.float(), pa_t, pc_t, pe_t)[:, p_idx].cpu().numpy()
            for loc_j, f_i in enumerate(valid_flat_idx):
                mol_j = samples[f_i]["rdkit_mol"]
                diag_j = samples[f_i]["diag"]
                # Prefer connected neutral valid candidates; rank by |y_pred_z - z_target|
                penalty = 0.0
                if not diag_j.get("connected", False):
                    penalty += 10.0
                if int(Chem.GetFormalCharge(mol_j)) != 0:
                    penalty += 2.0
                cand_scores[f_i] = float(abs(y_pred_z[loc_j] - z_rep[f_i])) + penalty

        for p_local in range(b_prompts):
            best_f = None
            best_sc = float("inf")
            for c_j in range(k_cand):
                f_i = p_local * k_cand + c_j
                if f_i in cand_scores and cand_scores[f_i] < best_sc:
                    best_sc = cand_scores[f_i]
                    best_f = f_i
            if best_f is not None:
                chosen = samples[best_f]
                mol = chosen["rdkit_mol"]
                diag = chosen["diag"]
                n_valid += 1
                selected_mols.append(mol)
                try:
                    unique_smiles.add(Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False))
                except Exception:
                    pass
                is_conn = bool(diag.get("connected", False))
                if is_conn:
                    n_conn += 1
                if is_conn and int(Chem.GetFormalCharge(mol)) == 0:
                    n_conn_neutral += 1
                    conn_neutral_mols.append(mol)
                else:
                    conn_neutral_mols.append(None)
            else:
                selected_mols.append(None)
                conn_neutral_mols.append(None)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0

    gvp_all = gvp_suite.evaluate_mols(prop, selected_mols, targets_raw)
    gvp_cn = gvp_suite.evaluate_mols(prop, conn_neutral_mols, targets_raw)
    return {
        "prop": prop,
        "n_prompts": n_total,
        "best_of_k": k_cand,
        "verifier": "train_rQM_v0_only_zero_leakage_GVP",
        "solver": solver,
        "n_steps": n_steps,
        "cfg_scale": cfg_scale,
        "xyz_cfg_scale": xyz_cfg_scale,
        "valid_pct": round(100.0 * n_valid / max(n_total, 1), 2),
        "connected_pct": round(100.0 * n_conn / max(n_total, 1), 2),
        "connected_neutral_pct": round(100.0 * n_conn_neutral / max(n_total, 1), 2),
        "uniqueness_pct": round(100.0 * len(unique_smiles) / max(n_valid, 1), 2),
        "mae": round(gvp_all["mae"], 4),
        "rmse": round(gvp_all["rmse"], 4),
        "pearson_r": round(gvp_all["pearson_r"], 4),
        "slope": round(gvp_all["slope"], 4),
        "n_evaluable": gvp_all["n_evaluable"],
        "conn_neutral_mae": round(gvp_cn["mae"], 4),
        "conn_neutral_pearson_r": round(gvp_cn["pearson_r"], 4),
        "mol_per_sec": round(float(n_total * k_cand) / max(wall_s, 1e-6), 2),
        "prompts_per_sec": round(float(n_total) / max(wall_s, 1e-6), 2),
        "wall_sec": round(wall_s, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["prepare", "train_qalign_gvp", "train_sft", "eval_full"],
    )
    p.add_argument("--propmolflow-root", type=str, default=str(DEFAULT_PMF_ROOT))
    p.add_argument("--sdf-path", type=str, default="work/qm9/gdb9.sdf")
    p.add_argument(
        "--cache-path",
        type=str,
        default="work/qm9_sft/rqm9_train_v0_cache.pt",
    )
    p.add_argument("--overwrite-cache", action="store_true")
    p.add_argument("--dev-size", type=int, default=1500)
    p.add_argument("--max-mols", type=int, default=0, help="Optional cap for smoke testing")
    p.add_argument("--skip-gvp-sanity", action="store_true")

    # Training args
    p.add_argument("--run-name", type=str, default="molgpf_base_qm9_sft_80k")
    p.add_argument("--pretrained-ckpt", type=str, default="")
    p.add_argument("--resume-sft-ckpt", type=str, default="")
    p.add_argument("--preset-scratch", type=str, default="")
    p.add_argument("--init-from-ema", action="store_true", default=True)
    p.add_argument("--output-dir", type=str, default="outputs/qm9_sft/runs/base_k6")
    p.add_argument("--steps", type=int, default=80000)
    p.add_argument("--warmup-cond-steps", type=int, default=1500)
    p.add_argument("--batch-per-gpu", type=int, default=48)
    p.add_argument("--lr-cond-warmup", type=float, default=6e-4)
    p.add_argument("--lr-backbone", type=float, default=2.0e-4)
    p.add_argument("--lr-cond", type=float, default=4.0e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.9995)
    p.add_argument("--geom-distort-max", type=float, default=0.05)
    p.add_argument("--geom-distort-prob", type=float, default=0.15)
    p.add_argument("--timestep-sampling", type=str, default="", help="Override config.timestep_sampling (e.g. uniform)")
    p.add_argument("--use-vec-modulation", action="store_true")
    p.add_argument("--use-time-context", action="store_true")
    p.add_argument("--uncond-prob", type=float, default=0.12)
    p.add_argument("--single-prop-prob", type=float, default=0.68)
    p.add_argument("--pair-prop-prob", type=float, default=0.12)
    p.add_argument("--focus-prop", type=str, default="", help="Optional single property for Step 3 K=1 polish")
    p.add_argument("--qalign-ckpt", type=str, default="", help="Zero-leakage train_rQM_v0 GVP surrogate ckpt")
    p.add_argument("--qalign-weight", type=float, default=0.0, help="Endpoint quantum-consistency loss weight")
    p.add_argument("--qalign-temp", type=float, default=0.5)
    p.add_argument("--qalign-min-t", type=float, default=0.15)
    p.add_argument("--qalign-train-steps", type=int, default=8000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=20000)
    p.add_argument("--inline-eval-n", type=int, default=250)
    p.add_argument("--inline-solver", type=str, default="euler", choices=["euler", "heun"])
    p.add_argument("--inline-grid-type", type=str, default="uniform", choices=["uniform", "quadratic_end", "log_end"])
    p.add_argument("--inline-stochasticity", type=float, default=10.0)
    p.add_argument("--inline-eval-steps", type=int, default=60)
    p.add_argument("--inline-cfg-scale", type=float, default=1.60)
    p.add_argument("--inline-xyz-cfg-scale", type=float, default=1.25)
    p.add_argument("--skip-inline-gvp", action="store_true")

    # Full eval args
    p.add_argument("--sft-ckpt", type=str, default="")
    p.add_argument("--output-json", type=str, default="outputs/qm9_sft/results/eval.json")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--eval-n", type=int, default=1000)
    p.add_argument("--solver", type=str, default="heun", choices=["heun", "euler"])
    p.add_argument("--n-steps", type=int, default=50)
    p.add_argument("--grid-type", type=str, default="quadratic_end", choices=["uniform", "quadratic_end", "log_end"])
    p.add_argument("--stochasticity", type=float, default=8.0)
    p.add_argument("--cat-temperature", type=float, default=0.05)
    p.add_argument("--cfg-scale", type=float, default=1.75)
    p.add_argument("--xyz-cfg-scale", type=float, default=1.30)
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--props", type=str, default="")
    p.add_argument("--tune-cfg", action="store_true")
    p.add_argument("--tune-dev-n", type=int, default=300)
    p.add_argument("--eval-joint", action="store_true")
    p.add_argument("--joint-n", type=int, default=500)
    p.add_argument("--best-of-k", type=int, default=1, help="Optional Best-of-K using zero-leakage train_rQM_v0 GVP")
    p.add_argument("--unconditional-eval", action="store_true")
    p.add_argument("--seed", type=int, default=20261124)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.stage == "prepare":
        run_prepare(args)
    elif args.stage == "train_qalign_gvp":
        run_train_qalign_gvp(args)
    elif args.stage == "train_sft":
        run_train_sft(args)
    elif args.stage == "eval_full":
        run_eval_full(args)
    else:
        raise ValueError(f"Unknown stage {args.stage}")


if __name__ == "__main__":
    main()
