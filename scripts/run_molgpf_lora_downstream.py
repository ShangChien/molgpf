"""Single-node 8xA100 downstream LoRA conditional fine-tuning & zero-leakage evaluation for MolGPF.

Benchmarks pre-trained MolGPF-Large (40.19M) and MolGPF-Base (12.74M) with LoRA + LoomConditioner
against matched-budget from-scratch MolGPF-Large across two disjoint 50/50 quantum benchmarks:
  1. tmQM (Transition-Metal Complexes, 30 3d/4d/5d metals + La, explicit COORDINATE bonds):
     4 unified DFT (TPSSh-D3BJ/def2-SVP) targets [hl_gap (eV), homo (eV), dipole (D), polarizability (Bohr^3)].
  2. QM9 (Organic Benchmark):
     6 unified DFT (B3LYP/6-31G(2df,p)) targets [alpha, gap, homo, lumo, mu, cv].

Each benchmark trains an independent SE(3)-equivariant 3D GVP Quantum Oracle strictly on the disjoint
second half (Split B) to guarantee zero oracle leakage during conditional evaluation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
from datetime import timedelta
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request
import zipfile

import numpy as np
from rdkit import Chem, RDLogger
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset, get_worker_info

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SRC_ROOT), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from molgpf.constants import (  # noqa: E402
    FLOWMOL_ATOM_TYPES,
    FLOWMOL_FORMAL_CHARGES,
    N_BOND_TYPES,
    _is_metal_atomic_num,
    build_periodic_feature_tensor,
    evaluate_sampled_molecules,
    mol_to_sparse_record,
    tensors_to_rdkit_mol,
)
from molgpf.data import FlowMolBatch, collate_flowmol_batch  # noqa: E402
from molgpf.gvp import (  # noqa: E402
    GVP,
    GVPConv,
    ToggleableLoRALinear,
    compute_edge_geometry_fp32,
    inject_flowmol_lora,
)
from molgpf.model import FlowMolConfig, FlowMolModel  # noqa: E402
from molgpf.priors import sample_aligned_coord_prior_np  # noqa: E402
from molgpf.scheduler import sample_train_timesteps  # noqa: E402

HARTREE_TO_EV = 27.211386245988
HARTREE_TO_MEV = 27211.386245988

TMQM_PROPS: Tuple[str, ...] = ("hl_gap", "homo", "dipole", "polarizability")
TMQM_UNITS: Dict[str, str] = {
    "hl_gap": "eV",
    "homo": "eV",
    "dipole": "D",
    "polarizability": "Bohr^3",
}
QM9_PROPS: Tuple[str, ...] = ("alpha", "gap", "homo", "lumo", "mu", "cv")
QM9_UNITS: Dict[str, str] = {
    "alpha": "Bohr^3",
    "gap": "meV",
    "homo": "meV",
    "lumo": "meV",
    "mu": "D",
    "cv": "cal/mol*K",
}

URLS: Dict[str, str] = {
    "qm9": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip",
    "tmqm_y": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_y.csv",
    "tmqm_x1_xyz": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_X1.xyz.gz",
    "tmqm_x2_xyz": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_X2.xyz.gz",
    "tmqm_x3_xyz": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_X3.xyz.gz",
    "tmqm_x1_bo": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_X1.BO.gz",
    "tmqm_x2_bo": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_X2.BO.gz",
    "tmqm_x3_bo": "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/tmQM_X3.BO.gz",
}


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
            dist.init_process_group(backend="nccl", init_method="env://", timeout=timedelta(minutes=30))
        else:
            dev = torch.device("cpu")
            dist.init_process_group(backend="gloo", init_method="env://", timeout=timedelta(minutes=30))
        return rank, world, local_rank, dev
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def cleanup_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "MolGPF-Benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)
    return dest


def _hash_bucket(key: str, seed: int = 20261123) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "little")
    return float(val) / float(1 << 64)


# ---------------------------------------------------------------------------
# Data preparation: tmQM (with DFT y) & QM9 (with DFT y)
# ---------------------------------------------------------------------------


def _parse_qm9_chunk(args: Tuple[List[Tuple[str, np.ndarray]], int]) -> List[Tuple[Dict[str, np.ndarray], np.ndarray, str]]:
    items, max_atoms = args
    out: List[Tuple[Dict[str, np.ndarray], np.ndarray, str]] = []
    for block, y_vec in items:
        mol = Chem.MolFromMolBlock(block, sanitize=True, removeHs=False)
        if mol is None:
            continue
        rec = mol_to_sparse_record(mol, max_atoms=max_atoms)
        if rec is None:
            continue
        name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        out.append((rec, y_vec.astype(np.float32), name))
    return out


def prepare_qm9_cache(work_dir: Path, out_path: Path, *, max_atoms: int = 29, workers: int = 16, max_mols: Optional[int] = None) -> None:
    if out_path.exists():
        print(f"[prepare_qm9] cache exists: {out_path}", flush=True)
        return
    t0 = time.perf_counter()
    zpath = _download(URLS["qm9"], work_dir / "qm9.zip")
    sdf_path = work_dir / "gdb9.sdf"
    csv_path = work_dir / "gdb9.sdf.csv"
    with zipfile.ZipFile(zpath, "r") as zf:
        for nm in zf.namelist():
            if nm.endswith("gdb9.sdf") and not sdf_path.exists():
                with zf.open(nm) as src, sdf_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            elif nm.endswith("gdb9.sdf.csv") and not csv_path.exists():
                with zf.open(nm) as src, csv_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

    y_rows: List[Optional[np.ndarray]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                vals = np.array(
                    [
                        float(row["alpha"]),
                        float(row["gap"]) * HARTREE_TO_MEV,
                        float(row["homo"]) * HARTREE_TO_MEV,
                        float(row["lumo"]) * HARTREE_TO_MEV,
                        float(row["mu"]),
                        float(row["cv"]),
                    ],
                    dtype=np.float32,
                )
                if np.all(np.isfinite(vals)):
                    y_rows.append(vals)
                else:
                    y_rows.append(None)
            except Exception:
                y_rows.append(None)

    chunks: List[Tuple[List[Tuple[str, np.ndarray]], int]] = []
    cur: List[Tuple[str, np.ndarray]] = []
    buf: List[str] = []
    mol_idx = 0
    with sdf_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            buf.append(line)
            if line.strip() == "$$$$":
                if mol_idx < len(y_rows) and y_rows[mol_idx] is not None:
                    cur.append(("".join(buf), y_rows[mol_idx]))  # type: ignore[arg-type]
                buf = []
                mol_idx += 1
                if len(cur) >= 2000:
                    chunks.append((cur, max_atoms))
                    cur = []
                if max_mols is not None and mol_idx >= max_mols:
                    break
    if cur:
        chunks.append((cur, max_atoms))

    recs: List[Dict[str, np.ndarray]] = []
    ys: List[np.ndarray] = []
    names: List[str] = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(_parse_qm9_chunk, chunks):
            for r, yv, nm in res:
                recs.append(r)
                ys.append(yv)
                names.append(nm or f"qm9_{len(recs)}")

    # Strictly disjoint 50/50 split (gen vs oracle)
    gen_train, gen_val, oracle_train, oracle_test = [], [], [], []
    for i, nm in enumerate(names):
        b = _hash_bucket(f"qm9:{nm}:{i}")
        if b < 0.45:
            gen_train.append(i)
        elif b < 0.50:
            gen_val.append(i)
        elif b < 0.95:
            oracle_train.append(i)
        else:
            oracle_test.append(i)

    y_arr = np.stack(ys, axis=0)
    y_mean = y_arr[gen_train].mean(axis=0).astype(np.float32)
    y_std = np.clip(y_arr[gen_train].std(axis=0), 1e-4, None).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dataset": "qm9",
            "prop_names": list(QM9_PROPS),
            "prop_units": QM9_UNITS,
            "records": recs,
            "y": y_arr,
            "y_mean": y_mean,
            "y_std": y_std,
            "splits": {
                "gen_train": gen_train,
                "gen_val": gen_val,
                "oracle_train": oracle_train,
                "oracle_test": oracle_test,
            },
            "allowed_elements": ["H", "C", "N", "O", "F"],
            "allowed_charges": [-1, 0, 1],
        },
        out_path,
    )
    print(
        f"[prepare_qm9] saved {len(recs):,} mols (gen_tr={len(gen_train):,}, gen_val={len(gen_val):,}, "
        f"ora_tr={len(oracle_train):,}, ora_te={len(oracle_test):,}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def _parse_tmqm_chunk_with_y(
    args: Tuple[List[Tuple[str, str, List[str], np.ndarray, List[str], np.ndarray]], int]
) -> List[Tuple[Dict[str, np.ndarray], np.ndarray, str]]:
    from build_molgpf_corpus import _build_tmqm_complex  # noqa: E402

    items, max_atoms = args
    out: List[Tuple[Dict[str, np.ndarray], np.ndarray, str]] = []
    for csd_code, hdr, syms, pos, bo_rows, y_vec in items:
        if len(syms) > max_atoms:
            continue
        mol = _build_tmqm_complex(hdr, syms, pos, bo_rows)
        if mol is None:
            continue
        rec = mol_to_sparse_record(mol, max_atoms=max_atoms)
        if rec is None:
            continue
        out.append((rec, y_vec.astype(np.float32), csd_code))
    return out


def prepare_tmqm_cache(work_dir: Path, out_path: Path, *, max_atoms: int = 100, workers: int = 16, max_mols: Optional[int] = None) -> None:
    if out_path.exists():
        print(f"[prepare_tmqm] cache exists: {out_path}", flush=True)
        return
    from build_molgpf_corpus import _iter_tmqm_xyz_gz, _load_tmqm_bo_map  # noqa: E402

    t0 = time.perf_counter()
    y_path = _download(URLS["tmqm_y"], work_dir / "tmQM_y.csv")
    y_map: Dict[str, np.ndarray] = {}
    with y_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            code = (row.get("CSD_code") or "").strip()
            if not code:
                continue
            try:
                vals = np.array(
                    [
                        float(row["HL_Gap"]) * HARTREE_TO_EV,
                        float(row["HOMO_Energy"]) * HARTREE_TO_EV,
                        float(row["Dipole_M"]),
                        float(row["Polarizability"]),
                    ],
                    dtype=np.float32,
                )
                if np.all(np.isfinite(vals)):
                    y_map[code] = vals
            except Exception:
                continue
    print(f"[prepare_tmqm] loaded {len(y_map):,} DFT property labels from tmQM_y.csv", flush=True)

    parts = [
        ("tmqm_x1_xyz", "tmqm_x1_bo", "tmQM_X1.xyz.gz", "tmQM_X1.BO.gz"),
        ("tmqm_x2_xyz", "tmqm_x2_bo", "tmQM_X2.xyz.gz", "tmQM_X2.BO.gz"),
        ("tmqm_x3_xyz", "tmqm_x3_bo", "tmQM_X3.xyz.gz", "tmQM_X3.BO.gz"),
    ]
    recs: List[Dict[str, np.ndarray]] = []
    ys: List[np.ndarray] = []
    codes: List[str] = []
    seen_codes: set[str] = set()

    for xyz_k, bo_k, xyz_fn, bo_fn in parts:
        xyz_p = _download(URLS[xyz_k], work_dir / xyz_fn)
        bo_p = _download(URLS[bo_k], work_dir / bo_fn)
        raw_entries = []
        wanted: set[str] = set()
        for csd_code, hdr, syms, pos in _iter_tmqm_xyz_gz(xyz_p, max_atoms=max_atoms):
            if csd_code in seen_codes or csd_code not in y_map:
                continue
            seen_codes.add(csd_code)
            raw_entries.append((csd_code, hdr, syms, pos))
            wanted.add(csd_code)
            if max_mols is not None and len(recs) + len(raw_entries) >= max_mols:
                break
        if not raw_entries:
            continue
        bo_map = _load_tmqm_bo_map(bo_p, wanted)
        paired = [
            (code, hdr, syms, pos, bo_map[code], y_map[code])
            for code, hdr, syms, pos in raw_entries
            if code in bo_map
        ]
        chunk_sz = 250
        chunks = [(paired[i : i + chunk_sz], max_atoms) for i in range(0, len(paired), chunk_sz)]
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            for res in ex.map(_parse_tmqm_chunk_with_y, chunks):
                for r, yv, code in res:
                    recs.append(r)
                    ys.append(yv)
                    codes.append(code)
        print(f"[prepare_tmqm] {xyz_fn}: cumulative accepted={len(recs):,} ({time.perf_counter() - t0:.1f}s)", flush=True)
        if max_mols is not None and len(recs) >= max_mols:
            break

    # Collect active elements & charges observed in tmQM
    active_el_idx: set[int] = set()
    active_chg_idx: set[int] = set()
    for r in recs:
        active_el_idx.update(int(z) for z in np.unique(r["atom_type"]))
        active_chg_idx.update(int(c) for c in np.unique(r["charge"]))
    allowed_elements = [FLOWMOL_ATOM_TYPES[i] for i in sorted(active_el_idx)]
    allowed_charges = [FLOWMOL_FORMAL_CHARGES[i] for i in sorted(active_chg_idx)]

    gen_train, gen_val, oracle_train, oracle_test = [], [], [], []
    for i, code in enumerate(codes):
        b = _hash_bucket(f"tmqm:{code}")
        if b < 0.45:
            gen_train.append(i)
        elif b < 0.50:
            gen_val.append(i)
        elif b < 0.95:
            oracle_train.append(i)
        else:
            oracle_test.append(i)

    y_arr = np.stack(ys, axis=0)
    y_mean = y_arr[gen_train].mean(axis=0).astype(np.float32)
    y_std = np.clip(y_arr[gen_train].std(axis=0), 1e-4, None).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dataset": "tmqm",
            "prop_names": list(TMQM_PROPS),
            "prop_units": TMQM_UNITS,
            "records": recs,
            "y": y_arr,
            "y_mean": y_mean,
            "y_std": y_std,
            "splits": {
                "gen_train": gen_train,
                "gen_val": gen_val,
                "oracle_train": oracle_train,
                "oracle_test": oracle_test,
            },
            "allowed_elements": allowed_elements,
            "allowed_charges": allowed_charges,
        },
        out_path,
    )
    print(
        f"[prepare_tmqm] saved {len(recs):,} complexes ({len(allowed_elements)} elements; "
        f"gen_tr={len(gen_train):,}, gen_val={len(gen_val):,}, ora_tr={len(oracle_train):,}, ora_te={len(oracle_test):,}) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Independent SE(3)-Equivariant 3D GVP Quantum Property Oracle (Split B only)
# ---------------------------------------------------------------------------


class SE3GVPQuantumOracle(nn.Module):
    """Pure-PyTorch SE(3)-equivariant 3D GVP regressor for zero-leakage quantum property evaluation."""

    def __init__(
        self,
        num_props: int,
        *,
        n_layers: int = 5,
        d_s: int = 192,
        d_v: int = 32,
        d_e: int = 64,
        rbf_dim: int = 32,
        rbf_dmax: float = 12.0,
    ) -> None:
        super().__init__()
        self.num_props = int(num_props)
        self.rbf_dim = int(rbf_dim)
        self.rbf_dmax = float(rbf_dmax)
        self.register_buffer("periodic_feats", build_periodic_feature_tensor(FLOWMOL_ATOM_TYPES))
        self.atom_emb = nn.Embedding(len(FLOWMOL_ATOM_TYPES) + 1, 64)
        self.charge_emb = nn.Embedding(len(FLOWMOL_FORMAL_CHARGES) + 1, 16)
        self.bond_emb = nn.Embedding(N_BOND_TYPES + 1, 16)

        self.in_proj = nn.Sequential(
            nn.Linear(64 + 16 + self.periodic_feats.shape[1], d_s),
            nn.LayerNorm(d_s),
            nn.SiLU(),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(16 + rbf_dim, d_e),
            nn.LayerNorm(d_e),
            nn.SiLU(),
        )
        self.convs = nn.ModuleList(
            [
                GVPConv(
                    scalar_size=d_s,
                    vector_size=d_v,
                    edge_feat_size=d_e,
                    rbf_dim=rbf_dim,
                    n_message_gvps=2,
                    n_update_gvps=2,
                    n_cp_feats=8,
                )
                for _ in range(n_layers)
            ]
        )
        self.edge_updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * d_s + d_e + rbf_dim, d_e),
                    nn.SiLU(),
                    nn.Linear(d_e, d_e),
                )
                for _ in range(max(0, n_layers - 1))
            ]
        )
        self.edge_norms = nn.ModuleList([nn.LayerNorm(d_e) for _ in range(max(0, n_layers - 1))])

        self.attn_gate = nn.Linear(d_s, 1)
        self.head = nn.Sequential(
            nn.Linear(3 * d_s + 1, d_s * 2),
            nn.LayerNorm(d_s * 2),
            nn.SiLU(),
            nn.Linear(d_s * 2, d_s),
            nn.SiLU(),
            nn.Linear(d_s, num_props),
        )

    def forward(
        self,
        pos: torch.Tensor,
        atom_idx: torch.Tensor,
        charge_idx: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        bond_dir: torch.Tensor,
        node_batch_idx: torch.Tensor,
        n_atoms: torch.Tensor,
    ) -> torch.Tensor:
        dev = pos.device
        bsz = int(n_atoms.shape[0])
        a_clamped = atom_idx.clamp(0, len(FLOWMOL_ATOM_TYPES) - 1)
        pfeat = self.periodic_feats[a_clamped].to(pos.dtype)
        h = self.in_proj(torch.cat([self.atom_emb(atom_idx), self.charge_emb(charge_idx), pfeat], dim=-1))
        v = torch.zeros((h.shape[0], 32, 3), dtype=torch.float32, device=dev)

        unit_diff, dist, rbf = compute_edge_geometry_fp32(
            pos, src, dst, rbf_dmax=self.rbf_dmax, rbf_dim=self.rbf_dim
        )
        # Keep only edges within cutoff (or covalent bonds) for sparse speed on large complexes
        keep = (dist <= self.rbf_dmax) | (bond_dir > 0)
        if keep.any():
            src = src[keep]
            dst = dst[keep]
            unit_diff = unit_diff[keep]
            rbf = rbf[keep]
            bond_dir = bond_dir[keep]
        e = self.edge_proj(torch.cat([self.bond_emb(bond_dir), rbf.to(h.dtype)], dim=-1))

        for idx, conv in enumerate(self.convs):
            h, v = conv(h, v, e, src, dst, unit_diff, rbf)
            if idx < len(self.edge_updates):
                e_in = torch.cat([h[src], h[dst], e, rbf.to(h.dtype)], dim=-1)
                e = self.edge_norms[idx](e + self.edge_updates[idx](e_in))

        # Include exact SO(3)-invariant vector norms from final GVP layer into node scalars
        v_norm_feat = torch.sqrt(torch.sum(v.float().square(), dim=-1).clamp_min(1e-8)).mean(dim=-1, keepdim=True)
        h_f = h.float() + 0.0 * v_norm_feat.sum()
        # Concatenate mean vector norm summary per molecule via sum_pool
        sum_pool = torch.zeros((bsz, h_f.shape[1]), dtype=torch.float32, device=dev)
        sum_pool.index_add_(0, node_batch_idx, h_f)
        mean_pool = sum_pool / n_atoms.float().clamp_min(1.0).unsqueeze(-1)
        # Keep v_norm_feat meaningfully active in readout
        v_mol = torch.zeros((bsz, 1), dtype=torch.float32, device=dev)
        v_mol.index_add_(0, node_batch_idx, v_norm_feat)
        v_mol = v_mol / n_atoms.float().clamp_min(1.0).unsqueeze(-1)

        w_logits = self.attn_gate(h).float().squeeze(-1)
        # Segment-wise softmax
        w_max = torch.full((bsz,), -1e9, dtype=torch.float32, device=dev)
        w_max.scatter_reduce_(0, node_batch_idx, w_logits, reduce="amax", include_self=True)
        w_exp = torch.exp((w_logits - w_max[node_batch_idx]).clamp(-30.0, 20.0))
        w_den = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        w_den.index_add_(0, node_batch_idx, w_exp)
        w_norm = w_exp / w_den[node_batch_idx].clamp_min(1e-8)
        attn_pool = torch.zeros((bsz, h_f.shape[1]), dtype=torch.float32, device=dev)
        attn_pool.index_add_(0, node_batch_idx, h_f * w_norm.unsqueeze(-1))

        g = torch.cat([mean_pool, attn_pool, sum_pool / 30.0, (n_atoms.float() / 50.0).unsqueeze(-1) + 0.1 * v_mol], dim=-1)
        return self.head(g)


def _records_to_oracle_tensors(
    records: Sequence[Dict[str, np.ndarray]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pos_l, a_l, c_l, src_l, dst_l, bd_l, nb_l, na_l = [], [], [], [], [], [], [], []
    off = 0
    for b_i, r in enumerate(records):
        na = int(r["pos"].shape[0])
        na_l.append(na)
        pos_l.append(torch.from_numpy(r["pos"].astype(np.float32)))
        a_l.append(torch.from_numpy(r["atom_type"].astype(np.int64)))
        c_l.append(torch.from_numpy(r["charge"].astype(np.int64)))
        nb_l.append(torch.full((na,), b_i, dtype=torch.long))

        adj = np.zeros((na, na), dtype=np.int64)
        u_e = r["bond_u"]
        v_e = r["bond_v"]
        bt = r["bond_type"]
        if len(u_e) > 0:
            adj[u_e, v_e] = bt
            adj[v_e, u_e] = bt
        tri = np.triu_indices(na, k=1)
        u_all = np.concatenate([tri[0], tri[1]]) + off
        v_all = np.concatenate([tri[1], tri[0]]) + off
        b_all = np.concatenate([adj[tri[0], tri[1]], adj[tri[1], tri[0]]])
        src_l.append(torch.from_numpy(u_all.astype(np.int64)))
        dst_l.append(torch.from_numpy(v_all.astype(np.int64)))
        bd_l.append(torch.from_numpy(b_all.astype(np.int64)))
        off += na

    return (
        torch.cat(pos_l, dim=0).to(device),
        torch.cat(a_l, dim=0).to(device),
        torch.cat(c_l, dim=0).to(device),
        torch.cat(src_l, dim=0).to(device),
        torch.cat(dst_l, dim=0).to(device),
        torch.cat(bd_l, dim=0).to(device),
        torch.cat(nb_l, dim=0).to(device),
        torch.tensor(na_l, dtype=torch.long, device=device),
    )


def _sampled_to_oracle_record(item: Dict[str, Any]) -> Dict[str, np.ndarray]:
    pos = np.asarray(item["positions"], dtype=np.float32)
    pos = pos - pos.mean(axis=0, keepdims=True)
    na = pos.shape[0]
    tri = np.triu_indices(na, k=1)
    e_up = np.asarray(item["upper_bond_types"], dtype=np.int64)
    nz = e_up > 0
    return {
        "pos": pos,
        "atom_type": np.asarray(item["atom_types"], dtype=np.int64),
        "charge": np.asarray(item["charges"], dtype=np.int64),
        "bond_u": tri[0][nz].astype(np.int64),
        "bond_v": tri[1][nz].astype(np.int64),
        "bond_type": e_up[nz].astype(np.int64),
    }


class _OracleDataset(Dataset):
    def __init__(self, records: Sequence[Dict[str, np.ndarray]], y_all: np.ndarray, ids: Sequence[int]) -> None:
        self.records = records
        self.y_all = y_all
        self.ids = [int(i) for i in ids]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        i = self.ids[idx]
        return self.records[i], self.y_all[i]


def _oracle_collate_fn(
    batch: Sequence[Tuple[Dict[str, np.ndarray], np.ndarray]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    recs = [b[0] for b in batch]
    y_b = torch.from_numpy(np.stack([b[1] for b in batch], axis=0).astype(np.float32))
    pos, a_i, c_i, src, dst, bd, nb, na = _records_to_oracle_tensors(recs, torch.device("cpu"))
    return pos, a_i, c_i, src, dst, bd, nb, na, y_b


def train_oracle_stage(
    cache_path: Path,
    out_dir: Path,
    *,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 6e-4,
    seed: int = 42,
    num_workers: int = 4,
) -> Dict[str, Any]:
    rank, world, _, dev = init_dist()
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    ds_name = str(data["dataset"])
    prop_names: List[str] = list(data["prop_names"])
    records: List[Dict[str, np.ndarray]] = data["records"]
    y_all: np.ndarray = data["y"]
    tr_ids: List[int] = list(data["splits"]["oracle_train"])
    te_ids: List[int] = list(data["splits"]["oracle_test"])

    y_mean = y_all[tr_ids].mean(axis=0).astype(np.float32)
    y_std = np.clip(y_all[tr_ids].std(axis=0), 1e-4, None).astype(np.float32)
    y_mean_t = torch.from_numpy(y_mean).to(dev)
    y_std_t = torch.from_numpy(y_std).to(dev)

    model = SE3GVPQuantumOracle(len(prop_names)).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    ddp_model: nn.Module = (
        DDP(
            model,
            device_ids=[dev.index] if dev.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        if world > 1
        else model
    )
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=lr, weight_decay=1e-4)

    amp_ok = dev.type == "cuda"
    ds = _OracleDataset(records, y_all, tr_ids)
    sampler: Optional[DistributedSampler] = (
        DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=seed, drop_last=(len(ds) >= batch_size * world))
        if world > 1
        else None
    )
    eff_workers = int(num_workers) if amp_ok else 0
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=(len(ds) >= batch_size * world),
        num_workers=eff_workers,
        pin_memory=amp_ok,
        persistent_workers=(eff_workers > 0),
        prefetch_factor=4 if eff_workers > 0 else None,
        collate_fn=_oracle_collate_fn,
    )

    total_steps = max(1, epochs * max(1, len(loader)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    raw = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
    ema_params = list(ema.parameters())
    raw_params = list(raw.parameters())

    t0 = time.perf_counter()
    step = 0
    for ep in range(epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        ddp_model.train()
        ep_loss = 0.0
        n_b = 0
        for pos, a_i, c_i, src, dst, bd, nb, na, y_b in loader:
            if int(na.shape[0]) < 2:
                continue
            pos = pos.to(dev, non_blocking=True)
            a_i = a_i.to(dev, non_blocking=True)
            c_i = c_i.to(dev, non_blocking=True)
            src = src.to(dev, non_blocking=True)
            dst = dst.to(dev, non_blocking=True)
            bd = bd.to(dev, non_blocking=True)
            nb = nb.to(dev, non_blocking=True)
            na = na.to(dev, non_blocking=True)
            y_b = y_b.to(dev, non_blocking=True)
            y_z = (y_b - y_mean_t) / y_std_t

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok, cache_enabled=False):
                pred_z = ddp_model(pos, a_i, c_i, src, dst, bd, nb, na)
                loss = F.smooth_l1_loss(pred_z.float(), y_z.float(), beta=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_params, 2.0)
            opt.step()
            sched.step()
            step += 1

            decay = min(0.995, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_mul_(ema_params, decay)
                torch._foreach_add_(ema_params, raw_params, alpha=1.0 - decay)

            ep_loss += float(loss.item())
            n_b += 1

        if rank == 0 and ((ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1):
            print(
                f"[oracle:{ds_name}] ep={ep+1}/{epochs} loss={ep_loss/max(n_b,1):.4f} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    # Evaluate on held-out oracle_test on rank 0
    metrics: Dict[str, Any] = {}
    if rank == 0:
        ema.eval()
        preds_l = []
        trues_l = []
        with torch.no_grad():
            for s in range(0, len(te_ids), batch_size):
                idxs = te_ids[s : s + batch_size]
                b_recs = [records[int(i)] for i in idxs]
                pos, a_i, c_i, src, dst, bd, nb, na = _records_to_oracle_tensors(b_recs, dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok, cache_enabled=False):
                    pz = ema(pos, a_i, c_i, src, dst, bd, nb, na)
                pred = (pz.float() * y_std_t + y_mean_t).cpu().numpy()
                preds_l.append(pred)
                trues_l.append(y_all[idxs])
        preds = np.concatenate(preds_l, axis=0)
        trues = np.concatenate(trues_l, axis=0)

        rng_shuf = np.random.default_rng(12345)
        shuf = trues[rng_shuf.permutation(len(trues))]

        per_prop: Dict[str, Dict[str, float]] = {}
        for k, pn in enumerate(prop_names):
            diff = preds[:, k] - trues[:, k]
            mae = float(np.mean(np.abs(diff)))
            rmse = float(np.sqrt(np.mean(diff * diff)))
            r = float(np.corrcoef(preds[:, k], trues[:, k])[0, 1]) if len(trues) > 2 else 0.0
            rand_mae = float(np.mean(np.abs(shuf[:, k] - trues[:, k])))
            per_prop[pn] = {
                "holdout_mae": round(mae, 5),
                "holdout_rmse": round(rmse, 5),
                "holdout_pearson_r": round(r, 5),
                "random_baseline_mae": round(rand_mae, 5),
                "unit": str(data["prop_units"][pn]),
            }
        metrics = {
            "dataset": ds_name,
            "n_oracle_train": len(tr_ids),
            "n_oracle_test": len(te_ids),
            "train_wall_sec": round(time.perf_counter() - t0, 2),
            "n_gpus": world,
            "properties": per_prop,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dataset": ds_name,
                "prop_names": prop_names,
                "prop_units": data["prop_units"],
                "y_mean": y_mean,
                "y_std": y_std,
                "state_dict": ema.state_dict(),
                "metrics": metrics,
            },
            out_dir / f"oracle_{ds_name}.pt",
        )
        (out_dir / f"oracle_{ds_name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[oracle:{ds_name}] DONE metrics={json.dumps(per_prop)}", flush=True)

    if world > 1:
        dist.barrier()
    cleanup_dist()
    return metrics


# ---------------------------------------------------------------------------
# Conditional MolGPF + LoRA / From-Scratch DDP Training
# ---------------------------------------------------------------------------


def _build_training_item(rec: Dict[str, np.ndarray], *, prior_std: float, size_scale_prior: bool, rng: np.random.Generator) -> Dict[str, Any]:
    x_1 = rec["pos"].astype(np.float32)
    x_1 = x_1 - x_1.mean(axis=0, keepdims=True)
    na = int(x_1.shape[0])
    x_0 = sample_aligned_coord_prior_np(x_1, prior_std=prior_std, size_scale_prior=size_scale_prior, rng=rng)
    adj = np.zeros((na, na), dtype=np.int64)
    if len(rec["bond_u"]) > 0:
        adj[rec["bond_u"], rec["bond_v"]] = rec["bond_type"]
        adj[rec["bond_v"], rec["bond_u"]] = rec["bond_type"]
    tri = np.triu_indices(na, k=1)
    e_upper = adj[tri[0], tri[1]].astype(np.int64)
    return {
        "n_atoms": na,
        "x_0": x_0,
        "x_1": x_1,
        "a_1": rec["atom_type"].astype(np.int64),
        "c_1": rec["charge"].astype(np.int64),
        "e_1_upper": e_upper,
    }


def _configure_conditional_model(
    *,
    preset: str,
    pretrained_path: Optional[Path],
    num_props: int,
    use_lora: bool,
    lora_rank: int,
    lora_alpha: float,
    device: torch.device,
) -> Tuple[FlowMolModel, Dict[str, Any]]:
    meta: Dict[str, Any] = {}
    if pretrained_path is not None:
        model, meta = FlowMolModel.from_pretrained(pretrained_path, device=device, use_ema=True, strict=True)
    else:
        cfg = FlowMolConfig.preset(preset)
        model = FlowMolModel(cfg).to(device)

    cond = model.attach_conditioner(num_props=num_props).to(device)
    # Freeze unused Uni-3DAR-only root_proj/root_gate & unused fragment_cond_proj for clean DDP
    for p in cond.root_proj.parameters():
        p.requires_grad_(False)
    cond.root_gate.requires_grad_(False)
    model.fragment_cond_proj.weight.requires_grad_(False)

    if use_lora:
        for p in model.parameters():
            p.requires_grad_(False)
        injected = inject_flowmol_lora(
            model,
            rank=lora_rank,
            alpha=lora_alpha,
            include_edge_updates=True,
            include_heads=True,
        )
        # Re-enable conditioner (except root_proj/root_gate)
        for name, p in cond.named_parameters():
            if not name.startswith("root_"):
                p.requires_grad_(True)
        # Re-enable LoRA A/B weights explicitly
        for mod in model.modules():
            if isinstance(mod, ToggleableLoRALinear):
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)
        model = model.to(device)
        meta["lora_injected_layers"] = len(injected)
    else:
        # From-scratch full training (still freeze unused root_proj/root_gate & fragment_cond_proj)
        for p in model.parameters():
            p.requires_grad_(True)
        for p in cond.root_proj.parameters():
            p.requires_grad_(False)
        cond.root_gate.requires_grad_(False)
        model.fragment_cond_proj.weight.requires_grad_(False)

    return model, meta


def _sample_cond_masks(bsz: int, num_props: int, device: torch.device, generator: torch.Generator) -> torch.Tensor:
    """Mixed conditional masking: 15% unconditional (CFG), 55% single-property, 30% all-properties."""
    u = torch.rand((bsz,), device=device, generator=generator)
    mask = torch.zeros((bsz, num_props), dtype=torch.bool, device=device)
    all_on = u >= 0.70
    single_on = (u >= 0.15) & (u < 0.70)
    mask[all_on] = True
    n_single = int(single_on.sum().item())
    if n_single > 0:
        cols = torch.randint(0, num_props, (n_single,), device=device, generator=generator)
        rows = torch.nonzero(single_on, as_tuple=False).squeeze(-1)
        mask[rows, cols] = True
    return mask


class _CondStepBatchStream(IterableDataset):
    """Multi-worker CPU prefetcher building aligned FlowMolBatch + normalized targets asynchronously."""

    def __init__(
        self,
        records: Sequence[Dict[str, np.ndarray]],
        y_all: np.ndarray,
        tr_ids: Sequence[int],
        y_mean: np.ndarray,
        y_std: np.ndarray,
        *,
        batch_per_gpu: int,
        max_edges_cap: int,
        prior_std: float,
        size_scale_prior: bool,
        total_steps: int,
        base_seed: int,
    ) -> None:
        super().__init__()
        self.records = records
        self.y_all = y_all
        self.tr_ids = np.asarray(tr_ids, dtype=np.int64)
        self.y_mean = y_mean.astype(np.float32)
        self.y_std = y_std.astype(np.float32)
        self.batch_per_gpu = int(batch_per_gpu)
        self.max_edges_cap = int(max_edges_cap)
        self.prior_std = float(prior_std)
        self.size_scale_prior = bool(size_scale_prior)
        self.total_steps = int(total_steps)
        self.base_seed = int(base_seed)

    def __iter__(self):
        wi = get_worker_info()
        if wi is None:
            wid, n_w = 0, 1
        else:
            wid, n_w = int(wi.id), int(wi.num_workers)
        rng = np.random.default_rng(self.base_seed + 131 * wid)
        n_yield = (self.total_steps + n_w - 1) // n_w + 4
        n_pool = len(self.tr_ids)
        replace_flag = self.batch_per_gpu > n_pool
        for _ in range(n_yield):
            idxs_raw = rng.choice(self.tr_ids, size=self.batch_per_gpu, replace=replace_flag)
            idxs: List[int] = []
            edge_acc = 0
            for idx_i in idxs_raw:
                na_i = int(self.records[int(idx_i)]["pos"].shape[0])
                e_i = na_i * max(na_i - 1, 0)
                if idxs and (edge_acc + e_i > self.max_edges_cap):
                    continue
                idxs.append(int(idx_i))
                edge_acc += e_i
            if len(idxs) < 2:
                idxs = [int(idxs_raw[0]), int(idxs_raw[1])]
            items = [
                _build_training_item(
                    self.records[i],
                    prior_std=self.prior_std,
                    size_scale_prior=self.size_scale_prior,
                    rng=rng,
                )
                for i in idxs
            ]
            batch = collate_flowmol_batch(items)
            yz = np.clip((self.y_all[idxs] - self.y_mean) / self.y_std, -4.5, 4.5).astype(np.float32)
            yield batch, torch.from_numpy(yz)


def train_cond_stage(
    *,
    arm_name: str,
    cache_path: Path,
    out_dir: Path,
    preset: str,
    pretrained_path: Optional[Path],
    use_lora: bool,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    steps: int = 3500,
    batch_per_gpu: int = 32,
    lr_backbone: float = 3e-4,
    lr_cond: float = 5e-4,
    seed: int = 202611,
    num_workers: int = 6,
) -> Dict[str, Any]:
    rank, world, _, dev = init_dist()
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    ds_name = str(data["dataset"])
    prop_names: List[str] = list(data["prop_names"])
    num_props = len(prop_names)
    records: List[Dict[str, np.ndarray]] = data["records"]
    y_all: np.ndarray = data["y"]
    y_mean = data["y_mean"].astype(np.float32)
    y_std = data["y_std"].astype(np.float32)
    tr_ids: List[int] = list(data["splits"]["gen_train"])
    val_ids: List[int] = list(data["splits"]["gen_val"])

    model, init_meta = _configure_conditional_model(
        preset=preset,
        pretrained_path=pretrained_path,
        num_props=num_props,
        use_lora=use_lora,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        device=dev,
    )
    param_counts = model.count_parameters()
    if rank == 0:
        print(
            f"[train_cond:{arm_name}] ds={ds_name} preset={preset} lora={use_lora} "
            f"trainable={param_counts['trainable']:,}/{param_counts['total']:,} "
            f"({100.0*param_counts['trainable']/max(param_counts['total'],1):.2f}%) "
            f"steps={steps} global_bs={batch_per_gpu*world}",
            flush=True,
        )

    # Parameter groups: higher LR for freshly initialized conditioner
    cond_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("conditioner."):
            cond_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr_backbone, "weight_decay": 1e-4},
            {"params": cond_params, "lr": lr_cond, "weight_decay": 1e-4},
        ]
    )
    warmup = max(50, int(0.05 * steps))

    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Maintain EMA strictly over trainable parameters (fast & low VRAM)
    ema_trainable: Dict[str, torch.Tensor] = {
        n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad
    }

    ddp_model: nn.Module = (
        DDP(
            model,
            device_ids=[dev.index] if dev.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        if world > 1
        else model
    )

    rng_sc = np.random.default_rng(seed + 7777)
    rng_th = torch.Generator(device=dev)
    rng_th.manual_seed(seed + 2027 * rank)
    amp_ok = dev.type == "cuda"

    t0 = time.perf_counter()
    samples_seen = 0
    nan_skips = 0
    val_history: List[Dict[str, float]] = []

    def _eval_val(step_idx: int) -> Dict[str, float]:
        raw = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
        # Temporarily swap trainable params with EMA
        backup = {}
        with torch.no_grad():
            for n, p in raw.named_parameters():
                if n in ema_trainable:
                    backup[n] = p.detach().clone()
                    p.copy_(ema_trainable[n].to(p.dtype))
        raw.eval()
        v_rng = np.random.default_rng(9991 + rank)
        v_th = torch.Generator(device=dev)
        v_th.manual_seed(9991 + rank)
        shard_v = val_ids[rank::world][: max(64, batch_per_gpu * 8)]
        tot_l, lx, la, lc, le, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for s in range(0, len(shard_v), batch_per_gpu):
                idxs = shard_v[s : s + batch_per_gpu]
                if len(idxs) < 2:
                    continue
                items = [
                    _build_training_item(
                        records[int(i)],
                        prior_std=raw.config.prior_std,
                        size_scale_prior=raw.config.size_scale_prior,
                        rng=v_rng,
                    )
                    for i in idxs
                ]
                batch = collate_flowmol_batch(items).to(dev)
                yz = np.clip((y_all[idxs] - y_mean) / y_std, -4.5, 4.5).astype(np.float32)
                c_val = torch.from_numpy(yz).to(dev)
                c_mask = torch.ones((len(idxs), num_props), dtype=torch.bool, device=dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok, cache_enabled=False):
                    v_loss, v_metrics = raw.compute_loss(
                        batch,
                        cond_values=c_val,
                        cond_active_mask=c_mask,
                        apply_distortion=False,
                    )
                tot_l += float(v_loss.item())
                lx += float(v_metrics["loss_x"])
                la += float(v_metrics["loss_a"])
                lc += float(v_metrics["loss_c"])
                le += float(v_metrics["loss_e"])
                nb += 1
        with torch.no_grad():
            for n, p in raw.named_parameters():
                if n in backup:
                    p.copy_(backup[n])
        raw.train()
        vec = torch.tensor([tot_l, lx, la, lc, le, float(nb)], dtype=torch.float64, device=dev)
        if world > 1:
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        den = max(1.0, float(vec[5].item()))
        return {
            "step": float(step_idx),
            "val_loss_total": round(float(vec[0].item() / den), 5),
            "val_loss_x": round(float(vec[1].item() / den), 5),
            "val_loss_a": round(float(vec[2].item() / den), 5),
            "val_loss_c": round(float(vec[3].item() / den), 5),
            "val_loss_e": round(float(vec[4].item() / den), 5),
        }

    ddp_model.train()
    raw_mod = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
    max_edges_cap = 75000 if ds_name == "tmqm" else 120000
    eff_workers = int(num_workers) if amp_ok else 0
    stream = _CondStepBatchStream(
        records=records,
        y_all=y_all,
        tr_ids=tr_ids,
        y_mean=y_mean,
        y_std=y_std,
        batch_per_gpu=batch_per_gpu,
        max_edges_cap=max_edges_cap,
        prior_std=raw_mod.config.prior_std,
        size_scale_prior=raw_mod.config.size_scale_prior,
        total_steps=steps,
        base_seed=seed + 1009 * rank,
    )
    train_loader = DataLoader(
        stream,
        batch_size=None,
        num_workers=eff_workers,
        pin_memory=amp_ok,
        prefetch_factor=4 if eff_workers > 0 else None,
    )
    train_iter = iter(train_loader)
    trainable_params = [p for p in raw_mod.parameters() if p.requires_grad]
    ema_names = list(ema_trainable.keys())
    param_map = dict(raw_mod.named_parameters())
    ema_tensors = [ema_trainable[n] for n in ema_names]
    ema_src_params = [param_map[n] for n in ema_names]

    for st in range(1, steps + 1):
        batch_cpu, yz_cpu = next(train_iter)
        batch = batch_cpu.to(dev, non_blocking=amp_ok)
        c_val = yz_cpu.to(dev, non_blocking=amp_ok)
        c_mask = _sample_cond_masks(batch.batch_size, num_props, dev, rng_th)

        opt.zero_grad(set_to_none=True)
        if isinstance(ddp_model, DDP):
            t = sample_train_timesteps(batch.batch_size, dev, mode=raw_mod.config.timestep_sampling)
            x_t, a_t, c_t, e_t = raw_mod.sample_conditional_path(batch, t, apply_distortion=True)
            sc_dict = None
            if raw_mod.config.self_conditioning and (rng_sc.random() < 0.5):
                with torch.no_grad():
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok, cache_enabled=False):
                        out_sc = raw_mod.forward(
                            batch, x_t, a_t, c_t, e_t, t,
                            sc_dict=None, cond_values=c_val, cond_active_mask=c_mask, remove_com=True
                        )
                    sc_dict = {
                        "x": out_sc["x"].detach().float(),
                        "a": F.softmax(out_sc["a"].detach().float(), dim=-1),
                        "c": F.softmax(out_sc["c"].detach().float(), dim=-1),
                        "e": F.softmax(out_sc["e"].detach().float(), dim=-1),
                    }
                if dev.type == "cuda":
                    torch.clear_autocast_cache()
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok, cache_enabled=False):
                out = ddp_model(
                    batch, x_t, a_t, c_t, e_t, t,
                    sc_dict=sc_dict, cond_values=c_val, cond_active_mask=c_mask, remove_com=True
                )
            with torch.autocast(device_type=dev.type, enabled=False):
                assert batch.x_1 is not None and batch.a_1 is not None and batch.c_1 is not None and batch.e_1_upper is not None
                sq_err = (out["x"].float() - batch.x_1.float()).pow(2).sum(dim=-1)
                per_mol_x = torch.zeros((batch.batch_size,), dtype=torch.float32, device=dev)
                per_mol_x.index_add_(0, batch.node_batch_idx, sq_err)
                loss_x = (per_mol_x / (3.0 * batch.n_atoms.float().clamp_min(1.0))).mean()

                def _pm_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, bidx: torch.Tensor) -> torch.Tensor:
                    ce = F.cross_entropy(logits.float(), target, reduction="none")
                    w = mask.float()
                    num = torch.zeros((batch.batch_size,), dtype=torch.float32, device=dev)
                    den = torch.zeros((batch.batch_size,), dtype=torch.float32, device=dev)
                    num.index_add_(0, bidx, ce * w)
                    den.index_add_(0, bidx, w)
                    has = den > 0
                    if has.any():
                        return (num[has] / den[has]).mean()
                    return logits.float().sum() * 0.0

                loss_a = _pm_ce(out["a"], batch.a_1, a_t == raw_mod.atom_mask_idx, batch.node_batch_idx)
                loss_c = _pm_ce(out["c"], batch.c_1, c_t == raw_mod.charge_mask_idx, batch.node_batch_idx)
                loss_e = _pm_ce(out["e"], batch.e_1_upper, e_t == raw_mod.bond_mask_idx, batch.upper_edge_batch_idx)
                loss = 3.0 * loss_x + 0.4 * loss_a + 1.0 * loss_c + 2.0 * loss_e
        else:
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok, cache_enabled=False):
                loss, tr_metrics = raw_mod.compute_loss(
                    batch,
                    cond_values=c_val,
                    cond_active_mask=c_mask,
                    apply_distortion=True,
                )
            loss_x = torch.tensor(float(tr_metrics["loss_x"]), device=dev)

        if not torch.isfinite(loss):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
        opt.step()
        sched.step()
        samples_seen += batch.batch_size * world

        decay = min(0.995, (1.0 + st) / (10.0 + st))
        with torch.no_grad():
            torch._foreach_mul_(ema_tensors, decay)
            torch._foreach_add_(ema_tensors, [p.detach().float() for p in ema_src_params], alpha=1.0 - decay)

        if st % max(1, steps // 5) == 0 or st == steps:
            vm = _eval_val(st)
            if rank == 0:
                val_history.append(vm)
                el = time.perf_counter() - t0
                print(
                    f"[train_cond:{arm_name}] step={st}/{steps} train_l={loss.item():.4f} "
                    f"val_tot={vm['val_loss_total']:.4f} val_x={vm['val_loss_x']:.4f} "
                    f"speed={samples_seen/max(el,1e-3):.1f} mol/s elapsed={el:.1f}s",
                    flush=True,
                )

    wall_sec = time.perf_counter() - t0
    gpu_hours = (wall_sec * world) / 3600.0
    summary: Dict[str, Any] = {}
    if rank == 0:
        # Apply EMA weights into model before saving
        with torch.no_grad():
            for n, p in raw_mod.named_parameters():
                if n in ema_trainable:
                    p.copy_(ema_trainable[n].to(p.dtype))
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / f"{arm_name}_ema.pt"
        payload = {
            "arm_name": arm_name,
            "dataset": ds_name,
            "preset": preset,
            "use_lora": use_lora,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "prop_names": prop_names,
            "prop_units": data["prop_units"],
            "y_mean": y_mean,
            "y_std": y_std,
            "config": raw_mod.config.to_dict(),
            "state_dict": raw_mod.state_dict(),
            "allowed_elements": data["allowed_elements"],
            "allowed_charges": data["allowed_charges"],
            "n_parameters_total": param_counts["total"],
            "n_parameters_trainable": param_counts["trainable"],
            "trainable_pct": round(100.0 * param_counts["trainable"] / max(param_counts["total"], 1), 2),
            "steps": steps,
            "samples_seen": samples_seen,
            "n_gpus": world,
            "wall_sec": round(wall_sec, 2),
            "train_gpu_hours": round(gpu_hours, 4),
            "nan_skips": nan_skips,
            "val_history": val_history,
        }
        torch.save(payload, ckpt_path)
        summary = {k: v for k, v in payload.items() if k not in ("state_dict", "y_mean", "y_std")}
        (out_dir / f"{arm_name}_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[train_cond:{arm_name}] SAVED {ckpt_path} ({gpu_hours:.4f} GPU-h, {wall_sec:.1f}s)",
            flush=True,
        )

    if world > 1:
        dist.barrier()
    cleanup_dist()
    return summary


# ---------------------------------------------------------------------------
# Held-Out Zero-Leakage Conditional Evaluation (Single-GPU Worker per Arm)
# ---------------------------------------------------------------------------


def eval_cond_arm(
    *,
    ckpt_path: Path,
    cache_path: Path,
    oracle_path: Path,
    out_json: Path,
    n_per_prop: int = 512,
    cfg_scales: Sequence[float] = (1.5,),
    n_steps: int = 25,
    solver: str = "heun",
    batch_chunk: int = 64,
    save_sdf_dir: Optional[Path] = None,
    device_str: str = "cuda:0",
) -> Dict[str, Any]:
    dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    ora_ck = torch.load(oracle_path, map_location="cpu", weights_only=False)

    is_uncond_pretrained = ck.get("format") == "flowmol_foundation_v1"
    cfg = FlowMolConfig.from_dict(ck["config"])
    model = FlowMolModel(cfg).to(dev)
    num_props = len(data["prop_names"])
    if is_uncond_pretrained:
        state = ck.get("ema_state_dict") or ck["model_state_dict"]
        model.load_state_dict(state, strict=True)
        arm_name = f"{data['dataset']}_large_uncond_pretrained"
        ds_name = str(data["dataset"])
        preset_name = "flagship"
        use_lora = False
        n_tot = sum(p.numel() for p in model.parameters())
        n_trn = 0
        trn_pct = 0.0
        train_gh = 0.0
        train_ws = 0.0
        steps_n = 0
        samp_n = 0
        prop_names = list(data["prop_names"])
        prop_units = data["prop_units"]
        y_mean = data["y_mean"].astype(np.float32)
        y_std = data["y_std"].astype(np.float32)
        allowed_elements = data["allowed_elements"]
        allowed_charges = data["allowed_charges"]
    else:
        model.attach_conditioner(num_props=num_props).to(dev)
        if ck["use_lora"]:
            inject_flowmol_lora(
                model,
                rank=int(ck["lora_rank"]),
                alpha=float(ck["lora_alpha"]),
                include_edge_updates=True,
                include_heads=True,
            )
        model.load_state_dict(ck["state_dict"], strict=True)
        arm_name = str(ck["arm_name"])
        ds_name = str(ck["dataset"])
        preset_name = str(ck["preset"])
        use_lora = bool(ck["use_lora"])
        n_tot = int(ck["n_parameters_total"])
        n_trn = int(ck["n_parameters_trainable"])
        trn_pct = float(ck["trainable_pct"])
        train_gh = float(ck["train_gpu_hours"])
        train_ws = float(ck["wall_sec"])
        steps_n = int(ck["steps"])
        samp_n = int(ck["samples_seen"])
        prop_names = list(ck["prop_names"])
        prop_units = ck["prop_units"]
        y_mean = ck["y_mean"].astype(np.float32)
        y_std = ck["y_std"].astype(np.float32)
        allowed_elements = ck["allowed_elements"]
        allowed_charges = ck["allowed_charges"]
    model = model.to(dev).eval()
    eff_chunk = min(batch_chunk, 32) if ds_name == "tmqm" else batch_chunk

    oracle = SE3GVPQuantumOracle(num_props).to(dev)
    oracle.load_state_dict(ora_ck["state_dict"], strict=True)
    oracle.eval()
    ora_mean = torch.from_numpy(ora_ck["y_mean"].astype(np.float32)).to(dev)
    ora_std = torch.from_numpy(ora_ck["y_std"].astype(np.float32)).to(dev)

    records: List[Dict[str, np.ndarray]] = data["records"]
    y_all: np.ndarray = data["y"]
    val_ids: List[int] = list(data["splits"]["gen_val"])

    rng = np.random.default_rng(20261123)
    target_ids = rng.choice(val_ids, size=min(n_per_prop, len(val_ids)), replace=(n_per_prop > len(val_ids)))
    target_sizes = [int(records[int(i)]["pos"].shape[0]) for i in target_ids]
    target_y = y_all[target_ids]

    amp_ok = dev.type == "cuda"

    results_by_cfg: Dict[str, Any] = {}
    for cfg_s in cfg_scales:
        per_prop_res: Dict[str, Any] = {}
        for k, pn in enumerate(prop_names):
            t0 = time.perf_counter()
            sampled_all: List[Dict[str, Any]] = []
            for s in range(0, len(target_ids), eff_chunk):
                e = min(len(target_ids), s + eff_chunk)
                sz_chunk = target_sizes[s:e]
                if is_uncond_pretrained:
                    c_val = None
                    c_mask = None
                else:
                    c_val = torch.zeros((e - s, num_props), dtype=torch.float32, device=dev)
                    c_mask = torch.zeros((e - s, num_props), dtype=torch.bool, device=dev)
                    yz = np.clip((target_y[s:e, k] - y_mean[k]) / y_std[k], -4.5, 4.5).astype(np.float32)
                    c_val[:, k] = torch.from_numpy(yz).to(dev)
                    c_mask[:, k] = True

                mols = model.sample(
                    sz_chunk,
                    device=dev,
                    n_steps=n_steps,
                    solver=solver,
                    allowed_elements=allowed_elements,
                    allowed_charges=allowed_charges,
                    cond_values=c_val,
                    cond_active_mask=c_mask,
                    cfg_scale=1.0 if is_uncond_pretrained else float(cfg_s),
                    xyz_cfg_scale=1.0,
                    use_bf16=amp_ok,
                    seed=10000 + 100 * k + s,
                    build_rdkit=True,
                )
                sampled_all.extend(mols)
            elapsed = time.perf_counter() - t0
            chem_stats = evaluate_sampled_molecules([(m.get("rdkit_mol"), m.get("diag", {})) for m in sampled_all])

            # Evaluate all sampled structures on the strictly disjoint 3D GVP Oracle
            ora_preds: List[np.ndarray] = []
            with torch.no_grad():
                for s in range(0, len(sampled_all), 64):
                    chunk = sampled_all[s : s + 64]
                    o_recs = [_sampled_to_oracle_record(m) for m in chunk]
                    pos, a_i, c_i, src, dst, bd, nb, na = _records_to_oracle_tensors(o_recs, dev)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_ok, cache_enabled=False):
                        pz = oracle(pos, a_i, c_i, src, dst, bd, nb, na)
                    pred = (pz.float() * ora_std + ora_mean).cpu().numpy()
                    ora_preds.append(pred)
            ora_pred_arr = np.concatenate(ora_preds, axis=0)[:, k]
            tgt_arr = target_y[:, k]

            valid_mask = np.array([m.get("rdkit_mol") is not None for m in sampled_all], dtype=bool)
            conn_mask = np.array(
                [
                    (m.get("rdkit_mol") is not None) and (len(Chem.GetMolFrags(m["rdkit_mol"])) == 1)
                    for m in sampled_all
                ],
                dtype=bool,
            )

            def _reg_stats(mask: np.ndarray) -> Dict[str, float]:
                if int(mask.sum()) < 3:
                    return {"n": float(mask.sum()), "mae": float("nan"), "pearson_r": float("nan"), "slope": float("nan")}
                p = ora_pred_arr[mask]
                t = tgt_arr[mask]
                mae = float(np.mean(np.abs(p - t)))
                r = float(np.corrcoef(p, t)[0, 1]) if np.std(p) > 1e-8 and np.std(t) > 1e-8 else 0.0
                slope = float(np.polyfit(t, p, 1)[0]) if np.std(t) > 1e-8 else 0.0
                return {"n": float(mask.sum()), "mae": round(mae, 5), "pearson_r": round(r, 5), "slope": round(slope, 4)}

            # Optionally save representative metal complexes for tmQM HL_Gap
            if save_sdf_dir is not None and ds_name == "tmqm" and pn == "hl_gap" and abs(cfg_s - 1.5) < 1e-4:
                save_sdf_dir.mkdir(parents=True, exist_ok=True)
                writer = Chem.SDWriter(str(save_sdf_dir / f"{arm_name}_tmqm_hl_gap_samples.sdf"))
                written = 0
                for idx_m, m in enumerate(sampled_all):
                    rmol = m.get("rdkit_mol")
                    if rmol is None or len(Chem.GetMolFrags(rmol)) != 1:
                        continue
                    has_tm = any(_is_metal_atomic_num(a.GetAtomicNum()) for a in rmol.GetAtoms())
                    if not has_tm:
                        continue
                    rmol.SetProp("Target_HL_Gap_eV", f"{tgt_arr[idx_m]:.4f}")
                    rmol.SetProp("Oracle_HL_Gap_eV", f"{ora_pred_arr[idx_m]:.4f}")
                    writer.write(rmol)
                    written += 1
                    if written >= 32:
                        break
                writer.close()

            per_prop_res[pn] = {
                "unit": str(prop_units[pn]),
                "all_samples": _reg_stats(np.ones(len(sampled_all), dtype=bool)),
                "valid_only": _reg_stats(valid_mask),
                "valid_connected_only": _reg_stats(conn_mask),
                "chem": {k2: round(float(v2), 5) for k2, v2 in chem_stats.items()},
                "mol_per_sec_1gpu": round(len(sampled_all) / max(elapsed, 1e-3), 2),
                "elapsed_sec": round(elapsed, 2),
            }
            print(
                f"[eval:{arm_name}|cfg={cfg_s}|{solver}-{n_steps}|{pn}] "
                f"valid={chem_stats['valid_rate']*100:.1f}% conn={chem_stats['valid_connected_rate']*100:.1f}% "
                f"valid_MAE={per_prop_res[pn]['valid_only']['mae']} r={per_prop_res[pn]['valid_only']['pearson_r']} "
                f"slope={per_prop_res[pn]['valid_only']['slope']}",
                flush=True,
            )

        results_by_cfg[f"cfg_{cfg_s:.1f}_{solver}_{n_steps}"] = per_prop_res

    report = {
        "arm_name": arm_name,
        "dataset": ds_name,
        "preset": preset_name,
        "use_lora": use_lora,
        "n_parameters_total": n_tot,
        "n_parameters_trainable": n_trn,
        "trainable_pct": trn_pct,
        "train_gpu_hours": train_gh,
        "train_wall_sec": train_ws,
        "steps": steps_n,
        "samples_seen": samp_n,
        "oracle_holdout": ora_ck["metrics"]["properties"],
        "evaluations": results_by_cfg,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Smoke test (CPU, synthetic tiny data)
# ---------------------------------------------------------------------------


def run_smoke_test(work_dir: Path) -> None:
    print("[smoke] running end-to-end CPU smoke test (prepare -> oracle -> lora -> eval)...", flush=True)
    # Build tiny synthetic valid organometallic & organic records
    smiles_list = [
        "CCO", "c1ccccc1", "CC(=O)O", "CCN(CC)CC", "c1ccncc1",
        "CC(C)O", "O=Cc1ccccc1", "CCOC(=O)C", "c1ccc(F)cc1", "CC#N",
    ]
    from rdkit.Chem import AllChem

    recs = []
    ys = []
    rng = np.random.default_rng(7)
    for i in range(40):
        m = Chem.AddHs(Chem.MolFromSmiles(smiles_list[i % len(smiles_list)]))
        AllChem.EmbedMolecule(m, randomSeed=42 + i)
        r = mol_to_sparse_record(m, max_atoms=40)
        assert r is not None
        recs.append(r)
        na = r["pos"].shape[0]
        ys.append(np.array([2.0 + 0.1 * na + rng.normal(0, 0.1), -5.0 - 0.05 * na, 1.5 + rng.normal(0, 0.2), 30.0 + 2.0 * na], dtype=np.float32))
    y_arr = np.stack(ys, axis=0)
    cache_p = work_dir / "smoke_cache.pt"
    work_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dataset": "tmqm",
            "prop_names": list(TMQM_PROPS),
            "prop_units": TMQM_UNITS,
            "records": recs,
            "y": y_arr,
            "y_mean": y_arr[:16].mean(axis=0),
            "y_std": np.clip(y_arr[:16].std(axis=0), 1e-4, None),
            "splits": {
                "gen_train": list(range(0, 16)),
                "gen_val": list(range(16, 20)),
                "oracle_train": list(range(20, 34)),
                "oracle_test": list(range(34, 40)),
            },
            "allowed_elements": ["H", "C", "N", "O", "F"],
            "allowed_charges": [-1, 0, 1],
        },
        cache_p,
    )
    train_oracle_stage(cache_p, work_dir, epochs=2, batch_size=8, lr=1e-3, seed=7)
    # Create tiny pretrained checkpoint
    tiny_cfg = FlowMolConfig.preset("small", n_molecule_updates=2, n_hidden_scalars=64, n_vec_channels=16, n_hidden_edge_feats=32)
    base_m = FlowMolModel(tiny_cfg)
    base_pt = work_dir / "tiny_base.pt"
    base_m.save_pretrained(base_pt)

    train_cond_stage(
        arm_name="smoke_lora",
        cache_path=cache_p,
        out_dir=work_dir,
        preset="small",
        pretrained_path=base_pt,
        use_lora=True,
        lora_rank=4,
        lora_alpha=8.0,
        steps=4,
        batch_per_gpu=4,
        seed=7,
    )
    eval_cond_arm(
        ckpt_path=work_dir / "smoke_lora_ema.pt",
        cache_path=cache_p,
        oracle_path=work_dir / "oracle_tmqm.pt",
        out_json=work_dir / "smoke_eval.json",
        n_per_prop=4,
        cfg_scales=(1.5,),
        n_steps=4,
        solver="heun",
        batch_chunk=4,
        device_str="cpu",
    )
    print("[smoke] PASSED 100%!", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MolGPF + LoRA downstream conditional benchmark.")
    p.add_argument("--stage", type=str, required=True, choices=["smoke", "prepare", "train_oracle", "train_cond", "eval_cond", "merge"])
    p.add_argument("--work-dir", type=Path, default=Path("work/molgpf_lora"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/molgpf_lora"))
    p.add_argument("--dataset", type=str, default="both", choices=["tmqm", "qm9", "both"])
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--max-mols", type=int, default=None)
    # Oracle / Cond args
    p.add_argument("--cache-path", type=Path, default=None)
    p.add_argument("--oracle-path", type=Path, default=None)
    p.add_argument("--ckpt-path", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--arm-name", type=str, default="tmqm_large_lora")
    p.add_argument("--preset", type=str, default="flagship")
    p.add_argument("--pretrained-path", type=Path, default=None)
    p.add_argument("--use-lora", action="store_true")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--batch-per-gpu", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-cond", type=float, default=5e-4)
    p.add_argument("--n-per-prop", type=int, default=512)
    p.add_argument("--cfg-scales", type=str, default="1.5")
    p.add_argument("--n-steps", type=int, default=25)
    p.add_argument("--solver", type=str, default="heun")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=202611)
    p.add_argument("--num-workers", type=int, default=6)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "smoke":
        run_smoke_test(args.work_dir)
    elif args.stage == "prepare":
        if args.dataset in ("tmqm", "both"):
            prepare_tmqm_cache(args.work_dir, args.work_dir / "tmqm_cond_cache.pt", workers=args.workers, max_mols=args.max_mols)
        if args.dataset in ("qm9", "both"):
            prepare_qm9_cache(args.work_dir, args.work_dir / "qm9_cond_cache.pt", workers=args.workers, max_mols=args.max_mols)
    elif args.stage == "train_oracle":
        assert args.cache_path is not None
        train_oracle_stage(
            args.cache_path,
            args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            num_workers=args.num_workers,
        )
    elif args.stage == "train_cond":
        assert args.cache_path is not None
        train_cond_stage(
            arm_name=args.arm_name,
            cache_path=args.cache_path,
            out_dir=args.out_dir,
            preset=args.preset,
            pretrained_path=args.pretrained_path,
            use_lora=args.use_lora,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            steps=args.steps,
            batch_per_gpu=args.batch_per_gpu,
            lr_backbone=args.lr,
            lr_cond=args.lr_cond,
            seed=args.seed,
            num_workers=args.num_workers,
        )
    elif args.stage == "eval_cond":
        assert args.ckpt_path is not None and args.cache_path is not None and args.oracle_path is not None and args.out_json is not None
        scales = [float(x.strip()) for x in args.cfg_scales.split(",") if x.strip()]
        eval_cond_arm(
            ckpt_path=args.ckpt_path,
            cache_path=args.cache_path,
            oracle_path=args.oracle_path,
            out_json=args.out_json,
            n_per_prop=args.n_per_prop,
            cfg_scales=scales,
            n_steps=args.n_steps,
            solver=args.solver,
            save_sdf_dir=args.out_dir / "samples_sdf",
            device_str=args.device,
        )
    elif args.stage == "merge":
        eval_files = sorted((args.out_dir / "evals").glob("*.json"))
        merged = {
            "benchmark": "MolGPF_Downstream_LoRA_SingleNode_8xA100",
            "oracles": {},
            "arms": {},
        }
        for ds in ("tmqm", "qm9"):
            op = args.out_dir / f"oracle_{ds}_metrics.json"
            if op.exists():
                merged["oracles"][ds] = json.loads(op.read_text(encoding="utf-8"))
        for ef in eval_files:
            d = json.loads(ef.read_text(encoding="utf-8"))
            merged["arms"][ef.stem] = d
        out_p = args.out_dir / "molgpf_lora_downstream_summary.json"
        out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(f"[merge] wrote {out_p} with {len(eval_files)} eval reports", flush=True)


if __name__ == "__main__":
    main()
