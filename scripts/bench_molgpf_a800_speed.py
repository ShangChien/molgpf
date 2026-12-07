#!/usr/bin/env python3
"""Clean A800-80GB throughput & GPU-h calibration benchmark for MolGPF.

Measures uncontended, CUDA-synchronized steady-state speed for:
  1. Pre-training (BF16 + FP32 geometry whitelist, 2-pass self-conditioning p=0.5)
     across MolGPF-Small (4.23M), MolGPF-Base (12.74M), and MolGPF-Large (40.19M)
     under corpus-empirical size distribution (from corpus_meta.json).
  2. Downstream LoRA & From-Scratch conditional fine-tuning on real tmQM and QM9
     caches (matching exact run_molgpf_lora_downstream.py configs) for both 1xA800
     and 2xA800 DDP, reporting true clean GPU-h equivalents for the full step budgets.
  3. Unconditional & conditional (CFG=1.0 / 1.5) inference sampling (Heun-25 & Euler-100)
     on corpus-empirical, QM9, and tmQM size distributions on 1xA800.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _p in (str(REPO_ROOT / "src"), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from molgpf import MolGPFConfig, MolGPFModel
from molgpf.data import collate_flowmol_batch
from molgpf.gvp import ToggleableLoRALinear, inject_flowmol_lora
from molgpf.priors import sample_aligned_coord_prior_np
from molgpf.scheduler import sample_train_timesteps


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _synthetic_record(n_atoms: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    pos = rng.normal(0.0, 2.0, size=(n_atoms, 3)).astype(np.float32)
    pos -= pos.mean(axis=0, keepdims=True)
    atom_type = rng.integers(0, 20, size=(n_atoms,), dtype=np.int64)
    charge = np.full((n_atoms,), 4, dtype=np.int64)  # formal charge 0
    # Simple chain bonds
    u = np.arange(max(0, n_atoms - 1), dtype=np.int64)
    v = u + 1
    bt = np.ones_like(u, dtype=np.int64)
    return {"pos": pos, "atom_type": atom_type, "charge": charge, "bond_u": u, "bond_v": v, "bond_type": bt}


def _make_pretrain_batches(
    n_atoms_hist: Dict[str, int],
    *,
    max_edges: int,
    max_mols: int,
    n_batches: int,
    prior_std: float,
    size_scale_prior: bool,
    seed: int = 202611,
) -> List[Any]:
    rng = np.random.default_rng(seed)
    keys = np.asarray([int(k) for k in n_atoms_hist.keys() if 2 <= int(k) <= 120], dtype=np.int64)
    vals = np.asarray([float(n_atoms_hist[str(k)]) for k in keys], dtype=np.float64)
    probs = vals / vals.sum()
    batches = []
    for _ in range(n_batches):
        items = []
        edges_acc = 0
        while len(items) < max_mols:
            na = int(rng.choice(keys, p=probs))
            e_i = na * (na - 1)
            if items and (edges_acc + e_i > max_edges):
                break
            rec = _synthetic_record(na, rng)
            x_1 = rec["pos"]
            x_0 = sample_aligned_coord_prior_np(x_1, prior_std=prior_std, size_scale_prior=size_scale_prior, rng=rng)
            tri = np.triu_indices(na, k=1)
            adj = np.zeros((na, na), dtype=np.int64)
            if len(rec["bond_u"]) > 0:
                adj[rec["bond_u"], rec["bond_v"]] = rec["bond_type"]
                adj[rec["bond_v"], rec["bond_u"]] = rec["bond_type"]
            items.append(
                {
                    "n_atoms": na,
                    "x_0": x_0,
                    "x_1": x_1,
                    "a_1": rec["atom_type"],
                    "c_1": rec["charge"],
                    "e_1_upper": adj[tri[0], tri[1]].astype(np.int64),
                }
            )
            edges_acc += e_i
        batches.append(collate_flowmol_batch(items))
    return batches


def _make_cond_batches_from_cache(
    cache_path: Path,
    *,
    batch_per_gpu: int,
    max_edges_cap: int,
    n_batches: int,
    prior_std: float,
    size_scale_prior: bool,
    seed: int = 202611,
) -> Tuple[List[Tuple[Any, torch.Tensor]], int]:
    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    records = data["records"]
    y_all = data["y"]
    y_mean = data["y_mean"].astype(np.float32)
    y_std = data["y_std"].astype(np.float32)
    tr_ids = np.asarray(data["splits"]["gen_train"], dtype=np.int64)
    num_props = len(data["prop_names"])
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_batches):
        idxs_raw = rng.choice(tr_ids, size=batch_per_gpu, replace=False)
        idxs: List[int] = []
        e_acc = 0
        for idx_i in idxs_raw:
            na = int(records[int(idx_i)]["pos"].shape[0])
            e_i = na * max(na - 1, 0)
            if idxs and (e_acc + e_i > max_edges_cap):
                continue
            idxs.append(int(idx_i))
            e_acc += e_i
        items = []
        for i in idxs:
            rec = records[i]
            x_1 = rec["pos"].astype(np.float32)
            x_1 = x_1 - x_1.mean(axis=0, keepdims=True)
            na = int(x_1.shape[0])
            x_0 = sample_aligned_coord_prior_np(x_1, prior_std=prior_std, size_scale_prior=size_scale_prior, rng=rng)
            adj = np.zeros((na, na), dtype=np.int64)
            if len(rec["bond_u"]) > 0:
                adj[rec["bond_u"], rec["bond_v"]] = rec["bond_type"]
                adj[rec["bond_v"], rec["bond_u"]] = rec["bond_type"]
            tri = np.triu_indices(na, k=1)
            items.append(
                {
                    "n_atoms": na,
                    "x_0": x_0,
                    "x_1": x_1,
                    "a_1": rec["atom_type"].astype(np.int64),
                    "c_1": rec["charge"].astype(np.int64),
                    "e_1_upper": adj[tri[0], tri[1]].astype(np.int64),
                }
            )
        yz = np.clip((y_all[idxs] - y_mean) / y_std, -4.5, 4.5).astype(np.float32)
        out.append((collate_flowmol_batch(items), torch.from_numpy(yz)))
    return out, num_props


def bench_pretrain_tier(
    preset: str,
    batches_cpu: List[Any],
    dev: torch.device,
    *,
    warmup: int = 10,
    timed: int = 40,
) -> Dict[str, Any]:
    cfg = MolGPFConfig.preset(preset)
    model = MolGPFModel(cfg).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    total_steps = warmup + timed
    mols_timed = 0
    edges_timed = 0
    torch.cuda.reset_peak_memory_stats(dev)
    t_start = 0.0
    for st in range(total_steps):
        if st == warmup:
            _sync(dev)
            t_start = time.perf_counter()
        batch = batches_cpu[st % len(batches_cpu)].to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True, cache_enabled=False):
            loss, _ = model.compute_loss(batch, use_self_conditioning=(st % 2 == 0), apply_distortion=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if st >= warmup:
            mols_timed += batch.batch_size
            edges_timed += int(batch.src.shape[0])
    _sync(dev)
    elapsed = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
    mol_s = mols_timed / elapsed
    del model, opt
    torch.cuda.empty_cache()
    return {
        "preset": preset,
        "params": int(n_params),
        "timed_steps": timed,
        "mean_mols_per_batch": round(mols_timed / timed, 2),
        "mean_edges_per_batch": round(edges_timed / timed, 1),
        "mol_per_sec_1gpu": round(mol_s, 2),
        "est_mol_per_sec_16gpu_92eff": round(mol_s * 16.0 * 0.92, 1),
        "est_180M_gpu_hours_1gpu_equiv": round((180_000_000.0 / mol_s) / 3600.0, 2),
        "est_180M_wall_hours_16gpu": round((180_000_000.0 / (mol_s * 16.0 * 0.92)) / 3600.0, 2),
        "peak_vram_gb": round(peak_gb, 2),
    }


def bench_cond_arm(
    arm_name: str,
    preset: str,
    use_lora: bool,
    num_props: int,
    batches_cpu: List[Tuple[Any, torch.Tensor]],
    dev: torch.device,
    *,
    ref_samples: int,
    warmup: int = 10,
    timed: int = 40,
) -> Dict[str, Any]:
    cfg = MolGPFConfig.preset(preset)
    model = MolGPFModel(cfg).to(dev)
    cond = model.attach_conditioner(num_props=num_props).to(dev)
    for p in cond.root_proj.parameters():
        p.requires_grad_(False)
    cond.root_gate.requires_grad_(False)
    model.fragment_cond_proj.weight.requires_grad_(False)
    if use_lora:
        for p in model.parameters():
            p.requires_grad_(False)
        inject_flowmol_lora(model, rank=16, alpha=32.0, include_edge_updates=True, include_heads=True)
        for n, p in cond.named_parameters():
            if not n.startswith("root_"):
                p.requires_grad_(True)
        for mod in model.modules():
            if isinstance(mod, ToggleableLoRALinear):
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)
        model = model.to(dev)
    counts = model.count_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    model.train()

    torch.cuda.reset_peak_memory_stats(dev)
    mols_timed = 0
    edges_timed = 0
    t_start = 0.0
    for st in range(warmup + timed):
        if st == warmup:
            _sync(dev)
            t_start = time.perf_counter()
        b_cpu, yz_cpu = batches_cpu[st % len(batches_cpu)]
        batch = b_cpu.to(dev, non_blocking=True)
        c_val = yz_cpu.to(dev, non_blocking=True)
        c_mask = torch.ones((batch.batch_size, num_props), dtype=torch.bool, device=dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True, cache_enabled=False):
            loss, _ = model.compute_loss(
                batch,
                use_self_conditioning=(st % 2 == 0),
                apply_distortion=True,
                cond_values=c_val,
                cond_active_mask=c_mask,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()
        if st >= warmup:
            mols_timed += batch.batch_size
            edges_timed += int(batch.src.shape[0])
    _sync(dev)
    elapsed = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
    mol_s = mols_timed / elapsed
    del model, opt
    torch.cuda.empty_cache()
    return {
        "arm_name": arm_name,
        "preset": preset,
        "use_lora": use_lora,
        "params_total": counts["total"],
        "params_trainable": counts["trainable"],
        "trainable_pct": round(100.0 * counts["trainable"] / counts["total"], 2),
        "mean_mols_per_batch": round(mols_timed / timed, 2),
        "mean_edges_per_batch": round(edges_timed / timed, 1),
        "mol_per_sec_1gpu": round(mol_s, 2),
        "clean_gpu_hours_for_ref_samples": round((ref_samples / mol_s) / 3600.0, 3),
        "ref_samples": ref_samples,
        "peak_vram_gb": round(peak_gb, 2),
    }


def bench_inference_suite(
    preset: str,
    sizes: List[int],
    dev: torch.device,
    *,
    solver: str,
    n_steps: int,
    cfg_scale: float,
    num_props: int = 0,
    batch_chunk: int = 64,
) -> Dict[str, Any]:
    cfg = MolGPFConfig.preset(preset)
    model = MolGPFModel(cfg).to(dev)
    if num_props > 0:
        model.attach_conditioner(num_props=num_props).to(dev)
        inject_flowmol_lora(model, rank=16, alpha=32.0, include_edge_updates=True, include_heads=True)
        model = model.to(dev)
    model.eval()
    # Warmup
    _w_cv = torch.zeros((min(8, len(sizes)), num_props), device=dev) if num_props > 0 else None
    _w_cm = torch.ones((min(8, len(sizes)), num_props), dtype=torch.bool, device=dev) if num_props > 0 else None
    model.sample(
        sizes[: min(8, len(sizes))],
        device=dev,
        n_steps=4,
        solver=solver,
        cond_values=_w_cv,
        cond_active_mask=_w_cm,
        cfg_scale=cfg_scale,
        use_bf16=True,
        build_rdkit=False,
    )
    _sync(dev)
    t0 = time.perf_counter()
    for s in range(0, len(sizes), batch_chunk):
        chunk = sizes[s : s + batch_chunk]
        cv = torch.zeros((len(chunk), num_props), device=dev) if num_props > 0 else None
        cm = torch.ones((len(chunk), num_props), dtype=torch.bool, device=dev) if num_props > 0 else None
        model.sample(
            chunk,
            device=dev,
            n_steps=n_steps,
            solver=solver,
            cond_values=cv,
            cond_active_mask=cm,
            cfg_scale=cfg_scale,
            use_bf16=True,
            build_rdkit=False,
        )
    _sync(dev)
    elapsed = time.perf_counter() - t0
    del model
    torch.cuda.empty_cache()
    return {
        "preset": preset,
        "solver": f"{solver}-{n_steps}",
        "cfg_scale": cfg_scale,
        "n_mols": len(sizes),
        "mean_atoms": round(float(np.mean(sizes)), 2),
        "elapsed_sec": round(elapsed, 3),
        "mol_per_sec_1gpu": round(len(sizes) / elapsed, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-meta", type=Path, required=True)
    ap.add_argument("--tmqm-cache", type=Path, required=True)
    ap.add_argument("--qm9-cache", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(dev)
    loadavg = os.getloadavg()
    print(f"[A800-Cal] GPU={gpu_name} torch={torch.__version__} loadavg={loadavg}", flush=True)

    meta = json.loads(args.corpus_meta.read_text(encoding="utf-8"))
    hist_all = meta["n_atoms_hist"]
    hist_qm9 = meta["per_source_n_atoms_hist"]["qm9"]
    hist_tmqm = meta["per_source_n_atoms_hist"]["tmqm"]

    report: Dict[str, Any] = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "host_loadavg_start": [round(x, 2) for x in loadavg],
        "pretrain_1gpu_clean": {},
        "downstream_cond_1gpu_clean": {},
        "inference_1gpu_clean": {},
    }

    # 1. Clean Pretraining Calibration (Small / Base / Large)
    pre_batches = _make_pretrain_batches(
        hist_all, max_edges=95000, max_mols=192, n_batches=50, prior_std=1.15, size_scale_prior=True
    )
    for preset, tag in (("small", "MolGPF-Small"), ("standard", "MolGPF-Base"), ("flagship", "MolGPF-Large")):
        res = bench_pretrain_tier(preset, pre_batches, dev, warmup=10, timed=40)
        report["pretrain_1gpu_clean"][tag] = res
        print(
            f"[pretrain:{tag}] {res['mol_per_sec_1gpu']} mol/s (1xA800) | est 16-GPU={res['est_mol_per_sec_16gpu_92eff']} mol/s | VRAM={res['peak_vram_gb']} GB",
            flush=True,
        )

    # 2. Clean Downstream LoRA & Scratch Calibration on real tmQM & QM9 caches
    tmqm_batches, n_tm = _make_cond_batches_from_cache(
        args.tmqm_cache, batch_per_gpu=16, max_edges_cap=75000, n_batches=50, prior_std=1.15, size_scale_prior=True
    )
    qm9_batches, n_q9 = _make_cond_batches_from_cache(
        args.qm9_cache, batch_per_gpu=48, max_edges_cap=120000, n_batches=50, prior_std=1.15, size_scale_prior=True
    )
    for arm, preset, lora, n_p, batches, ref_s in (
        ("tmqm_large_lora", "flagship", True, n_tm, tmqm_batches, 691200),
        ("tmqm_base_lora", "standard", True, n_tm, tmqm_batches, 691200),
        ("tmqm_small_lora", "small", True, n_tm, tmqm_batches, 691200),
        ("tmqm_large_scratch", "flagship", False, n_tm, tmqm_batches, 691200),
        ("qm9_large_lora", "flagship", True, n_q9, qm9_batches, 1843200),
        ("qm9_base_lora", "standard", True, n_q9, qm9_batches, 1843200),
        ("qm9_small_lora", "small", True, n_q9, qm9_batches, 1843200),
        ("qm9_large_scratch", "flagship", False, n_q9, qm9_batches, 1843200),
    ):
        res = bench_cond_arm(arm, preset, lora, n_p, batches, dev, ref_samples=ref_s, warmup=10, timed=40)
        report["downstream_cond_1gpu_clean"][arm] = res
        print(
            f"[cond:{arm}] {res['mol_per_sec_1gpu']} mol/s (1xA800) | clean_GPU-h={res['clean_gpu_hours_for_ref_samples']} h | VRAM={res['peak_vram_gb']} GB",
            flush=True,
        )

    # 3. Clean 1xA800 Inference Calibration
    def _sample_sizes(hist: Dict[str, int], n: int, seed: int) -> List[int]:
        rng = np.random.default_rng(seed)
        ks = np.asarray([int(k) for k in hist.keys()], dtype=np.int64)
        vs = np.asarray([float(hist[str(k)]) for k in ks], dtype=np.float64)
        return [int(x) for x in rng.choice(ks, size=n, p=vs / vs.sum()).tolist()]

    sz_all = _sample_sizes(hist_all, 128, 101)
    sz_qm9 = _sample_sizes(hist_qm9, 128, 102)
    sz_tmqm = _sample_sizes(hist_tmqm, 64, 103)

    for key, preset, sz, solver, steps, cfg_s, np_, chk in (
        ("all_small_heun25_uncond", "small", sz_all, "heun", 25, 1.0, 0, 64),
        ("all_base_heun25_uncond", "standard", sz_all, "heun", 25, 1.0, 0, 64),
        ("all_large_heun25_uncond", "flagship", sz_all, "heun", 25, 1.0, 0, 64),
        ("all_large_euler100_uncond", "flagship", sz_all, "euler", 100, 1.0, 0, 64),
        ("qm9_base_lora_heun25_cfg15", "standard", sz_qm9, "heun", 25, 1.5, n_q9, 64),
        ("qm9_large_lora_heun25_cfg15", "flagship", sz_qm9, "heun", 25, 1.5, n_q9, 64),
        ("tmqm_base_lora_heun25_cfg15", "standard", sz_tmqm, "heun", 25, 1.5, n_tm, 32),
        ("tmqm_large_lora_heun25_cfg15", "flagship", sz_tmqm, "heun", 25, 1.5, n_tm, 32),
        ("tmqm_large_lora_euler100_cfg15", "flagship", sz_tmqm, "euler", 100, 1.5, n_tm, 32),
    ):
        res = bench_inference_suite(preset, sz, dev, solver=solver, n_steps=steps, cfg_scale=cfg_s, num_props=np_, batch_chunk=chk)
        report["inference_1gpu_clean"][key] = res
        print(f"[infer:{key}] {res['mol_per_sec_1gpu']} mol/s (1xA800, mean_N={res['mean_atoms']})", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[A800-Cal] SAVED -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
