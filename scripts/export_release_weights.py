#!/usr/bin/env python3
"""Export deduplicated, pickle-free `.safetensors` MolGPF release weights + SHA256SUMS and verify numerical parity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, Tuple
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from safetensors.torch import save_file  # noqa: E402

from molgpf.data import build_complete_graph_batch  # noqa: E402
from molgpf.gvp import inject_flowmol_lora  # noqa: E402
from molgpf.model import MolGPFConfig, MolGPFModel, _json_sanitize  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_safetensors(tensors: Dict[str, torch.Tensor], meta: Dict[str, Any], out_path: Path) -> Tuple[str, float]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    header_meta = {"molgpf_meta": json.dumps(_json_sanitize(meta), separators=(",", ":"))}
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    save_file(clean_tensors, str(tmp), metadata=header_meta)
    tmp.replace(out_path)
    return _sha256(out_path), out_path.stat().st_size / 1048576.0


@torch.no_grad()
def _forward_parity(model_a: MolGPFModel, model_b: MolGPFModel, num_props: int = 0) -> float:
    model_a.eval()
    model_b.eval()
    torch.manual_seed(1234)
    batch = build_complete_graph_batch([12, 18], device=torch.device("cpu"))
    n_nodes = batch.x_0.shape[0]
    n_up = int(batch.upper_edge_mask.sum().item())
    a_t = torch.randint(0, 10, (n_nodes,), dtype=torch.long)
    c_t = torch.full((n_nodes,), 4, dtype=torch.long)
    e_t = torch.randint(0, 5, (n_up,), dtype=torch.long)
    t = torch.tensor([0.35, 0.72], dtype=torch.float32)
    cond_vals = torch.randn(2, num_props) if num_props > 0 else None
    cond_mask = torch.ones(2, num_props, dtype=torch.bool) if num_props > 0 else None

    out_a = model_a.forward(batch, batch.x_0, a_t, c_t, e_t, t, cond_values=cond_vals, cond_active_mask=cond_mask)
    out_b = model_b.forward(batch, batch.x_0, a_t, c_t, e_t, t, cond_values=cond_vals, cond_active_mask=cond_mask)
    return max((out_a[k].float() - out_b[k].float()).abs().max().item() for k in ("x", "a", "c", "e"))


def export_all(pretrained_dir: Path, out_dir: Path, verify: bool = True) -> Dict[str, Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Dict[str, Any]] = {}

    # 1. Three core periodic-table foundation backbones (FP32 EMA)
    base_specs = [
        ("molgpf-small-118", pretrained_dir / "small" / "best_ema.pt"),
        ("molgpf-base-118", pretrained_dir / "standard" / "best_ema.pt"),
        ("molgpf-large-118", pretrained_dir / "flagship" / "best_ema.pt"),
    ]
    base_qm9_hist: Dict[str, Any] = {}
    for name, src_path in base_specs:
        ck = torch.load(src_path, map_location="cpu", weights_only=False)
        state = ck.get("ema_state_dict") or ck["model_state_dict"]
        meta = {
            k: v
            for k, v in ck.items()
            if k not in ("model_state_dict", "ema_state_dict", "optimizer_state_dict")
        }
        meta["model_name"] = name
        meta["release_format"] = "molgpf_safetensors_v1"
        if name == "molgpf-base-118":
            base_qm9_hist = dict((meta.get("per_source_n_atoms_hist") or {}).get("qm9", {}))

        dst = out_dir / f"{name}.safetensors"
        digest, size_mb = _save_safetensors(state, meta, dst)
        max_diff = 0.0
        if verify:
            ref_m, _ = MolGPFModel.from_pretrained(src_path, device="cpu")
            exp_m, exp_meta = MolGPFModel.from_pretrained(dst, device="cpu")
            max_diff = _forward_parity(ref_m, exp_m)
            assert max_diff < 1e-6, f"{name} forward mismatch: {max_diff}"
            assert exp_meta["model_name"] == name
        manifest[name] = {"filename": dst.name, "sha256": digest, "size_mb": round(size_mb, 2), "max_diff": max_diff}
        print(f"[OK] {dst.name:38s} | {size_mb:6.2f} MB | sha256={digest[:16]}... | max_diff={max_diff:.2e}")

    # 2. Two core LoRA + AdaLN-Zero conditional adapters (BF16 delta over molgpf-large-118)
    large_st_path = out_dir / "molgpf-large-118.safetensors"
    lora_specs = [
        (
            "molgpf-large-tmqm-lora",
            pretrained_dir / "lora_downstream_v5" / "tmqm_large_lora_delta_bf16.pt",
            pretrained_dir / "lora_downstream_v5" / "tmqm_large_lora_ema.pt",
        ),
        (
            "molgpf-large-qm9-lora",
            pretrained_dir / "lora_downstream_v5" / "qm9_large_lora_delta_bf16.pt",
            pretrained_dir / "lora_downstream_v5" / "qm9_large_lora_ema.pt",
        ),
    ]
    for name, delta_src, full_src in lora_specs:
        ck = torch.load(delta_src, map_location="cpu", weights_only=False)
        delta_sd = ck["delta_state_dict"]
        num_props = len(ck["prop_names"])
        meta = {
            "format": "molgpf_lora_adapter_v1",
            "release_format": "molgpf_safetensors_v1",
            "model_name": name,
            "base_model": "molgpf-large-118",
            "is_lora_delta": True,
            "use_lora": True,
            "dataset": str(ck["dataset"]),
            "preset": str(ck["preset"]),
            "config": ck["config"],
            "conditioner_kwargs": {
                "num_props": int(num_props),
                "use_edge_modulation": False,
                "use_vec_modulation": False,
            },
            "lora_config": {
                "rank": int(ck["lora_rank"]),
                "alpha": float(ck["lora_alpha"]),
                "dropout": 0.0,
                "include_edge_updates": True,
                "include_heads": True,
            },
            "lora_rank": int(ck["lora_rank"]),
            "lora_alpha": float(ck["lora_alpha"]),
            "prop_names": list(ck["prop_names"]),
            "prop_units": dict(ck["prop_units"]),
            "y_mean": ck["y_mean"],
            "y_std": ck["y_std"],
            "allowed_elements": list(ck["allowed_elements"]),
            "allowed_charges": [int(q) for q in ck["allowed_charges"]],
            "steps": int(ck["steps"]),
            "samples_seen": int(ck["samples_seen"]),
        }
        dst = out_dir / f"{name}.safetensors"
        digest, size_mb = _save_safetensors(delta_sd, meta, dst)
        max_diff = 0.0
        merged_diff = 0.0
        if verify:
            # Build reference from the original full LoRA checkpoint
            full_ck = torch.load(full_src, map_location="cpu", weights_only=False)
            ref_m = MolGPFModel(MolGPFConfig.from_dict(full_ck["config"]))
            ref_m.attach_conditioner(num_props=num_props)
            inject_flowmol_lora(
                ref_m,
                rank=int(full_ck["lora_rank"]),
                alpha=float(full_ck["lora_alpha"]),
                include_edge_updates=True,
                include_heads=True,
            )
            ref_m.load_state_dict(full_ck["state_dict"], strict=True)

            exp_m, exp_meta = MolGPFModel.from_pretrained(dst, base_model=large_st_path, device="cpu")
            max_diff = _forward_parity(ref_m, exp_m, num_props=num_props)
            assert max_diff < 1e-6, f"{name} forward mismatch vs full checkpoint: {max_diff}"

            merged_m, _ = MolGPFModel.from_pretrained(dst, base_model=large_st_path, device="cpu", merge_lora=True)
            merged_diff = _forward_parity(ref_m, merged_m, num_props=num_props)
            assert merged_diff < 5e-4, f"{name} merged LoRA mismatch: {merged_diff}"
            assert exp_meta["prop_names"] == list(ck["prop_names"])
        manifest[name] = {
            "filename": dst.name,
            "sha256": digest,
            "size_mb": round(size_mb, 2),
            "max_diff": max_diff,
            "merged_diff": merged_diff,
        }
        print(
            f"[OK] {dst.name:38s} | {size_mb:6.2f} MB | sha256={digest[:16]}... "
            f"| max_diff={max_diff:.2e} | merged_diff={merged_diff:.2e}"
        )

    # 3. Unified QM9 Base 1xK=6 Full-Parameter SFT (EMA-only, 2x smaller than training checkpoint)
    sft_name = "molgpf-base-qm9-k6-sft"
    sft_src = pretrained_dir / "qm9_sft" / "base_k6_b512_32k" / "best_dev_ema.pt"
    sft_ck = torch.load(sft_src, map_location="cpu", weights_only=False)
    sft_sd = sft_ck["ema_state_dict"]
    sft_props = list(sft_ck["props"])
    sft_meta = {
        "format": str(sft_ck.get("format", "molgpf_qm9_sft_v1")),
        "release_format": "molgpf_safetensors_v1",
        "model_name": sft_name,
        "dataset": "qm9",
        "preset": "standard",
        "step": int(sft_ck["step"]),
        "samples_seen": int(sft_ck["samples_seen"]),
        "config": sft_ck["config"],
        "conditioner_kwargs": dict(sft_ck["conditioner_kwargs"]),
        "props": sft_props,
        "prop_names": sft_props,
        "prop_units": {
            "alpha": "Bohr^3",
            "gap": "Ha",
            "homo": "Ha",
            "lumo": "Ha",
            "mu": "D",
            "cv": "cal/mol*K",
        },
        "y_mean": sft_ck["y_mean"],
        "y_std": sft_ck["y_std"],
        "allowed_elements": ["H", "C", "N", "O", "F"],
        "allowed_charges": [-1, 0, 1],
        "n_atoms_hist": base_qm9_hist,
        "per_source_n_atoms_hist": {"qm9": base_qm9_hist},
        "run_name": str(sft_ck.get("run_name", "molgpf_base_k6_b512_32k")),
    }
    sft_dst = out_dir / f"{sft_name}.safetensors"
    digest, size_mb = _save_safetensors(sft_sd, sft_meta, sft_dst)
    max_diff = 0.0
    if verify:
        ref_sft, _ = MolGPFModel.from_pretrained(sft_src, device="cpu", use_ema=True)
        exp_sft, exp_meta = MolGPFModel.from_pretrained(sft_dst, device="cpu")
        max_diff = _forward_parity(ref_sft, exp_sft, num_props=len(sft_props))
        assert max_diff < 1e-6, f"{sft_name} forward mismatch: {max_diff}"
        assert exp_meta["prop_names"] == sft_props
    manifest[sft_name] = {"filename": sft_dst.name, "sha256": digest, "size_mb": round(size_mb, 2), "max_diff": max_diff}
    print(f"[OK] {sft_dst.name:38s} | {size_mb:6.2f} MB | sha256={digest[:16]}... | max_diff={max_diff:.2e}")

    # Write SHA256SUMS.txt
    sums_lines = [f"{info['sha256']}  {info['filename']}" for info in manifest.values()]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n")
    (out_dir / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total_mb = sum(info["size_mb"] for info in manifest.values())
    print(f"\nExported {len(manifest)} release weights ({total_mb:.2f} MB total) -> {out_dir}")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrained-dir", type=Path, default=REPO_ROOT / "pretrained")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "release_weights")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args()
    export_all(args.pretrained_dir, args.out_dir, verify=not args.no_verify)


if __name__ == "__main__":
    main()
