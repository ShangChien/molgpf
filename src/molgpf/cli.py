"""Command-line interface for listing, downloading, and sampling with MolGPF models."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence
import torch

from .constants import evaluate_sampled_molecules
from .hub import PRETRAINED_MODELS, download_pretrained, list_pretrained_models
from .model import MolGPFModel


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def _cmd_list(_args: argparse.Namespace) -> int:
    models = list_pretrained_models()
    print(f"{'MODEL':<26} {'KIND':<13} {'PARAMS':<14} {'SIZE':>8}  DESCRIPTION")
    print("-" * 100)
    for spec in models.values():
        print(f"{spec.name:<26} {spec.kind:<13} {spec.params:<14} {spec.size_mb:>6.1f}MB  {spec.description}")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    targets = list(PRETRAINED_MODELS.keys()) if args.all else list(args.models)
    if not targets:
        print("Specify one or more model names or pass --all.", file=sys.stderr)
        return 2
    for name in targets:
        path = download_pretrained(
            name,
            cache_dir=args.cache_dir,
            force_download=args.force,
            download_base=True,
        )
        print(f"[ok] {name} -> {path}")
    return 0


def _parse_props(prop_items: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in prop_items:
        if "=" not in item:
            raise ValueError(f"Expected --prop NAME=VALUE, got '{item}'")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def _cmd_sample(args: argparse.Namespace) -> int:
    from rdkit import Chem

    device = _resolve_device(args.device)
    model, meta = MolGPFModel.from_pretrained(
        args.model,
        device=device,
        cache_dir=args.cache_dir,
        merge_lora=args.merge_lora,
    )

    domain = args.domain
    if domain is None:
        domain = meta.get("dataset") or None

    if args.n_atoms is not None:
        sizes = [int(args.n_atoms)] * int(args.n_mols)
    else:
        sizes = MolGPFModel.sample_empirical_sizes(
            meta,
            n_mols=int(args.n_mols),
            domain=domain,
            seed=int(args.seed),
        )

    allowed_elements = None
    if not args.open_118:
        if args.elements:
            allowed_elements = [e.strip() for e in args.elements.split(",") if e.strip()]
        elif meta.get("allowed_elements"):
            allowed_elements = list(meta["allowed_elements"])
        elif domain and (meta.get("per_source_active_elements") or {}).get(domain):
            allowed_elements = list(meta["per_source_active_elements"][domain])
        elif meta.get("active_elements"):
            allowed_elements = list(meta["active_elements"])

    allowed_charges = list(meta["allowed_charges"]) if meta.get("allowed_charges") else None

    cond_values = None
    cond_mask = None
    if args.prop:
        targets = _parse_props(args.prop)
        cond_values, cond_mask = MolGPFModel.encode_property_targets(
            meta, targets, batch_size=len(sizes), device=device
        )

    samples = model.sample(
        sizes,
        device=device,
        n_steps=int(args.steps),
        solver=args.solver,
        grid_type=args.grid_type,
        allowed_elements=allowed_elements,
        allowed_charges=allowed_charges,
        cond_values=cond_values,
        cond_active_mask=cond_mask,
        cfg_scale=float(args.cfg_scale),
        xyz_cfg_scale=float(args.xyz_cfg_scale),
        decouple_sc_cfg=bool(args.decouple_sc_cfg),
        seed=int(args.seed),
        build_rdkit=True,
    )

    stats = evaluate_sampled_molecules([(s["rdkit_mol"], s["diag"]) for s in samples])
    valid_mols: List[Chem.Mol] = []
    for idx, s in enumerate(samples):
        mol = s["rdkit_mol"]
        if mol is not None:
            mol.SetProp("_Name", f"molgpf_{idx:04d}")
            valid_mols.append(mol)

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = Chem.SDWriter(str(out_path))
        for mol in valid_mols:
            writer.write(mol)
        writer.close()
        print(f"Wrote {len(valid_mols)}/{len(samples)} valid 3D molecules to {out_path}")

    print(
        f"Summary ({args.model}, device={device}, {args.solver}-{args.steps}): "
        f"valid={stats['valid_rate'] * 100:.1f}%, "
        f"connected={stats['valid_connected_rate'] * 100:.1f}%, "
        f"unique={stats['unique_valid_rate'] * 100:.1f}%, "
        f"distinct_elements={int(stats['n_distinct_valid_elements'])}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="molgpf",
        description="MolGPF: Periodic-Table-Wide 3D Molecular Generative Pre-trained Flow CLI.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List official MolGPF pretrained, LoRA, and SFT models.")
    p_list.set_defaults(func=_cmd_list)

    p_dl = sub.add_parser("download", help="Download and verify official checkpoints from GitHub Releases.")
    p_dl.add_argument("models", nargs="*", help="Model names or aliases (e.g. molgpf-large-118, tmqm-lora)")
    p_dl.add_argument("--all", action="store_true", help="Download all official release weights")
    p_dl.add_argument("--cache-dir", type=Path, default=None)
    p_dl.add_argument("--force", action="store_true", help="Re-download even if cached")
    p_dl.set_defaults(func=_cmd_download)

    p_samp = sub.add_parser("sample", help="Sample 3D molecules and optionally write them to an SDF file.")
    p_samp.add_argument("--model", type=str, default="molgpf-base-118", help="Model name, alias, or local path")
    p_samp.add_argument("-n", "--n-mols", type=int, default=8, help="Number of molecules to sample")
    p_samp.add_argument("--n-atoms", type=int, default=None, help="Fixed atom count (overrides empirical size sampling)")
    p_samp.add_argument("--domain", type=str, default=None, help="Empirical size/element domain (qm9, oe62, pcqm4mv2, geom_drugs, tmqm, all)")
    p_samp.add_argument("--elements", type=str, default=None, help="Comma-separated allowed element symbols")
    p_samp.add_argument("--open-118", action="store_true", help="Disable element restriction (unconstrained Z=1..118)")
    p_samp.add_argument("--solver", type=str, default="heun", choices=["heun", "euler"])
    p_samp.add_argument("--steps", type=int, default=25)
    p_samp.add_argument("--grid-type", type=str, default="quadratic_end", choices=["uniform", "quadratic_end", "log_end"])
    p_samp.add_argument("--prop", action="append", default=[], help="Conditional property target NAME=VALUE (repeatable)")
    p_samp.add_argument("--cfg-scale", type=float, default=1.5)
    p_samp.add_argument("--xyz-cfg-scale", type=float, default=1.0)
    p_samp.add_argument("--decouple-sc-cfg", action="store_true")
    p_samp.add_argument("--merge-lora", action="store_true")
    p_samp.add_argument("--device", type=str, default="auto")
    p_samp.add_argument("--seed", type=int, default=42)
    p_samp.add_argument("--cache-dir", type=Path, default=None)
    p_samp.add_argument("-o", "--output", type=Path, default=None, help="Optional output SDF file path")
    p_samp.set_defaults(func=_cmd_sample)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
