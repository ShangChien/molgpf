"""Lightweight GitHub Release model registry and verified local cache for MolGPF checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
from typing import Dict, Optional
import urllib.error
import urllib.request

DEFAULT_RELEASE_REPO = "ShangChien/molgpf"
DEFAULT_RELEASE_TAG = "v1.1.0"
DEFAULT_RELEASE_BASE_URL = f"https://github.com/{DEFAULT_RELEASE_REPO}/releases/download/{DEFAULT_RELEASE_TAG}"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing an official MolGPF release checkpoint hosted on GitHub Releases."""

    name: str
    filename: str
    kind: str  # "pretrained" | "lora_adapter" | "sft"
    preset: str  # "small" | "standard" | "flagship"
    params: str
    size_mb: float
    sha256: str
    description: str
    base_model: Optional[str] = None
    domain: Optional[str] = None

    @property
    def url(self) -> str:
        base_url = os.environ.get("MOLGPF_RELEASE_BASE_URL", DEFAULT_RELEASE_BASE_URL).rstrip("/")
        raw_url = f"{base_url}/{self.filename}"
        mirror = os.environ.get("MOLGPF_MIRROR_URL", "").strip()
        if mirror:
            if not mirror.endswith("/"):
                mirror += "/"
            return f"{mirror}{raw_url}"
        return raw_url


PRETRAINED_MODELS: Dict[str, ModelSpec] = {
    "molgpf-small-118": ModelSpec(
        name="molgpf-small-118",
        filename="molgpf-small-118.safetensors",
        kind="pretrained",
        preset="small",
        params="4.23M",
        size_mb=16.21,
        sha256="54535700217ad0dd913a834c3a228a0ea5983ae52d0e29f431adf77c531545a6",
        description="118-element 3D flow foundation model (Small, 6 layers, 36.1 mol/s on 1xA800).",
    ),
    "molgpf-base-118": ModelSpec(
        name="molgpf-base-118",
        filename="molgpf-base-118.safetensors",
        kind="pretrained",
        preset="standard",
        params="12.74M",
        size_mb=48.69,
        sha256="1384dcbae551254abb55ef56575319faa92c49a3a4c1d38f4152da9c129e71b6",
        description="118-element 3D flow foundation model (Base, 9 layers, 18.8 mol/s on 1xA800).",
    ),
    "molgpf-large-118": ModelSpec(
        name="molgpf-large-118",
        filename="molgpf-large-118.safetensors",
        kind="pretrained",
        preset="flagship",
        params="40.19M",
        size_mb=153.44,
        sha256="8be1b899f9a03336f0fcbe6c4971957d378588fb603e808c92bebd1b6a780ed4",
        description="118-element 3D flow foundation model (Large flagship, 12 layers, 10.3 mol/s on 1xA800).",
    ),
    "molgpf-large-tmqm-lora": ModelSpec(
        name="molgpf-large-tmqm-lora",
        filename="molgpf-large-tmqm-lora.safetensors",
        kind="lora_adapter",
        preset="flagship",
        params="+15.6M (r=16)",
        size_mb=27.13,
        sha256="37092742cccd6d315f39ccc35b96a4d507bd8cc602e76ae18718a0a26f946416",
        base_model="molgpf-large-118",
        domain="tmqm",
        description="tmQM 4-property transition-metal conditional LoRA + AdaLN-Zero adapter for MolGPF-Large.",
    ),
    "molgpf-large-qm9-lora": ModelSpec(
        name="molgpf-large-qm9-lora",
        filename="molgpf-large-qm9-lora.safetensors",
        kind="lora_adapter",
        preset="flagship",
        params="+15.6M (r=16)",
        size_mb=30.28,
        sha256="4735ad06129e4c5d01b985a7dce240f585c5353c4b4bac3875dc2f7616fca803",
        base_model="molgpf-large-118",
        domain="qm9",
        description="QM9 6-property conditional LoRA + AdaLN-Zero adapter for MolGPF-Large.",
    ),
    "molgpf-base-qm9-k6-sft": ModelSpec(
        name="molgpf-base-qm9-k6-sft",
        filename="molgpf-base-qm9-k6-sft.safetensors",
        kind="sft",
        preset="standard",
        params="18.65M",
        size_mb=71.25,
        sha256="3ce84546627a2b07dcef669a6fd87dda62a5cc929aa826e573198ff172ccc201",
        domain="qm9",
        description="Unified 6-property full-parameter QM9 SFT model (MolGPF-Base 1xK=6, supports single & joint control).",
    ),
}

MODEL_ALIASES: Dict[str, str] = {
    "small": "molgpf-small-118",
    "molgpf-small": "molgpf-small-118",
    "base": "molgpf-base-118",
    "standard": "molgpf-base-118",
    "molgpf-base": "molgpf-base-118",
    "large": "molgpf-large-118",
    "flagship": "molgpf-large-118",
    "molgpf-large": "molgpf-large-118",
    "tmqm-lora": "molgpf-large-tmqm-lora",
    "tmqm": "molgpf-large-tmqm-lora",
    "qm9-lora": "molgpf-large-qm9-lora",
    "qm9-base-sft": "molgpf-base-qm9-k6-sft",
    "qm9-sft": "molgpf-base-qm9-k6-sft",
}


def resolve_model_name(name: str) -> Optional[str]:
    """Resolve an official model name or short alias to its canonical registry key, or None."""
    key = name.strip().lower()
    if key in PRETRAINED_MODELS:
        return key
    return MODEL_ALIASES.get(key)


def list_pretrained_models() -> Dict[str, ModelSpec]:
    """Return a copy of the official MolGPF pretrained model registry."""
    return dict(PRETRAINED_MODELS)


def get_cache_dir(cache_dir: Optional[Path | str] = None) -> Path:
    """Return the local directory used to cache downloaded MolGPF checkpoints."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("MOLGPF_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return root / "molgpf" / DEFAULT_RELEASE_TAG


def compute_sha256(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, *, quiet: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".download.tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "molgpf/1.1.2"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_pct = -1
            with tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if not quiet and total > 0:
                        pct = int(downloaded * 100 // total)
                        if pct != last_pct and (pct % 5 == 0 or pct == 100):
                            last_pct = pct
                            sys.stderr.write(
                                f"\r[molgpf] downloading {dest.name}: "
                                f"{downloaded / 1048576:.1f}/{total / 1048576:.1f} MB ({pct}%)"
                            )
                            sys.stderr.flush()
            if not quiet and total > 0:
                sys.stderr.write("\n")
                sys.stderr.flush()
    except urllib.error.URLError as exc:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(
            f"Failed to download MolGPF checkpoint from {url}: {exc}. "
            "You can set MOLGPF_MIRROR_URL or download the file manually from GitHub Releases."
        ) from exc
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    tmp.replace(dest)


def download_pretrained(
    name: str,
    *,
    cache_dir: Optional[Path | str] = None,
    force_download: bool = False,
    verify_sha256: bool = True,
    download_base: bool = False,
    quiet: bool = False,
) -> Path:
    """Download an official MolGPF checkpoint from GitHub Releases into the local cache."""
    canonical = resolve_model_name(name)
    if canonical is None:
        known = ", ".join(PRETRAINED_MODELS.keys())
        raise KeyError(f"Unknown MolGPF model '{name}'. Available models: {known}")

    spec = PRETRAINED_MODELS[canonical]
    if download_base and spec.base_model is not None:
        download_pretrained(
            spec.base_model,
            cache_dir=cache_dir,
            force_download=force_download,
            verify_sha256=verify_sha256,
            download_base=False,
            quiet=quiet,
        )

    dest = get_cache_dir(cache_dir) / spec.filename
    if dest.exists() and not force_download:
        if verify_sha256 and spec.sha256:
            actual = compute_sha256(dest)
            if actual == spec.sha256:
                return dest
            if not quiet:
                sys.stderr.write(f"[molgpf] checksum mismatch on cached {dest.name}, re-downloading...\n")
        else:
            return dest

    _download_file(spec.url, dest, quiet=quiet)

    if verify_sha256 and spec.sha256:
        actual = compute_sha256(dest)
        if actual != spec.sha256:
            dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 verification failed for {spec.filename}: expected {spec.sha256}, got {actual}."
            )
    return dest
