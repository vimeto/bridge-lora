"""Utilities for configuring HuggingFace caches on HPC systems."""

from pathlib import Path
from typing import Optional
import os


def configure_hf_cache(base_dir: Optional[str] = None) -> str:
    """
    Configure HuggingFace caches to live under a writable directory.

    Args:
        base_dir: Optional base directory to place all caches/logs. If provided,
                  this sets HF_HOME, HF_DATASETS_CACHE, HUGGINGFACE_HUB_CACHE,
                  and WANDB_DIR under the base path.
                  Note: TRANSFORMERS_CACHE is deprecated in favor of HF_HOME.

    Returns:
        The resolved HF_HOME path being used.
    """
    if base_dir is None:
        # Backwards compatible env var used in docs
        base_dir = os.environ.get("HF_CACHE_DIR")

    if base_dir:
        base = Path(base_dir).expanduser()
        os.environ.setdefault("HF_HOME", str(base / "hf_cache"))
        os.environ.setdefault("HF_DATASETS_CACHE", str(base / "hf_cache" / "datasets"))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(base / "hf_cache" / "hub"))
        # Note: TRANSFORMERS_CACHE is deprecated, HF_HOME is used instead
        os.environ.setdefault("WANDB_DIR", str(base / "wandb"))

    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    datasets_cache = Path(os.environ.get("HF_DATASETS_CACHE", cache_root / "datasets")).expanduser()
    hub_cache = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", cache_root / "hub")).expanduser()
    wandb_dir = Path(os.environ.get("WANDB_DIR", cache_root.parent / "wandb")).expanduser()

    for path in (cache_root, datasets_cache, hub_cache, wandb_dir):
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            # Fall back to home cache if scratch isn't writable
            fallback_root = Path.home() / ".cache" / "huggingface"
            fallback_root.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(fallback_root)
            os.environ["HF_DATASETS_CACHE"] = str(fallback_root / "datasets")
            os.environ["HUGGINGFACE_HUB_CACHE"] = str(fallback_root / "hub")
            os.environ["WANDB_DIR"] = str(fallback_root.parent / "wandb")
            return str(fallback_root)

    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ["WANDB_DIR"] = str(wandb_dir)

    return str(cache_root)
