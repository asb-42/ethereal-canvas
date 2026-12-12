"""
Weight downloader used by the API's catalog endpoints (and usable by CLI).

Refuses before touching the network unless the operator has accepted the
model's terms (``modules.runtime.model_access``); the UI surfaces the terms and
records the acceptance, so users do not need a separate script.
"""

from __future__ import annotations

from typing import Callable, Optional

#: Files that indicate real weights rather than config-only trees.
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".ckpt", ".pth", ".gguf")

#: Below this a "shard" is almost certainly a stub from an interrupted fetch.
_WEIGHT_FLOOR = 1 * 1024 ** 3


def model_present(model_id: str) -> bool:
    """Whether a usable checkpoint for ``model_id`` is already on disk.

    First asks the loaders' own check (a diffusers/transformers snapshot with
    real shards). Repos whose weights sit below a subdirectory (H3's ``FL2VA``)
    or that ship as a single GGUF have no such root, so fall back to a scan for
    a weight file of plausible size anywhere in the model's cache directory.
    """
    from modules.backends.prompt_rewriter import _local_snapshot
    from modules.runtime.paths import model_cache_dir_for

    if _local_snapshot(model_id, require_weights=True) is not None:
        return True
    cache = model_cache_dir_for(model_id)
    if not cache.is_dir():
        return False
    for path in cache.rglob("*"):
        if not path.is_file() or not path.name.endswith(_WEIGHT_SUFFIXES):
            continue
        try:
            if path.stat().st_size >= _WEIGHT_FLOOR:
                return True
        except OSError:
            continue
    return False


def download_model(model_id: str, *,
                   log: Optional[Callable[[str], None]] = None) -> bool:
    """Fetch ``model_id`` into its cache directory; return True if usable."""
    from modules.runtime import model_access
    from modules.runtime.paths import model_cache_dir_for

    model_access.require(model_id)  # licence gate: raises if not accepted
    cache = model_cache_dir_for(model_id)
    cache.mkdir(parents=True, exist_ok=True)

    def say(message: str) -> None:
        if log:
            log(message)

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(f"huggingface_hub is not installed: {exc}") from exc

    say(f"downloading {model_id} → {cache}")
    snapshot_download(repo_id=model_id, cache_dir=str(cache))
    ok = model_present(model_id)
    say(f"{'downloaded' if ok else 'incomplete'}: {model_id}")
    return ok
