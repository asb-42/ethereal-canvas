"""
Weight downloader used by the API's catalog endpoints (and usable by CLI).

Refuses before touching the network unless the operator has accepted the
model's terms (``modules.runtime.model_access``); the UI surfaces the terms and
records the acceptance, so users do not need a separate script.
"""

from __future__ import annotations

from typing import Callable, Optional

def model_present(model_id: str) -> bool:
    """Whether a usable checkpoint for ``model_id`` is already on disk.

    Uses the same check the loaders use: a snapshot with real shards, not just
    configs a partial fetch left behind.
    """
    from modules.backends.prompt_rewriter import _local_snapshot

    return _local_snapshot(model_id, require_weights=True) is not None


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
