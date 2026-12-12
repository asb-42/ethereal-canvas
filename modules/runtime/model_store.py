"""
Central model store, discovery and adoption by symlink.

A machine often already holds the same checkpoints in several places: the
Hugging Face hub cache, ComfyUI, another studio, ``~/models``. Copying or
re-downloading them just to satisfy this app is wasteful, so this module:

* scans configured roots (read-only) for HF repo caches, diffusers /
  transformers directories and standalone weight files;
* adopts a found tree into the app store with a **symlink** (never a copy),
  so the bytes stay where they are and other apps can keep using them;
* resolves a model id to the checkpoint the loaders should open, preferring the
  adopted link, then the store, then nothing.

The store is ``models/`` by default, overridable with ``EC_MODEL_STORE``.
Discovery roots and adopted links live in ``runtime/model_sources.json``;
``EC_MODEL_SEARCH_PATHS`` (os.pathsep separated) adds roots without editing it.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from modules.runtime import paths

#: Where adopted symlinks and downloaded weights live.
STORE_ROOT = Path(os.environ.get("EC_MODEL_STORE") or paths.MODEL_CACHE_DIR)

#: Roots + adopted links. Runtime-owned and gitignored.
SOURCES_FILE = Path(
    os.environ.get("EC_MODEL_SOURCES") or paths.RUNTIME_ROOT / "model_sources.json"
)

ENV_SEARCH_PATHS = "EC_MODEL_SEARCH_PATHS"

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".ckpt", ".pth", ".gguf")
CHECKPOINT_MARKERS = ("model_index.json", "config.json")
MIN_WEIGHT_BYTES = 64 * 1024 ** 2          # ignore tiny adapters/config shards
MIN_CHECKPOINT_BYTES = 1 * 1024 ** 3       # a "usable" checkpoint floor

#: Directory names that hold standalone weights worth listing. Restricting the
#: file scan to these keeps a 14 TB Pinokio tree from producing noise.
MODEL_DIR_NAMES = {
    "checkpoints", "checkpoint", "loras", "lora", "vae", "unet",
    "diffusion_models", "text_encoders", "text_encoder", "clip", "controlnet",
    "embeddings", "upscale_models", "upscalers", "models",
}

#: Directories that never contain a model and are expensive to descend into.
SKIP_DIR_NAMES = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    "site-packages", "blobs", "snapshots", "outputs", "output", "input",
    "temp", "tmp", "logs", ".Trash", "lost+found", ".cache",
}

DEFAULT_MAX_DEPTH = 6
DEFAULT_MAX_ENTRIES = 4000
DEFAULT_BUDGET_SECONDS = 60.0


class ModelStoreError(RuntimeError):
    """Raised when an adoption link cannot be created safely."""


class AdoptConflict(ModelStoreError):
    """The destination already exists and points somewhere else."""


@dataclass(frozen=True)
class FoundModel:
    """One checkpoint discovered on disk (not necessarily adopted)."""

    id: str
    path: str
    layout: str                      # hf | diffusers | transformers | file
    size: int = 0
    kind: str = "model"
    adopted: bool = False
    duplicate_of: Optional[str] = None

    def public(self) -> dict:
        return {
            "id": self.id,
            "path": self.path,
            "layout": self.layout,
            "size": self.size,
            "kind": self.kind,
            "adopted": self.adopted,
            "duplicate_of": self.duplicate_of,
        }


@dataclass(frozen=True)
class ResolvedModel:
    """The concrete checkpoint a loader should open."""

    id: str
    path: Path
    layout: str                      # directory | file
    source: str                      # adopted | store | direct


# --------------------------------------------------------------------- state
def _default_roots() -> list[str]:
    roots = [
        Path.home() / ".cache" / "huggingface" / "hub",
        Path.home() / "models",
        Path.home() / "ComfyUI" / "models",
        STORE_ROOT,
    ]
    extra = os.environ.get(ENV_SEARCH_PATHS, "")
    roots.extend(Path(p).expanduser() for p in extra.split(os.pathsep) if p.strip())

    seen: set[str] = set()
    out: list[str] = []
    for root in roots:
        key = str(root.expanduser())
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _read_state() -> dict:
    default = {"roots": _default_roots(), "adopted": {}}
    if not SOURCES_FILE.is_file():
        return default
    try:
        data = json.loads(SOURCES_FILE.read_text())
    except (ValueError, OSError):
        return default
    if not isinstance(data, dict):
        return default
    roots = data.get("roots")
    adopted = data.get("adopted")
    return {
        "roots": [str(r) for r in roots] if isinstance(roots, list) else default["roots"],
        "adopted": adopted if isinstance(adopted, dict) else {},
    }


def _write_state(state: dict) -> None:
    SOURCES_FILE.parent.mkdir(parents=True, exist_ok=True)
    SOURCES_FILE.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def roots() -> list[str]:
    return _read_state()["roots"]


def add_root(path: str) -> list[str]:
    state = _read_state()
    resolved = str(Path(path).expanduser().resolve())
    if not Path(resolved).is_dir():
        raise ModelStoreError(f"not a directory: {path}")
    if resolved not in state["roots"]:
        state["roots"].append(resolved)
        _write_state(state)
    return state["roots"]


def remove_root(path: str) -> list[str]:
    state = _read_state()
    state["roots"] = [r for r in state["roots"] if r != path]
    _write_state(state)
    return state["roots"]


def adopted() -> dict:
    return _read_state()["adopted"]


def reset_state_for_tests() -> None:
    """Drop the persisted state (tests only; paths can be monkeypatched)."""
    if SOURCES_FILE.is_file():
        SOURCES_FILE.unlink()


# ------------------------------------------------------------------- helpers
def _tail(model_id: str) -> str:
    key = str(model_id).strip().strip("/")
    return key.split("/", 1)[1] if "/" in key else key


def _is_hf_repo(path: Path) -> bool:
    return path.name.startswith("models--") and (path / "snapshots").is_dir()


def _hf_id(path: Path) -> str:
    return path.name[len("models--"):].replace("--", "/")


def _weight_files(root: Path, limit: int = 20000,
                  deadline: Optional[float] = None) -> Iterable[Path]:
    """Yield weight files under ``root``, bounded by count and wall clock.

    Uses ``os.walk`` rather than ``rglob`` so a 14 TB app tree does not have to
    be enumerated in full before the first match is found.
    """
    seen = 0
    skip = SKIP_DIR_NAMES - {"snapshots", "blobs"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for name in filenames:
            if not name.endswith(WEIGHT_SUFFIXES):
                continue
            yield Path(dirpath) / name
            seen += 1
            if seen >= limit:
                return
        if deadline is not None and time.monotonic() > deadline:
            return


def _has_weights(root: Path, floor: int = MIN_CHECKPOINT_BYTES,
                 deadline: Optional[float] = None) -> bool:
    for path in _weight_files(root, limit=5000, deadline=deadline):
        try:
            if path.stat().st_size >= floor:
                return True
        except OSError:
            continue
    return False


def _dir_size(root: Path, limit: int = 200000,
              deadline: Optional[float] = None) -> int:
    """Sum file sizes without double-counting hardlinks or symlink targets."""
    total = 0
    seen: set[tuple[int, int]] = set()
    seen_count = 0
    # For an HF repo, blobs hold the real bytes; snapshots only symlink to them.
    scan_root = root / "blobs" if (root / "blobs").is_dir() else root
    # Snapshot entries are symlinks to the blobs; when there is no blobs/ dir
    # (a copied cache, or a test fixture) they are the files we want to count.
    skip = SKIP_DIR_NAMES - {"snapshots", "blobs"}
    for dirpath, dirnames, filenames in os.walk(scan_root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for name in filenames:
            path = Path(dirpath) / name
            try:
                stat = path.stat()
            except OSError:
                continue
            key = (stat.st_dev, stat.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += stat.st_size
            seen_count += 1
            if seen_count >= limit or (
                    deadline is not None and time.monotonic() > deadline):
                return total
    return total


def _guess_id(path: Path) -> str:
    """A registry id when the folder name matches one, else a local id.

    A checkpoint may sit one level *inside* its model folder (H3 keeps its
    pipeline in ``MiniMax-H3/FL2VA``), so the parent's name is checked too.
    """
    name = path.name
    candidates = [name]
    if path.parent.name:
        candidates.append(path.parent.name)
    try:
        from modules.registry import default_registry
        models = list(default_registry().models.values())
    except Exception:
        models = []
    for candidate in candidates:
        for model in models:
            if model.id.split("/", 1)[-1].casefold() == candidate.casefold():
                return model.id
    return f"local/{name}"


def _kind_for(path: Path) -> str:
    parent = path.parent.name.casefold()
    if parent in {"loras", "lora"}:
        return "lora"
    if parent in {"vae"}:
        return "vae"
    if parent in {"text_encoders", "text_encoder", "clip"}:
        return "text_encoder"
    if parent in {"controlnet"}:
        return "controlnet"
    if parent in {"embeddings"}:
        return "embedding"
    if parent in {"upscale_models", "upscalers"}:
        return "upscaler"
    return "model"


# -------------------------------------------------------------------- scan
def scan(roots_override: Optional[Iterable[str]] = None, *,
         max_depth: int = DEFAULT_MAX_DEPTH,
         max_entries: int = DEFAULT_MAX_ENTRIES,
         budget_seconds: float = DEFAULT_BUDGET_SECONDS) -> dict:
    """Find checkpoints under the configured roots (read-only).

    Returns ``{"roots": [...], "models": [...], "duplicates": [...],
    "truncated": bool}``. The scan never writes to the discovered roots.
    """
    candidates = [str(r) for r in (roots_override or roots())]
    found: list[FoundModel] = []
    visited: set[tuple[int, int]] = set()
    started = time.monotonic()
    deadline = started + budget_seconds
    truncated = False

    def budget_ok() -> bool:
        return (len(found) < max_entries
                and (time.monotonic() - started) < budget_seconds)

    def remember(path: Path, layout: str, model_id: Optional[str] = None,
                 kind: Optional[str] = None, size: int = 0) -> None:
        nonlocal truncated
        if not budget_ok():
            truncated = True
            return
        model_id = model_id or _guess_id(path)
        found.append(FoundModel(
            id=model_id, path=str(path), layout=layout, size=size,
            kind=kind or _kind_for(path)))

    for root in candidates:
        root_path = Path(root).expanduser()
        if not root_path.is_dir():
            continue
        try:
            root_stat = root_path.stat()
        except OSError:
            continue
        stack: list[tuple[Path, int]] = [(root_path, 0)]
        while stack and budget_ok():
            current, depth = stack.pop()
            try:
                stat = current.stat()
                key = (stat.st_dev, stat.st_ino)
            except OSError:
                continue
            if key in visited:
                continue
            visited.add(key)

            if _is_hf_repo(current):
                remember(current, "hf", _hf_id(current), "model",
                         _dir_size(current, deadline=deadline))
                continue
            if (current / "model_index.json").is_file():
                remember(current, "diffusers",
                         size=_dir_size(current, deadline=deadline))
                continue
            if ((current / "config.json").is_file()
                    and _has_weights(current, deadline=deadline)):
                remember(current, "transformers",
                         size=_dir_size(current, deadline=deadline))
                continue

            try:
                entries = list(os.scandir(current))
            except OSError:
                continue
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=True):
                        if entry.name.casefold() in SKIP_DIR_NAMES:
                            continue
                        if depth + 1 <= max_depth:
                            stack.append((Path(entry.path), depth + 1))
                    elif (entry.is_file(follow_symlinks=True)
                          and entry.name.endswith(WEIGHT_SUFFIXES)
                          and current.name.casefold() in MODEL_DIR_NAMES):
                        path = Path(entry.path)
                        try:
                            size = entry.stat(follow_symlinks=True).st_size
                        except OSError:
                            continue
                        if size < MIN_WEIGHT_BYTES:
                            continue
                        remember(path, "file",
                                 f"local/{current.name}/{path.stem}",
                                 _kind_for(path), size)
                except OSError:
                    continue

    # A model id seen in several roots is the duplicate worth reporting.
    by_id: dict[str, list[int]] = {}
    for index, entry in enumerate(found):
        if entry.layout != "file":
            by_id.setdefault(entry.id, []).append(index)
    duplicates: list[dict] = []
    duplicate_of: dict[int, str] = {}
    for model_id, indexes in by_id.items():
        if len(indexes) < 2:
            continue
        first = min(indexes, key=lambda i: (len(found[i].path), found[i].path))
        for index in indexes:
            if index != first:
                duplicate_of[index] = found[first].path
        duplicates.append({
            "id": model_id,
            "paths": [found[i].path for i in indexes],
        })

    # Same large file in two app trees is also a duplicate, even without an id.
    by_file: dict[tuple[str, int], list[int]] = {}
    for index, entry in enumerate(found):
        if entry.layout == "file":
            by_file.setdefault((Path(entry.path).name, entry.size), []).append(index)
    for (name, size), indexes in by_file.items():
        if len(indexes) < 2:
            continue
        first = min(indexes, key=lambda i: (len(found[i].path), found[i].path))
        for index in indexes:
            if index != first:
                duplicate_of[index] = found[first].path
        duplicates.append({
            "id": name,
            "size": size,
            "paths": [found[i].path for i in indexes],
        })

    adopted_state = adopted()
    models = []
    for index, entry in enumerate(found):
        entry = FoundModel(
            id=entry.id, path=entry.path, layout=entry.layout,
            size=entry.size, kind=entry.kind,
            adopted=entry.id in adopted_state,
            duplicate_of=duplicate_of.get(index))
        models.append(entry.public())

    return {"roots": candidates, "models": models,
            "duplicates": duplicates, "truncated": truncated}


# ------------------------------------------------------------------ adopt
def _link_target(model_id: str, source: Path, layout: str) -> Path:
    dest_dir = STORE_ROOT / _tail(model_id)
    if layout == "hf":
        return dest_dir / source.name
    if source.is_dir():
        return dest_dir / "source"
    return dest_dir / source.name


def adopt(model_id: str, source: str, *, layout: str = "",
          kind: str = "model") -> dict:
    """Make ``model_id`` available in the store via a symlink."""
    src = Path(source).expanduser()
    if not src.exists():
        raise ModelStoreError(f"source does not exist: {source}")
    src = src.resolve()
    if not layout:
        layout = "hf" if _is_hf_repo(src) else ("diffusers" if src.is_dir()
                                               else "file")
    if layout == "hf" and not _is_hf_repo(src):
        layout = "diffusers" if src.is_dir() else "file"

    dest = _link_target(model_id, src, layout)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        try:
            same = dest.resolve() == src
        except OSError:
            same = False
        if not same:
            raise AdoptConflict(
                f"{dest} already points elsewhere; unlink it first")
    else:
        os.symlink(src, dest, target_is_directory=src.is_dir())

    state = _read_state()
    state["adopted"][model_id] = {
        "id": model_id,
        "source": str(src),
        "link": str(dest),
        "layout": layout,
        "kind": kind,
    }
    _write_state(state)
    return state["adopted"][model_id]


def unadopt(model_id: str) -> bool:
    """Drop an adopted link. Never deletes the source bytes."""
    state = _read_state()
    entry = state["adopted"].pop(model_id, None)
    if entry:
        link = Path(entry.get("link", ""))
        if link.is_symlink():
            link.unlink(missing_ok=True)
        # Remove the now-empty wrapper directory, never a real model tree.
        parent = link.parent
        try:
            if parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            pass
        _write_state(state)
        return True
    return False


# ---------------------------------------------------------------- resolve
def _pick_snapshot(repo: Path) -> Optional[Path]:
    snap_root = repo / "snapshots"
    if not snap_root.is_dir():
        return None
    candidates = [p for p in snap_root.iterdir() if p.is_dir()]
    if not candidates:
        return None

    def rank(path: Path) -> tuple:
        has_marker = any((path / marker).is_file() for marker in CHECKPOINT_MARKERS)
        weight = 0
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0
        for candidate in (path / "*.safetensors", path / "*.bin",
                          path / "*.gguf"):
            for hit in path.glob(candidate.name):
                try:
                    weight = max(weight, hit.stat().st_size)
                except OSError:
                    pass
        return (has_marker, weight, mtime)

    return max(candidates, key=rank)


def _as_resolved(model_id: str, path: Path, source: str) -> Optional[ResolvedModel]:
    if not path.exists():
        return None
    if path.is_file():
        if path.name.endswith(WEIGHT_SUFFIXES):
            return ResolvedModel(id=model_id, path=path, layout="file",
                                 source=source)
        return None
    if _is_hf_repo(path):
        snapshot = _pick_snapshot(path)
        if snapshot:
            return ResolvedModel(id=model_id, path=snapshot,
                                 layout="directory", source=source)
        return None
    if (path / "snapshots").is_dir():
        snapshot = _pick_snapshot(path)
        if snapshot:
            return ResolvedModel(id=model_id, path=snapshot,
                                 layout="directory", source=source)
        return None
    if any((path / marker).is_file() for marker in CHECKPOINT_MARKERS):
        return ResolvedModel(id=model_id, path=path, layout="directory",
                             source=source)
    return None


def resolve(model_id: str) -> Optional[ResolvedModel]:
    """The on-disk checkpoint for ``model_id``, or None.

    Checks an explicit path first (useful for tests/CLI), then the adopted
    link, then anything already in the store. It never touches the network.
    """
    raw = str(model_id or "").strip().strip("/")
    if not raw:
        return None
    direct = Path(raw).expanduser()
    if direct.is_absolute() and direct.exists():
        return _as_resolved(raw, direct, "direct")

    state = _read_state()
    entry = state["adopted"].get(raw)
    if entry:
        resolved = _as_resolved(raw, Path(entry["source"]), "adopted")
        if resolved:
            return resolved

    tail = _tail(raw)
    dest_dir = STORE_ROOT / tail
    candidates = [dest_dir / "source", dest_dir]
    if dest_dir.is_dir():
        candidates.extend(dest_dir.glob("models--*"))
        candidates.extend(p for p in dest_dir.glob("*")
                          if p.name.endswith(WEIGHT_SUFFIXES))
    for candidate in candidates:
        resolved = _as_resolved(raw, candidate, "store")
        if resolved:
            return resolved
    return None


def model_present(model_id: str, *, require_weights: bool = True) -> bool:
    resolved = resolve(model_id)
    if resolved is None:
        return False
    if resolved.layout == "file":
        try:
            return resolved.path.stat().st_size >= MIN_CHECKPOINT_BYTES
        except OSError:
            return False
    if not require_weights:
        return True
    return _has_weights(resolved.path)


def status(model_id: str) -> dict:
    resolved = resolve(model_id)
    entry = adopted().get(model_id)
    return {
        "id": model_id,
        "adopted": bool(entry),
        "adopted_source": entry.get("source") if entry else None,
        "path": str(resolved.path) if resolved else None,
        "layout": resolved.layout if resolved else None,
        "present": bool(resolved),
    }


def pretrained_target(model_id: str,
                      cache_dir: Optional[str | Path] = None) -> tuple[str, dict]:
    """What ``from_pretrained`` should be given for ``model_id``.

    Returns ``(source, kwargs)``. When the store has a usable checkpoint the
    source is that directory and nothing may be fetched; otherwise the repo id
    is returned with ``cache_dir`` so the hub uses the per-model cache.
    """
    resolved = resolve(model_id)
    if resolved is not None:
        if resolved.layout == "file":
            ok = False
            try:
                ok = resolved.path.stat().st_size >= MIN_CHECKPOINT_BYTES
            except OSError:
                ok = False
        else:
            ok = _has_weights(resolved.path)
        if ok:
            # A local directory needs no hub lookup at all.
            return str(resolved.path), {}
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    return model_id, kwargs

