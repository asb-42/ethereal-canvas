"""
Content-addressed asset library: sharded blobs + JSON sidecars + SQLite index.

Layout (under ``runtime/assets`` by default)::

    ab/cd/<sha256>.png        # blob, two-level hash fan-out
    ab/cd/<sha256>.json       # sidecar (the authoritative record)
    index.sqlite3             # derived cache (rebuildable)

The fan-out keeps directories bounded, which is the exact problem with a flat
"everything in one folder" library (slow listings and startup as the file
count grows). Files + sidecars are the source of truth; ``rebuild``
reconstructs the index from them.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Optional

from .index import AssetIndex

_EXT_BY_MIME = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "video/mp4": "mp4",
    "video/webm": "webm",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp4": "m4a",
}
_MIME_BY_EXT = {v: k for k, v in _EXT_BY_MIME.items()}
_KIND_BY_EXT = {
    "png": "image", "jpg": "image", "jpeg": "image", "webp": "image",
    "mp4": "video", "webm": "video",
    "wav": "audio", "mp3": "audio", "m4a": "audio",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ext_for(mime: str, filename: Optional[str], kind: str) -> str:
    if filename and "." in filename:
        suffix = filename.rsplit(".", 1)[1].lower()
        if suffix:
            return suffix
    if mime in _EXT_BY_MIME:
        return _EXT_BY_MIME[mime]
    return {"image": "png", "video": "mp4", "audio": "wav"}.get(kind, "bin")


@dataclass
class AssetRecord:
    id: str
    kind: str
    path: str
    filename: str
    bytes: int
    mime: str
    created_at: str
    width: Optional[int] = None
    height: Optional[int] = None
    duration_s: Optional[float] = None
    fps: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    parameters: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    lineage: tuple = ()
    tags: tuple = ()
    pinned: bool = False
    deleted_at: Optional[str] = None
    source: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["lineage"] = list(self.lineage)
        data["tags"] = list(self.tags)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "AssetRecord":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in data.items() if k in known}
        clean["lineage"] = tuple(clean.get("lineage") or ())
        clean["tags"] = tuple(clean.get("tags") or ())
        return cls(**clean)


class AssetStore:
    def __init__(self, root: Optional[Path] = None):
        if root is None:
            from modules.runtime.paths import RUNTIME_ROOT
            root = Path(RUNTIME_ROOT) / "assets"
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = AssetIndex(self.root / "index.sqlite3")

    # ------------------------------------------------------------------ paths
    def _hex(self, asset_id: str) -> str:
        return asset_id.split(":", 1)[1] if ":" in asset_id else asset_id

    def blob_relpath(self, asset_id: str, ext: str) -> Path:
        digest = self._hex(asset_id)
        return Path(digest[:2]) / digest[2:4] / f"{digest}.{ext}"

    def sidecar_relpath(self, asset_id: str) -> Path:
        digest = self._hex(asset_id)
        return Path(digest[:2]) / digest[2:4] / f"{digest}.json"

    def thumbnail_relpath(self, asset_id: str) -> Path:
        digest = self._hex(asset_id)
        return Path(digest[:2]) / digest[2:4] / f"{digest}.thumb.webp"

    def ensure_thumbnail(self, record: Any) -> Optional[Path]:
        """A cached 256px WebP preview for image assets (None otherwise)."""
        kind = record["kind"] if isinstance(record, dict) else record.kind
        asset_id = record["id"] if isinstance(record, dict) else record.id
        if kind != "image":
            return None
        thumb = self.root / self.thumbnail_relpath(asset_id)
        if thumb.is_file():
            return thumb
        try:
            from PIL import Image

            blob = self.abs_path(record)
            with Image.open(blob) as image:
                image = image.convert("RGB")
                image.thumbnail((256, 256))
                thumb.parent.mkdir(parents=True, exist_ok=True)
                image.save(thumb, format="WEBP", quality=80)
            return thumb
        except Exception:
            return None

    def abs_path(self, record: Any) -> Path:
        path = record["path"] if isinstance(record, dict) else record.path
        return self.root / path

    # --------------------------------------------------------------- ingestion
    def _image_size(self, data: bytes) -> tuple[Optional[int], Optional[int], Optional[str]]:
        try:
            from PIL import Image
            with Image.open(BytesIO(data)) as image:
                return image.width, image.height, Image.MIME.get(image.format or "")
        except Exception:
            return None, None, None

    def ingest_bytes(
        self,
        data: bytes,
        *,
        kind: str,
        mime: str,
        filename: Optional[str] = None,
        parameters: Optional[dict] = None,
        metadata: Optional[dict] = None,
        lineage: Iterable[str] = (),
        tags: Iterable[str] = (),
        source: str = "job",
    ) -> AssetRecord:
        digest = _sha256(data)
        asset_id = f"sha256:{digest}"
        ext = _ext_for(mime, filename, kind)
        blob_rel = self.blob_relpath(asset_id, ext)
        sidecar_rel = self.sidecar_relpath(asset_id)
        blob_abs = self.root / blob_rel
        sidecar_abs = self.root / sidecar_rel

        existing: Optional[AssetRecord] = None
        if sidecar_abs.is_file():
            try:
                existing = AssetRecord.from_dict(json.loads(sidecar_abs.read_text()))
            except Exception:
                existing = None

        width = height = None
        if kind == "image":
            width, height, detected = self._image_size(data)
            mime = detected or mime

        merged_parameters = dict(existing.parameters) if existing else {}
        merged_parameters.update(parameters or {})
        merged_metadata = dict(existing.metadata) if existing else {}
        merged_metadata.update(metadata or {})
        merged_lineage = tuple(sorted(set(existing.lineage if existing else ()) | set(lineage)))
        merged_tags = tuple(sorted(set(existing.tags if existing else ()) | set(tags)))

        record = AssetRecord(
            id=asset_id,
            kind=kind,
            path=str(blob_rel),
            filename=filename or (existing.filename if existing else f"{kind}_{digest[:12]}.{ext}"),
            bytes=len(data),
            mime=mime,
            created_at=existing.created_at if existing else _now(),
            width=width if width is not None else (existing.width if existing else None),
            height=height if height is not None else (existing.height if existing else None),
            duration_s=(metadata or {}).get("duration_s",
                                            existing.duration_s if existing else None),
            fps=(metadata or {}).get("fps", existing.fps if existing else None),
            sample_rate=(metadata or {}).get("sample_rate",
                                             existing.sample_rate if existing else None),
            channels=(metadata or {}).get("channels",
                                          existing.channels if existing else None),
            parameters=merged_parameters,
            metadata=merged_metadata,
            lineage=merged_lineage,
            tags=merged_tags,
            pinned=existing.pinned if existing else False,
            deleted_at=existing.deleted_at if existing else None,
            source=source or (existing.source if existing else ""),
        )

        if not blob_abs.is_file():
            blob_abs.parent.mkdir(parents=True, exist_ok=True)
            blob_abs.write_bytes(data)
        sidecar_abs.parent.mkdir(parents=True, exist_ok=True)
        sidecar_abs.write_text(json.dumps(record.to_dict(), indent=2, sort_keys=True) + "\n")

        self.index.upsert(record.to_dict())
        self.index.add_alias(record.filename, record.id, record.created_at)
        return record

    def ingest_file(self, path: Path, **kwargs: Any) -> AssetRecord:
        path = Path(path)
        data = path.read_bytes()
        kind = kwargs.pop("kind", None)
        if kind is None:
            ext = path.suffix.lstrip(".").lower()
            kind = _KIND_BY_EXT.get(ext, "image")
        mime = kwargs.pop("mime", None) or _MIME_BY_EXT.get(
            path.suffix.lstrip(".").lower(), "application/octet-stream")
        kwargs.setdefault("filename", path.name)
        return self.ingest_bytes(data, kind=kind, mime=mime, **kwargs)

    # ------------------------------------------------------------------ query
    def get(self, asset_id: str) -> Optional[dict]:
        return self.index.get(asset_id)

    def find_by_filename(self, filename: str) -> Optional[dict]:
        return self.index.get_by_alias(filename)

    def list(self, **kwargs: Any):
        return self.index.list(**kwargs)

    def lineage(self, asset_id: str) -> dict:
        return self.index.lineage(asset_id)

    def stats(self) -> dict:
        return self.index.stats()

    def distinct_tags(self, q: Optional[str] = None, limit: int = 200) -> list[str]:
        return self.index.distinct_tags(q=q, limit=limit)

    def add_tag(self, asset_id: str, tag: str) -> None:
        self.index.add_tag(asset_id, tag)

    def remove_tag(self, asset_id: str, tag: str) -> None:
        self.index.remove_tag(asset_id, tag)

    def set_pinned(self, asset_id: str, pinned: bool) -> None:
        self.index.set_pinned(asset_id, pinned)

    def soft_delete(self, asset_id: str) -> None:
        self.index.set_deleted(asset_id, _now())

    # -------------------------------------------------------------------- gc
    def _purge(self, record: dict) -> None:
        for path in (self.abs_path(record),
                     self.root / self.sidecar_relpath(record["id"]),
                     self.root / self.thumbnail_relpath(record["id"])):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        self.index.delete(record["id"])

    def gc(self, *, dry_run: bool = True,
           older_than_days: Optional[int] = None) -> list[str]:
        """Remove soft-deleted and (optionally) expired unpinned assets.

        ``older_than_days`` adds a retention window: live assets created before
        the cutoff are removed too. Pinned assets are never touched.
        """
        targets = [r for r in self.index.deleted_assets() if not r.get("pinned")]
        if older_than_days is not None:
            cutoff = (datetime.now(timezone.utc)
                      - timedelta(days=older_than_days)).isoformat(timespec="seconds")
            targets += self.index.expired(cutoff)

        removed: list[str] = []
        seen: set[str] = set()
        for record in targets:
            if record["id"] in seen or record.get("pinned"):
                continue
            seen.add(record["id"])
            removed.append(record["id"])
            if not dry_run:
                self._purge(record)
        return removed

    # --------------------------------------------------------------- rebuild
    def rebuild(self) -> int:
        """Reconstruct the index from sidecars (the authoritative records)."""
        self.index.clear()
        count = 0
        for sidecar in self.root.rglob("*.json"):
            try:
                data = json.loads(sidecar.read_text())
                record = AssetRecord.from_dict(data)
                if not record.id or not record.path:
                    continue
            except Exception:
                continue
            self.index.upsert(record.to_dict())
            self.index.add_alias(record.filename, record.id, record.created_at)
            count += 1
        return count

    def export_zip(self, path: Path) -> int:
        """Write a backup bundle: manifest + blobs, content-addressed."""
        import zipfile

        path = Path(path)
        records = list(self.index.all_records())
        count = 0
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("manifest.json",
                            json.dumps(records, indent=2, sort_keys=True))
            for record in records:
                blob = self.abs_path(record)
                if blob.is_file():
                    bundle.write(blob, f"blobs/{record['path']}")
                    count += 1
        return count

    def import_zip(self, path: Path) -> int:
        """Ingest a bundle produced by :meth:`export_zip`, restoring metadata
        (parameters, tags, lineage) from its manifest."""
        import zipfile

        count = 0
        with zipfile.ZipFile(path) as bundle:
            names = bundle.namelist()
            manifest: dict[str, dict] = {}
            if "manifest.json" in names:
                for record in json.loads(bundle.read("manifest.json")):
                    manifest[record.get("path", "")] = record

            for name in names:
                if not name.startswith("blobs/"):
                    continue
                rel = name[len("blobs/"):]
                ext = Path(rel).suffix.lstrip(".").lower()
                meta = manifest.get(rel, {})
                self.ingest_bytes(
                    bundle.read(name),
                    kind=meta.get("kind") or _KIND_BY_EXT.get(ext, "image"),
                    mime=meta.get("mime") or _MIME_BY_EXT.get(
                        ext, "application/octet-stream"),
                    filename=meta.get("filename") or Path(rel).name,
                    parameters=meta.get("parameters") or {},
                    metadata=meta.get("metadata") or {},
                    lineage=meta.get("lineage") or (),
                    tags=meta.get("tags") or (),
                    source="import")
                count += 1
        return count

    def import_dir(self, directory: Path, *, source: str = "import") -> int:
        """Ingest loose files (e.g. legacy runtime/outputs) into the store."""
        directory = Path(directory)
        if not directory.is_dir():
            return 0
        count = 0
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            ext = path.suffix.lstrip(".").lower()
            if ext not in _KIND_BY_EXT:
                continue
            self.ingest_file(path, metadata={"imported_from": str(path)}, source=source)
            count += 1
        return count


_default: Optional[AssetStore] = None


def default_store() -> AssetStore:
    global _default
    if _default is None:
        root = os.environ.get("EC_ASSET_ROOT")
        _default = AssetStore(Path(root) if root else None)
    return _default