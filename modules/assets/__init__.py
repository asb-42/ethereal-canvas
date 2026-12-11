"""
Asset library: sharded content-addressed blobs + sidecars + SQLite index.

See ``docs/plans/05-asset-management.md``. Importing this package is cheap; it
does not touch the network or heavy ML dependencies.
"""

from .store import AssetRecord, AssetStore, default_store

__all__ = ["AssetRecord", "AssetStore", "default_store"]
