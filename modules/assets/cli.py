"""
Asset library maintenance CLI.

    python -m modules.assets.cli rebuild
    python -m modules.assets.cli import runtime/outputs
    python -m modules.assets.cli gc            # dry run
    python -m modules.assets.cli gc --apply
    python -m modules.assets.cli stats

``EC_ASSET_ROOT`` overrides the asset root (default ``runtime/assets``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .store import default_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m modules.assets.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("rebuild", help="rebuild the index from sidecars")

    imp = sub.add_parser("import", help="ingest loose files into the store")
    imp.add_argument("directory", type=Path)
    imp.add_argument("--source", default="import")

    gc = sub.add_parser("gc", help="remove soft-deleted, unpinned assets")
    gc.add_argument("--apply", action="store_true", help="actually delete")

    sub.add_parser("stats", help="print library statistics")

    args = parser.parse_args(argv)
    store = default_store()

    if args.command == "rebuild":
        print(f"indexed {store.rebuild()} asset(s)")
    elif args.command == "import":
        print(f"imported {store.import_dir(args.directory, source=args.source)} asset(s)")
    elif args.command == "gc":
        removed = store.gc(dry_run=not args.apply)
        verb = "removed" if args.apply else "would remove"
        print(f"{verb} {len(removed)} asset(s)")
        for asset_id in removed:
            print(f"  {asset_id}")
    elif args.command == "stats":
        print(json.dumps(store.stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
