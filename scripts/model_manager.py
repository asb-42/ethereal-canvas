#!/usr/bin/env python3
"""
Central model store helper (scan / adopt / unadopt).

Adoption is a symlink: the bytes stay in the other app's cache, nothing is
copied or downloaded. The Vue "Model Manager" view calls the same functions.

Examples:
    python scripts/model_manager.py roots
    python scripts/model_manager.py scan
    python scripts/model_manager.py scan --root ~/ComfyUI/models
    python scripts/model_manager.py adopt MiniMaxAI/MiniMax-H3 \
        ~/.cache/huggingface/hub/models--MiniMaxAI--MiniMax-H3
    python scripts/model_manager.py status MiniMaxAI/MiniMax-H3
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.runtime import model_store  # noqa: E402


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.0f} {unit}" if unit in ("B", "GB", "TB") else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("roots", help="list discovery roots")

    scan = sub.add_parser("scan", help="find checkpoints under the roots")
    scan.add_argument("--root", action="append", default=None,
                      help="override the configured roots (repeatable)")

    adopt = sub.add_parser("adopt", help="symlink a found checkpoint into the store")
    adopt.add_argument("id")
    adopt.add_argument("path")
    adopt.add_argument("--kind", default="model")

    unadopt = sub.add_parser("unadopt", help="remove an adopted link (not the bytes)")
    unadopt.add_argument("id")

    status = sub.add_parser("status", help="where would this id resolve?")
    status.add_argument("id")

    args = parser.parse_args()

    if args.command == "roots":
        print(f"store: {model_store.STORE_ROOT}")
        for root in model_store.roots():
            print(f"  {root}")
        return 0

    if args.command == "scan":
        result = model_store.scan(args.root)
        print(f"store: {model_store.STORE_ROOT}")
        for model in result["models"]:
            flags = "linked" if model["adopted"] else "      "
            print(f"{flags}  {human_size(model['size']):>9}  "
                  f"{model['layout']:<12}  {model['id']}\n"
                  f"          {model['path']}")
        if result["duplicates"]:
            print("\nduplicate candidates:")
            for group in result["duplicates"]:
                print(f"  {group['id']}")
                for path in group["paths"]:
                    print(f"    {path}")
        if result["truncated"]:
            print("\nscan hit its budget; scan one root at a time", file=sys.stderr)
        return 0

    if args.command == "adopt":
        try:
            entry = model_store.adopt(args.id, args.path, kind=args.kind)
        except model_store.ModelStoreError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(entry, indent=2))
        return 0

    if args.command == "unadopt":
        removed = model_store.unadopt(args.id)
        print("removed" if removed else "not linked")
        return 0 if removed else 1

    if args.command == "status":
        print(json.dumps(model_store.status(args.id), indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
