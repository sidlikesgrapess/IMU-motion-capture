"""Export the skeleton description (JSON) for the Blender add-on.

    python tools/export_skeleton.py --out skeleton.json            # config/ of the repository
    python tools/export_skeleton.py --config-dir my_config --height 1.82 --out -   # to stdout

The JSON (format documented in ``mocap/outputs/skeleton_json.py``) is read by the add-on operator
*Create Mocap Armature* ("Skeleton JSON" field) and by the live retargeting.  ``--update-addon``
rewrites the add-on's built-in default (``blender_addon/mocap_live/default_skeleton.json``) from
the repository's ``config/body.yaml``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from mocap.config import Config
from mocap.outputs.skeleton_json import skeleton_description
from mocap.skeleton import Skeleton

HOST_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ADDON_JSON = HOST_DIR / "blender_addon" / "mocap_live" / "default_skeleton.json"
JSON_INDENT = 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config-dir", type=Path, default=None, help="directory with the YAML files")
    ap.add_argument("--height", type=float, default=None, help="override body height (m)")
    ap.add_argument("--out", default="-", help="output path, '-' for stdout (default)")
    ap.add_argument(
        "--update-addon",
        action="store_true",
        help=f"write the add-on's built-in default skeleton ({DEFAULT_ADDON_JSON.name})",
    )
    return ap


def export_text(config_dir: Path | None = None, height_m: float | None = None) -> str:
    """The JSON text for the skeleton of ``config_dir`` (default: the repository config)."""
    cfg = Config.load(config_dir) if config_dir is not None else Config.load()
    body = cfg.body
    if height_m is not None:
        body = dataclasses.replace(body, height_m=height_m)
    return json.dumps(skeleton_description(Skeleton.from_config(body)), indent=JSON_INDENT) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    text = export_text(args.config_dir, args.height)
    if args.update_addon:
        DEFAULT_ADDON_JSON.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {DEFAULT_ADDON_JSON}", file=sys.stderr)
    if args.out == "-":
        if not args.update_addon:
            sys.stdout.write(text)
    else:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
