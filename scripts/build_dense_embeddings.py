#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tender.artifacts import write_rebuild_artifact
from tender.config import get_settings


def run_build_rebuild_artifact() -> None:
    parser = argparse.ArgumentParser(description="Build offline rebuild artifact")
    parser.add_argument("--catalog-path", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    base = get_settings()
    settings = replace(base, catalog_path=Path(args.catalog_path))
    manifest = write_rebuild_artifact(
        settings=settings,
        catalog_path=Path(args.catalog_path),
        output_dir=Path(args.output_dir),
    )
    print(json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_build_rebuild_artifact()
