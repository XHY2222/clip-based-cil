#!/usr/bin/env python3
"""Verify every archived source file against its server-side SHA256 inventory."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--assets-dir", type=Path, help="Directory containing downloaded Release assets")
a = p.parse_args()
inventory = [json.loads(line) for line in (ROOT / "archive/source_inventory.jsonl").read_text().splitlines()]
checked = {}
for entry in inventory:
    if entry["destination"] != "git":
        continue
    path = ROOT / entry["path"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert path.stat().st_size == entry["bytes"] and digest == entry["sha256"], entry["path"]
    checked["git"] = checked.get("git", 0) + 1

if a.assets_dir:
    assets = json.loads((ROOT / "archive/release_assets.json").read_text())
    for asset in assets:
        path = a.assets_dir / asset["name"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == asset["sha256"] and path.stat().st_size == asset["bytes"], path.name
        expected = {x["path"]: x for x in inventory if x["destination"] == asset["destination"]}
        seen = set()
        with tarfile.open(path, "r:gz") as archive:
            for member in archive:
                if member.isdir():
                    continue
                assert member.isfile() and member.name in expected, member.name
                entry = expected[member.name]
                with archive.extractfile(member) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                assert digest == entry["sha256"] and member.size == entry["bytes"], member.name
                seen.add(member.name)
        assert seen == set(expected), sorted(set(expected) - seen)
        checked[asset["destination"]] = len(seen)

print(json.dumps({"verified_files": checked, "status": "ok"}, ensure_ascii=False))
