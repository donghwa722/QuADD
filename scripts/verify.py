"""Offline consistency checks. Standard library only, no model execution."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from tables import verify_tables

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def check_files():
    checksums = DATA / "checksums.json"
    manifest = json.loads(checksums.read_text(encoding="utf-8"))
    files = {
        path.relative_to(ROOT).as_posix()
        for folder in (DATA, ROOT / "results")
        for path in folder.rglob("*")
        if path.is_file() and path != checksums and not path.name.startswith(".")
    }
    if files != set(manifest):
        raise ValueError(f"Missing files: {sorted(manifest.keys() - files)}. "
                         f"Files without checksums: {sorted(files - manifest.keys())}")
    for name, expected in manifest.items():
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"File differs from the recorded copy: {name}")
    print(f"Checked {len(manifest)} data and result files.")
    return manifest


def check_weights(manifest):
    folder = DATA / "weights"
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    for fit in (*index["fits"].values(), index["direct"]):
        if manifest.get("data/weights/" + fit["file"]) != fit["sha256"]:
            raise ValueError(f"Weight index and checksums disagree for {fit['file']}")
    for name, fit in index["fits"].items():
        schema = fit["schema"]
        if schema not in index["schemas"] or fit["file"] != name + ".npz":
            raise ValueError(f"Unknown parameter schema or file for {name}")
        with ZipFile(folder / fit["file"]) as archive:
            members = archive.namelist()
            count = 220 if schema == "DeepBypass" else 225
            if len(members) != count or len(set(members)) != count:
                raise ValueError(f"Unexpected parameter list for {name}")
            for key in members:
                if not key.endswith(".npy") or "/" in key:
                    raise ValueError(f"Unexpected member in {name}: {key}")
    direct = json.loads((folder / index["direct"]["file"]).read_text(encoding="utf-8"))
    for key in ("operator_real", "operator_imag"):
        if len(direct[key]) != 16 or any(len(row) != 4 for row in direct[key]):
            raise ValueError(f"Unexpected Direct operator shape for {key}")
    print(f"Checked {len(index['fits'])} parameter archives and the Direct operator.")


if __name__ == "__main__":
    manifest = check_files()
    check_weights(manifest)
    verify_tables()
