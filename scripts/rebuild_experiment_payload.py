"""Reconstruct the pinned unpacked Kaggle source payload; the original ZIP is separate."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "docs/evidence/final/provenance"


def relative_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid source manifest path: {name}")
    return Path(*path.parts)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verified_bytes(raw, expected, path):
    lf = raw.replace(b"\r\n", b"\n")
    for candidate in (raw, lf, lf.replace(b"\n", b"\r\n")):
        if digest(candidate) == expected:
            return candidate
    raise ValueError(f"No byte-equivalent source for {path}")


def rebuild(release, destination):
    manifest_path = MANIFESTS / f"{release}-source-manifest.json"
    raw_manifest = manifest_path.read_bytes()
    files = json.loads(raw_manifest)["files"]
    with tempfile.TemporaryDirectory(prefix="overlap-source-") as work:
        scratch = Path(work)
        for name in files:
            path = relative_path(name)
            target = scratch / path
            target.parent.mkdir(parents=True, exist_ok=True)
            source = (ROOT / path).read_bytes()
            target.write_bytes(source if digest(source) == files[name] else source.replace(b"\r\n", b"\n"))
        if release == "e1-v15":
            patch = ROOT / "experiments/releases/e1-v15-source.patch"
            subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=scratch, check=True)
        for name, expected in files.items():
            target = scratch / relative_path(name)
            target.write_bytes(verified_bytes(target.read_bytes(), expected, name))
        (scratch / "source_manifest.json").write_bytes(raw_manifest)
        shutil.copytree(scratch, destination)
    print(f"PASS {len(files)} payload SHA-256; manifest SHA-256 {digest(raw_manifest)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release", choices=("e1-v15", "e2-v9.2"))
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    rebuild(args.release, args.destination)
