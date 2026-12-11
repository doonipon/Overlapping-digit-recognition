"""Build the deterministic source-only bundle for the shared E2-A/B/C/D/E notebook."""
import hashlib
import json
from pathlib import Path
import zipfile

BASE_COMMIT = "74b8c224cbfb15197ee2cd04374e31bd4368a51a"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def source_files(root):
    root = Path(root).resolve()
    selected = set()
    for folder in (root / "src/overlap_digits", root / "experiments/e1", root / "experiments/e2a"):
        selected.update(p for p in folder.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts)
    selected.update(root / name for name in (
        "tests/test_e2a_sampling.py",
        "tests/test_e2a_checkpoint_orchestration.py",
        "tests/test_e2a_notebook.py",
        "tests/test_e2a_resume_validation.py",
    ))
    selected.update((root / name for name in (
        "experiments/e1/config.json",
        "experiments/e1/windows_acceptance_evidence.json",
        "experiments/e2a/config.json",
    )))
    selected.update((root / "experiments/e2a/variants").glob("*.json"))
    selected.update(p for p in (root / "experiments/e2a/checkpoint_sink_init").rglob("*")
                    if p.is_file() and not p.is_symlink())
    files = {}
    for path in sorted(selected):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Refusing linked/missing source file: {path}")
        name = path.relative_to(root).as_posix()
        files[name] = path.read_bytes()
    return files


def build(root, output):
    root = Path(root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite source bundle: {output}")
    payloads = source_files(root)
    manifest = {
        "schema": "e2-kaggle-source-v1",
        "base_commit": BASE_COMMIT,
        "files": {name: sha256(raw) for name, raw in payloads.items()},
    }
    manifest_raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, raw in sorted(payloads.items()):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, raw)
        info = zipfile.ZipInfo("source_manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o100644 << 16
        archive.writestr(info, manifest_raw)
    return {"path": str(output), "sha256": sha256(output.read_bytes()),
            "manifest_sha256": sha256(manifest_raw), "file_count": len(payloads)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.output), indent=2))
