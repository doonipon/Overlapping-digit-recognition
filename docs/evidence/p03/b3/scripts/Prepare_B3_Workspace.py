"""Tái dựng workspace kiểm thử từ ba SHA pin; không sửa repository nguồn."""
import argparse
import pathlib
import subprocess

P03 = "797a8dea8f78f5242350d2ca6d0922ad5f6580f5"
LOSS = "ac8508bb4ea26e367577677cc67c0b82f63d8aa2"
ENGINE = "11ad54ac0435b707d8beca2b5bb61271abbaee12"

def main():
    """Clone vào nơi chưa tồn tại, pin P03 và thêm nguyên bytes các file P04."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--destination", type=pathlib.Path, required=True)
    args = parser.parse_args()
    dest = args.destination.resolve()
    assert not dest.exists(), "Không ghi đè workspace cũ"
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--no-hardlinks", "--no-checkout", args.source_repo, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--detach", P03], check=True)
    def git(*argv):
        """Đọc Git trong clone mới; không fetch/checkout ở nguồn."""
        return subprocess.run(["git", "-C", str(dest), *argv], capture_output=True, check=True).stdout
    overlays = {
        LOSS: ["src/overlap_digits/losses.py", "tests/test_losses.py", "configs/p04_pilot_v1.json"],
        ENGINE: git("ls-tree", "-r", "--name-only", ENGINE, "src/overlap_digits/training").decode().splitlines()
                + ["tests/test_training_engine.py", "tests/test_training_checkpoint.py", "tests/test_training_runner.py"]
    }
    for sha, paths in overlays.items():
        for rel in paths:
            target = dest / rel
            assert not target.exists(), rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(git("show", sha + ":" + rel))
    print("Workspace source nguyên bản đã chuẩn bị:", dest)
    print("P03:", P03, "Loss:", LOSS, "Engine:", ENGINE)
    print("Không có source edits; chưa chạy tests trong workspace mới này.")

if __name__ == "__main__":
    main()
