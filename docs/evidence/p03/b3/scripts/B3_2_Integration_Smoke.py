"""Smoke test P03–P04 thật bằng micro-batch synthetic, không huấn luyện dataset."""
import argparse
import gc
import hashlib
import inspect
import json
import math
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "workspace"
sys.path.insert(0, str(WORKSPACE / "src"))
import torch
from torch.utils.data import DataLoader, TensorDataset
from overlap_digits.models import CapsNet, capsule_lengths
from overlap_digits.losses import MarginLoss
from overlap_digits.training.engine import train_one_epoch, validate_one_epoch

def verify_sources():
    """Đối chiếu mọi file source với hash nguyên bản lấy từ các commit đã pin."""
    provenance = json.loads((ROOT / "reports/source_provenance.json").read_text(encoding="utf-8"))
    for rel, expected in provenance["overlaid_files"].items():
        assert hashlib.sha256((WORKSPACE / rel).read_bytes()).hexdigest() == expected["sha256"], rel
    for symbol in (CapsNet, MarginLoss, train_one_epoch, validate_one_epoch, capsule_lengths):
        assert Path(inspect.getfile(symbol)).resolve().is_relative_to(WORKSPACE)
    return provenance

def gradients(model):
    """Thống kê gradient thật theo parameter, không yêu cầu mọi phần tử khác zero."""
    rows = []
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        rows.append({"name": name, "present": grad is not None,
                     "finite": bool(torch.isfinite(grad).all()) if grad is not None else False,
                     "norm": float(grad.norm()) if grad is not None else None,
                     "nonzero": bool(torch.count_nonzero(grad)) if grad is not None else False})
    assert all(row["present"] and row["finite"] for row in rows), rows
    for prefix in ("primary_caps.", "digit_caps."):
        assert any(row["nonzero"] for row in rows if row["name"].startswith(prefix))
    return {"parameters": rows, "with_gradient": sum(r["present"] for r in rows),
            "finite_count": sum(r["finite"] for r in rows),
            "nonzero_count": sum(r["nonzero"] for r in rows),
            "total_l2_norm": math.sqrt(sum(r["norm"] ** 2 for r in rows)),
            "missing": [r["name"] for r in rows if not r["present"]]}

def snapshot(model):
    """Chụp trọng số ba khối chính để đo thay đổi optimizer."""
    return {name: value.detach().clone() for name, value in model.named_parameters()
            if name.endswith("weight")}

def updates(model, before):
    """Đo max chênh lệch và xác nhận trọng số ba khối thực sự đổi, vẫn hữu hạn."""
    rows = {}
    for name, value in model.named_parameters():
        assert bool(torch.isfinite(value).all()), name
        if name in before:
            delta = float((value.detach() - before[name]).abs().max())
            rows[name] = {"max_abs_delta": delta, "changed": delta > 0}
    assert all(row["changed"] for row in rows.values()), rows
    return rows

def metrics_check(result):
    """Kiểm tra kết quả epoch một mẫu, không dùng accuracy làm tiêu chí chất lượng."""
    assert result["sample_count"] == 1, result
    assert math.isfinite(result["loss"]) and result["loss"] >= 0
    assert 0 <= result["all_label_accuracy"] <= 1

def run():
    """Chạy forward/loss/backward thủ công rồi gọi engine thật với model mới."""
    provenance = verify_sources()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    images = torch.rand(1, 1, 36, 36, dtype=torch.float32, requires_grad=True)
    class_ids = torch.tensor([3], dtype=torch.int64)
    model = CapsNet().to(device="cpu", dtype=torch.float32)
    loss_fn = MarginLoss()
    assert (loss_fn.m_plus, loss_fn.m_minus, loss_fn.lambda_) == (.9, .1, .5)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    optimizer.zero_grad(set_to_none=True)
    capsules = model(images)
    scores = capsule_lengths(capsules)
    assert tuple(capsules.shape) == (1, 65, 16)
    assert tuple(scores.shape) == (1, 65)
    for tensor in (capsules, scores):
        assert tensor.dtype == torch.float32 and tensor.device.type == "cpu"
        assert bool(torch.isfinite(tensor).all())
    assert bool((scores >= 0).all())
    loss = loss_fn(scores, class_ids)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss >= 0 and loss.requires_grad
    loss_value = float(loss.detach())
    loss.backward()
    assert images.grad is not None and torch.isfinite(images.grad).all()
    assert images.grad.norm() > 0
    grad_report = gradients(model)
    before = snapshot(model)
    optimizer.step()
    changed = updates(model, before)
    manual = {"status":"PASS","input_shape":list(images.shape),"capsule_shape":list(capsules.shape),
              "scores_shape":list(scores.shape),"dtype":str(capsules.dtype),"finite":True,
              "loss":loss_value,"input_gradient_norm":float(images.grad.norm()),
              "gradients":grad_report,"optimizer_updates":changed}
    del model, optimizer, before, capsules, scores, loss, images
    gc.collect()

    # Model mới bảo đảm bài engine độc lập với bước optimizer thủ công.
    torch.manual_seed(42)
    model = CapsNet().float()
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    loader = DataLoader(TensorDataset(torch.rand(1,1,36,36), class_ids),batch_size=1,shuffle=False)
    calls = []
    def check_loss_input(module, args):
        """Chỉ quan sát scores thật vào MarginLoss, không thay tensor hoặc kết quả."""
        assert args[0].shape == (1,65) and torch.isfinite(args[0]).all()
        calls.append(list(args[0].shape))
    handle = loss_fn.register_forward_pre_hook(check_loss_input)
    before = snapshot(model)
    try:
        trained = train_one_epoch(model, loader, optimizer, loss_fn, "cpu", capsule_lengths)
        metrics_check(trained)
        engine_grad = gradients(model)
        changed = updates(model, before)
        # Hash toàn state trước/sau validation để kiểm tra không có cập nhật.
        def state_hash():
            """Băm toàn bộ state_dict trong bộ nhớ, không lưu checkpoint."""
            h = hashlib.sha256()
            for name, tensor in model.state_dict().items():
                h.update(name.encode())
                h.update(tensor.detach().cpu().numpy().tobytes())
            return h.hexdigest()
        before_val = state_hash()
        validated = validate_one_epoch(model, loader, loss_fn, "cpu", capsule_lengths)
        metrics_check(validated)
        assert state_hash() == before_val
        assert len(calls) == 2
    finally:
        handle.remove()
    return {"status":"PASS", "timestamp_utc":datetime.now(timezone.utc).isoformat(),
            "timestamp_local":datetime.now().astimezone().isoformat(),
            "environment":{"python":sys.version,"torch":torch.__version__,"os":platform.platform(),
                           "device":"cpu","dtype":"float32","threads":torch.get_num_threads()},
            "versions":{key:provenance[key] for key in ("p03","loss","engine")},
            "input_source":"synthetic torch.rand, seed=42; NOT real P02 or independent Colab",
            "batch_size":1,"manual":manual,"engine":{"status":"PASS","train":trained,
            "validate":validated,"gradients":engine_grad,"optimizer_updates":changed,
            "validation_state_unchanged":True,"loss_input_shapes":calls},
            "checkpoint_created":False,"source_edits":[],
            "command": [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve())]}

def main():
    """Ghi evidence không ghi đè; lỗi thật được lưu traceback và exit code 1."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--result",type=Path,default=ROOT/"logs/B3_2_Integration_Smoke.json")
    args=parser.parse_args()
    assert not args.result.exists(), "Không ghi đè evidence cũ"
    started=time.perf_counter()
    try:
        result=run()
        code=0
    except Exception:
        result={"status":"FAIL","exception":traceback.format_exc()}
        code=1
    result["runtime_seconds"]=time.perf_counter()-started
    with args.result.open("x",encoding="utf-8") as handle:
        json.dump(result,handle,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    raise SystemExit(code)

if __name__ == "__main__":
    main()
