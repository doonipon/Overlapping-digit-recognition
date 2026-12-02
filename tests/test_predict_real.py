"""Kiểm CLI bằng fixture rõ nhãn; không dùng MOCK thay smoke real-dev."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from overlap_digits import e0_adapter, predict
from test_e0_adapter import FixtureConfig
from test_inference import FixtureCapsules, checkpoint_fixture


def fixture_preprocess(path, config):
    """Đọc fixture PNG nhỏ cho unit tests, không thay implementation P06-A."""
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("L"), dtype=np.float32)/255).unsqueeze(0)


class RealImageCLITests(unittest.TestCase):
    """Đi qua factory E0 và loader P04 thật với identity binary fixture."""

    def setUp(self):
        """Tạo ảnh/checkpoint/config unit riêng trong thư mục tạm."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root/"MOCK.png"
        Image.fromarray(np.arange(1296,dtype=np.uint16).reshape(36,36).astype(np.uint8)).save(self.image)
        self.config = self.root/"MOCK_config.json"
        self.config.write_text(json.dumps(e0_adapter.GLOBAL_CONFIG),encoding="utf-8")
        self.checkpoint = self.root/"MOCK.pt"
        payload = checkpoint_fixture(FixtureCapsules(37))
        payload.update(epoch=5,code_commit=e0_adapter.E0_SOURCE,run_id=e0_adapter.E0_RUN_ID)
        torch.save(payload,self.checkpoint)
        module = types.ModuleType("overlap_digits.preprocessing")
        module.PreprocessingConfig = FixtureConfig
        module.preprocess_image = fixture_preprocess
        self.module = module
        for item in [
            patch.dict(sys.modules,{"overlap_digits.preprocessing":module}),
            patch("overlap_digits.e0_adapter.CapsNet",FixtureCapsules),
            patch("overlap_digits.e0_adapter.E0_SHA256",hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()),
            patch("overlap_digits.predict.P06A_GLOBAL_SHA256",hashlib.sha256(self.config.read_bytes()).hexdigest()),
        ]:
            item.start();self.addCleanup(item.stop)

    def call(self,extra=None):
        """Thu stdout/stderr và exit code từ cùng entrypoint CLI."""
        args=["--image",str(self.image),"--checkpoint",str(self.checkpoint),
              "--input-mode","real-image","--real-config",str(self.config)]
        if extra:args+=extra
        out,err=io.StringIO(),io.StringIO()
        with contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
            code=predict.main(args)
        return code,out.getvalue(),err.getvalue()

    def assert_user_error(self,extra=None):
        """Lỗi không được xuất prediction hoặc traceback."""
        code,out,err=self.call(extra)
        self.assertEqual(code,2)
        self.assertEqual(out,"")
        self.assertIn("Lỗi P06-B",err)
        self.assertNotIn("Traceback",err)
        return err

    def test_success_and_strict_loader(self):
        """Xuất đúng schema, giữ metadata P04 và weights_only/CPU."""
        from overlap_digits.training.checkpoint import load_model_for_inference
        with patch("overlap_digits.e0_adapter.load_model_for_inference",wraps=load_model_for_inference) as loader:
            with patch("overlap_digits.training.checkpoint.torch.load",wraps=torch.load) as load:
                code,out,err=self.call()
        self.assertEqual((code,err),(0,""))
        result=json.loads(out)
        self.assertEqual(set(result),{"class_id","labels","scores","capsule_score","run_id","input_mode"})
        self.assertEqual(result["labels"],[3,3])
        self.assertEqual(len(result["scores"]),65)
        self.assertEqual(result["input_mode"],"real-image")
        self.assertEqual(loader.call_args.kwargs["preprocessing"],{"version":"p04-png-v1","scale":"uint8/255"})
        self.assertEqual(load.call_args.kwargs,{"map_location":"cpu","weights_only":True})
        self.assertNotIn("confidence",result)

    def test_missing_real_config(self):
        """Không tự sinh JSON khi thiếu tham số."""
        out,err=io.StringIO(),io.StringIO()
        with contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
            code=predict.main(["--image",str(self.image),"--checkpoint",str(self.checkpoint),
                               "--input-mode","real-image"])
        self.assertEqual(code,2);self.assertEqual(out.getvalue(),"")
        self.assertIn("--real-config",err.getvalue())

    def test_wrong_config_hash(self):
        """Config sai hash bị chặn trước khi nạp E0."""
        self.config.write_text("{}",encoding="utf-8")
        with patch.object(e0_adapter.ExperimentalE0Session,"from_e0_checkpoint") as factory:
            self.assert_user_error()
        factory.assert_not_called()

    def test_invalid_config_json(self):
        """Hash fixture đúng vẫn phải kiểm JSON/UTF-8/object."""
        for raw in (b"{broken",b"[]",b"\xff"):
            self.config.write_bytes(raw)
            with self.subTest(raw=raw),patch.object(predict,"P06A_GLOBAL_SHA256",hashlib.sha256(raw).hexdigest()):
                self.assert_user_error()

    def test_wrong_global_values(self):
        """Adapter vẫn từ chối config sai dù hash fixture đúng."""
        raw=json.dumps({**e0_adapter.GLOBAL_CONFIG,"background_method":"adaptive"}).encode()
        self.config.write_bytes(raw)
        with patch.object(predict,"P06A_GLOBAL_SHA256",hashlib.sha256(raw).hexdigest()):
            self.assert_user_error()

    def test_missing_config_file(self):
        """JSON không tồn tại báo lỗi dễ hiểu."""
        self.assert_user_error(["--real-config",str(self.root/"missing.json")])

    def test_wrong_checkpoint(self):
        """Không nạp binary sai E0 dù là checkpoint hợp lệ khác."""
        self.checkpoint.write_bytes(b"not approved E0")
        self.assertIn("SHA-256",self.assert_user_error())

    def test_missing_checkpoint(self):
        """Thiếu checkpoint không trả prediction."""
        self.assert_user_error(["--checkpoint",str(self.root/"missing.pt")])

    def test_missing_dependency(self):
        """Thiếu P06-A chính thức báo lỗi, không fallback."""
        with patch.dict(sys.modules,{"overlap_digits.preprocessing":None}):
            self.assertIn("P06-A",self.assert_user_error())

    def test_missing_and_corrupt_image(self):
        """Ảnh thiếu/hỏng qua đường CLI đều exit2."""
        self.assert_user_error(["--image",str(self.root/"missing.png")])
        bad=self.root/"bad.png";bad.write_bytes(b"broken image")
        self.assert_user_error(["--image",str(bad)])

    def test_empty_image(self):
        """Ảnh trắng/đen trống bị tensor contract từ chối."""
        Image.new("L",(36,36),0).save(self.image)
        self.assert_user_error()

    def test_runtime_failure(self):
        """Lỗi inference không xuất JSON thành công giả."""
        with patch.object(FixtureCapsules,"forward",side_effect=RuntimeError("test failure")):
            self.assertIn("test failure",self.assert_user_error())

    def test_checkpoint_metadata_config_is_not_real_config(self):
        """Từ chối --config riêng của P04 trên nhánh real-image."""
        self.assertIn("--config",self.assert_user_error(["--config",str(self.config)]))

    def test_real_config_not_silently_ignored_for_p04(self):
        """Tham số nhánh raw không bị bỏ qua ở p04-png."""
        self.assert_user_error(["--input-mode","p04-png"])

    def test_checkpoint_config_and_image_unchanged(self):
        """CLI đọc file gốc, không sửa checkpoint/config/ảnh."""
        before={p:p.read_bytes() for p in (self.checkpoint,self.config,self.image)}
        self.assertEqual(self.call()[0],0)
        self.assertTrue(all(p.read_bytes()==raw for p,raw in before.items()))

    def test_required_image_argument(self):
        """Argparse xử lý tham số ảnh thiếu bằng exit2."""
        err=io.StringIO()
        with contextlib.redirect_stderr(err),self.assertRaises(SystemExit) as caught:
            predict.main(["--checkpoint","x","--input-mode","real-image"])
        self.assertEqual(caught.exception.code,2)
        self.assertIn("--image",err.getvalue())


if __name__=="__main__":
    unittest.main()
