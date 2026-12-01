"""Kiểm adapter bằng fixture; không thay thế evidence checkpoint/ảnh thật."""
import copy
import hashlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from overlap_digits import e0_adapter
from overlap_digits.e0_adapter import ExperimentalE0Session, GLOBAL_CONFIG
from overlap_digits.inference import InferenceError, InferenceSession, predict_request
from test_inference import FixtureCapsules, checkpoint_fixture, input_tensor


class FixtureConfig:
    """Cấu hình giả cho unit test, không phải implementation P06-A."""

    def __init__(self, **values):
        """Giữ config fixture để kiểm ranh giới metadata."""
        self.values = values

    def to_dict(self):
        """Trả bản sao config fixture."""
        return dict(self.values)


class E0AdapterTests(unittest.TestCase):
    """Dùng loader P04 thật, binary nhỏ chưa huấn luyện và identity fixture."""

    def setUp(self):
        """Tạo dữ liệu riêng, không dùng mock như evidence thật."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"fixture.pt"
        self.payload = checkpoint_fixture(FixtureCapsules(37))
        self.payload.update(epoch=5, code_commit=e0_adapter.E0_SOURCE, run_id=e0_adapter.E0_RUN_ID)
        self.module = types.ModuleType("overlap_digits.preprocessing")
        self.module.PreprocessingConfig = FixtureConfig
        self.module.preprocess_image = lambda image, config: input_tensor()[0]
        patches = [patch.dict(sys.modules, {"overlap_digits.preprocessing": self.module}),
                   patch("overlap_digits.e0_adapter.CapsNet", FixtureCapsules)]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.save()

    def save(self):
        """Lưu binary fixture trong thư mục tạm riêng."""
        torch.save(self.payload, self.path)
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def load(self, config=None):
        """Chỉ đổi identity fixture trong test; không patch strict loader."""
        with patch("overlap_digits.e0_adapter.E0_SHA256", self.digest):
            return ExperimentalE0Session.from_e0_checkpoint(
                self.path, preprocessing_config=dict(GLOBAL_CONFIG) if config is None else config)

    def test_strict_loading_and_no_rewrite(self):
        """Kiểm weights_only/CPU, hai config độc lập và file bất biến."""
        before = self.path.read_bytes()
        with patch("overlap_digits.training.checkpoint.torch.load", wraps=torch.load) as load:
            session = self.load()
        self.assertEqual(load.call_args.kwargs, {"map_location": "cpu", "weights_only": True})
        self.assertEqual(self.path.read_bytes(), before)
        info = session.experimental_provenance
        self.assertEqual(info["checkpoint_preprocessing"], {"version":"p04-png-v1","scale":"uint8/255"})
        self.assertEqual(info["inference_preprocessing"], GLOBAL_CONFIG)

    def test_wrong_hash_before_loader(self):
        """Binary không đúng phải dừng trước loader."""
        with patch("overlap_digits.e0_adapter.load_model_for_inference") as load:
            with self.assertRaisesRegex(InferenceError, "SHA-256"):
                ExperimentalE0Session.from_e0_checkpoint(self.path, preprocessing_config=dict(GLOBAL_CONFIG))
        load.assert_not_called()

    def test_invalid_config(self):
        """Config thiếu/sai/khóa lạ và kiểu sai đều bị từ chối."""
        for config in [{}, [], {**GLOBAL_CONFIG,"background_method":"adaptive"},
                       {**GLOBAL_CONFIG,"content_size":36},
                       {**GLOBAL_CONFIG,"canvas_size":36.0},
                       {**GLOBAL_CONFIG,"foreground_threshold":0.1},
                       {**GLOBAL_CONFIG,"extra":True}]:
            with self.subTest(config=config), self.assertRaises(InferenceError):
                self.load(config)

    def test_missing_config(self):
        """Không tự điền config khi caller không cung cấp."""
        with self.assertRaises(InferenceError):
            ExperimentalE0Session.from_e0_checkpoint(self.path, preprocessing_config=None)

    def test_missing_p06a(self):
        """Thiếu module chính thức phải báo lỗi."""
        with patch.dict(sys.modules, {"overlap_digits.preprocessing": None}):
            with self.assertRaisesRegex(InferenceError, "P06-A"):
                self.load()

    def test_metadata_and_state_rejected(self):
        """Strict validation thật vẫn kiểm cả metadata lẫn state_dict."""
        for field,value in [("preprocessing",dict(GLOBAL_CONFIG)),("input_size",[1,28,28]),
                            ("class_mapping_version","f"*40),("checkpoint_version","2"),
                            ("manifest_hash","bad"),("model_state",{})]:
            old = copy.deepcopy(self.payload)
            self.payload[field] = value
            self.save()
            with self.subTest(field=field), self.assertRaises(InferenceError):
                self.load()
            self.payload = old

    def test_missing_metadata(self):
        """Thiếu trường bắt buộc không vượt qua loader."""
        del self.payload["preprocessing"]
        self.save()
        with self.assertRaises(InferenceError):
            self.load()

    def test_wrong_provenance(self):
        """Kiểm epoch/source/run riêng của E0."""
        for field,value in [("epoch",9),("code_commit","a"*40),("run_id","other")]:
            old = copy.deepcopy(self.payload)
            self.payload[field] = value
            self.save()
            with self.subTest(field=field), self.assertRaises(InferenceError):
                self.load()
            self.payload = old

    def test_config_api_mismatch(self):
        """API P06-A phải giữ đúng config đã duyệt."""
        with patch.object(FixtureConfig, "to_dict", return_value={}):
            with self.assertRaises(InferenceError):
                self.load()

    def test_success_contract(self):
        """Giữ nguyên envelope và prediction keys."""
        session = self.load()
        response = predict_request(session, object(), input_mode="real-image")
        self.assertEqual(set(response), {"status","prediction","error"})
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["prediction"], session.predict_tensor(input_tensor()))
        self.assertEqual(set(response["prediction"]),
                         {"class_id","labels","scores","capsule_score","run_id"})
        self.assertFalse(session.model.training)

    def test_error_clears_prediction(self):
        """Lỗi sau request thành công không giữ prediction cũ."""
        session = self.load()
        self.assertEqual(predict_request(session, object(), input_mode="real-image")["status"], "ok")
        with patch.object(self.module, "preprocess_image", side_effect=ValueError("invalid input")):
            response = predict_request(session, None, input_mode="real-image")
        self.assertEqual(response["status"], "error")
        self.assertIsNone(response["prediction"])

    def test_invalid_tensor_output(self):
        """Vẫn kiểm tensor qua API P06-B hiện có."""
        session = self.load()
        for tensor in [torch.zeros(1,35,36),torch.full((1,36,36),float("nan")),torch.ones(1,36,36), None]:
            with patch.object(self.module, "preprocess_image", return_value=tensor):
                self.assertEqual(predict_request(session, None, input_mode="real-image")["status"], "error")

    def test_provenance_copy(self):
        """Caller không sửa được config qua provenance."""
        session = self.load()
        info = session.experimental_provenance
        info["inference_preprocessing"]["background_method"] = "legacy"
        self.assertEqual(session.experimental_provenance["inference_preprocessing"], GLOBAL_CONFIG)

    def test_default_session_stays_blocked(self):
        """Luồng cũ vẫn chặn ảnh raw."""
        session = InferenceSession(FixtureCapsules())
        self.assertEqual(predict_request(session, None, input_mode="real-image")["status"], "blocked")

    def test_constructor_does_not_enable_raw(self):
        """Chỉ factory đã kiểm checkpoint mới bật session."""
        response = predict_request(ExperimentalE0Session(FixtureCapsules()), None, input_mode="real-image")
        self.assertEqual(response["status"], "error")
        self.assertIsNone(response["prediction"])

    def test_missing_file(self):
        """File thiếu báo lỗi thân thiện."""
        with self.assertRaises(InferenceError):
            ExperimentalE0Session.from_e0_checkpoint(self.path.parent/"missing.pt",
                                                    preprocessing_config=dict(GLOBAL_CONFIG))


if __name__ == "__main__":
    unittest.main()
