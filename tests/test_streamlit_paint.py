"""Unit biên PNG/state; browser REAL có evidence riêng, không suy accuracy từ doubles."""
import base64
import io
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from overlap_digits.streamlit_paint import snapshot_png, paint_reply, upload_preview, public_error, MAX_ENCODED
from overlap_digits.streamlit_trial import TrialError


def request(mode='RGB', blank=False, size=(280, 280), format='PNG'):
    image = Image.new(mode, size, (255, 255, 255, 0) if mode == 'RGBA' else 'white')
    if not blank:
        ImageDraw.Draw(image).line([(70, 30), (70, 240)], fill='black', width=8)
    data = io.BytesIO()
    image.save(data, format=format)
    return {'id': 'request-unit', 'revision': 1,
            'png': 'data:image/png;base64,' + base64.b64encode(data.getvalue()).decode()}


class StreamlitPaintTests(unittest.TestCase):
    def test_public_errors_hide_technical_and_private_details(self):
        for error in [RuntimeError('private/path secret'), TrialError('P06-B REAL CPU E0')]:
            for drawing in [False, True]:
                message = public_error(error, drawing=drawing)
                self.assertNotIn('private', message); self.assertNotIn('secret', message)
                self.assertNotIn('E0', message); self.assertNotIn('P06-B', message)
        blank = TrialError('Vùng vẽ đang trống. Vui lòng vẽ chữ số trước.')
        self.assertEqual(public_error(blank, drawing=True), str(blank))

    def test_public_branding_and_upload_empty_state(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest
        from overlap_digits import streamlit_trial_cache as cache
        cache.get_resource.clear(); self.addCleanup(cache.get_resource.clear)
        with patch.object(cache, 'create_resource', return_value=object()):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'streamlit_app.py')).run(timeout=20)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, 'Nhận diện chữ số')
        self.assertEqual(list(app.radio[0].options), ['Tải ảnh', 'Vẽ trực tiếp'])
        self.assertEqual(len(app.warning), 0)
        self.assertIn('Kết quả nhận diện do AI tạo ra và có thể chưa chính xác.', [x.value for x in app.caption])
        self.assertEqual(app.button[0].label, 'Nhận diện')
        self.assertIn('Tải ảnh lên', app.info[0].value)

    def test_component_registers_with_real_streamlit_inline_css(self):
        # Một dòng CSS có selector [] bị heuristics Components v2 coi là glob/path.
        from overlap_digits.streamlit_paint import component_definition
        component_definition.cache_clear()
        self.assertTrue(callable(component_definition()))

    def test_upload_preview_rgb_thumbnail_does_not_change_input(self):
        for mode, format in [('RGB', 'PNG'), ('RGBA', 'PNG'), ('RGB', 'JPEG')]:
            value = request(mode=mode, size=(1080, 1080), format=format)
            payload = base64.b64decode(value['png'].split(',')[1]); before = bytes(payload)
            preview = upload_preview(payload)
            with Image.open(io.BytesIO(preview)) as image:
                self.assertEqual(image.mode, 'RGB')
                self.assertEqual(image.size, (560, 560))
            self.assertEqual(payload, before)

    def test_invalid_upload_preview_rejected_before_predict(self):
        for value in [b'bad', b'', None]:
            with self.assertRaises(TrialError): upload_preview(value)
        with patch('overlap_digits.streamlit_trial.MAX_BYTES', 1):
            with self.assertRaises(TrialError): upload_preview(base64.b64decode(request()['png'].split(',')[1]))

    def test_blank_or_transparent_upload_preview_rejected(self):
        for mode in ['RGB', 'RGBA']:
            data = base64.b64decode(request(mode=mode, blank=True)['png'].split(',')[1])
            with self.assertRaisesRegex(TrialError, 'trống'): upload_preview(data)

    def test_callback_factory_failure_is_safe_and_visible(self):
        import streamlit_app as app
        state = {'input_mode': 'Paint', 'paint_epoch': 2, 'paint_2': {'predict': request()}}
        with patch.object(app.st, 'session_state', state), patch.object(app, 'get_resource', side_effect=RuntimeError('private/path secret')):
            app.paint_predict('paint_2', 2)
        reply = state['paint_reply']
        self.assertEqual(reply['status'], 'error'); self.assertEqual(reply['id'], 'request-unit')
        self.assertNotIn('prediction', reply); self.assertNotIn('secret', reply['message'])

    def test_rgb_geometry_and_pixels_preserved(self):
        value = request()
        payload = snapshot_png(value)
        with Image.open(io.BytesIO(payload)) as image:
            self.assertEqual(image.mode, 'RGB'); self.assertEqual(image.size, (280, 280))
            self.assertEqual(image.getpixel((70, 100)), (0, 0, 0))
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(value, request())

    def test_rgba_composited_white_and_exported_without_alpha(self):
        with Image.open(io.BytesIO(snapshot_png(request(mode='RGBA')))) as image:
            self.assertEqual(image.mode, 'RGB')
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(image.getpixel((70, 100)), (0, 0, 0))

    def test_blank_and_transparent_rejected_before_inference(self):
        for mode in ['RGB', 'RGBA']:
            resource = Mock()
            reply = paint_reply(resource, request(mode=mode, blank=True))
            resource.predict.assert_not_called()
            self.assertEqual(reply['status'], 'error'); self.assertNotIn('prediction', reply)

    def test_invalid_snapshot_metadata_and_encoding(self):
        valid = request()
        for value in [None, {}, valid | {'revision': True}, valid | {'revision': -1},
                      valid | {'id': ''}, valid | {'id': 'x'*81}, valid | {'png': 'bad'},
                      valid | {'png': 'data:image/png;base64,%%%!!'}, valid | {'png': 'x'*(MAX_ENCODED+1)}]:
            with self.subTest(value=type(value)), self.assertRaises(TrialError):
                snapshot_png(value)

    def test_corrupt_png_wrong_size_and_wrong_codec(self):
        for value in [request(size=(36, 36)), request(format='JPEG')]:
            with self.assertRaises(TrialError): snapshot_png(value)
        value = request(); raw = bytearray(base64.b64decode(value['png'].split(',')[1]))
        raw[raw.index(b'IDAT')+4] ^= 1
        value['png'] = 'data:image/png;base64,' + base64.b64encode(raw).decode()
        with self.assertRaises(TrialError): snapshot_png(value)

    def test_single_different_repeated_labels_and_request_binding(self):
        for labels in [[3], [3, 8], [3, 3]]:
            resource = Mock(); resource.predict.return_value = {'labels': labels}
            value = request(); result = paint_reply(resource, value)
            self.assertEqual(result['prediction']['labels'], labels)
            self.assertEqual((result['id'], result['revision']), (value['id'], 1))
            with Image.open(io.BytesIO(resource.predict.call_args.args[0])) as image:
                self.assertEqual(image.mode, 'RGB')

    def test_inference_error_has_no_old_prediction_or_private_details(self):
        resource = Mock(); resource.predict.side_effect = RuntimeError('private/path secret')
        result = paint_reply(resource, request())
        self.assertEqual(result['status'], 'error'); self.assertNotIn('prediction', result)
        self.assertNotIn('private', result['message']); self.assertNotIn('secret', result['message'])

    def test_mode_change_resets_predictions_and_epoch(self):
        import streamlit_app as app
        state = {'prediction': {'labels': [1]}, 'paint_reply': {'prediction': [2]}, 'paint_epoch': 3}
        with patch.object(app.st, 'session_state', state): app.change_mode()
        self.assertEqual(state, {'paint_epoch': 4})

    def test_inflight_reply_discarded_after_mode_change(self):
        import streamlit_app as app
        state = {'input_mode': 'Paint', 'paint_epoch': 2, 'paint_2': {'predict': request()}}
        resource = Mock()
        def predict(_):
            state['input_mode'] = 'Upload'; state['paint_epoch'] = 3
            return {'labels': [1]}
        resource.predict.side_effect = predict
        with patch.object(app.st, 'session_state', state), patch.object(app, 'get_resource', return_value=resource):
            app.paint_predict('paint_2', 2)
        self.assertNotIn('paint_reply', state)


if __name__ == '__main__': unittest.main()
