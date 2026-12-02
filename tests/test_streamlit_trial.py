"""Unit doubles chỉ kiểm tra biên/cache; REAL E0 có integration evidence riêng."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock,patch

from PIL import Image,ImageDraw

from overlap_digits import streamlit_trial as trial


def png(blank=False,mode='RGB',size=(36,36),format='PNG'):
    image=Image.new(mode,size,'white')
    if not blank:ImageDraw.Draw(image).line([(10,5),(10,30)],fill='black',width=3)
    data=io.BytesIO();image.save(data,format=format);return data.getvalue()


def response(class_id):
    from overlap_digits.labels import decode_class_id
    return {'status':'ok','prediction':{'class_id':class_id,'labels':decode_class_id(class_id)},'error':None}


class StreamlitTrialTests(unittest.TestCase):
    def test_content_validation_png_jpeg_and_digest(self):
        for mode,format in [('RGB','PNG'),('L','PNG'),('P','PNG'),('RGB','JPEG')]:
            payload=png(mode=mode,format=format)
            self.assertEqual(trial.validate_upload(payload),hashlib.sha256(payload).hexdigest())

    def test_invalid_content_limits_and_crc(self):
        for payload in [None,'path',b'',b'bad',png(format='GIF')]:
            with self.subTest(payload=type(payload)),self.assertRaises(trial.TrialError):trial.validate_upload(payload)
        with patch.object(trial,'MAX_BYTES',1),self.assertRaises(trial.TrialError):trial.validate_upload(png())
        with patch.object(trial,'MAX_PIXELS',100),self.assertRaises(trial.TrialError):trial.validate_upload(png())
        damaged=bytearray(png());damaged[-5]^=1
        # CRC của IDAT phải được verify, không chỉ extension/header.
        offset=damaged.find(b'IDAT');damaged[offset+4]^=1
        with self.assertRaises(trial.TrialError):trial.validate_upload(bytes(damaged))

    def test_blank_never_enters_p06b(self):
        resource=trial.CpuResource(object())
        with patch('overlap_digits.inference.predict_request') as predict:
            with self.assertRaisesRegex(trial.TrialError,'trống'):resource.predict(png(blank=True))
            predict.assert_not_called()

    def test_original_pixels_labels_repeat_and_result_copy(self):
        from overlap_digits.labels import encode_labels
        resource=trial.CpuResource(object());payload=png();seen=[]
        for labels in [[3],[3,8],[3,3]]:
            envelope=response(encode_labels(labels))
            def infer(session,image,*,input_mode):
                seen.append(image)
                self.assertEqual(input_mode,'real-image')
                with Image.open(io.BytesIO(payload)) as original:self.assertEqual(image.tobytes(),original.tobytes())
                return envelope
            with patch('overlap_digits.inference.predict_request',side_effect=infer):
                result=resource.predict(payload)
            self.assertEqual(result['labels'],labels)
            result['labels'].append(9)
            self.assertEqual(envelope['prediction']['labels'],labels)
        self.assertEqual(set(vars(resource)),{'_session','_lock'})
        self.assertEqual(payload,png())

    def test_errors_are_safe_and_do_not_return_previous_prediction(self):
        resource=trial.CpuResource(object())
        with patch('overlap_digits.inference.predict_request',return_value=response(3)):
            good=resource.predict(png())
        for reply in [{'status':'error','error':{'message':'private/path hf_fixture_secret'}},response(3)|{'prediction':{'class_id':3,'labels':[True]}}]:
            with patch('overlap_digits.inference.predict_request',return_value=reply),self.assertRaises(trial.TrialError) as caught:
                resource.predict(png())
            self.assertNotIn('private',str(caught.exception));self.assertNotIn('hf_fixture',str(caught.exception))
        with patch('overlap_digits.inference.predict_request',side_effect=RuntimeError('private token')):
            with self.assertRaises(trial.TrialError) as caught:resource.predict(png())
        self.assertNotIn('private',str(caught.exception))
        self.assertIsNotNone(good)

    def test_concurrent_requests_serialized_and_not_retained(self):
        resource=trial.CpuResource(object());active=0;peak=0;guard=threading.Lock()
        def infer(*args,**kwargs):
            nonlocal active,peak
            with guard:active+=1;peak=max(peak,active)
            time.sleep(.03)
            with guard:active-=1
            return response(3)
        with patch('overlap_digits.inference.predict_request',side_effect=infer):
            with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(resource.predict,[png()]*4))
        self.assertEqual(peak,1);self.assertEqual(len(results),4)
        self.assertEqual(set(vars(resource)),{'_session','_lock'})

    def test_missing_partial_or_wrong_local_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);bad=root/'bad';bad.write_bytes(b'bad')
            for settings in [{},{'E0_CHECKPOINT_PATH':str(bad)},
                {'E0_CHECKPOINT_PATH':str(bad),'E0_CONFIG_PATH':str(bad)},
                {'E0_CHECKPOINT_PATH':str(root/'missing'),'E0_CONFIG_PATH':str(bad)}]:
                with self.assertRaises(trial.TrialError):trial.create_resource(settings)

    def test_remote_pin_explicit_read_token_and_no_credential_in_error(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ck=root/'best.pt';cfg=root/'locked-preprocessing-real-v2.json';ck.write_bytes(b'ck');cfg.write_bytes(b'cfg')
            settings={'E0_ARTIFACT_REPO':'owner/private','E0_ARTIFACT_REVISION':'a'*40,'ARTIFACT_READ_TOKEN':'unit-read-secret'}
            download=Mock(side_effect=[str(ck),str(cfg)])
            with patch.object(trial,'E0_SHA256',trial.sha256(ck)),patch.object(trial,'CONFIG_SHA256',trial.sha256(cfg)):
                self.assertEqual(trial._artifact_paths(settings,root,download),(ck,cfg))
            for call in download.call_args_list:
                self.assertEqual(call.kwargs['revision'],'a'*40);self.assertEqual(call.kwargs['token'],'unit-read-secret')
                self.assertEqual(call.kwargs['endpoint'],'https://huggingface.co')
            download=Mock(side_effect=RuntimeError('unit-read-secret https://private'))
            with self.assertRaises(trial.TrialError) as caught:trial._artifact_paths(settings,root,download)
            self.assertNotIn('unit-read-secret',str(caught.exception));self.assertNotIn('https://',str(caught.exception))
            for updates in [{'E0_ARTIFACT_REVISION':'main'},{'ARTIFACT_READ_TOKEN':''}]:
                download=Mock()
                with self.assertRaises(trial.TrialError):trial._artifact_paths(settings|updates,root,download)
                download.assert_not_called()
            outside=root.parent/'outside'
            with self.assertRaises(trial.TrialError):trial._artifact_paths(settings,root,Mock(return_value=str(outside)))

    def test_native_loader_once_per_creation_and_private_cache_cleanup(self):
        captured=[]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ck=root/'best.pt';cfg=root/'config.json';ck.write_bytes(b'fixture');cfg.write_text('{}')
            def paths(settings,cache,download):captured.append(cache);return ck,cfg
            with patch.object(trial,'CONFIG_SHA256',trial.sha256(cfg)),patch.object(trial,'_artifact_paths',side_effect=paths),patch('overlap_digits.e0_adapter.ExperimentalE0Session.from_e0_checkpoint',return_value=object()) as load:
                resource=trial.create_resource({})
            load.assert_called_once_with(ck,preprocessing_config={})
            self.assertIsInstance(resource,trial.CpuResource);self.assertFalse(captured[0].exists())
            with patch.object(trial,'CONFIG_SHA256',trial.sha256(cfg)),patch.object(trial,'_artifact_paths',side_effect=paths),patch('overlap_digits.e0_adapter.ExperimentalE0Session.from_e0_checkpoint',side_effect=RuntimeError('private')):
                with self.assertRaises(trial.TrialError) as caught:trial.create_resource({})
            self.assertFalse(captured[-1].exists());self.assertNotIn('private',str(caught.exception))

    def test_config_bytes_checked_again_before_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'changed.json';path.write_text('{}')
            with patch.object(trial,'_artifact_paths',return_value=(path,path)),patch('overlap_digits.e0_adapter.ExperimentalE0Session.from_e0_checkpoint') as load:
                with self.assertRaises(trial.TrialError):trial.create_resource({})
            load.assert_not_called()

    def test_streamlit_cache_single_factory_across_threads(self):
        from overlap_digits import streamlit_trial_cache as cache
        cache.get_resource.clear();self.addCleanup(cache.get_resource.clear)
        resource=object()
        with patch.object(cache,'create_resource',return_value=resource) as create,patch.dict(os.environ,{'E0_CHECKPOINT_PATH':'local','E0_CONFIG_PATH':'config'}):
            with ThreadPoolExecutor(max_workers=4) as pool:result=list(pool.map(lambda _:cache.get_resource(),range(8)))
            self.assertTrue(all(x is resource for x in result));create.assert_called_once()

    def test_ui_failure_stops_and_contains_no_internal_traceback(self):
        from streamlit.testing.v1 import AppTest
        from overlap_digits import streamlit_trial_cache as cache
        cache.get_resource.clear();self.addCleanup(cache.get_resource.clear)
        app=Path(__file__).resolve().parents[1]/'streamlit_app.py'
        with patch.object(cache,'create_resource',side_effect=trial.TrialError('private/path unit-secret')):
            at=AppTest.from_file(str(app)).run(timeout=20)
        self.assertEqual(len(at.exception),0);self.assertEqual(len(at.error),1)
        self.assertNotIn('unit-secret',at.error[0].value);self.assertNotIn('private/path',at.error[0].value)
        self.assertEqual(len(at.button),0)


if __name__=='__main__':unittest.main()
