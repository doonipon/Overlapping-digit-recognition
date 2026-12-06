"""Exact numerical arithmetic, strict pixels/SHA, runtime-cache portability."""
from fractions import Fraction
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.e1 import pipeline as p
from experiments.e1 import numeric as n
from experiments.e1 import execution as e

ROOT=Path(__file__).resolve().parents[1]


class PortableReplayTests(unittest.TestCase):
    def test_multiply_add_matches_exact_rational_rounding(self):
        rng=np.random.default_rng(42)
        for a,b,c in rng.uniform(-10,10,(128,3)).astype(np.float32):
            exact=Fraction(float(a))*Fraction(float(b))+Fraction(float(c))
            guess=np.float32(float(exact))
            choices=[guess,np.nextafter(guess,np.float32(-np.inf)),np.nextafter(guess,np.float32(np.inf))]
            expected=min(choices,key=lambda x:(abs(Fraction(float(x))-exact),int(x.view(np.uint32))&1))
            self.assertEqual(int(n.madd(a,b,c).view(np.uint32)),int(expected.view(np.uint32)))

    def test_lattice_and_identity_quantized_pixels(self):
        identity=np.array([[1,0,0],[0,1,0]],np.float32)
        image=np.arange(4096,dtype=np.uint16).reshape(64,64).astype(np.uint8)
        actual=n.warp(image.astype(np.float32)/255,identity,np.zeros((2,4,4),np.float32),.6)
        self.assertTrue(np.array_equal(np.rint(actual*255).astype(np.uint8),image))
        self.assertTrue(np.array_equal(n.bicubic_flow(np.ones((2,4,4),np.float32)),np.ones((64,64,2),np.float32)))

    def test_geometry_does_not_call_torch_kernels(self):
        cfg=json.loads((ROOT/'experiments/e1/config.json').read_text())
        raw=np.zeros((28,28),np.uint8);raw[5:23,10:14]=255
        with patch('torch.nn.functional.affine_grid',side_effect=AssertionError('backend-dependent')),patch('torch.nn.functional.interpolate',side_effect=AssertionError('backend-dependent')),patch('torch.nn.functional.grid_sample',side_effect=AssertionError('backend-dependent')):
            a=p.digit_patch(raw,42,True,cfg);b=p.digit_patch(raw,42,True,cfg)
        self.assertTrue(np.array_equal(a,b))

    def test_original_png_sha_and_pixels_both_required_without_tolerance(self):
        cfg=json.loads((ROOT/'experiments/e1/config.json').read_text());raw=np.zeros((28,28),np.uint8);raw[5:23,10:14]=255
        sid='mnist-train-000000';sources={sid:p.Source(sid,'mnist',1,'train',raw)}
        image,ratio,pixels=p.render([sid],[42],[[3,3]],True,11,sources,cfg)
        buf=io.BytesIO();Image.fromarray(image).save(buf,format='PNG',compress_level=0);encoded=buf.getvalue()
        row={'split':'train','labels':[1],'class_id':1,'digit_count':1,'source_ids':[sid],'augmentation_seeds':[42],
             'offsets':[[3,3]],'augmented':True,'photometric_seed':11,'overlap_ratio':ratio,'overlap_pixels':pixels,'png_sha256':p.digest(encoded)}
        self.assertTrue(np.array_equal(p.reconstruct(row,sources,cfg,reference_png=encoded),image))
        with self.assertRaisesRegex(ValueError,'checksum'):p.reconstruct(row,sources,cfg,reference_png=encoded+b'changed')
        wrong=image.copy();wrong[0,0]^=1;buf=io.BytesIO();Image.fromarray(wrong).save(buf,format='PNG');bad=buf.getvalue()
        with self.assertRaisesRegex(ValueError,'pixel'):p.reconstruct(row|{'png_sha256':p.digest(bad)},sources,cfg,reference_png=bad)

    def test_legacy_cache_optional_but_payload_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'__pycache__').mkdir();cache=root/'__pycache__/a.pyc';cache.write_bytes(b'old runtime')
            data=root/'payload.json';data.write_bytes(b'important')
            e.atomic_json(root/'session_hashes.json',{'__pycache__/a.pyc':e.file_hash(cache),'payload.json':e.file_hash(data)})
            e.atomic_json(root/'receipt.json',{'status':'COMPLETE','session_hash_index_sha256':e.file_hash(root/'session_hashes.json')})
            e.atomic_json(root/'session_state.json',{'status':'COMPLETE','receipt_sha256':e.file_hash(root/'receipt.json')})
            cache.unlink();e.verify_completed_session(root)
            data.write_bytes(b'tampered')
            with self.assertRaises(ValueError):e.verify_completed_session(root)

    def test_new_receipt_excludes_runtime_cache(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(e,'check_resources',return_value={}):
            root=Path(directory);(root/'__pycache__').mkdir();(root/'__pycache__/a.pyc').write_bytes(b'runtime')
            runner=e.StageRunner(root,root,{})
            runner.note_environment({'status':'PASS','pip_exit_code':0,'pip_check':{'status':'PASS','exit_code':0},'functional_smoke':{'status':'PASS'}})
            runner.finalize({'mode':'fixture'},[])
            self.assertNotIn('__pycache__/a.pyc',json.loads((root/'session_hashes.json').read_text()))
