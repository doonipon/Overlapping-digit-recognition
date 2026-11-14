"""Offline contract tests; mapping is read unchanged from its pinned Git object."""
import ast
import os
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / 'notebooks/explore_data.ipynb').read_text(encoding='utf-8'))
COMMIT = '62a73751767c026b6b163226072d9e9fa7381a13'

def definitions(index, namespace):
    tree = ast.parse(''.join(NOTEBOOK['cells'][index]['source']))
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    exec(compile(tree, '<notebook>', 'exec'), namespace)

def environment():
    mapping = types.ModuleType('mapping')
    exec(subprocess.check_output(['git', 'show', COMMIT + ':src/overlap_digits/labels.py'], cwd=ROOT, text=True), mapping.__dict__)
    ns = dict(np=np, CANVAS_SIZE=36, OVERLAP_LOW_THRESHOLD=.15, OVERLAP_HIGH_THRESHOLD=.35,
              normalize_labels=mapping.normalize_labels, encode_labels=mapping.encode_labels)
    definitions(8, ns)
    definitions(10, ns)
    return ns, mapping

class PilotTests(unittest.TestCase):
    def setUp(self):
        self.ns, self.mapping = environment()
        self.base = dict(sample_id=0, split='train', domain='synthetic', labels_list=[3],
                         source_ids=[1], offsets=[[0,8]], seed=42)
    def record(self, **changes):
        return self.ns['create_manifest_record'](**(self.base | changes))
    def test_mapping(self):
        m = self.mapping
        for i in range(65): self.assertEqual(m.encode_labels(m.decode_class_id(i)), i)
        self.assertEqual(m.encode_labels([3,8]), m.encode_labels([8,3]))
        self.assertNotEqual(m.encode_labels([3]), m.encode_labels([3,3]))
    def test_invalid_manifest(self):
        for change in [dict(split='validation'), dict(seed=True), dict(seed=1.5), dict(seed='42'),
                       dict(seed=-1), dict(offsets=[[-1,0]]), dict(offsets=[[9,0]]),
                       dict(offsets=[[True,0]]), dict(offsets=[]), dict(domain='other'),
                       dict(label_status=''), dict(label_status='unknown'),
                       dict(label_status='pending '), dict(label_status=None),
                       dict(exclusion_reason=3), dict(source_ids=[]),
                       dict(labels_list=[3,3],source_ids=[1,1],offsets=[[0,0],[0,0]])]:
            with self.subTest(change=change), self.assertRaises((ValueError,TypeError)):
                self.record(**change)
    def test_source_id_format(self):
        for sid in ('mnist_train:abc','mnist_test:','mnist_train:-1','mnist_train:1:2',
                    'mnist_train:1.5','other:1','mnist_train: 1', 'mnist_train:01',
                    'mnist_train:00','mnist_train:60000'):
            with self.subTest(sid=sid),self.assertRaises(ValueError):self.record(source_ids=[sid])
        self.assertEqual(self.record(split='test',source_ids=['mnist_test:12'])['source_ids'],['mnist_test:12'])
        for sid in ('mnist_train:0','mnist_train:59999','mnist_test:0','mnist_test:9999'):
            split = 'test' if sid.startswith('mnist_test:') else 'train'
            self.assertEqual(self.record(split=split,source_ids=[sid])['source_ids'],[sid])
        with self.assertRaises(ValueError):
            self.record(labels_list=[3,3],source_ids=['mnist_train:1','mnist_train:01'],
                        offsets=[[0,0],[1,1]],blend_mode='sum_clip',overlap_ratio=.1)


    def test_mnist_source_partition_matches_split(self):
        for split, source_id in (('train', 'mnist_test:0'), ('val', 'mnist_test:0'),
                                 ('test', 'mnist_train:0')):
            with self.subTest(split=split, source_id=source_id):
                with self.assertRaisesRegex(ValueError, 'partition does not match split'):
                    self.record(split=split, source_ids=[source_id])
        with self.assertRaisesRegex(ValueError, 'out-of-range'):
            self.record(split='test', source_ids=['mnist_test:10000'])
        self.assertEqual(self.record(split='val', source_ids=['mnist_train:59999'])['split'], 'val')

    def test_overlap_pixels_valid_integer_counts(self):
        for pixels in (None, 0, 1, 36, 784):
            with self.subTest(pixels=pixels):
                record = self.record(
                    labels_list=[3, 8], source_ids=[1, 2],
                    offsets=[[0, 0], [1, 1]], blend_mode='sum_clip',
                    overlap_ratio=0 if pixels == 0 else .2,
                    overlap_pixels=pixels,
                )
                self.assertEqual(record['overlap_pixels'], pixels)
                self.assertIs(type(record['overlap_pixels']), type(pixels))

    def test_overlap_pixels_rejects_coercion_and_negative_counts(self):
        class IntLike:
            def __int__(self):
                return 2

        invalid = (
            True, False, 2.0, 2.8, -0.5, -1, float('nan'), float('inf'),
            '2', '', [], {}, complex(2, 0), IntLike(), np.bool_(True),
        )
        for pixels in invalid:
            with self.subTest(pixels=pixels):
                with self.assertRaisesRegex(ValueError, 'overlap_pixels'):
                    self.record(
                        labels_list=[3, 8], source_ids=[1, 2],
                        offsets=[[0, 0], [1, 1]], blend_mode='sum_clip',
                        overlap_ratio=.2, overlap_pixels=pixels,
                    )

    def test_label_status_accepts_only_allowed_values(self):
        for status in ('pending', 'verified', 'excluded'):
            with self.subTest(status=status):
                reason = 'duplicate or unusable image' if status == 'excluded' else None
                record = self.record(label_status=status, exclusion_reason=reason)
                self.assertEqual(record['label_status'], status)

    def test_label_status_rejects_invalid_values(self):
        for status in ('', 'unknown', 'pending ', None):
            with self.subTest(status=status), self.assertRaises(ValueError):
                self.record(label_status=status)

    def test_excluded_requires_nonempty_reason(self):
        for reason in (None, '', '   '):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                self.record(label_status='excluded', exclusion_reason=reason)
        record = self.record(label_status='excluded', exclusion_reason='duplicate image')
        self.assertEqual(record['exclusion_reason'], 'duplicate image')

    def test_other_statuses_require_null_exclusion_reason(self):
        for status in ('pending', 'verified'):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, 'exclusion_reason'):
                self.record(label_status=status, exclusion_reason='duplicate image')

    def test_real(self):
        for labels in ([3], [3,8]):
            r=self.record(domain='real',split='val',labels_list=labels,source_ids=['original:1'],
                          source_group='session-a',image_path='images/real.png',
                          seed=None,offsets=None)
            self.assertEqual(r['source_ids'], ['original:1'])
            for key in ('seed','offsets','overlap_ratio','overlap_bin','blend_mode'):
                self.assertIsNone(r[key])

    def test_real_allows_unknown_source_group(self):
        record = self.record(domain='real', split='val', source_ids=['original:1'],
                             source_group=None, image_path='images/real.png',
                             seed=None, offsets=None)
        self.assertIsNone(record['source_group'])

    def test_real_requires_nonempty_image_path(self):
        for path in (None, '', '   '):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.record(domain='real', split='val', source_ids=['original:1'],
                            source_group=None, image_path=path, seed=None, offsets=None)

    def test_real_image_path_stays_relative_to_manifest(self):
        for path in ('/images/real.png', 'C:/images/real.png', 'C:real.png',
                     '//server/share/real.png', '../real.png', r'images\..\real.png', '.'):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'image_path'):
                self.record(domain='real', split='val', source_ids=['original:1'],
                            image_path=path, seed=None, offsets=None)
    def test_reconstruct_and_png(self):
        # Controlled source pixels, not MNIST: exercise actual notebook placement functions.
        for labels in ([3], [3,3], [3,8]):
            sources=[np.random.default_rng(i).random((28,28),dtype=np.float32) for i in range(len(labels))]
            offsets=[[0,8],[8,0]][:len(labels)]
            r=self.record(labels_list=labels, source_ids=list(range(len(labels))),offsets=offsets,
                          blend_mode='sum_clip' if len(labels)==2 else None,
                          overlap_ratio=.2 if len(labels)==2 else None)
            lookup=dict(zip(r['source_ids'],sources))
            rebuilt=self.ns['reconstruct_synthetic'](r, lookup.__getitem__, {'generator': {'canvas_size':36}})
            expected=np.zeros_like(rebuilt)
            for src,(x,y) in zip(sources,offsets): expected[y:y+28,x:x+28]=np.clip(expected[y:y+28,x:x+28]+src,0,1)
            np.testing.assert_array_equal(rebuilt,expected)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'sample.png'; Image.fromarray((rebuilt*255).astype(np.uint8)).save(path)
                with Image.open(path) as image:
                    self.assertEqual(image.mode,'L'); self.assertEqual(image.size,(36,36))
                    self.assertLessEqual(np.max(np.abs(np.asarray(image)/255-rebuilt)),1/255+1e-7)
    def test_output_sessions(self):
        class Tensor:
            def __init__(self, image): self.image=image
            def squeeze(self, axis): return self
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.image
        records=[]; samples=[]
        for class_id in range(65):
            labels=self.mapping.decode_class_id(class_id)
            for repeat in range(2):
                rec=self.record(sample_id=2*class_id+repeat,labels_list=labels,
                    source_ids=[100+class_id*2+i for i in range(len(labels))],
                    offsets=[[0,0]]*len(labels),
                    blend_mode='sum_clip' if len(labels)==2 else None,
                    overlap_ratio=.2 if len(labels)==2 else None)
                records.append(rec); samples.append((Tensor(np.full((36,36),.4,dtype=np.float32)),rec))
        # Run actual storage cell, stopping before statistics/montage.
        storage=''.join(NOTEBOOK['cells'][13]['source'])
        storage=storage.split('# 4. THỐNG KÊ CHI TIẾT')[0]
        tree=ast.parse(storage)
        tree.body=[node for node in tree.body if not (
            isinstance(node,ast.Import) and any(a.name=='matplotlib.pyplot' for a in node.names))]
        ns=self.ns | dict(pilot_dataset=samples,manifest_records=records)
        old=os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                exec(compile(tree,'<storage>','exec'),ns)
                first=ns['OUTPUT_DIR']; before={p.name:p.read_bytes() for p in first.rglob('*') if p.is_file()}
                exec(compile(tree,'<storage>','exec'),ns)
                self.assertNotEqual(first,ns['OUTPUT_DIR'])
                self.assertEqual(before,{p.name:p.read_bytes() for p in first.rglob('*') if p.is_file()})
                self.assertEqual(len(list(ns['IMAGE_DIR'].glob('*.png'))),130)
                for record in records:
                    self.assertTrue((ns['OUTPUT_DIR']/record['image_path']).is_file())
                    self.assertEqual(record['config_id'],'reproducibility_config.json')
            finally: os.chdir(old)

    def test_syntax(self):
        for c in NOTEBOOK['cells']:
            if c['cell_type']=='code': ast.parse(''.join(c['source']))

if __name__=='__main__': unittest.main()
