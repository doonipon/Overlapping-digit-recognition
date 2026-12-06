"""Fixtures kiểm input adapter; không giả fixture là dataset E0 thật."""
import gzip
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from experiments.e1 import inputs as i
from experiments.e1.t4_notebook import make_notebook


class ExtractedInputsTests(unittest.TestCase):
    def test_linked_input_root_refused(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(Path,'is_symlink',return_value=True):
            with self.assertRaisesRegex(ValueError,'Linked input'):i.tree_files(Path(directory))

    def test_source_directory_requires_external_manifest_pin_and_exact_payload(self):
        notebook=make_notebook('a'*64,'b'*64)
        code=''.join(notebook['cells'][2]['source'])
        function=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name=='install_source')
        payload={'fixture.py':b'pass\n'};manifest=json.dumps({'files':{'fixture.py':i.sha(payload['fixture.py'])}}).encode()
        payload['source_manifest.json']=manifest
        for mode in ['valid','manifest','payload','extra']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                env={'CODE':Path(directory),'EXPECTED_SOURCE_MANIFEST_SHA':i.sha(manifest),'hashlib':hashlib,'json':json}
                exec(compile(ast.Module(body=[function],type_ignores=[]),'source-installer','exec'),env)
                values=dict(payload)
                if mode=='manifest':values['source_manifest.json']=b'{}'
                if mode=='payload':values['fixture.py']=b'changed'
                if mode=='extra':values['extra.py']=b'extra'
                if mode=='valid':
                    env['install_source'](list(values),values.__getitem__)
                    self.assertEqual((Path(directory)/'fixture.py').read_bytes(),payload['fixture.py'])
                else:
                    with self.assertRaises(ValueError):env['install_source'](list(values),values.__getitem__)

    def e0_fixture(self,root):
        root.mkdir();content={'train.jsonl':b'fixture train','images/a.png':b'opaque fixture, not PNG decode'}
        raw=json.dumps({'file_sha256':{n:i.sha(v) for n,v in content.items()}}).encode()
        for n,v in content.items():
            path=root/n;path.parent.mkdir(exist_ok=True);path.write_bytes(v)
        (root/'dataset_lock.json').write_bytes(raw)
        return i.sha(raw)

    def test_directory_payload_verified_without_repack(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);lock=self.e0_fixture(root/'input')
            before={p.relative_to(root/'input').as_posix():i.file_sha(p) for p in (root/'input').rglob('*') if p.is_file()}
            with patch.object(i,'E0_LOCK_SHA',lock):
                output,receipt=i.prepare_e0(root/'input',root/'working')
                with i.E0Reader(output) as z:self.assertEqual(z.read('train.jsonl'),b'fixture train')
            self.assertEqual(output,root/'input');self.assertFalse((root/'working').exists());self.assertFalse(receipt['repacked'])
            self.assertIn('NOT VERIFIED',receipt['original_zip_sha256'])
            self.assertEqual(receipt['payload_sha256'],'PASS')
            self.assertEqual(before,{p.relative_to(root/'input').as_posix():i.file_sha(p) for p in (root/'input').rglob('*') if p.is_file()})

    def test_original_archive_exact_sha_and_corruption_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'original.zip';lock=self.e0_fixture(root/'input')
            with zipfile.ZipFile(path,'w') as z:
                for p in (root/'input').rglob('*'):
                    if p.is_file():z.writestr(p.relative_to(root/'input').as_posix(),p.read_bytes())
            with patch.object(i,'E0_ORIGINAL_SHA',i.file_sha(path)),patch.object(i,'E0_LOCK_SHA',lock):
                result,receipt=i.prepare_e0(path,root/'not-created')
                self.assertEqual(result,path);self.assertEqual(receipt['original_zip_sha256'],'PASS')
                path.write_bytes(path.read_bytes()+b'changed')
                with self.assertRaises(ValueError):i.prepare_e0(path,root/'not-created')
            self.assertFalse((root/'not-created').exists())

    def test_changed_file_after_verification_and_new_reader_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);lock=self.e0_fixture(root/'input')
            with patch.object(i,'E0_LOCK_SHA',lock),i.E0Reader(root/'input') as reader:
                (root/'input/train.jsonl').write_bytes(b'changed after verification')
                with self.assertRaisesRegex(ValueError,'changed'):reader.read('train.jsonl')
                with self.assertRaises(ValueError):i.E0Reader(root/'input')

    def test_directory_tampered_lock_payload_or_extra_refused(self):
        for mode in ['payload','lock','extra']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);lock=self.e0_fixture(root/'input')
                if mode=='payload':(root/'input/train.jsonl').write_bytes(b'changed')
                elif mode=='lock':(root/'input/dataset_lock.json').write_text('{}')
                else:(root/'input/extra').write_bytes(b'extra')
                with patch.object(i,'E0_LOCK_SHA',lock),self.assertRaises(ValueError):i.prepare_e0(root/'input',root/'working')
                self.assertFalse((root/'working').exists())

    def test_mnist_raw_separate_folders_and_original_gzip(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);names=list(i.MNIST_RAW);payload=[b'fixture IDX images',b'fixture IDX labels']
            pins=dict(zip(names,map(i.sha,payload)))
            paths=[]
            for n,raw in zip(names,payload):
                folder=root/n;folder.mkdir();p=folder/n;p.write_bytes(raw);paths.append(p)
            with patch.object(i,'MNIST_RAW',pins):
                target,receipt=i.prepare_mnist(*paths,root/'raw-compat')
                self.assertEqual(i.read_mnist_payload(target),payload)
            self.assertTrue(all('NOT VERIFIED' in x['original_gzip_md5'] for x in receipt['files']))
            compressed=[gzip.compress(x,mtime=7) for x in payload]
            md5=dict(zip(names,[__import__('hashlib').md5(x).hexdigest() for x in compressed]))
            for p,v in zip(paths,compressed):p.write_bytes(v)
            with patch.object(i,'MNIST_RAW',pins),patch.object(i,'MNIST_MD5',md5):
                _,receipt=i.prepare_mnist(*paths,root/'gzip-compat')
            self.assertTrue(all(x['original_gzip_md5']=='PASS' for x in receipt['files']))

    def test_mnist_wrong_raw_hash_refused_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'input';folder.mkdir();a=folder/'a';a.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'IDX payload SHA'):i.prepare_mnist(a,a,root/'working')
            self.assertFalse((root/'working').exists())
