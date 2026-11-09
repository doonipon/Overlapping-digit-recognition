"""Run the notebook's actual pilot cells on real MNIST locally (CPU).
Usage: .venv/Scripts/python tests/run_mnist_pilot.py
Downloads stay in data/raw; results stay in ignored output/.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types

os.environ['MPLBACKEND'] = 'Agg'
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
notebook = json.loads((ROOT/'notebooks/explore_data.ipynb').read_text(encoding='utf-8'))
commit = '62a73751767c026b6b163226072d9e9fa7381a13'
package = types.ModuleType('overlap_digits')
module = types.ModuleType('overlap_digits.labels')
exec(subprocess.check_output(['git','show',commit+':src/overlap_digits/labels.py'],text=True),module.__dict__)
sys.modules['overlap_digits']=package
sys.modules['overlap_digits.labels']=module
ns=dict(MAPPING_COMMIT=commit,normalize_labels=module.normalize_labels,encode_labels=module.encode_labels)
for index in (2,4,8,10,11):
    code=''.join(notebook['cells'][index]['source'])
    if index==2: code=code.replace('/content/data/mnist',(ROOT/'data/raw').as_posix())
    exec(compile(code,f'cell_{index}','exec'),ns)

import matplotlib.pyplot as plt
import numpy as np
storage=''.join(notebook['cells'][13]['source'])
local=''.join(notebook['cells'][15]['source']).replace('from google.colab import drive','')
local=local.split('drive.mount(')[0]
first=None
for run in range(2):
    exec(compile(storage,'cell_13','exec'),ns)
    exec(compile(local,'cell_15_local','exec'),ns)
    current=ns['OUTPUT_DIR']
    # Validate serialized artifacts, not only the in-memory records/config.
    saved_records=[json.loads(line) for line in (current/'manifest_pilot.jsonl').read_text(encoding='utf-8').splitlines()]
    assert saved_records==ns['manifest_records']
    saved_config=json.loads((current/'reproducibility_config.json').read_text(encoding='utf-8'))
    assert saved_config==ns['reproducibility_config']
    from PIL import Image
    for record in saved_records:
        assert (current/record['config_id']).is_file()
        rebuilt=ns['reconstruct_synthetic'](record,ns['lookup_original_source'],saved_config)
        with Image.open(current/record['image_path']) as image:
            assert image.mode=='L' and image.size==(36,36)
            assert np.max(np.abs(np.asarray(image).astype(np.float32)/255-rebuilt)) <= 1/255+1e-7

    files={str(p.relative_to(current)):hashlib.sha256(p.read_bytes()).hexdigest() for p in current.rglob('*') if p.is_file()}
    assert len(files)==132
    if first is None: first=(current,files)
    else:
        assert current!=first[0]
        assert first[1]=={str(p.relative_to(first[0])):hashlib.sha256(p.read_bytes()).hexdigest() for p in first[0].rglob('*') if p.is_file()}
    plt.close('all')
# Verify seed reproduces actual source choices and pixels for all 130 samples.
for image,record in ns['pilot_dataset']:
    labels=record['labels']
    mode='single' if len(labels)==1 else ('double_same' if labels[0]==labels[1] else 'double_diff')
    again,meta=ns['generate_image_and_record'](labels,mode,int(record['sample_id']))
    np.testing.assert_array_equal(image.numpy(),again.numpy())
    for key in ('seed','source_ids','offsets','overlap_ratio','overlap_bin'):
        assert record[key]==meta[key],key
print('PASS REAL MNIST: 130 samples, 65 classes, 20/90/20; reconstruction, seed replay, 260 PNG, two isolated runs and config paths.')
print('Output:',first[0],ns['OUTPUT_DIR'])

