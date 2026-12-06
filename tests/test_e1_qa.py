"""QA template, counterfactual layers và notebook schema; không giả human approval."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.e1 import pipeline as p
from experiments.e1.qa import summarize_reviews,decomposition,export,FIELDS
from experiments.e1.benchmark import summarize_sampling

ROOT=Path(__file__).resolve().parents[1]


class E1QATests(unittest.TestCase):
    def test_qa_coverage_attribution_and_statistics(self):
        rows=[{'sample_id':'a','png_sha256':'a'*64,'class_id':0,'overlap_bin':None},
              {'sample_id':'b','png_sha256':'b'*64,'class_id':10,'overlap_bin':'high'}]
        reviews=[dict(zip(FIELDS,[r['sample_id'],r['png_sha256'],'','','',''])) for r in rows]
        self.assertEqual(summarize_reviews(rows,reviews)['overall']['pending'],2)
        original=copy.deepcopy(rows)
        for status in ['readable','ambiguous','unreadable','uncertain']:
            reviewed=copy.deepcopy(reviews);reviewed[1].update(status=status,reason='visible ambiguity',reviewer='fixture',reviewed_at='2026-12-03T00:00:00Z')
            self.assertEqual(summarize_reviews(rows,reviewed)['overlap/high'][status],1)
        self.assertEqual(rows,original)
        for change in [{'status':'unreadable'},{'image_sha256':'0'*64},{'status':'accepted'}]:
            bad=copy.deepcopy(reviews);bad[1].update(change)
            with self.assertRaises(ValueError):summarize_reviews(rows,bad)
        with self.assertRaises(ValueError):summarize_reviews(rows,reviews[:1])
        with self.assertRaises(ValueError):summarize_reviews(rows,[reviews[0],reviews[0]])

    def test_layers_explain_sum_clip_without_editing_pixels(self):
        cfg=json.loads((ROOT/'experiments/e1/config.json').read_text())
        im=np.zeros((28,28),np.uint8);im[5:20,10:15]=255
        sources={f'mnist-train-{i:06d}':p.Source(f'mnist-train-{i:06d}','mnist',3,'train',im.copy()) for i in range(2)}
        row={'source_ids':list(sources),'augmentation_seeds':[1,2],'offsets':[[4,4],[4,4]],'augmented':False}
        raw,clean,patches,layers,blend,metrics=decomposition(row,sources,cfg)
        self.assertEqual(metrics['unique_foreground_fraction'],[0,0])
        self.assertGreater(metrics['saturated_fraction_of_union'],0)
        self.assertTrue(np.array_equal(blend,np.clip(sum(layers),0,1)))
        self.assertTrue(np.array_equal(sources[row['source_ids'][0]].image,im))

    def test_sampling_rejection_and_failure_are_not_success(self):
        stats=[{'class_id':10,'target_bin':'high','attempts':3,'accepted':True,'rejected':{'target':2},'seconds':.1},
               {'class_id':10,'target_bin':'high','attempts':4,'accepted':False,'rejected':{'target':4},'seconds':.2}]
        result=summarize_sampling(stats)['overlap/high']
        self.assertEqual(result['accepted'],1);self.assertEqual(result['requested'],2)
        self.assertAlmostEqual(result['rejection_rate'],6/7)

    def test_clean_counterfactual_unavailable_does_not_hide_valid_augmented(self):
        cfg=json.loads((ROOT/'experiments/e1/config.json').read_text())
        im=np.zeros((28,28),np.uint8);im[0:20,10:15]=255
        source=p.Source('mnist-train-000000','mnist',1,'train',im)
        accepted=None
        for seed in range(30):
            try:p.digit_patch(im,seed,True,cfg);accepted=seed;break
            except ValueError:pass
        self.assertIsNotNone(accepted)
        row={'source_ids':[source.id],'augmentation_seeds':[accepted],'offsets':[[1,1]],'augmented':True}
        *_,metrics=decomposition(row,{source.id:source},cfg)
        self.assertEqual(metrics['clean_gate_errors'],['Empty/clipped foreground'])
        self.assertFalse(metrics['placement_clipped'])

    def test_notebook_schema_and_code_cells(self):
        import nbformat
        if not (ROOT/'experiments/e1/E1_Kaggle.ipynb').is_file():
            self.skipTest('Notebook distributed separately from source ZIP; validate before upload')
        notebook=nbformat.read(ROOT/'experiments/e1/E1_Kaggle.ipynb',as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type=='code':compile(cell.source,'notebook','exec');self.assertFalse(cell.outputs)
        broken=copy.deepcopy(notebook);broken.cells[1].outputs='invalid'
        with self.assertRaises(nbformat.ValidationError):nbformat.validate(broken)

    def test_export_preserves_original_and_keeps_human_pending(self):
        cfg=json.loads((ROOT/'experiments/e1/config.json').read_text())
        im=np.zeros((28,28),np.uint8);im[5:20,10:15]=255
        sid='mnist-train-000000';sources={sid:p.Source(sid,'mnist',3,'train',im)}
        image,ratio,pixels=p.render([sid],[1],[[4,4]],False,2,sources,cfg)
        row={'sample_id':'qa-fixture','source_ids':[sid],'augmentation_seeds':[1],'offsets':[[4,4]],
             'augmented':False,'photometric_seed':2,'split':'train','labels':[3],'class_id':3,'digit_count':1,
             'overlap_ratio':ratio,'overlap_pixels':pixels,'overlap_bin':None,
             'png_sha256':p.digest(p.png_bytes(image)),'image_path':'images/a.png'}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=root/'pilot';data.mkdir();(data/'images').mkdir()
            (data/'config.json').write_text(json.dumps(cfg));(data/'manifest.jsonl').write_bytes(p.canonical_json(row)+b'\n')
            original=p.png_bytes(image);(data/'images/a.png').write_bytes(original)
            export(data,root/'qa',sources)
            self.assertEqual((data/'images/a.png').read_bytes(),original)
            with (root/'qa/human_qa.csv').open(encoding='utf-8-sig',newline='') as handle:reviews=list(csv.DictReader(handle))
            self.assertEqual(reviews[0]['status'],'');self.assertEqual(reviews[0]['sample_id'],'qa-fixture')
            metadata=json.loads((root/'qa/metadata.jsonl').read_text())
            self.assertEqual(metadata['transform_trace'],[{'seed':1,'augmented':False}])
            self.assertTrue((root/'qa/details/qa-fixture.png').is_file())
            self.assertEqual(json.loads((root/'qa/qa_summary.json').read_text())['overall']['pending'],1)


if __name__=='__main__':unittest.main()
