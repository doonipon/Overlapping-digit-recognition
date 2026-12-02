"""Integration REAL E0; không thay model, không dùng double cho inference/cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

from PIL import Image,ImageDraw

from overlap_digits.streamlit_trial import TrialError,sha256,E0_SHA256,CONFIG_SHA256
from overlap_digits.streamlit_trial_cache import get_resource
from overlap_digits.e0_adapter import ExperimentalE0Session
from overlap_digits.inference import predict_request


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--qa-image',required=True,type=Path)
    parser.add_argument('--evidence',required=True,type=Path)
    args=parser.parse_args();args.evidence.mkdir(parents=True,exist_ok=False)
    assert sha256(args.checkpoint)==E0_SHA256 and sha256(args.config)==CONFIG_SHA256
    os.environ['E0_CHECKPOINT_PATH']=str(args.checkpoint.resolve())
    os.environ['E0_CONFIG_PATH']=str(args.config.resolve())
    get_resource.clear()
    cache_before=set(Path(tempfile.gettempdir()).glob('streamlit-e0-private-*'))
    with ThreadPoolExecutor(max_workers=2) as pool:resources=list(pool.map(lambda _:get_resource(),range(4)))
    assert all(x is resources[0] for x in resources)
    resource=resources[0]
    assert isinstance(resource._session,ExperimentalE0Session)
    assert resource._session.experimental_provenance['checkpoint_sha256']==E0_SHA256
    assert set(Path(tempfile.gettempdir()).glob('streamlit-e0-private-*'))==cache_before
    reference=ExperimentalE0Session.from_e0_checkpoint(args.checkpoint,
        preprocessing_config=json.loads(args.config.read_bytes()))
    payload=args.qa_image.read_bytes()
    # JPEG là fixture codec từ bản sao ảnh QA, không thay ảnh QA đã khóa.
    jpeg=io.BytesIO()
    with Image.open(io.BytesIO(payload)) as image:image.convert('RGB').save(jpeg,format='JPEG')
    cases=[('qa-original',payload),('qa-jpeg-codec-fixture',jpeg.getvalue())]
    records=[]
    for name,data in cases:
        result=resource.predict(data)
        with Image.open(io.BytesIO(data)) as image:expected=predict_request(reference,image,input_mode='real-image')
        with Image.open(io.BytesIO(data)) as image:raw=predict_request(resource._session,image,input_mode='real-image')
        assert expected['status']==raw['status']=='ok'
        assert result['class_id']==expected['prediction']['class_id']
        assert result['labels']==expected['prediction']['labels']
        score_error=max(abs(a-b) for a,b in zip(raw['prediction']['scores'],expected['prediction']['scores']))
        assert score_error<=1e-6
        records.append(dict(case=name,status='PASS',prediction=result,max_score_difference=score_error))
    def weights_hash():
        digest=hashlib.sha256()
        for name,tensor in resource._session.model.state_dict().items():
            digest.update(name.encode());digest.update(tensor.detach().cpu().numpy().tobytes())
        return digest.hexdigest()
    before=weights_hash()
    with ThreadPoolExecutor(max_workers=2) as pool:concurrent=list(pool.map(resource.predict,[payload,jpeg.getvalue()]*2))
    assert all(x['labels']==records[i%2]['prediction']['labels'] for i,x in enumerate(concurrent))
    assert weights_hash()==before
    for name,data in [('corrupt',b'bad PNG'),('blank',None)]:
        if data is None:
            buff=io.BytesIO();Image.new('RGB',(100,100),'white').save(buff,format='PNG');data=buff.getvalue()
        try:resource.predict(data)
        except TrialError:records.append(dict(case=name,status='PASS rejected'))
        else:raise AssertionError('invalid input accepted')
    assert sha256(args.checkpoint)==E0_SHA256 and sha256(args.config)==CONFIG_SHA256
    report=dict(status='PASS',mode='REAL CPU E0',checkpoint_sha256=E0_SHA256,config_sha256=CONFIG_SHA256,
        source_qa_sha256=hashlib.sha256(payload).hexdigest(),cache_same_object_on_four_accesses=True,
        concurrent_requests=4,model_state_unchanged=True,private_artifact_temp_cleanup=True,
        inference_reference='fresh original P06-B ExperimentalE0Session',records=records,
        accuracy_evaluation=False)
    (args.evidence/'integration.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    get_resource.clear()
    print('PASS REAL E0 reference comparison, cache identity, concurrency, error inputs, artifact/model integrity')


if __name__=='__main__':main()
