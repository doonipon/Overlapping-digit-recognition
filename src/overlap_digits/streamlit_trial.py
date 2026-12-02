"""Biên I/O cho thí nghiệm Streamlit; inference/preprocessing dùng P06-A/B gốc."""
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import threading

from PIL import Image

E0_SHA256 = '71b96182adb268eb5da52c9b8ac05494f2767a98e9efb4fe10c3a3c194c0a553'
CONFIG_SHA256 = '08e87cb3f00d3b2694dc888c079bc372f60115986d156dbd4a370dd30a0f9430'
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000


class TrialError(ValueError):
    """Chỉ chứa thông báo an toàn để hiển thị, không mang exception HTTP/model gốc."""


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def _artifact_paths(settings, cache, download=None):
    checkpoint,config=settings.get('E0_CHECKPOINT_PATH'),settings.get('E0_CONFIG_PATH')
    if checkpoint or config:
        if not isinstance(checkpoint,str) or not isinstance(config,str) or not checkpoint or not config:
            raise TrialError('Cần đủ hai artifact E0 và config P06-A đã khóa.')
        paths=Path(checkpoint).resolve(),Path(config).resolve()
    else:
        repo,revision=settings.get('E0_ARTIFACT_REPO',''),settings.get('E0_ARTIFACT_REVISION','')
        token=settings.get('ARTIFACT_READ_TOKEN')
        if (not isinstance(repo,str) or not re.fullmatch(r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*',repo)
                or not isinstance(revision,str) or not re.fullmatch(r'[0-9a-fA-F]{40}',revision)):
            raise TrialError('Chưa cấu hình nguồn artifact private và commit SHA cố định.')
        if not isinstance(token,str) or not token.strip():
            raise TrialError('Thiếu secret read-only để tải artifact private.')
        if download is None:
            from huggingface_hub import hf_hub_download
            download=hf_hub_download
        try:
            paths=tuple(Path(download(repo_id=repo,repo_type='model',revision=revision,
                filename=name,local_dir=str(cache),token=token,endpoint='https://huggingface.co')).resolve()
                for name in ['best.pt','locked-preprocessing-real-v2.json'])
        except Exception:
            raise TrialError('Không tải được artifact private; kiểm tra quyền và cấu hình hosting.') from None
        if any(not path.is_relative_to(Path(cache).resolve()) for path in paths):
            raise TrialError('Đường dẫn artifact không hợp lệ.')
    try:
        if sha256(paths[0])!=E0_SHA256 or sha256(paths[1])!=CONFIG_SHA256:
            raise TrialError('SHA-256 artifact không khớp bản E0/P06-A đã khóa.')
    except OSError:
        raise TrialError('Thiếu hoặc không đọc được artifact đã khóa.') from None
    return paths


def create_resource(settings, download=None):
    """Tải/xác minh một lần; chỉ giữ model và lock, xóa cache artifact tạm sau load."""
    try:
        with tempfile.TemporaryDirectory(prefix='streamlit-e0-private-') as cache:
            checkpoint,config=_artifact_paths(settings,Path(cache),download)
            raw_config=config.read_bytes()
            if hashlib.sha256(raw_config).hexdigest()!=CONFIG_SHA256:
                raise TrialError('Config thay đổi trong lúc nạp; từ chối tài nguyên.')
            values=json.loads(raw_config)
            import torch
            if torch.version.cuda is not None:
                raise TrialError('Thí nghiệm yêu cầu bản PyTorch CPU-only.')
            torch.set_num_threads(2)
            from .e0_adapter import ExperimentalE0Session
            session=ExperimentalE0Session.from_e0_checkpoint(checkpoint,preprocessing_config=values)
            return CpuResource(session)
    except TrialError:
        raise
    except Exception:
        raise TrialError('Không khởi tạo được REAL CPU E0 từ artifact đã khóa.') from None


def validate_upload(payload):
    """Kiểm tra nội dung thực, không tin extension; không đổi pixel/geometry."""
    if not isinstance(payload,bytes) or not payload:
        raise TrialError('Hãy chọn một ảnh PNG hoặc JPEG.')
    if len(payload)>MAX_BYTES:
        raise TrialError('Ảnh vượt giới hạn 10 MiB.')
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format not in {'PNG','JPEG'} or getattr(image,'n_frames',1)!=1:
                raise TrialError('Chỉ chấp nhận PNG/JPEG một frame.')
            if image.width*image.height>MAX_PIXELS:
                raise TrialError('Ảnh vượt giới hạn 16 triệu pixel.')
            image.verify()
    except TrialError:
        raise
    except (OSError,ValueError,SyntaxError,Image.DecompressionBombError):
        raise TrialError('Ảnh hỏng hoặc không phải PNG/JPEG hợp lệ.') from None
    return hashlib.sha256(payload).hexdigest()


class CpuResource:
    """Cache chỉ chứa tài nguyên dùng chung; serialize decode+inference, không giữ ảnh/kết quả."""
    def __init__(self,session):
        self._session=session
        self._lock=threading.Lock()

    def predict(self,payload):
        # Bao cả decode trong lock: không nhân RAM ảnh lớn theo số request đang chạy.
        with self._lock:
            digest=validate_upload(payload)
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    extrema=image.getextrema()
                    if isinstance(extrema[0],int):extrema=(extrema,)
                    if all(low==high for low,high in extrema):
                        raise TrialError('Ảnh trống/đồng màu, không có nét chữ số hợp lệ.')
                    from .inference import predict_request
                    response=predict_request(self._session,image,input_mode='real-image')
                if response.get('status')!='ok':
                    raise TrialError('Không tìm được nét hợp lệ hoặc không thể suy luận ảnh này.')
                prediction=response['prediction']
                labels=prediction['labels']
                from .labels import decode_class_id
                if (type(prediction['class_id']) is not int or not isinstance(labels,list)
                        or any(type(x) is not int for x in labels)
                        or labels!=decode_class_id(prediction['class_id'])):
                    raise TrialError('Kết quả inference không đúng hợp đồng P06-B.')
                return {'image_sha256':digest,'labels':list(labels),'class_id':prediction['class_id']}
            except TrialError:
                raise
            except Exception:
                raise TrialError('Không thể suy luận ảnh này trên REAL CPU E0.') from None
