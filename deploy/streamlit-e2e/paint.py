"""Biên canvas Streamlit; không thay preprocessing hoặc inference P06-A/B."""
import base64
import binascii
import io
from functools import lru_cache
from pathlib import Path

from PIL import Image

from runtime import TrialError, validate_upload

SIZE = (280, 280)
MAX_ENCODED = 2 * 1024 * 1024


def public_error(error, *, drawing=False):
    """Chỉ hiển thị lỗi đầu vào quen thuộc; chi tiết hợp đồng/model ở phía server."""
    messages = {
        'Ảnh trống/đồng màu, không có nét chữ số hợp lệ.',
        'Ảnh hỏng hoặc không phải PNG/JPEG hợp lệ.',
        'Ảnh vượt giới hạn 10 MiB.',
        'Ảnh vượt giới hạn 16 triệu pixel.',
        'Chỉ chấp nhận PNG/JPEG một frame.',
        'Vùng vẽ đang trống. Vui lòng vẽ chữ số trước.',
    }
    if isinstance(error, TrialError) and str(error) in messages:
        return str(error)
    return ('Không thể nhận diện nét vẽ này. Vui lòng xóa và vẽ lại.' if drawing
            else 'Không thể nhận diện ảnh này. Vui lòng chọn ảnh khác hoặc thử lại.')


def upload_preview(payload):
    """Validate trước Predict; thumbnail chỉ dùng hiển thị, inference vẫn nhận bytes gốc."""
    validate_upload(payload)
    try:
        with Image.open(io.BytesIO(payload)) as source:
            rgba = source.convert('RGBA')
            rgb = Image.alpha_composite(Image.new('RGBA', source.size, 'white'), rgba).convert('RGB')
        extrema = rgb.getextrema()
        if all(low == high for low, high in extrema):
            raise TrialError('Ảnh trống/đồng màu, không có nét chữ số hợp lệ.')
        rgb.thumbnail((560, 560))
        output = io.BytesIO(); rgb.save(output, format='PNG')
        return output.getvalue()
    except TrialError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise TrialError('Không đọc được ảnh để hiển thị preview.') from None


def snapshot_png(request):
    """Kiểm snapshot nguyên tử rồi trả PNG RGB nền trắng, không alpha."""
    if (not isinstance(request, dict) or type(request.get('revision')) is not int
            or request['revision'] < 1 or not isinstance(request.get('id'), str)
            or not 1 <= len(request['id']) <= 80):
        raise TrialError('Snapshot vùng vẽ không hợp lệ.')
    url = request.get('png')
    prefix = 'data:image/png;base64,'
    if not isinstance(url, str) or len(url) > MAX_ENCODED or not url.startswith(prefix):
        raise TrialError('PNG vùng vẽ không hợp lệ hoặc quá lớn.')
    try:
        payload = base64.b64decode(url[len(prefix):], validate=True)
        with Image.open(io.BytesIO(payload)) as source:
            if source.format != 'PNG' or source.size != SIZE or getattr(source, 'n_frames', 1) != 1:
                raise TrialError('Vùng vẽ phải là PNG 280×280.')
            source.verify()
        with Image.open(io.BytesIO(payload)) as source:
            rgba = source.convert('RGBA')
            rgb = Image.alpha_composite(Image.new('RGBA', SIZE, 'white'), rgba).convert('RGB')
        if all(extreme == (255, 255) for extreme in rgb.getextrema()):
            raise TrialError('Vùng vẽ đang trống. Vui lòng vẽ chữ số trước.')
        output = io.BytesIO()
        rgb.save(output, format='PNG')
        return output.getvalue()
    except TrialError:
        raise
    except (OSError, ValueError, SyntaxError, binascii.Error, Image.DecompressionBombError):
        raise TrialError('Không đọc được PNG vùng vẽ.') from None


def paint_reply(resource, request):
    """Chỉ trả kết quả của snapshot đang xử lý; mọi lỗi xóa dự đoán trước."""
    reply = {'id': request.get('id') if isinstance(request, dict) else None,
             'revision': request.get('revision') if isinstance(request, dict) else None}
    try:
        result = resource.predict(snapshot_png(request))
        reply.update(status='ok', message='Chữ số nhận diện: ' + str(result['labels']) + ' · Số lượng: ' + str(result['digit_count']),
                     prediction=result)
    except TrialError as error:
        reply.update(status='error', message=public_error(error, drawing=True))
    except Exception:
        reply.update(status='error', message='Không thể nhận diện nét vẽ này. Vui lòng thử lại.')
    return reply


@lru_cache(maxsize=1)
def component_definition():
    """Đăng ký mã tĩnh do repository kiểm soát; không nội suy upload/secret vào JS."""
    import streamlit as st
    folder = Path(__file__).parent
    return st.components.v2.component(
        'overlap_digits_paint',
        html='<div class="paint"><section class="input-card"><h2>Vùng vẽ</h2>'
             '<p>Viết một hoặc hai chữ số vào vùng trắng.</p>'
             '<canvas width="280" height="280" aria-label="Vùng vẽ chữ số" tabindex="0"></canvas>'
             '<div class="tools"><button data-action="undo">Hoàn tác</button>'
             '<button data-action="clear">Xóa</button><button data-action="predict">Dự đoán</button></div></section>'
             '<section class="result-card" aria-label="Kết quả nhận diện"><h2>Kết quả nhận diện</h2>'
             '<p role="status" aria-live="polite">Vẽ chữ số vào vùng trắng rồi nhấn Dự đoán.</p></section></div>',
        css='.paint{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px;'
            'width:100%;color:inherit;font-family:inherit;box-sizing:border-box}\n'
            'section{min-width:0;padding:24px;background:#111728;border:1px solid #303550;border-radius:16px;box-sizing:border-box}'
            'h2{font-size:1.5rem;margin:0 0 12px}p{line-height:1.5}'
            'canvas{background:white;border:2px solid #64748b;width:100%;max-width:420px;height:auto;'
            'aspect-ratio:1;touch-action:none;display:block;box-sizing:border-box}'
            '.tools{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}'
            'button{min-height:44px;padding:10px 14px;font-size:16px;border:1px solid #64748b;'
            'border-radius:8px;cursor:pointer}button[data-action=predict]{background:linear-gradient(100deg,#ffaf73,#f580ba);color:#161022}'
            'button:disabled{opacity:.45;cursor:not-allowed}button:focus-visible,canvas:focus-visible{outline:3px solid #f59e0b}'
            '[role=status]{font-size:clamp(1.15rem,2.2vw,2rem);font-weight:600;overflow-wrap:anywhere}'
            '[data-status=ok]{color:#9be8be}[data-status=error]{color:#ffacaa}.badge{font-size:1rem;color:#64748b}'
            '@media(max-width:760px){.paint{grid-template-columns:minmax(0,1fr);gap:16px}'
            'section{padding:16px}button[data-action=predict]{flex:1 0 100%}}',
        js=(folder / 'streamlit_paint.js').read_text(encoding='utf-8'),
    )
