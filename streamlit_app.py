"""Thí nghiệm hosting độc lập; không thay thế Web Demo Gradio/Paint chính thức."""
from pathlib import Path
import sys
import hashlib

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))

import streamlit as st
from overlap_digits.streamlit_trial import TrialError
from overlap_digits.streamlit_trial_cache import get_resource
from overlap_digits.streamlit_paint import component_definition, paint_reply, upload_preview, public_error


def clear_result():
    st.session_state.pop('prediction',None)


def change_mode():
    clear_result()
    st.session_state.pop('paint_reply', None)
    st.session_state['paint_epoch'] = st.session_state.get('paint_epoch', 0) + 1


def paint_predict(key, epoch):
    request = st.session_state.get(key, {}).get('predict')
    if request is None:
        return
    try:
        reply = paint_reply(get_resource(), request)
    except Exception:
        reply = {'id': request.get('id') if isinstance(request, dict) else None,
                 'revision': request.get('revision') if isinstance(request, dict) else None,
                 'status': 'error', 'message': 'Hiện chưa thể nhận diện. Vui lòng thử lại sau.'}
    # Đổi mode trong lúc callback chạy không được nhận lại kết quả của mode cũ.
    if st.session_state.get('input_mode') == 'Paint' and st.session_state.get('paint_epoch', 0) == epoch:
        st.session_state['paint_reply'] = reply


def main():
    st.set_page_config(page_title='Nhận diện chữ số',layout='wide')
    # CSS tĩnh, không nội suy upload/metadata/secret.
    st.markdown('''<style>
    [data-testid="stMainBlockContainer"]{max-width:96%;padding:2rem 1rem}
    [data-testid="stImage"] img{max-width:100%;max-height:440px;object-fit:contain}
    @media(max-width:760px){[data-testid="stMainBlockContainer"]{max-width:100%;padding:1rem .75rem}}
    </style>''', unsafe_allow_html=True)
    st.title('Nhận diện chữ số')
    st.write('Tải ảnh hoặc vẽ trực tiếp để AI nhận diện một hoặc hai chữ số viết tay.')
    st.caption('Kết quả nhận diện do AI tạo ra và có thể chưa chính xác.')
    try:
        resource=get_resource()
    except Exception:
        clear_result()
        st.error('Hiện chưa thể nhận diện. Vui lòng thử lại sau.')
        st.stop()
    mode = st.radio('Cách nhập chữ số', ['Upload', 'Paint'], horizontal=True,
                    format_func=lambda value: {'Upload': 'Tải ảnh', 'Paint': 'Vẽ trực tiếp'}[value],
                    key='input_mode', on_change=change_mode)
    epoch = st.session_state.get('paint_epoch', 0)
    if mode == 'Paint':
        key = f'paint_{epoch}'
        component_definition()(key=key, data={'reply': st.session_state.get('paint_reply')},
                               on_predict_change=lambda: paint_predict(key, epoch))
        return
    left, right = st.columns(2, gap='large')
    error = None
    with left, st.container(border=True):
        st.subheader('Ảnh đầu vào')
        upload=st.file_uploader('Chọn ảnh PNG/JPEG — tối đa 10 MiB, 16 triệu pixel',
            type=['png','jpg','jpeg'],accept_multiple_files=False,max_upload_size=10,
            key=f'upload_{epoch}',on_change=clear_result)
        payload=upload.getvalue() if upload is not None else None
        digest=hashlib.sha256(payload).hexdigest() if payload is not None else None
        saved=st.session_state.get('prediction')
        if saved and saved['image_sha256']!=digest:clear_result()
        preview = None
        if payload is not None:
            try:
                preview = upload_preview(payload)
                st.image(preview, caption='Ảnh xem trước', width='stretch')
            except TrialError as failure:
                error = public_error(failure); clear_result()
            except Exception:
                error = 'Không đọc được ảnh đầu vào.'; clear_result()
        if st.button('Nhận diện',disabled=preview is None,type='primary',width='stretch'):
            clear_result()
            try:
                with st.spinner('Đang nhận diện…'):
                    prediction=resource.predict(payload)
                current=st.session_state.get(f'upload_{epoch}')
                if current is not None and hashlib.sha256(current.getvalue()).hexdigest()==digest:
                    st.session_state['prediction']=prediction
            except TrialError as failure:
                error = public_error(failure)
            except Exception:
                error = 'Không thể nhận diện ảnh này. Vui lòng thử lại với ảnh khác.'
    with right, st.container(border=True):
        st.subheader('Kết quả nhận diện')
        saved=st.session_state.get('prediction')
        if error:
            st.error(error)
        elif saved and saved['image_sha256']==digest:
            st.success('Chữ số nhận diện: '+str(saved['labels']))
        else:
            st.info('Tải ảnh lên, kiểm tra ảnh xem trước rồi nhấn Nhận diện.')


if __name__=='__main__':main()
