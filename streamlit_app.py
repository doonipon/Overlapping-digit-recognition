"""Thí nghiệm hosting độc lập; không thay thế Web Demo Gradio/Paint chính thức."""
from pathlib import Path
import sys
import hashlib

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))

import streamlit as st
from overlap_digits.streamlit_trial import TrialError
from overlap_digits.streamlit_trial_cache import get_resource


def clear_result():
    st.session_state.pop('prediction',None)


def main():
    st.set_page_config(page_title='E0 CPU — hosting trial',layout='centered')
    st.title('Thử nghiệm REAL CPU E0')
    st.warning('E0 thử nghiệm; có domain shift và có thể dự đoán sai. Đây không phải Web Demo chính thức.')
    st.caption('Một hoặc hai chữ số, không xét thứ tự, giữ cặp lặp. Không hiển thị confidence.')
    try:
        resource=get_resource()
    except Exception:
        clear_result()
        st.error('Không khởi tạo được E0. Operator cần kiểm tra artifact, SHA-256 và Secrets.')
        st.stop()
    upload=st.file_uploader('Chọn ảnh PNG/JPEG — tối đa 10 MiB, 16 triệu pixel',
        type=['png','jpg','jpeg'],accept_multiple_files=False,max_upload_size=10,
        key='upload',on_change=clear_result)
    payload=upload.getvalue() if upload is not None else None
    digest=hashlib.sha256(payload).hexdigest() if payload is not None else None
    saved=st.session_state.get('prediction')
    if saved and saved['image_sha256']!=digest:clear_result()
    if st.button('Dự đoán',disabled=payload is None,type='primary'):
        clear_result()
        try:
            with st.spinner('Đang chạy REAL CPU E0…'):
                prediction=resource.predict(payload)
            # Không ghi kết quả của upload cũ nếu session đã nhận ảnh khác/rerun.
            current=st.session_state.get('upload')
            if current is not None and hashlib.sha256(current.getvalue()).hexdigest()==digest:
                st.session_state['prediction']=prediction
        except TrialError as error:
            st.error(str(error))
        except Exception:
            st.error('Không thể hoàn tất inference. Hãy thử lại với ảnh hợp lệ.')
    saved=st.session_state.get('prediction')
    if saved and saved['image_sha256']==digest:
        st.success('Nhãn dự đoán: '+str(saved['labels']))


if __name__=='__main__':main()
