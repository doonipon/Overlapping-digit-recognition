"""Streamlit entrypoint for the experimental E2-E baseline."""

import hashlib
import os
from pathlib import Path
import sys

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from paint import component_definition, paint_reply, public_error, upload_preview
from runtime import TrialError, load_private_resource, load_resource

STYLE = """<style>
.stApp {background: radial-gradient(ellipse at 10% 0%,#4c267b40,transparent 60%),
 radial-gradient(ellipse at 100% 45%,#153f7440,transparent 65%),#080b17;color:#e6e9f5}
.stApp [data-testid="stHeader"] {background:transparent}
.stApp [data-testid="stToolbar"] {color:#bac2dc}
[data-testid="stMainBlockContainer"] {max-width:96%;padding:2.6rem 1rem}
.stApp h1 {font-size:clamp(2.15rem,4vw,3.875rem);line-height:1.2}
.stApp h1 span {background:linear-gradient(100deg,#ffaf73,#f580ba 50%,#b59cff);
 background-clip:text;color:transparent}
.stApp :is(h1,h2,h3,p,label,small) {color:#e6e9f5}
.stApp [data-testid="stVerticalBlockBorderWrapper"] {border-color:#303550}
.stApp [data-testid="stFileUploaderDropzone"] {background:#171e33;color:#e6e9f5;border:1px solid #303550}
.stApp [data-testid="stFileUploaderDropzone"] * {color:#e6e9f5}
.stApp button[kind="primary"],.stApp button[data-testid="stBaseButton-primary"] {
 background:linear-gradient(100deg,#ffaf73,#f580ba);border:0;color:#161022}
.stApp button[data-testid="stBaseButton-primary"] p {color:#161022}
.stApp button:focus-visible {outline:3px solid #f5ac67}
.stApp [data-testid="stImage"] img {max-width:100%;max-height:420px;object-fit:contain}
.st-key-upload_card,.st-key-result_card {background:#111728;border-radius:16px}
.e2-notice {border:1px solid #ba804b66;border-radius:13px;padding:.75rem 1rem;
 background:#ac672615;color:#e6e9f5;text-align:left;margin-bottom:.75rem}
.e2-notice h2 {margin:0 0 .35rem;padding:0;color:#f5c69d;font-size:1rem;line-height:1.4}
.e2-notice ul {margin:0;padding-inline-start:1.25rem;line-height:1.5}
.e2-notice li + li {margin-top:.25rem}
@media(max-width:760px) {
 [data-testid="stMainBlockContainer"] {max-width:100%;padding:1.5rem .8rem}
 .stApp [data-testid="stHorizontalBlock"]:has(.st-key-upload_card) {flex-direction:column}
 .stApp [data-testid="stHorizontalBlock"]:has(.st-key-upload_card) > div {width:100% !important;flex:auto}
}
</style>"""


@st.cache_resource(max_entries=1, show_spinner=False)
def get_resource():
    weights = os.getenv("E2E_WEIGHTS")
    config = os.getenv("E2E_PREPROCESSING")
    if weights or config:
        if not weights or not config:
            raise TrialError("Set both local artifact paths")
        resource = load_resource(weights, config)
    else:
        resource = load_private_resource(
            st.secrets["E2E_ARTIFACT_REPO"],
            st.secrets["E2E_ARTIFACT_REVISION"],
            st.secrets["E2E_ARTIFACT_READ_TOKEN"],
        )
    print("E2-E CPU resource loaded (epoch 25)", flush=True)
    return resource


def clear_result():
    st.session_state.pop("prediction", None)


def change_mode():
    clear_result()
    st.session_state.pop("paint_reply", None)
    st.session_state["input_revision"] = st.session_state.get("input_revision", 0) + 1


def paint_predict(key, revision):
    request = st.session_state.get(key, {}).get("predict")
    if request is None:
        return
    reply = paint_reply(get_resource(), request)
    if st.session_state.get("input_mode") == "Paint" and st.session_state.get("input_revision", 0) == revision:
        st.session_state["paint_reply"] = reply


def show_upload(resource, revision):
    left, right = st.columns(2, gap="large")
    error = None
    digest = None
    with left, st.container(border=True, key="upload_card"):
        st.subheader("Ảnh đầu vào")
        key = f"upload_{revision}"
        upload = st.file_uploader(
            "Chọn ảnh PNG/JPEG", type=["png", "jpg", "jpeg"], max_upload_size=10,
            key=key, on_change=clear_result,
        )
        payload = upload.getvalue() if upload is not None else None
        preview = None
        if payload is not None:
            digest = hashlib.sha256(payload).hexdigest()
            try:
                preview = upload_preview(payload)
                st.image(preview, caption="Ảnh xem trước", width="stretch")
            except TrialError as failure:
                clear_result()
                error = public_error(failure)
        if st.button("Dự đoán", disabled=preview is None, type="primary", width="stretch"):
            clear_result()
            try:
                with st.spinner("Đang nhận diện…"):
                    prediction = resource.predict(payload)
                current = st.session_state.get(key)
                if current is not None and hashlib.sha256(current.getvalue()).hexdigest() == digest:
                    st.session_state["prediction"] = prediction
            except TrialError as failure:
                error = public_error(failure)
        st.button("Xóa", disabled=upload is None, on_click=change_mode, width="stretch")
    with right, st.container(border=True, key="result_card"):
        st.subheader("Kết quả nhận diện")
        prediction = st.session_state.get("prediction")
        if error:
            st.error(error)
        elif prediction and prediction["image_sha256"] == digest:
            st.success(f"Chữ số nhận diện: {prediction['labels']}")
            st.write(f"Số lượng: {prediction['digit_count']}")
        else:
            st.write("Tải ảnh lên, kiểm tra ảnh xem trước rồi nhấn Dự đoán.")


def main():
    title = "Nhận diện chữ số viết tay chồng chéo"
    st.set_page_config(page_title=title, layout="wide")
    st.html(STYLE)
    st.title(title)
    st.write("Tải ảnh hoặc vẽ trực tiếp để nhận diện một hoặc hai chữ số.")
    st.html("""<aside class="e2-notice" aria-labelledby="usage-note-title">
        <h2 id="usage-note-title">Lưu ý khi sử dụng</h2>
        <ul>
            <li>Mô hình hỗ trợ nhận diện một chữ số hoặc hai chữ số viết tay chồng lấn, kể cả hai chữ số giống nhau.</li>
            <li>Nên sử dụng ảnh vẽ trực tiếp hoặc ảnh tạo bằng Paint, có nét chữ rõ ràng và nền đơn sắc tương phản với chữ số.</li>
            <li>Mô hình chưa được tối ưu cho ảnh chụp thực tế, ảnh có nền phức tạp, nhiễu hoặc nhiều hơn hai chữ số. Kết quả nhận diện trong những trường hợp này có thể không chính xác.</li>
        </ul>
    </aside>""")
    try:
        with st.spinner("Đang nạp mô hình…"):
            resource = get_resource()
    except Exception as failure:
        print(f"E2-E model startup failed ({type(failure).__name__})", flush=True)
        st.error("Chưa tải được mô hình nhận diện. Vui lòng thử lại sau.")
        st.stop()
    mode = st.radio(
        "Cách nhập chữ số", ["Upload", "Paint"], horizontal=True,
        format_func={"Upload": "Tải ảnh", "Paint": "Vẽ trực tiếp"}.get,
        key="input_mode", on_change=change_mode,
    )
    revision = st.session_state.get("input_revision", 0)
    if mode == "Paint":
        key = f"paint_{revision}"
        component_definition()(
            key=key, data={"reply": st.session_state.get("paint_reply")},
            on_predict_change=lambda: paint_predict(key, revision),
        )
    else:
        show_upload(resource, revision)
    st.caption("Kết quả nhận diện do AI tạo ra và có thể chưa chính xác.")


if __name__ == "__main__":
    main()
