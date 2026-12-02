"""Chrome REAL smoke: runner opt-in, không thuộc unittest, cần Playwright riêng.

Chạy từ root với PYTHONPATH chứa src và Playwright QA; --evidence là thư mục mới.
Không dùng MOCK. Fixture nét vẽ chỉ kiểm tra chức năng, không phải accuracy data.
"""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from PIL import Image
from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', required=True)
    parser.add_argument('--qa-image', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--evidence', required=True, type=Path)
    args = parser.parse_args()
    out = args.evidence; out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    import sys
    sys.path.insert(0, str(root/'src'))
    from overlap_digits.streamlit_paint import snapshot_png
    from overlap_digits.e0_adapter import ExperimentalE0Session
    from overlap_digits.inference import predict_request
    import torch
    torch.set_num_threads(2)
    reference = ExperimentalE0Session.from_e0_checkpoint(args.checkpoint,
                    preprocessing_config=json.loads(args.config.read_bytes()))
    env = os.environ.copy(); env['PYTHONPATH'] = str(root / 'src')
    # Server phải đọc Secrets local; không đi đường dẫn artifact local hoặc OAuth.
    for key in ['E0_CHECKPOINT_PATH', 'E0_CONFIG_PATH', 'E0_ARTIFACT_REPO', 'E0_ARTIFACT_REVISION', 'ARTIFACT_READ_TOKEN']:
        env.pop(key, None)
    events = []; started = time.monotonic(); result = {'status': 'FAIL'}
    def record(name, **details): events.append({'seconds': round(time.monotonic()-started, 3), 'case': name, **details})
    with (out/'server.log').open('w', encoding='utf-8') as log:
        server = subprocess.Popen([args.python, '-B', '-m', 'streamlit', 'run', 'streamlit_app.py',
                                   '--server.address=127.0.0.1', '--server.port=8503', '--browser.serverAddress=paint.test'], cwd=root, env=env, stdout=log, stderr=log)
        try:
            for _ in range(150):
                try:
                    assert urllib.request.urlopen('http://127.0.0.1:8503/_stcore/health').status == 200
                    break
                except Exception: time.sleep(.2)
            else: raise AssertionError('health timeout')
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe', headless=True,
                    args=['--host-resolver-rules=MAP paint.test 127.0.0.1','--no-proxy-server'])
                contexts = [browser.new_context(viewport={'width':1366, 'height':900}) for _ in range(2)]
                for context in contexts: context.tracing.start(screenshots=True, snapshots=True, sources=False)
                pages = [context.new_page() for context in contexts]
                try:
                    for page in pages:
                        page.goto('http://127.0.0.1:8503'); expect(page.locator('input[type=file]')).to_be_attached(timeout=90000)
                        expect(page).to_have_title('Nhận diện chữ số')
                        expect(page.get_by_role('heading',name='Nhận diện chữ số',exact=True)).to_be_visible()
                        expect(page.get_by_text('Kết quả nhận diện do AI tạo ra và có thể chưa chính xác.',exact=True)).to_be_visible()
                        assert page.locator('[data-testid=stAlertContainer]').filter(has_text='không phải Web Demo').count()==0
                        expect(page.get_by_text('Tải ảnh lên, kiểm tra ảnh xem trước rồi nhấn Nhận diện.',exact=True)).to_be_visible()
                        page.get_by_text('Vẽ trực tiếp', exact=True).click()
                        expect(page.locator('canvas')).to_be_visible(timeout=30000)
                        expect(page.locator('.paint [role=status]')).to_contain_text('Vẽ chữ số vào vùng trắng')
                        assert 'Tải ảnh' not in page.locator('.paint [role=status]').inner_text()
                        assert all(x not in page.locator('body').inner_text() for x in ['REAL CPU','E0','Operator','Secrets','P06-'])
                    def button(page, name): return page.get_by_role('button', name=name, exact=True)
                    def snapshot(page):
                        value=page.locator('canvas').evaluate("c=>c.toDataURL('image/png')")
                        raw=base64.b64decode(value.split(',')[1])
                        with Image.open(io.BytesIO(raw)) as image:
                            assert image.size==(280,280)
                            if image.mode == 'RGBA': assert image.getextrema()[3] == (255,255)
                            return {'sha':hashlib.sha256(image.convert('RGB').tobytes()).hexdigest(), 'mode':image.mode, 'extrema':image.convert('RGB').getextrema()}
                    def draw(page, x=80):
                        box=page.locator('canvas').bounding_box()
                        page.mouse.move(box['x']+x,box['y']+35); page.mouse.down()
                        page.mouse.move(box['x']+x+10,box['y']+235,steps=20); page.mouse.up()
                        expect(button(page,'Nhận diện')).to_be_enabled(timeout=10000)
                    for page in pages:
                        expect(button(page,'Nhận diện')).to_be_disabled()
                        expect(button(page,'Redo')).to_have_count(0)
                    blank=snapshot(pages[0]); draw(pages[0]); one=snapshot(pages[0])
                    record('snapshot diagnostics', blank=blank, drawn=one)
                    assert blank['sha']!=one['sha']
                    assert all(v==(255,255) for v in blank['extrema'])
                    record('fresh session first stroke ready; white 280x280', canvas_png_mode=one['mode'], server_export='RGB via snapshot_png')
                    draw(pages[0],160); two=snapshot(pages[0])
                    button(pages[0],'Hoàn tác').click()
                    record('undo diagnostics', expected=one, actual=snapshot(pages[0]))
                    assert snapshot(pages[0])['sha']==one['sha']; expect(button(pages[0],'Nhận diện')).to_be_enabled()
                    draw(pages[0],220)
                    assert snapshot(pages[0])['sha'] not in (one['sha'],two['sha'])
                    button(pages[0],'Hoàn tác').click(); assert snapshot(pages[0])['sha']==one['sha']
                    button(pages[0],'Hoàn tác').click(); expect(button(pages[0],'Nhận diện')).to_be_disabled()
                    assert snapshot(pages[0])['sha']==blank['sha']
                    draw(pages[0]); draw(pages[0],160)
                    assert snapshot(pages[0])['sha']==two['sha']
                    record('Undo then draw replaces removed stroke; Undo exact pixels; blank disabled; no removed control')
                    png = pages[0].locator('canvas').evaluate("c=>c.toDataURL('image/png')")
                    exported = snapshot_png({'id':'browser-reference','revision':1,'png':png})
                    (out/'paint-rgb.png').write_bytes(exported)
                    with Image.open(io.BytesIO(exported)) as image:
                        assert image.mode=='RGB'
                        expected = predict_request(reference, image, input_mode='real-image')
                    assert expected['status']=='ok'
                    locked=button(pages[0],'Nhận diện').evaluate("b=>{b.click();return [...b.parentElement.querySelectorAll('button')].every(x=>x.disabled)}")
                    assert locked
                    status=pages[0].locator('.paint [role=status]')
                    expect(status).to_contain_text('Chữ số nhận diện:', timeout=60000)
                    expect(status).to_contain_text(str(expected['prediction']['labels']))
                    record('REAL Paint inference and immediate lock', displayed=status.inner_text())
                    pages[0].screenshot(path=str(out/'paint-real.png'))
                    cards = pages[0].locator('.paint section')
                    a, b = cards.nth(0).bounding_box(), cards.nth(1).bounding_box()
                    assert b['x'] > a['x']+a['width'] and abs(b['y']-a['y'])<2
                    record('desktop Paint input/result side by side')
                    expect(button(pages[1],'Nhận diện')).to_be_disabled()
                    assert snapshot(pages[1])['sha']==blank['sha']
                    draw(pages[1],120); button(pages[1],'Nhận diện').click()
                    expect(pages[1].locator('.paint [role=status]')).to_contain_text('Chữ số nhận diện:', timeout=60000)
                    button(pages[0],'Xóa').click(); expect(button(pages[0],'Nhận diện')).to_be_disabled()
                    expect(pages[0].locator('.paint [role=status]')).to_contain_text('Vẽ chữ số vào vùng trắng')
                    assert snapshot(pages[0])['sha']==blank['sha']
                    expect(pages[1].locator('.paint [role=status]')).to_contain_text('Chữ số nhận diện:')
                    record('two contexts independent canvas/results/Clear')
                    for _ in range(3):
                        draw(pages[0]); button(pages[0],'Hoàn tác').click(); expect(button(pages[0],'Nhận diện')).to_be_disabled()
                        draw(pages[0],160)
                        button(pages[0],'Xóa').click(); expect(button(pages[0],'Nhận diện')).to_be_disabled()
                    record('three rapid draw/undo/draw/clear cycles; drawing after Clear works')
                    pages[0].get_by_text('Tải ảnh', exact=True).click()
                    upload=pages[0].locator('input[type=file]'); expect(upload).to_be_attached()
                    upload.set_input_files(str(args.qa_image))
                    expect(pages[0].get_by_text('Ảnh xem trước',exact=True)).to_be_visible()
                    expect(pages[0].locator('[data-testid=stImage] img')).to_be_visible()
                    assert pages[0].locator('[data-testid=stAlertContainer]').filter(has_text='Chữ số nhận diện:').count()==0
                    pages[0].screenshot(path=str(out/'upload-preview-before-predict.png'))
                    button(pages[0],'Nhận diện').click()
                    expect(pages[0].locator('[data-testid=stAlertContainer]').filter(has_text='Chữ số nhận diện:')).to_contain_text('[1, 1]',timeout=60000)
                    pages[0].screenshot(path=str(out/'upload-real.png'))
                    record('REAL Upload authorized QA [1,1]')
                    jpeg=io.BytesIO()
                    with Image.open(args.qa_image) as image: image.convert('RGB').save(jpeg,format='JPEG')
                    pages[0].locator('input[type=file]').set_input_files({'name':'qa-codec.jpg','mimeType':'image/jpeg','buffer':jpeg.getvalue()})
                    expect(pages[0].get_by_text('Ảnh xem trước',exact=True)).to_be_visible()
                    expect(pages[0].locator('[data-testid=stAlertContainer]').filter(has_text='Chữ số nhận diện:')).to_have_count(0)
                    button(pages[0],'Nhận diện').click()
                    expect(pages[0].locator('[data-testid=stAlertContainer]').filter(has_text='Chữ số nhận diện:')).to_contain_text('[1, 1]',timeout=60000)
                    record('PNG to JPEG change clears previous result, previews and predicts REAL')
                    pages[0].get_by_text('Vẽ trực tiếp',exact=True).click(); expect(button(pages[0],'Nhận diện')).to_be_disabled()
                    assert snapshot(pages[0])['sha']==blank['sha']
                    assert pages[0].locator('[data-testid=stAlertContainer]').filter(has_text='Chữ số nhận diện:').count()==0
                    pages[0].get_by_text('Tải ảnh',exact=True).click(); expect(button(pages[0],'Nhận diện')).to_be_disabled()
                    assert pages[0].locator('[data-testid=stFileChip]').count()==0
                    record('mode changes reset image and result; no stale Upload/Paint state')
                    pages[0].screenshot(path=str(out/'upload-reset.png'))
                    pages[0].locator('input[type=file]').set_input_files({'name':'broken.png','mimeType':'image/png','buffer':b'not a PNG'})
                    expect(button(pages[0],'Nhận diện')).to_be_disabled()
                    expect(pages[0].get_by_text('Ảnh hỏng hoặc không phải PNG/JPEG hợp lệ.',exact=True)).to_be_visible()
                    white=io.BytesIO();Image.new('RGB',(36,36),'white').save(white,format='PNG')
                    pages[0].locator('input[type=file]').set_input_files({'name':'white.png','mimeType':'image/png','buffer':white.getvalue()})
                    expect(button(pages[0],'Nhận diện')).to_be_disabled()
                    expect(pages[0].get_by_text('Ảnh trống/đồng màu, không có nét chữ số hợp lệ.',exact=True)).to_be_visible()
                    assert pages[0].locator('[data-testid=stAlertContainer]').filter(has_text='Chữ số nhận diện:').count()==0
                    record('corrupt/blank Upload rejected without old result')
                    pages[0].get_by_text('Vẽ trực tiếp',exact=True).click();draw(pages[0])
                    button(pages[0],'Nhận diện').evaluate('b=>b.click()')
                    pages[0].get_by_text('Tải ảnh',exact=True).click()
                    expect(button(pages[0],'Nhận diện')).to_be_disabled()
                    expect(pages[0].locator('canvas')).to_have_count(0)
                    pages[0].get_by_text('Vẽ trực tiếp',exact=True).click()
                    expect(button(pages[0],'Nhận diện')).to_be_disabled()
                    expect(pages[0].locator('.paint [role=status]')).not_to_contain_text('Chữ số nhận diện:')
                    assert snapshot(pages[0])['sha']==blank['sha']
                    record('quick Predict/mode switch discards prior canvas/result')
                    # Origin HTTP không secure: không monkeypatch crypto và không dùng MOCK.
                    http_context=browser.new_context(viewport={'width':1920,'height':1080})
                    contexts.append(http_context);http_context.tracing.start(screenshots=True,snapshots=True,sources=False)
                    http_page=http_context.new_page();pages.append(http_page);js_errors=[]
                    http_page.on('pageerror',lambda error:js_errors.append(str(error)))
                    http_page.goto('http://paint.test:8503');expect(http_page.locator('input[type=file]')).to_be_attached(timeout=60000)
                    assert http_page.evaluate('isSecureContext') is False
                    assert http_page.evaluate('typeof crypto.randomUUID')=='undefined'
                    http_page.get_by_text('Vẽ trực tiếp',exact=True).click();expect(http_page.locator('canvas')).to_be_visible()
                    draw(http_page);button(http_page,'Nhận diện').click()
                    expect(http_page.locator('.paint [role=status]')).to_contain_text('Chữ số nhận diện:',timeout=60000)
                    assert not js_errors
                    http_page.screenshot(path=str(out/'http-fallback-real.png'))
                    record('nonsecure HTTP origin without randomUUID receives REAL result',displayed=http_page.locator('.paint [role=status]').inner_text())
                    for width,height in [(390,844),(360,800)]:
                        context=browser.new_context(viewport={'width':width,'height':height},is_mobile=True,has_touch=True)
                        contexts.append(context);context.tracing.start(screenshots=True,snapshots=True,sources=False)
                        page=context.new_page();pages.append(page);page.goto('http://127.0.0.1:8503')
                        expect(page.locator('input[type=file]')).to_be_attached(timeout=60000)
                        page.get_by_text('Vẽ trực tiếp',exact=True).click();expect(page.locator('canvas')).to_be_visible()
                        page.locator('canvas').scroll_into_view_if_needed();box=page.locator('canvas').bounding_box()
                        scroll=page.evaluate('({window:scrollY,main:document.querySelector("[data-testid=stMain]")?.scrollTop ?? 0})');cdp=context.new_cdp_session(page)
                        for i in range(21):
                            cdp.send('Input.dispatchTouchEvent',{'type':'touchStart' if i==0 else 'touchMove',
                                'touchPoints':[{'x':box['x']+box['width']*.4,'y':box['y']+box['height']*(.15+.7*i/20),'id':0}]})
                        cdp.send('Input.dispatchTouchEvent',{'type':'touchEnd','touchPoints':[]})
                        after=page.evaluate('({window:scrollY,main:document.querySelector("[data-testid=stMain]")?.scrollTop ?? 0})')
                        assert abs(after['window']-scroll['window'])<2 and abs(after['main']-scroll['main'])<2
                        expect(button(page,'Nhận diện')).to_be_enabled()
                        assert page.locator('canvas').get_attribute('width')=='280'
                        button(page,'Nhận diện').click()
                        expect(page.locator('.paint [role=status]')).to_contain_text('Chữ số nhận diện:',timeout=60000)
                        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                        a,b=page.locator('.paint section').nth(0).bounding_box(),page.locator('.paint section').nth(1).bounding_box()
                        assert b['y']>=a['y']+a['height']
                        page.screenshot(path=str(out/f'touch-{width}.png'),full_page=True)
                        button(page,'Xóa').click();expect(button(page,'Nhận diện')).to_be_disabled()
                        record(f'{width}x{height}: emulated touch REAL, no drawing scroll, stacked cards, Clear',
                               phone_hardware_test=False,scroll_before=scroll,scroll_after=after)
                    result={'status':'PASS','browser':'local Chrome headless','real_cpu':True,'events':events,'accuracy_evaluation':False}
                except Exception:
                    for i,p in enumerate(pages):
                        p.screenshot(path=str(out/f'failure-{i}.png'))
                        (out/f'dom-{i}.txt').write_text(p.locator('body').inner_text(),encoding='utf-8')
                    raise
                finally:
                    for i,c in enumerate(contexts): c.tracing.stop(path=str(out/f'context-{i}.zip')); c.close()
                    browser.close()
        finally:
            server.terminate(); server.wait(timeout=15)
            result['events']=events
            (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
