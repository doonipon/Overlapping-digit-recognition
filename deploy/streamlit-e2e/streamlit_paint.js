// Chỉ giữ một editor trong mỗi trang trình duyệt; không có state dùng chung giữa sessions.
let active = null;
export default function(component) {
  const {parentElement: root, data, key, setTriggerValue} = component;
  if (!active || active.key !== key) {
    active = {key, strokes: [], revision: 0, busy: false, request: null, stroke: null, sequence: 0};
  }
  const state = active;
  const canvas = root.querySelector('canvas');
  // Readiness đọc pixel thường xuyên; cố định raster CPU, tránh chuyển GPU/CPU làm lệch anti-alias khi Undo.
  const ctx = canvas.getContext('2d', {alpha: false, willReadFrequently: true});
  const buttons = Object.fromEntries([...root.querySelectorAll('button')].map(b => [b.dataset.action, b]));
  const status = root.querySelector('[role=status]');
  function paint() {
    ctx.fillStyle = 'white'; ctx.fillRect(0, 0, 280, 280);
    ctx.strokeStyle = 'black'; ctx.fillStyle = 'black'; ctx.lineWidth = 8;
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    for (const line of [...state.strokes, ...(state.stroke ? [state.stroke] : [])]) {
      ctx.beginPath(); ctx.moveTo(...line[0]);
      if (line.length === 1) {ctx.arc(line[0][0], line[0][1], 4, 0, Math.PI * 2); ctx.fill();}
      else {for (const point of line.slice(1)) ctx.lineTo(...point); ctx.stroke();}
    }
  }
  function ink() {
    const pixels = ctx.getImageData(0, 0, 280, 280).data;
    for (let i=0; i<pixels.length; i+=4) if (pixels[i]<255 || pixels[i+1]<255 || pixels[i+2]<255) return true;
    return false;
  }
  function controls() {
    buttons.undo.disabled = state.busy || !state.strokes.length;
    buttons.clear.disabled = state.busy || !state.strokes.length;
    buttons.predict.disabled = state.busy || !!state.stroke || !ink();
    canvas.setAttribute('aria-disabled', String(state.busy));
    root.querySelector('.paint').setAttribute('aria-busy', String(state.busy));
  }
  function changed() {
    state.revision++; state.request = null; delete status.dataset.status;
    paint();
    status.textContent = ink() ? 'Nhấn Nhận diện để xem kết quả nét vẽ hiện tại.'
      : 'Vẽ chữ số vào vùng trắng rồi nhấn Nhận diện.';
    controls();
    // Edit/Undo là local: không phát rerun có thể ngắt một pointer gesture mới.
    // Predict gửi một snapshot PNG+revision nguyên tử; reply cũ không khớp ID bị bỏ.
  }
  function point(event) {
    const box = canvas.getBoundingClientRect();
    // Trừ border và scale theo content box: viewport thay đổi vẫn xuất đúng 280×280.
    return [Math.max(0, Math.min(280, (event.clientX-box.left-canvas.clientLeft)*280/canvas.clientWidth)),
            Math.max(0, Math.min(280, (event.clientY-box.top-canvas.clientTop)*280/canvas.clientHeight))];
  }
  canvas.onpointerdown = event => {
    if (state.busy || event.button !== 0) return;
    if (state.strokes.length >= 64) {status.textContent='Đã đạt giới hạn nét vẽ. Hãy Hoàn tác hoặc Xóa trước khi vẽ tiếp.'; return;}
    canvas.setPointerCapture(event.pointerId); state.stroke = [point(event)];
    status.textContent = 'Hoàn thành nét vẽ rồi nhấn Nhận diện.';
    delete status.dataset.status; paint(); controls(); event.preventDefault();
  };
  canvas.onpointermove = event => {
    if (!state.stroke || state.busy) return;
    if (state.stroke.length < 2048) state.stroke.push(point(event));
    paint();
  };
  function finish(event) {
    if (!state.stroke) return;
    state.strokes.push(state.stroke);
    state.stroke = null;
    if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    changed();
  }
  canvas.onpointerup = finish; canvas.onpointercancel = finish;
  buttons.undo.onclick = () => {if (!state.busy && state.strokes.length) {state.strokes.pop(); changed();}};
  buttons.clear.onclick = () => {if (!state.busy) {state.strokes=[]; changed();}};
  buttons.predict.onclick = () => {
    if (state.busy || state.stroke || !ink()) return;
    // ID chỉ đối chiếu reply trong session, không phải credential. HTTP LAN có thể thiếu randomUUID.
    const id = typeof globalThis.crypto?.randomUUID === 'function' ? globalThis.crypto.randomUUID()
      : `paint-${Date.now().toString(36)}-${++state.sequence}-${state.revision}`;
    const request = {id, revision: state.revision, png: canvas.toDataURL('image/png')};
    state.request = request.id; state.busy = true; status.textContent = 'Đang nhận diện…'; controls();
    try {setTriggerValue('predict', request);}
    catch (_) {state.busy=false; status.dataset.status='error'; status.textContent='Không gửi được yêu cầu. Hãy thử lại.'; controls();}
  };
  paint();
  const reply = data?.reply;
  if (reply && reply.id === state.request && reply.revision === state.revision) {
    state.busy = false;
    // textContent không cho metadata trở thành HTML/script.
    status.textContent = reply.message;
    status.dataset.status = reply.status;
  } else if (state.busy) status.textContent = 'Đang nhận diện…';
  controls();
  return () => {
    canvas.onpointerdown=null; canvas.onpointermove=null; canvas.onpointerup=null; canvas.onpointercancel=null;
    for (const button of Object.values(buttons)) button.onclick=null;
  };
}
