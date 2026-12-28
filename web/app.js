import { parsePly } from './ply.js';
import { parsePlyWasm } from './ply-wasm.js';
import { gaussianCovariance, projectGaussian, makeCameraBasis } from './math.js';

const canvas = document.querySelector('#scene');
const input = document.querySelector('#file-input');
const status = document.querySelector('#status');
const errorBox = document.querySelector('#error');
const fileName = document.querySelector('#file-name');
const countLabel = document.querySelector('#count');
const fpsLabel = document.querySelector('#fps');
const dropOverlay = document.querySelector('#drop-overlay');
const gl = canvas.getContext('webgl2', {
  alpha: false, antialias: false, depth: false, premultipliedAlpha: false, powerPreference: 'high-performance',
});

if (!gl) {
  showError('This browser does not support WebGL2. Open this viewer in a current desktop or mobile browser.');
  status.hidden = true;
} else {
  startViewer();
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}
function clearError() { errorBox.hidden = true; errorBox.textContent = ''; }

function startViewer() {
  const vertexShader = `#version 300 es
    precision highp float;
    layout(location=0) in vec2 corner;
    layout(location=1) in vec4 centerDepth;
    layout(location=2) in vec3 conic;
    layout(location=3) in vec4 colorAlpha;
    uniform vec2 viewport;
    out vec2 delta;
    out vec3 shape;
    out vec4 tint;
    void main() {
      delta = corner * centerDepth.w;
      shape = conic;
      tint = colorAlpha;
      vec2 pixel = centerDepth.xy + delta;
      vec2 clip = vec2(pixel.x / viewport.x * 2.0 - 1.0, 1.0 - pixel.y / viewport.y * 2.0);
      gl_Position = vec4(clip, 0.0, 1.0);
    }`;
  const fragmentShader = `#version 300 es
    precision highp float;
    in vec2 delta;
    in vec3 shape;
    in vec4 tint;
    out vec4 outColor;
    void main() {
      float power = -0.5 * (shape.x * delta.x * delta.x + 2.0 * shape.y * delta.x * delta.y + shape.z * delta.y * delta.y);
      if (power < -6.0) discard;
      float alpha = tint.a * exp(power);
      if (alpha < 0.0039) discard;
      outColor = vec4(tint.rgb, alpha);
    }`;
  const program = makeProgram(vertexShader, fragmentShader);
  if (!program) return;

  const vao = gl.createVertexArray();
  const quad = gl.createBuffer();
  const splats = gl.createBuffer();
  if (!vao || !quad || !splats) {
    showError('Could not allocate WebGL rendering buffers.');
    return;
  }
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  // Six actual triangle vertices in local [-1, 1] coordinates; the vertex shader scales by radius once.
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, 1,1, -1,-1, 1,1, -1,1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const splatStride = 11 * 4; // centerDepth(4) + conic(3) + colorAlpha(4)
  gl.bindBuffer(gl.ARRAY_BUFFER, splats);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, splatStride, 0); gl.vertexAttribDivisor(1, 1);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, splatStride, 16); gl.vertexAttribDivisor(2, 1);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.FLOAT, false, splatStride, 28); gl.vertexAttribDivisor(3, 1);
  gl.bindVertexArray(null);

  const viewportLoc = gl.getUniformLocation(program, 'viewport');
  const model = {
    data: null, target: [0, 0, 0], radius: 1, yaw: 0, pitch: 0, distance: 3, fov: 45,
    dirty: true, count: 0,
  };
  let lastFrame = performance.now(), frames = 0;
  let loadGeneration = 0;
  let wakeFrame = 0;
  let order = new Uint32Array(0);
  let sortDepth = new Float64Array(0);
  let instanceData = new Float32Array(0);
  const projected = {};
  const cov = new Float32Array(6);
  const eye = [0, 0, 0];

  function ensureScratch(count) {
    if (order.length >= count) return;
    order = new Uint32Array(count);
    sortDepth = new Float64Array(count);
    instanceData = new Float32Array(count * 11);
  }
  function fitDistance(radius) {
    const fitted = radius * 2.6;
    if (Number.isFinite(fitted) && fitted > 0) return Math.max(fitted, 0.1);
    const tanHalf = Math.tan((model.fov * Math.PI) / 360);
    return Math.max(0.1, 2.2 / (tanHalf || 1));
  }
  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h; gl.viewport(0, 0, w, h); model.dirty = true;
      return true;
    }
    return false;
  }
  function requestDraw() {
    if (!wakeFrame) wakeFrame = requestAnimationFrame(draw);
  }
  const worldUp = [0, 1, 0];
  let frame = null;
  // Orbit fixes the target; free look applies the same offset backwards to fix the eye.
  function offsetCamera(out, origin, distance) {
    const horizontal = distance * Math.cos(model.pitch);
    const x = horizontal * Math.sin(model.yaw), y = distance * Math.sin(model.pitch), z = horizontal * Math.cos(model.yaw);
    out[0] = origin[0] + (frame ? x * frame.rx + y * frame.ux - z * frame.fx : x);
    out[1] = origin[1] + (frame ? x * frame.ry + y * frame.uy - z * frame.fy : y);
    out[2] = origin[2] + (frame ? x * frame.rz + y * frame.uz - z * frame.fz : z);
  }
  function camera() {
    offsetCamera(eye, model.target, model.distance);
    const up = frame ? [frame.ux, frame.uy, frame.uz] : worldUp;
    return makeCameraBasis(eye, model.target, up, canvas.width, canvas.height, model.fov);
  }
  function uploadSplats() {
    const data = model.data;
    if (!data) return;
    const cam = camera();
    const count = data.count;
    const positions = data.positions, scales = data.scales;
    const colors = data.colors, opacities = data.opacities, rotations = data.rotations;
    ensureScratch(count);
    let candidates = 0;
    for (let i = 0; i < count; i++) {
      const p = i * 3;
      const dx = positions[p] - cam.eyeX, dy = positions[p + 1] - cam.eyeY, dz = positions[p + 2] - cam.eyeZ;
      const depth = dx * cam.fx + dy * cam.fy + dz * cam.fz;
      if (depth > 1e-3 && Number.isFinite(depth)) {
        sortDepth[i] = depth;
        order[candidates++] = i;
      }
    }
    // Standard alpha blending needs far-to-near order. This sort runs only after camera/model changes.
    const sorted = order.subarray(0, candidates);
    sorted.sort((a, b) => sortDepth[b] - sortDepth[a]);
    const width = canvas.width, height = canvas.height;
    let visible = 0;
    for (let k = 0; k < candidates; k++) {
      const i = sorted[k], p = i * 3, q = i * 4;
      gaussianCovariance(scales[p], scales[p + 1], scales[p + 2],
        rotations[q], rotations[q + 1], rotations[q + 2], rotations[q + 3], cov, 0);
      if (!projectGaussian(positions[p], positions[p + 1], positions[p + 2], cov, 0, cam, projected)) continue;
      const radius = projected.radius;
      if (projected.sx + radius < 0 || projected.sy + radius < 0 ||
          projected.sx - radius > width || projected.sy - radius > height) continue;
      const o = visible * 11;
      instanceData[o] = projected.sx;
      instanceData[o + 1] = projected.sy;
      instanceData[o + 2] = projected.depth;
      instanceData[o + 3] = radius;
      instanceData[o + 4] = projected.a;
      instanceData[o + 5] = projected.b;
      instanceData[o + 6] = projected.c;
      instanceData[o + 7] = colors[p];
      instanceData[o + 8] = colors[p + 1];
      instanceData[o + 9] = colors[p + 2];
      instanceData[o + 10] = opacities[i];
      visible++;
    }
    if (gl.isContextLost()) throw new Error('WebGL context was lost.');
    gl.bindBuffer(gl.ARRAY_BUFFER, splats);
    gl.bufferData(gl.ARRAY_BUFFER, instanceData.subarray(0, visible * 11), gl.DYNAMIC_DRAW);
    model.count = visible;
    model.dirty = false;
  }
  let previousFrame = performance.now();
  function draw(timestamp) {
    wakeFrame = 0;
    const dt = Math.max(0, Math.min(0.1, (timestamp - previousFrame) / 1000));
    previousFrame = timestamp;
    if (keys.size) updateFlight(dt);
    if (resize()) model.dirty = true;
    if (gl.isContextLost()) { requestDraw(); return; }
    if (model.data && model.dirty) {
      try {
        uploadSplats();
      } catch (err) {
        model.dirty = false;
        model.count = 0;
        showError(err?.message || 'Could not render this PLY checkpoint.');
      }
    }
    gl.clearColor(0.035, 0.04, 0.045, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    if (model.data && model.count > 0) {
      try {
        gl.useProgram(program); gl.bindVertexArray(vao);
        gl.uniform2f(viewportLoc, canvas.width, canvas.height);
        gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.DEPTH_TEST);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, model.count);
      } catch (err) {
        showError(err?.message || 'Could not draw this PLY checkpoint.');
      }
    }
    frames++;
    const now = performance.now();
    if (now - lastFrame >= 500) {
      fpsLabel.textContent = String(Math.round(frames * 1000 / (now - lastFrame)));
      frames = 0; lastFrame = now;
    }
    requestDraw();
  }
  resize();
  requestDraw();
  new ResizeObserver(requestDraw).observe(canvas);
  window.addEventListener('resize', requestDraw);

  async function loadFile(file, example = false) {
    if (!file || !file.name.toLowerCase().endsWith('.ply')) {
      showError('Choose a .ply Gaussian checkpoint.');
      return;
    }
    const generation = ++loadGeneration;
    clearError();
    try {
      const parsed = await parsePlyWasm(await file.arrayBuffer());
      if (generation !== loadGeneration) return;
      model.data = parsed;
      views.hidden = true;
      views.replaceChildren(new Option('Free view', ''));
      resetCamera();
      if (example && canvas.dataset.camerasUrl) loadViews(parsed);
      model.count = 0;
      countLabel.textContent = `${parsed.count.toLocaleString()} ${parsed.pointCloud ? 'points' : 'splats'}`;
      requestDraw();
      fileName.textContent = file.name; status.hidden = true;
    } catch (err) {
      if (generation === loadGeneration) showError(err?.message || 'Could not load this PLY checkpoint.');
    }
  }
  input.addEventListener('change', () => {
    const file = input.files?.[0];
    input.value = '';
    loadFile(file);
  });
  window.addEventListener('instantgs-load-ply', event => loadFile(event.detail));
  if (['127.0.0.1', 'localhost'].includes(location.hostname)) setupTraining(loadFile);
  document.querySelector('#choose-button').addEventListener('click', () => input.click());
  const exampleButton = document.querySelector('#example-button');
  if (exampleButton) exampleButton.addEventListener('click', () => loadExample());
  function loadExample() {
    const generation = ++loadGeneration;
    const url = canvas.dataset.exampleUrl;
    if (!url) { showError('Bicycle example is not configured for this viewer.'); return; }
    fetch(new URL(url, document.baseURI), {cache: 'no-cache'})
      .then(response => { if (!response.ok) throw new Error(`Bicycle example request failed (${response.status}).`); return response.blob(); })
      .then(blob => { if (generation === loadGeneration) loadFile(new File([blob], 'bicycle.ply'), true); })
      .catch(err => { if (generation === loadGeneration) showError(err?.message || 'Could not load Bicycle example.'); });
  }
  if (canvas.dataset.autoloadExample === 'true') loadExample();
  let pointer = null;
  const keys = new Set();
  const mode = document.createElement('select');
  mode.setAttribute('aria-label', 'Camera mode');
  mode.add(new Option('Free flight', 'flight'));
  mode.add(new Option('Orbit', 'orbit'));
  const help = document.createElement('span');
  help.id = 'camera-help';
  const views = document.createElement('select');
  views.hidden = true;
  views.id = 'camera-select';
  views.setAttribute('aria-label', 'Scene camera');
  const comparison = document.createElement('aside');
  comparison.id = 'comparison';
  comparison.hidden = true;
  comparison.innerHTML = `<div><img alt="Gaussian splat render"><img alt="Original camera image"></div>
    <label>Original <input type="range" value="50" aria-label="Reveal original image over render"> Render</label>`;
  canvas.after(comparison);
  const [render, original] = comparison.querySelectorAll('img');
  const slider = comparison.querySelector('input');
  slider.oninput = () => { original.style.clipPath = `inset(0 ${100 - slider.value}% 0 0)`; };
  slider.oninput();
  function showComparison(view) {
    const pair = view.original === 'original.png' && view.render === 'splat.png';
    const local = /^gt\/\d{5}\.png$/.test(view.original) && view.render === `renders/${view.original.slice(3)}`;
    comparison.hidden = view.split !== 'eval' || !(pair || local);
    if (comparison.hidden) return;
    const base = new URL(canvas.dataset.camerasUrl, document.baseURI);
    original.src = new URL(view.original, base);
    render.src = new URL(view.render, base);
  }
  document.querySelector('.help').replaceChildren(mode, views, help);
  let cameras = [];
  async function loadViews(data) {
    try {
      const response = await fetch(new URL(canvas.dataset.camerasUrl, document.baseURI));
      if (!response.ok) return;
      const manifest = await response.json();
      if (model.data !== data || manifest.version !== 1 || !Array.isArray(manifest.cameras)) return;
      const vector = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
      cameras = manifest.cameras.filter(c => c && [c.eye, c.forward, c.up].every(vector) &&
        Number.isFinite(c.fovY) && c.fovY > 0 && c.fovY < Math.PI && Math.hypot(...c.forward) > 0);
      cameras.forEach((c, i) => views.add(new Option(`${c.split} · ${c.name}`, String(i))));
      views.hidden = !cameras.length;
    } catch (err) {
      console.warn('Scene cameras unavailable; using free view.', err);
    }
  }
  views.addEventListener('change', () => {
    const view = cameras[views.value];
    if (!view) { resetCamera(); return; }
    stopControls();
    showComparison(view);
    // Preserve the source camera's roll as the local horizon for subsequent flight.
    const target = view.eye.map((v, i) => v + view.forward[i]);
    model.fov = view.fovY * 180 / Math.PI;
    frame = makeCameraBasis(view.eye, target, view.up, canvas.width, canvas.height, model.fov);
    model.yaw = model.pitch = 0;
    model.distance = fitDistance(model.radius);
    offsetCamera(model.target, view.eye, -model.distance);
    model.dirty = true;
  });
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-describedby', help.id);
  function updateHelp() {
    help.textContent = mode.value === 'flight'
      ? 'Click scene · Drag or arrows to look · WASD move · Q/E down/up · Shift faster'
      : 'Drag to orbit · Shift or right-drag to pan · Scroll to zoom';
    document.querySelector('.gesture-note').textContent = help.textContent;
  }
  updateHelp();
  function stopControls() {
    keys.clear();
    pointer = null;
  }
  mode.addEventListener('change', () => {
    stopControls();
    updateHelp();
    canvas.focus();
  });
  function resetCamera() {
    stopControls();
    frame = null;
    comparison.hidden = true;
    views.value = '';
    model.fov = 45;
    model.yaw = 0; model.pitch = 0;
    model.target = model.data ? model.data.bounds.center.slice() : [0, 0, 0];
    model.radius = model.data ? model.data.bounds.radius : 1;
    model.distance = fitDistance(model.radius);
    model.dirty = true;
  }
  document.querySelector('#reset-button').addEventListener('click', () => {
    resetCamera();
    canvas.focus();
  });
  function look(yaw, pitch) {
    const flight = mode.value === 'flight';
    if (flight) offsetCamera(eye, model.target, model.distance);
    model.yaw = (model.yaw - yaw) % (2 * Math.PI);
    model.pitch = Math.max(-1.52, Math.min(1.52, model.pitch + pitch));
    if (flight) offsetCamera(model.target, eye, -model.distance);
    cameraChanged();
  }
  function cameraChanged() {
    if (views.value) {
      views.value = '';
      comparison.hidden = true;
    }
    model.dirty = true;
  }
  function move(forward, right, up, step) {
    const cam = camera();
    const dx = forward * cam.fx + right * cam.rx + up * (frame?.ux ?? 0);
    const dy = forward * cam.fy + right * cam.ry + up * (frame?.uy ?? 1);
    const dz = forward * cam.fz + right * cam.rz + up * (frame?.uz ?? 0);
    const scale = step / Math.max(1, Math.hypot(dx, dy, dz));
    model.target[0] += dx * scale;
    model.target[1] += dy * scale;
    model.target[2] += dz * scale;
    cameraChanged();
  }
  function updateFlight(dt) {
    const yaw = keys.has('ArrowRight') - keys.has('ArrowLeft');
    const pitch = keys.has('ArrowDown') - keys.has('ArrowUp');
    if (yaw || pitch) look(yaw * dt * 1.5, pitch * dt * 1.5);
    const forward = keys.has('KeyW') - keys.has('KeyS');
    const right = keys.has('KeyD') - keys.has('KeyA');
    const up = keys.has('KeyE') - keys.has('KeyQ');
    const fast = keys.has('ShiftLeft') || keys.has('ShiftRight');
    if (forward || right || up) move(forward, right, up, fitDistance(model.radius) * dt * (fast ? 1.2 : 0.4));
  }
  canvas.addEventListener('keydown', e => {
    if (e.key === 'Escape') stopControls();
    if (!model.data || mode.value !== 'flight' || document.hidden || e.ctrlKey || e.metaKey || e.altKey) return;
    if (!/^(Key[WASDQE]|Arrow(Up|Down|Left|Right)|Shift(Left|Right))$/.test(e.code)) return;
    e.preventDefault();
    if (!e.repeat) keys.add(e.code);
  });
  canvas.addEventListener('keyup', e => keys.delete(e.code));
  canvas.addEventListener('blur', stopControls);
  window.addEventListener('blur', stopControls);
  document.addEventListener('visibilitychange', stopControls);
  canvas.addEventListener('pointerdown', (e) => {
    if (!e.isPrimary) return;
    canvas.focus({ preventScroll: true });
    const pan = e.button === 2 || (mode.value === 'orbit' && e.shiftKey);
    pointer = { id: e.pointerId, x: e.clientX, y: e.clientY, pan };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (pointer?.id !== e.pointerId) return;
    const dx = e.clientX - pointer.x, dy = e.clientY - pointer.y;
    pointer.x = e.clientX; pointer.y = e.clientY;
    if (pointer.pan) {
      const scale = model.distance * 0.0018;
      const cam = camera();
      model.target[0] += scale * (-dx * cam.rx + dy * cam.ux);
      model.target[1] += scale * (-dx * cam.ry + dy * cam.uy);
      model.target[2] += scale * (-dx * cam.rz + dy * cam.uz);
      cameraChanged();
    } else {
      look(dx * 0.006, dy * 0.006);
    }
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(type, e => { if (pointer?.id === e.pointerId) pointer = null; });
  }
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    if (mode.value === 'flight') {
      move(1, 0, 0, fitDistance(model.radius) * Math.max(-0.2, Math.min(0.2, -e.deltaY * 0.0006)));
      return;
    }
    const zoom = Math.exp(e.deltaY * 0.001);
    model.distance = Math.max(model.radius * 0.05, Math.min(model.radius * 100, model.distance * zoom));
    cameraChanged();
  }, { passive: false });
  for (const type of ['dragenter', 'dragover']) {
    canvas.addEventListener(type, e => { e.preventDefault(); dropOverlay.classList.add('active'); });
  }
  for (const type of ['dragleave', 'drop']) {
    canvas.addEventListener(type, e => { e.preventDefault(); dropOverlay.classList.remove('active'); });
  }
  canvas.addEventListener('drop', e => loadFile(e.dataTransfer?.files?.[0]));
  canvas.addEventListener('webglcontextlost', e => {
    e.preventDefault();
    showError('WebGL context was lost. Reload the page to render again.');
  });
  canvas.addEventListener('webglcontextrestored', () => {
    model.dirty = true;
    clearError();
  });
}

async function setupTraining(loadFile) {
  const api = '/api/training';
  const config = await fetch(api).then(r => r.ok && r.json()).catch(() => null);
  if (!config?.enabled) return;
  const panel = document.createElement('details');
  panel.id = 'training-panel';
  panel.className = 'training';
  panel.innerHTML = `<summary>Local training</summary>
    <form id="training-service">
      <label>Service port <input id="training-live-port" type="number" min="1" max="65535" required></label>
      <button type="submit">Open service in new tab</button>
    </form>
    <form id="training-form">
      <label>Dataset <select id="training-dataset" name="dataset" required></select></label>
      <label>Images <select id="training-images" name="images" required></select></label>
      <label>Iterations <input id="training-iterations" name="iterations" type="number" min="2" max="8192" value="1000" required></label>
      <button id="training-start" type="submit">Start training</button>
      <output></output><progress id="training-progress" hidden aria-label="Training progress"></progress>
      <span></span><pre id="training-log" tabindex="0" aria-label="Trainer log" hidden></pre>
      <button id="training-open" type="button" hidden>Open trained PLY</button>
    </form>`;
  canvas.after(panel);
  const port = panel.querySelector('#training-live-port');
  port.value = location.port || '80';
  port.form.onsubmit = e => {
    e.preventDefault();
    const url = new URL('/', location.origin);
    url.port = port.valueAsNumber;
    window.open(url.href, '_blank', 'noopener,noreferrer');
  };
  const form = panel.querySelector('#training-form');
  const { dataset, images, iterations } = form.elements;
  const [start, open] = form.querySelectorAll('button');
  const message = form.querySelector('output'), progress = form.querySelector('progress');
  const stats = form.querySelector('span'), log = form.querySelector('pre');
  const datasets = config.datasets;
  if (!datasets.length) {
    start.disabled = true;
    message.value = 'No COLMAP datasets found under the training root.';
    return;
  }
  for (const d of datasets) dataset.add(new Option(d.id));
  function updateImages() {
    images.replaceChildren(...datasets[dataset.selectedIndex].images.map(name => new Option(name)));
  }
  dataset.onchange = updateImages;
  updateImages();
  function showProgress(p) {
    progress.hidden = false;
    progress.max = p.totalUpdates;
    progress.value = p.iteration;
    const fields = [`${p.iteration}/${p.totalUpdates} updates`, `Loss ${p.loss ?? '—'}`, `${p.gaussians?.toLocaleString() ?? '—'} Gaussians`];
    if (p.deviceType) fields.push(p.deviceType);
    if (Number.isFinite(p.elapsedMs)) fields.push(`${Math.round(p.elapsedMs / 1000)}s elapsed`);
    if (Number.isFinite(p.etaMs)) fields.push(`ETA ${Math.ceil(p.etaMs / 1000)}s`);
    if (p.checkpointEvery) fields.push(`Checkpoint every ${p.checkpointEvery}`);
    stats.textContent = fields.join(' · ');
  }
  function watch(job) {
    let stream;
    const lines = [];
    function update(state) {
      const running = state.status === 'running';
      for (const field of [dataset, images, iterations, start]) field.disabled = running;
      message.value = `${state.dataset}: ${state.error || state.status}`;
      if (state.progress) showProgress(state.progress);
      if (!running) stream?.close();
      open.hidden = !state.checkpointUrl;
      open.onclick = async () => {
        open.disabled = true;
        try {
          const response = await fetch(state.checkpointUrl, { mode: 'same-origin' });
          if (!response.ok) throw Error('Checkpoint unavailable');
          await loadFile(new File([await response.blob()], `${state.dataset}-${state.iterations}.ply`));
          panel.open = false;
        } catch (err) { message.value = err.message; }
        finally { open.disabled = false; }
      };
    }
    update(job);
    if (job.status !== 'running') {
      log.textContent = job.logs.join('\n');
      log.hidden = !job.logs.length;
      return;
    }
    stream = new EventSource(`${api}/${job.id}/events`);
    stream.onopen = () => { lines.length = 0; };
    stream.addEventListener('log', e => {
      lines.push(JSON.parse(e.data).line);
      if (lines.length > 200) lines.shift();
      log.hidden = false;
      log.textContent = lines.join('\n');
      log.scrollTop = log.scrollHeight;
    });
    stream.addEventListener('progress', e => showProgress(JSON.parse(e.data)));
    stream.addEventListener('state', e => update(JSON.parse(e.data)));
    stream.onerror = () => { message.value = 'Training connection lost. Reload if it does not reconnect.'; };
  }
  form.onsubmit = async e => {
    e.preventDefault();
    start.disabled = true;
    message.value = 'Starting training…';
    const options = { dataset: dataset.value, images: images.value, iterations: iterations.valueAsNumber };
    try {
      const response = await fetch(api, { method: 'POST', redirect: 'error',
        headers: { 'Content-Type': 'application/json', 'X-Training-Token': config.token }, body: JSON.stringify(options) });
      const result = await response.json();
      if (!response.ok) throw Error(result.error || 'Training could not start.');
      progress.hidden = log.hidden = true;
      stats.textContent = '';
      watch(result.job);
    } catch (err) { message.value = err.message; start.disabled = false; }
  };
  if (config.job) {
    dataset.value = config.job.dataset;
    updateImages();
    images.value = config.job.images;
    iterations.value = config.job.iterations;
    watch(config.job);
  }
}

function makeProgram(vsSource, fsSource) {
  const compile = (kind, source) => {
    const shader = gl.createShader(kind);
    if (!shader) { showError('Could not allocate a WebGL shader.'); return null; }
    gl.shaderSource(shader, source); gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      showError(gl.getShaderInfoLog(shader) || 'WebGL shader compile failed.'); gl.deleteShader(shader); return null;
    }
    return shader;
  };
  const vs = compile(gl.VERTEX_SHADER, vsSource), fs = compile(gl.FRAGMENT_SHADER, fsSource);
  if (!vs || !fs) { if (vs) gl.deleteShader(vs); if (fs) gl.deleteShader(fs); return null; }
  const program = gl.createProgram();
  if (!program) { showError('Could not allocate a WebGL program.'); gl.deleteShader(vs); gl.deleteShader(fs); return null; }
  gl.attachShader(program, vs); gl.attachShader(program, fs); gl.linkProgram(program);
  gl.deleteShader(vs); gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    showError(gl.getProgramInfoLog(program) || 'WebGL program link failed.'); gl.deleteProgram(program); return null;
  }
  return program;
}
