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
  function camera() {
    const cp = Math.cos(model.pitch), sp = Math.sin(model.pitch), cy = Math.cos(model.yaw), sy = Math.sin(model.yaw);
    eye[0] = model.target[0] + model.distance * cp * sy;
    eye[1] = model.target[1] + model.distance * sp;
    eye[2] = model.target[2] + model.distance * cp * cy;
    return makeCameraBasis(eye, model.target, [0, 1, 0], canvas.width, canvas.height, model.fov);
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
  function draw() {
    wakeFrame = 0;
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
    requestAnimationFrame(draw);
  }
  resize();
  requestDraw();
  new ResizeObserver(requestDraw).observe(canvas);
  window.addEventListener('resize', requestDraw);

  async function loadFile(file) {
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
      model.target = parsed.bounds.center.slice();
      model.radius = parsed.bounds.radius;
      model.distance = fitDistance(model.radius);
      model.yaw = 0; model.pitch = 0;
      model.count = 0; model.dirty = true;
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
  document.querySelector('#choose-button').addEventListener('click', () => input.click());
  const exampleButton = document.querySelector('#example-button');
  if (exampleButton) exampleButton.addEventListener('click', () => loadExample());
  function loadExample() {
    const generation = ++loadGeneration;
    const url = canvas.dataset.exampleUrl;
    if (!url) { showError('Bicycle example is not configured for this viewer.'); return; }
    fetch(new URL(url, document.baseURI), {cache: 'no-cache'})
      .then(response => { if (!response.ok) throw new Error(`Bicycle example request failed (${response.status}).`); return response.blob(); })
      .then(blob => { if (generation === loadGeneration) loadFile(new File([blob], 'bicycle.ply')); })
      .catch(err => { if (generation === loadGeneration) showError(err?.message || 'Could not load Bicycle example.'); });
  }
  if (canvas.dataset.autoloadExample === 'true') loadExample();
  document.querySelector('#reset-button').addEventListener('click', () => {
    model.yaw = 0; model.pitch = 0;
    model.target = model.data ? model.data.bounds.center.slice() : [0, 0, 0];
    model.radius = model.data ? model.data.bounds.radius : 1;
    model.distance = fitDistance(model.radius);
    model.dirty = true;
  });
  let pointer = null;
  canvas.addEventListener('pointerdown', (e) => {
    pointer = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!pointer) return;
    const dx = e.clientX - pointer.x, dy = e.clientY - pointer.y;
    pointer.x = e.clientX; pointer.y = e.clientY;
    if (pointer.pan) {
      const scale = model.distance * 0.0018;
      const cy = Math.cos(model.yaw), sy = Math.sin(model.yaw);
      const cp = Math.cos(model.pitch), sp = Math.sin(model.pitch);
      // Camera right = (cy, 0, -sy), camera up = (-sp*sy, cp, -sp*cy).
      model.target[0] += scale * (-dx * cy - dy * sp * sy);
      model.target[1] += scale * (dy * cp);
      model.target[2] += scale * (dx * sy - dy * sp * cy);
    } else {
      model.yaw -= dx * 0.006;
      model.pitch = Math.max(-1.52, Math.min(1.52, model.pitch + dy * 0.006));
    }
    model.dirty = true;
  });
  canvas.addEventListener('pointerup', () => { pointer = null; });
  canvas.addEventListener('pointercancel', () => { pointer = null; });
  canvas.addEventListener('lostpointercapture', () => { pointer = null; });
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const zoom = Math.exp(e.deltaY * 0.001);
    model.distance = Math.max(model.radius * 0.05, Math.min(model.radius * 100, model.distance * zoom));
    model.dirty = true;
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
