import {copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';

const args = process.argv.slice(2);
const local = args.at(-1) === '--local';
if (local) args.pop();
const [source, output, repo, commit, run, wasm = new URL('../web/wasm/', import.meta.url).pathname] = args;
const wasmFiles = ['instantgs.mjs', 'instantgs.wasm'];
const hasWasm = wasmFiles.every(file => existsSync(`${wasm}/${file}`));
assert(local || hasWasm, 'Missing WASM assets');
assert.match(repo, /^[\w.-]+\/[\w.-]+$/);
assert.match(commit, /^[0-9a-f]{40}$/);
assert.match(run, /^\d+$/);
const data = JSON.parse(readFileSync(`${source}/bicycle.json`, 'utf8'));
assert.equal(data.scene, 'Mip-NeRF 360 Bicycle');
assert(Number.isSafeInteger(data.iteration_setting) && data.iteration_setting >= 2);
assert(Number.isSafeInteger(data.updates_completed) && data.updates_completed === data.iteration_setting - 1);
assert(Number.isSafeInteger(data.wall_ms) && data.wall_ms > 0);
assert(Number.isFinite(data.PSNR) && Number.isFinite(data.SSIM));
assert(Number.isSafeInteger(data.gaussian_count) && data.gaussian_count > 0);
assert.match(data.source_commit, /^[0-9a-f]{40}$/);
assert.match(data.model, /^[\w.-]+\.ply$/);
assert.match(data.preview, /^[\w.-]+\.png$/);
assert(existsSync(`${source}/${data.model}`) && existsSync(`${source}/${data.preview}`));
const sha256 = createHash('sha256').update(readFileSync(`${source}/${data.model}`)).digest('hex');
const escapeHtml = value => String(value).replace(/[&<>"']/g, character => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
})[character]);
const hardware = escapeHtml(data.hardware);
const backend = escapeHtml(data.backend);
const url = `https://github.com/${repo}`;
if (!local) {
  assert(!existsSync(`${output}/gt`) && !existsSync(`${output}/renders`),
    'Pages requires a separate output directory without local evaluation images');
}
mkdirSync(output, {recursive: true});
copyFileSync(`${source}/${data.model}`, `${output}/bicycle.ply`);
copyFileSync(`${source}/${data.preview}`, `${output}/bicycle-preview.png`);
const manifest = JSON.parse(readFileSync(`${source}/cameras.json`, 'utf8'));
assert.equal(manifest.version, 1);
const evalViews = manifest.cameras.filter(c => c.split === 'eval');
const selected = evalViews.find(c => c.name === data.comparison_view);
assert(selected && selected.width === data.comparison_width && selected.height === data.comparison_height,
  'Comparison must match a held-out camera');
if (local) {
  for (const dir of ['gt', 'renders']) mkdirSync(`${output}/${dir}`, {recursive: true});
  evalViews.forEach((camera, i) => {
    const filename = `${String(i).padStart(5, '0')}.png`;
    assert.equal(camera.original, `gt/${filename}`);
    assert.equal(camera.render, `renders/${filename}`);
    for (const image of [camera.original, camera.render]) copyFileSync(`${source}/${image}`, `${output}/${image}`);
  });
  copyFileSync(`${output}/${selected.original}`, `${output}/original.png`);
  copyFileSync(`${output}/${selected.render}`, `${output}/splat.png`);
} else {
  // Pages can include only the existing approved pair, never arbitrary evaluation originals.
  assert.equal(selected.name, '_DSC8679');
  for (const image of ['original.png', 'splat.png']) {
    const approved = new URL(`./assets/${image}`, import.meta.url);
    assert(readFileSync(`${source}/${image}`).equals(readFileSync(approved)), `Unexpected public ${image}`);
    copyFileSync(approved, `${output}/${image}`);
  }
}
const cameras = manifest.cameras.map(camera => {
  const {name, split, width, height, eye, forward, up, fovX, fovY} = camera;
  const pose = {name, split, width, height, eye, forward, up, fovX, fovY};
  if (local && split === 'eval') return {...pose, original: camera.original, render: camera.render};
  return camera === selected ? {...pose, original: 'original.png', render: 'splat.png'} : pose;
});
writeFileSync(`${output}/cameras.json`, JSON.stringify({version: 1, cameras}) + '\n');
mkdirSync(`${output}/viewer`, {recursive: true});
for (const file of ['app.js', 'math.js', 'ply.js', 'ply-wasm.js', 'style.css'])
  copyFileSync(new URL(`../web/${file}`, import.meta.url), `${output}/viewer/${file}`);
if (hasWasm) {
  mkdirSync(`${output}/viewer/wasm`, {recursive: true});
  for (const file of wasmFiles) copyFileSync(`${wasm}/${file}`, `${output}/viewer/wasm/${file}`);
}
copyFileSync(new URL('./viewer/index.html', import.meta.url), `${output}/viewer/index.html`);
assert.match(data.comparison_view, /^[\w.-]+$/);
assert(Number.isSafeInteger(data.comparison_width) && data.comparison_width > 0);
assert(Number.isSafeInteger(data.comparison_height) && data.comparison_height > 0);
const report = {repo, commit, run, scene: data.scene, iteration_setting: data.iteration_setting,
  comparison_view: data.comparison_view, comparison_width: data.comparison_width, comparison_height: data.comparison_height,
  updates_completed: data.updates_completed,
  wall_ms: data.wall_ms, PSNR: data.PSNR, SSIM: data.SSIM, gaussian_count: data.gaussian_count,
  source_commit: data.source_commit, hardware: data.hardware, backend: data.backend, sha256,
  held_out_views: evalViews.length,
  artifacts: {model: 'bicycle.ply', preview: 'bicycle-preview.png', viewer: 'viewer/index.html', cameras: 'cameras.json'}};
const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="A Mip-NeRF 360 Bicycle training result with checkpoint download, quality metrics, and lavapipe runtime."><title>Bicycle benchmark</title>
<style>:root{color-scheme:dark;--bg:#101714;--panel:#19221d;--text:#e4eee5;--muted:#aebbb0;--accent:#b8f278;--line:#344238}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.6 system-ui,sans-serif}main{max-width:920px;margin:0 auto;padding:56px 16px 64px}.eyebrow{color:var(--accent);font-size:12px;font-weight:700;letter-spacing:.14em;text-transform:uppercase}h1{font-size:clamp(38px,8vw,76px);line-height:1.02;letter-spacing:-.055em;margin:12px 0 18px}p{color:var(--muted);max-width:68ch}.scene{width:100%;height:auto;border-radius:10px;border:1px solid var(--line);background:#090c0a;display:block;margin:28px 0}.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:24px 0}.metric{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px}.metric b{display:block;font-size:clamp(20px,4vw,32px);font-variant-numeric:tabular-nums}.metric span{color:var(--muted);font-size:12px}.actions{display:flex;flex-wrap:wrap;gap:10px;margin:24px 0 38px}a.button{padding:11px 16px;background:var(--accent);color:#172014;text-decoration:none;font-weight:700;border-radius:5px}a.secondary{border:1px solid var(--line);background:transparent;color:var(--text)}section{border-top:1px solid var(--line);padding-top:22px;margin-top:28px}.compare{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:16px 0}.compare figure{margin:0}.compare img{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:8px}.compare figcaption{color:var(--muted);font-size:13px;margin-top:6px}@media(max-width:600px){.compare{grid-template-columns:1fr}}code{overflow-wrap:anywhere;color:var(--accent)}small{color:var(--muted)}@media(max-width:600px){main{padding-top:36px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}}.viewer{width:100%;height:min(68vh,680px);min-height:420px;border:1px solid var(--line);border-radius:10px;background:#111310;margin:24px 0 14px}@media(max-width:600px){.viewer{height:62vh;min-height:360px}}</style></head><body><main><div class="eyebrow">InstantGS / Real scene</div><h1>Mip-NeRF 360<br>Bicycle</h1><p>Checkpoint trained from the Bicycle scene's COLMAP point cloud and held-out cameras. Open the interactive WebGL2 scene below or download its PLY checkpoint.</p><iframe class="viewer" src="viewer/index.html" title="Interactive Bicycle Gaussian splat viewer" loading="eager" allow="webgl" referrerpolicy="no-referrer"></iframe><p><a class="button secondary" href="viewer/index.html">Open viewer by itself</a></p><img class="scene" src="bicycle-preview.png" width="640" height="426" alt="CPU reference render of the trained Bicycle Gaussian checkpoint"><section><h2>Same-camera comparison</h2><p>Held-out Bicycle view ${escapeHtml(data.comparison_view)} at ${data.comparison_width} × ${data.comparison_height} pixels. Both images use the same camera; this checkpoint is only a short, undertrained run.</p><div class="compare"><figure><img src="original.png" width="${data.comparison_width}" height="${data.comparison_height}" alt="Original held-out Bicycle image ${escapeHtml(data.comparison_view)}"><figcaption>Original</figcaption></figure><figure><img src="splat.png" width="${data.comparison_width}" height="${data.comparison_height}" alt="Gaussian splat render from the same held-out camera ${escapeHtml(data.comparison_view)}"><figcaption>InstantGS render · same camera</figcaption></figure></div></section><div class="metrics"><div class="metric"><b>${data.iteration_setting}</b><span>iteration setting · ${data.updates_completed} updates</span></div><div class="metric"><b>${(data.wall_ms/1000).toFixed(1)} s</b><span>wall time</span></div><div class="metric"><b>${data.PSNR.toFixed(3)}</b><span>held-out PSNR · dB</span></div><div class="metric"><b>${data.SSIM.toFixed(4)}</b><span>held-out SSIM</span></div></div><p>Model contains ${data.gaussian_count.toLocaleString('en-US')} Gaussians. Timing is one measured run on ${hardware} using ${backend}; lavapipe is software Vulkan, not a physical-GPU performance result. Only the iteration count shown was run, so this is a short-run demo checkpoint, not a converged quality result.</p><div class="actions"><a class="button" href="bicycle.ply" download>Download PLY checkpoint</a><a class="button secondary" href="results.json">Raw result JSON</a></div><section><h2>Method and provenance</h2><p>Dataset: Mip-NeRF 360 Bicycle, <code>images_8</code> training and deterministic held-out split, 54,275 initial COLMAP points. PSNR and SSIM are averaged over ${evalViews.length} held-out views. The trained PLY is ${ (readFileSync(`${source}/${data.model}`).length/1048576).toFixed(2)} MiB (SHA-256 <code>${sha256}</code>).</p><p>Trainer source ${data.source_commit} · workflow commit ${commit.slice(0,7)} · <a href="${url}/actions/runs/${run}">Actions run</a> · <a href="${url}/commit/${commit}">source revision</a>.</p><small>The comparison above is exported by native evaluation: original and render share the held-out camera pose and resolution.</small></section></main></body></html>`;
writeFileSync(`${output}/results.json`, JSON.stringify({...report, preview_width: 640, preview_height: 426}, null, 2) + '\n');
writeFileSync(`${output}/index.html`, html);
