import assert from 'node:assert/strict';
import {mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {parsePly} from '../web/ply.js';

const model = readFileSync(new URL('./assets/model.ply', import.meta.url));
const assets = JSON.parse(readFileSync(new URL('./assets/cameras.json', import.meta.url)));
assert.equal(assets.version, 1);
const heldOut = assets.cameras.filter(c => c.split === 'eval');
assert.equal(heldOut.length, 25);
const names = heldOut.map(c => c.name);
assert.deepEqual(names, [...names].sort());
assert.deepEqual(assets.cameras.filter(c => c.original || c.render).map(c => [c.name, c.original, c.render]),
  [['_DSC8679', 'original.png', 'splat.png']]);
const root = mkdtempSync(path.join(os.tmpdir(), 'instantgs-report-test-'));
try {
  const work = path.join(root, 'work');
  const output = path.join(root, 'pages');
  mkdirSync(work);
  for (const name of ['original.png', 'splat.png']) writeFileSync(path.join(work, name), readFileSync(new URL('./assets/' + name, import.meta.url)));
  const pose = {eye: [1, 2, 3], forward: [0, 0, -1], up: [0, 1, 0], fovX: 1, fovY: 0.7, width: 618, height: 411};
  const manifest = {version: 1, cameras: [
    {...pose, split: 'eval', name: '_DSC8679', original: 'gt/00000.png', render: 'renders/00000.png'},
    {...pose, split: 'eval', name: 'second', original: 'gt/00001.png', render: 'renders/00001.png'},
    {...pose, split: 'train', name: 'train'}
  ]};
  writeFileSync(path.join(work, 'cameras.json'), JSON.stringify(manifest));
  const wasm = path.join(root, 'wasm');
  mkdirSync(wasm);
  for (const name of ['instantgs.mjs', 'instantgs.wasm']) writeFileSync(path.join(wasm, name), name);
  writeFileSync(path.join(work, 'model.ply'), model);
  writeFileSync(path.join(work, 'preview.png'), 'image');
  writeFileSync(path.join(work, 'bicycle.json'), JSON.stringify({scene: 'Mip-NeRF 360 Bicycle', iteration_setting: 2,
    updates_completed: 1, wall_ms: 123, PSNR: 12.5, SSIM: 0.75, gaussian_count: 54275,
    model: 'model.ply', preview: 'preview.png', comparison_view: '_DSC8679', comparison_width: 618, comparison_height: 411, source_commit: 'b'.repeat(40),
    hardware: '<img src=x onerror=alert(1)>', backend: 'lavapipe'}));
  const env = {...process.env, GITHUB_SHA: 'a'.repeat(40), GITHUB_REPOSITORY: 'owner/repo', GITHUB_RUN_ID: '123'};
  const result = spawnSync(process.execPath, [new URL('./report.mjs', import.meta.url).pathname,
    work, output, 'owner/repo', 'a'.repeat(40), '123', wasm], {env, encoding: 'utf8'});
  assert.equal(result.status, 0, result.stderr);
  const report = JSON.parse(readFileSync(path.join(output, 'results.json'), 'utf8'));
  assert.equal(report.scene, 'Mip-NeRF 360 Bicycle');
  assert.equal(report.PSNR, 12.5);
  assert.equal(report.wall_ms, 123);
  assert.equal(report.artifacts.model, 'bicycle.ply');
  assert.equal(report.comparison_view, '_DSC8679');
  assert.equal(report.artifacts.cameras, 'cameras.json');
  const published = JSON.parse(readFileSync(path.join(output, report.artifacts.cameras)));
  assert.deepEqual(published.cameras, [
    {...manifest.cameras[0], original: 'original.png', render: 'splat.png'},
    {...pose, split: 'eval', name: 'second'}, manifest.cameras[2]
  ]);
  assert.throws(() => readFileSync(path.join(output, 'gt/00001.png')), /ENOENT/);
  const modelPath = path.join(output, 'bicycle.ply');
  assert.equal(parsePly(readFileSync(modelPath)).count, 54275);
  assert.equal(readFileSync(path.join(output, 'bicycle-preview.png'), 'utf8'), 'image');
  const html = readFileSync(path.join(output, 'index.html'), 'utf8');
  for (const name of ['original.png', 'splat.png']) {
    assert.ok(html.includes(`src="${name}"`));
    assert.deepEqual(readFileSync(path.join(output, name)), readFileSync(new URL('./assets/' + name, import.meta.url)));
  }
  assert.match(html, /Same-camera comparison/);
  assert.match(html, /_DSC8679 at 618 × 411 pixels/);
  assert.match(html, /&lt;img src=x onerror=alert\(1\)&gt;/);
  assert.doesNotMatch(html, /<img src=x onerror=/);
  assert.match(html, /<iframe[^>]+src="viewer\/index\.html"/);
  assert.match(html, /Open viewer by itself/);
  const viewer = readFileSync(path.join(output, 'viewer', 'index.html'), 'utf8');
  assert.ok(viewer.includes('data-example-url="../bicycle.ply" data-autoload-example="true"'));
  assert.ok(viewer.includes('data-cameras-url="../cameras.json"'));
  const local = path.join(root, 'local');
  for (const dir of ['gt', 'renders']) mkdirSync(path.join(work, dir));
  for (const camera of manifest.cameras.filter(c => c.split === 'eval')) {
    for (const file of [camera.original, camera.render]) writeFileSync(path.join(work, file), file);
  }
  const runLocal = () => spawnSync(process.execPath, [new URL('./report.mjs', import.meta.url).pathname,
    work, local, 'owner/repo', 'a'.repeat(40), '0', '--local'], {encoding: 'utf8'});
  const packaged = runLocal();
  assert.equal(packaged.status, 0, packaged.stderr);
  assert.deepEqual(JSON.parse(readFileSync(path.join(local, 'cameras.json'))), manifest);
  for (const file of ['gt/00000.png', 'gt/00001.png', 'renders/00000.png', 'renders/00001.png'])
    assert.equal(readFileSync(path.join(local, file), 'utf8'), file);
  manifest.cameras[1].original = '../work/preview.png';
  writeFileSync(path.join(work, 'cameras.json'), JSON.stringify(manifest));
  assert.notEqual(runLocal().status, 0);
  assert.match(readFileSync(path.join(output, 'viewer', 'app.js'), 'utf8'), /parsePlyWasm/);
  assert.equal(readFileSync(path.join(output, 'viewer', 'wasm', 'instantgs.mjs'), 'utf8'), 'instantgs.mjs');
  assert.equal(readFileSync(path.join(output, 'viewer', 'wasm', 'instantgs.wasm'), 'utf8'), 'instantgs.wasm');
  assert.match(readFileSync(path.join(output, 'viewer', 'ply-wasm.js'), 'utf8'), /instantgs\.mjs/);
  assert.match(readFileSync(path.join(output, 'viewer', 'app.js'), 'utf8'), /parsePlyWasm/);
  assert.match(readFileSync(path.join(output, 'viewer', 'index.html'), 'utf8'), /data-example-url="\.\.\/bicycle\.ply"/);
} finally {
  rmSync(root, {recursive: true, force: true});
}
console.log('bicycle report tests: all assertions passed');
