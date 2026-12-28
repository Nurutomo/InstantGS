import assert from 'node:assert/strict';
import {mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';

const root = mkdtempSync(path.join(os.tmpdir(), 'instantgs-report-test-'));
try {
  const work = path.join(root, 'work');
  const output = path.join(root, 'pages');
  mkdirSync(work);
  writeFileSync(path.join(work, 'model.ply'), 'ply\n');
  writeFileSync(path.join(work, 'preview.png'), 'image');
  writeFileSync(path.join(work, 'bicycle.json'), JSON.stringify({scene: 'Mip-NeRF 360 Bicycle', iteration_setting: 2, updates_completed: 1,
    wall_ms: 123, PSNR: 12.5, SSIM: 0.75, gaussian_count: 42, model: 'model.ply', preview: 'preview.png',
    source_commit: 'b'.repeat(40), hardware: '<img src=x onerror=alert(1)>', backend: 'lavapipe'}));
  const env = {...process.env, GITHUB_SHA: 'a'.repeat(40), GITHUB_REPOSITORY: 'owner/repo', GITHUB_RUN_ID: '123'};
  const result = spawnSync(process.execPath, [new URL('./report.mjs', import.meta.url).pathname,
    work, output, 'owner/repo', 'a'.repeat(40), '123'], {env, encoding: 'utf8'});
  assert.equal(result.status, 0, result.stderr);
  const report = JSON.parse(readFileSync(path.join(output, 'results.json'), 'utf8'));
  assert.equal(report.scene, 'Mip-NeRF 360 Bicycle');
  assert.equal(report.PSNR, 12.5);
  assert.equal(report.wall_ms, 123);
  assert.equal(report.artifacts.model, 'bicycle.ply');
  assert.equal(readFileSync(path.join(output, 'bicycle.ply'), 'utf8'), 'ply\n');
  assert.equal(readFileSync(path.join(output, 'bicycle-preview.png'), 'utf8'), 'image');
  const html = readFileSync(path.join(output, 'index.html'), 'utf8');
  assert.match(html, /&lt;img src=x onerror=alert\(1\)&gt;/);
  assert.doesNotMatch(html, /<img src=x onerror=/);
  assert.match(html, /<iframe[^>]+src="viewer\/index\.html"/);
  assert.match(html, /viewer\/index\.html/);
  assert.match(html, /Open viewer by itself/);
  assert.equal(readFileSync(path.join(output, 'bicycle.ply'), 'utf8'), 'ply\n');
  assert.match(readFileSync(path.join(output, 'viewer', 'index.html'), 'utf8'), /fetch\('\.\.\/bicycle\.ply'\)/);
  assert.match(readFileSync(path.join(output, 'viewer', 'index.html'), 'utf8'), /instantgs-load-ply/);
  const viewerApp = readFileSync(path.join(output, 'viewer', 'app.js'), 'utf8');
  assert.match(viewerApp, /instantgs-load-ply/);
} finally {
  rmSync(root, {recursive: true, force: true});
}
console.log('bicycle report tests: all assertions passed');
