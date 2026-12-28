import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { get } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

async function start(t, ...args) {
  const server = spawn(process.execPath, [fileURLToPath(new URL('./serve.mjs', import.meta.url)), '0', ...args],
    { stdio: ['ignore', 'pipe', 'inherit'] });
  t.after(() => server.kill('SIGKILL'));
  for await (const chunk of server.stdout) {
    const url = chunk.toString().match(/http:\/\/127\.0\.0\.1:[1-9]\d*/);
    if (url) return url[0];
    throw Error(`Unexpected startup: ${chunk}`);
  }
  throw Error('Server exited before listening');
}

const api = '/api/training';
test('default viewer has no training capability', async t => {
  const base = await start(t);
  const html = await (await fetch(base + '/?example')).text();
  assert.match(html, /data-cameras-url="\.\/example\/cameras.json"/);
  const manifest = await (await fetch(base + '/example/cameras.json')).json();
  const pair = manifest.cameras.find(c => c.original && c.render);
  for (const image of [pair.original, pair.render]) {
    assert.equal((await fetch(`${base}/example/${image}`)).headers.get('content-type'), 'image/png');
  }
  assert.equal((await fetch(base + '/example/bicycle.json')).status, 404);
  assert.equal((await fetch(base + '/example/bicycle.ply', { method: 'HEAD' })).status, 200);
  assert.deepEqual(await (await fetch(base + api)).json(), { enabled: false });
  assert.equal((await fetch(base + api, { method: 'POST' })).status, 403);
});

const progress = { iteration: 1, totalUpdates: 11, loss: 0.123, gaussians: 42, elapsedMs: 123,
  etaMs: null, deviceType: 'cpu', checkpointEvery: 10 };
const header = 'ply\nformat binary_little_endian 1.0\nelement vertex 1\n' +
  'x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split(' ')
    .map(name => `property float ${name}\n`).join('') + 'end_header\n';
const fake = `#!/usr/bin/env node
const fs = require('node:fs');
const args = process.argv.slice(2), out = args[7], n = args[5];
fs.writeFileSync(out + '/argv', JSON.stringify(args));
for (let i=0; i<205; i++) console.log('message ' + i);
console.log('[TRAIN_PROGRESS] broken');
console.log('[TRAIN_PROGRESS] ${JSON.stringify(progress)}');
console.error('diagnostic');
const dir = out + '/point_cloud/iteration_' + n;
fs.mkdirSync(dir, {recursive:true});
if (n !== '3') fs.writeFileSync(dir + '/point_cloud.ply', ${JSON.stringify(header)} + '\\0'.repeat(n === '4' ? 1 : 56));
if (n === '6') {
  fs.copyFileSync(${JSON.stringify(fileURLToPath(new URL('../benchmarks/assets/model.ply', import.meta.url)))}, dir + '/point_cloud.ply');
  console.log('[ITER 2] loss 0.42 Gaussians 50');
}
if (n === '2') process.exitCode = 7;
if (n === '12') {
  const timer = setInterval(() => { if (fs.existsSync(out + '/release')) clearInterval(timer); }, 10);
  setTimeout(() => process.exit(9), 5000).unref();
}
`;

test('only same-origin allowlisted jobs run; disconnect, replay, close and checkpoint checks',
  { skip: process.platform === 'win32', timeout: 15000 }, async t => {
  const root = await mkdtemp(join(tmpdir(), 'training test '));
  t.after(() => rm(root, { recursive: true, force: true }));
  const train = join(root, 'data'), scene = join(train, 'scene'), out = join(root, 'out'), bin = join(root, 'fake');
  for (const folder of ['sparse/0', 'images', 'images_4']) await mkdir(join(scene, folder), { recursive: true });
  await symlink(scene, join(train, 'alias'));
  await symlink(root, join(scene, 'images_2'));
  await writeFile(bin, fake, { mode: 0o700 });
  const base = await start(t, '--train-root', train, '--output-root', out, '--binary', bin);
  const snapshot = async () => (await fetch(base + api)).json();
  const info = await snapshot();
  assert.equal(info.enabled, true);
  assert.ok(info.token.length >= 32);
  assert.deepEqual(info.datasets, [{ id: 'scene', images: ['images', 'images_4'] }]);
  const headers = { origin: base, 'x-training-token': info.token, 'content-type': 'application/json' };
  const valid = { dataset: 'scene', images: 'images_4', iterations: 12 };
  const post = (body = valid, overrides = {}) => fetch(base + api, { method: 'POST', headers: { ...headers, ...overrides },
    body: typeof body === 'string' ? body : JSON.stringify(body) });
  const [wrongHost] = await once(get(base + api, { headers: { host: 'example.org' } }), 'response');
  assert.equal(wrongHost.statusCode, 403);
  wrongHost.resume();
  for (const h of [{ origin: '' }, { origin: 'http://localhost:90' }, { 'x-training-token': 'wrong' }])
    assert.equal((await post(valid, h)).status, 403);
  assert.equal((await post(valid, { 'content-type': 'text/plain' })).status, 415);
  assert.equal((await post(' '.repeat(16385))).status, 413);
  for (const invalid of ['{', null, { dataset: '../scene' }, { dataset: 'alias' }, { images: 'images_2' },
    { images: '../images' }, { binary: bin }, ...[1, 8193, 2.5, '2'].map(iterations => ({ iterations }))]) {
    assert.equal((await post(invalid && typeof invalid === 'object' ? { ...valid, ...invalid } : invalid)).status, 400);
  }
  await symlink(bin, join(scene, 'images_4', 'escape'));
  assert.equal((await post()).status, 400);
  await rm(join(scene, 'images_4', 'escape'));
  const responses = await Promise.all([post(), post()]);
  assert.deepEqual(responses.map(r => r.status).sort(), [202, 409]);
  const { job } = await responses.find(r => r.status === 202).json();
  const url = base + api + '/' + job.id;
  const subscription = await fetch(url + '/events');
  assert.match(subscription.headers.get('content-type'), /text\/event-stream/);
  await subscription.body.cancel();
  assert.equal((await fetch(url + '/checkpoint.ply')).status, 404);
  const events = await fetch(url + '/events');
  await writeFile(join(out, job.id, 'release'), '');
  const stream = await events.text();
  assert.match(stream, /event: log\ndata: .*diagnostic/);
  assert.match(stream, /event: progress\ndata: .*"etaMs":null/);
  assert.match(stream, /event: state\ndata: .*"status":"completed"/);
  const done = (await snapshot()).job;
  assert.deepEqual(done.progress, progress);
  assert.equal(done.logs.length, 200);
  assert.ok(done.logs.includes('[TRAIN_PROGRESS] broken'));
  assert.deepEqual(JSON.parse(await readFile(join(out, job.id, 'argv'))),
    ['train', scene, '--images', valid.images, '--iterations', '12', '--model-path', join(out, job.id)]);
  assert.equal((await (await fetch(base + done.checkpointUrl)).arrayBuffer()).byteLength, header.length + 56);
  const file = join(out, job.id, 'point_cloud/iteration_12/point_cloud.ply');
  await rm(file);
  await symlink(bin, file);
  assert.equal((await fetch(base + done.checkpointUrl)).status, 404);
  const native = await (await post({ ...valid, iterations: 6 })).json();
  const nativeEvents = await (await fetch(`${base}${api}/${native.job.id}/events`)).text();
  assert.match(nativeEvents, /"status":"completed"/);
  assert.equal((await snapshot()).job.progress.loss, 0.42);
  for (const iterations of [2, 3, 4, 5]) {
    if (iterations === 5) await rm(bin);
    const response = await post({ ...valid, iterations });
    const { job: next } = await response.json();
    const replay = await (await fetch(`${base}${api}/${next.id}/events`)).text();
    assert.match(replay, /"status":"failed"/);
    const failed = (await snapshot()).job;
    if (iterations === 2) assert.equal(failed.exitCode, 7);
    assert.ok(failed.error);
    assert.equal(failed.checkpointUrl, null);
    assert.equal((await fetch(`${base}${api}/${next.id}/checkpoint.ply`)).status, 404);
  }
});
