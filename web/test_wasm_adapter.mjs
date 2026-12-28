import assert from 'node:assert/strict';
import {existsSync, readFileSync} from 'node:fs';
import {parsePlyWasm, parsePlyWasmWithModule} from './ply-wasm.js';
import {parsePly} from './ply.js';

const bytes = new TextEncoder().encode('ply\nformat binary_little_endian 1.0\nelement vertex 1\n' +
  'property float x\nproperty float y\nproperty float z\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n' +
  'property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n' +
  'property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n' +
  '\x00'.repeat(56));
const js = parsePly(bytes);
let memory = new ArrayBuffer(1024);
const module = {
  get HEAPU8() { return new Uint8Array(memory); },
  get HEAPF32() { return new Float32Array(memory); },
  _malloc: (() => { let next = 8; return n => { const ptr = next; next += n; return ptr; }; })(),
  _free() {},
  _igs_parse_ply(inputPtr, inputSize, dataPtrOut, countOut, boundsOut) {
    assert.equal(inputSize, bytes.length);
    // Model heap growth invalidates views acquired before this call.
    const grown = new ArrayBuffer(2048); new Uint8Array(grown).set(new Uint8Array(memory)); memory = grown;
    const view = new DataView(memory);
    const values = [...js.positions, ...js.colors, ...js.scales, ...js.opacities, ...js.rotations];
    view.setUint32(countOut, 1, true);
    const dataPtr = 256;
    view.setUint32(dataPtrOut, dataPtr, true);
    for (let i=0;i<values.length;i++) view.setFloat32(dataPtr+i*4, values[i], true);
    for (let i=0;i<6;i++) view.setFloat64(boundsOut+i*8, 0, true);
    return 0;
  },
};
const result = parsePlyWasmWithModule(bytes, module);
assert.equal(result.count, js.count);
assert.equal(result.pointCloud, false);
for (const key of ['positions','colors','scales','opacities','rotations']) {
  assert.deepEqual(result[key], js[key]);
  assert.ok(result[key] instanceof Float32Array);
}
assert.deepEqual(result.bounds, js.bounds);
const unsupported = new TextEncoder().encode('ply\nformat binary_little_endian 1.0\nelement vertex 1\n' +
  'property float x\nproperty float y\nproperty float z\nend_header\n' + '\x00'.repeat(12));
const fallback = await parsePlyWasm(unsupported);
assert.equal(fallback.pointCloud, true);
if (existsSync(new URL('./wasm/instantgs.mjs', import.meta.url))) {
  const model = readFileSync(new URL('../benchmarks/assets/model.ply', import.meta.url));
  const expected = parsePly(model);
  const actual = await parsePlyWasm(model);
  assert.equal(actual.count, 54275);
  for (const key of ['positions','colors','scales','opacities','rotations'])
    assert.deepEqual(actual[key], expected[key], `compiled WASM parity: ${key}`);
  assert.deepEqual(actual.bounds, expected.bounds);
}
console.log('WASM adapter contract tests: all assertions passed');
