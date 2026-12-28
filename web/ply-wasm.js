import {parsePly} from './ply.js';

let modulePromise;
async function getModule() {
  if (!modulePromise) {
    const factory = globalThis.InstantGSPlyWasm ??
      (await import('./wasm/instantgs.mjs')).default;
    modulePromise = factory({locateFile: name => new URL(`./wasm/${name}`, import.meta.url).href});
  }
  return modulePromise;
}

export async function parsePlyWasm(input) {
  const bytes = input instanceof Uint8Array ? input :
    ArrayBuffer.isView(input) ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength) :
      new Uint8Array(input);
  if (bytes.byteLength === 0 || bytes.byteLength > 256 * 1024 * 1024) throw new Error('PLY file size is outside supported limits.');
  let module;
  try { module = await getModule(); } catch { return parsePly(bytes); }
  try { return parsePlyWasmWithModule(bytes, module); }
  catch (error) {
    // The native loader intentionally supports fewer PLY variants than the browser parser.
    try { return parsePly(bytes); } catch { throw error; }
  }
}

export function parsePlyWasmWithModule(bytes, module) {
  let inputPtr = 0, resultPtr = 0, boundsPtr = 0, outputPtr = 0;
  try {
    inputPtr = module._malloc(bytes.byteLength); resultPtr = module._malloc(8); boundsPtr = module._malloc(48);
    if (!inputPtr || !resultPtr || !boundsPtr) throw new Error('WASM memory allocation failed.');
    module.HEAPU8.set(bytes, inputPtr);
    if (module._igs_parse_ply(inputPtr, bytes.byteLength, resultPtr, resultPtr + 4, boundsPtr) !== 0)
      throw new Error('WASM PLY decoder rejected input.');
    const view = new DataView(module.HEAPU8.buffer);
    outputPtr = view.getUint32(resultPtr, true);
    const count = view.getUint32(resultPtr + 4, true);
    if (!outputPtr || !count || count > 10000000) throw new Error('WASM PLY decoder returned invalid output.');
    const outputBytes = count * 14 * Float32Array.BYTES_PER_ELEMENT;
    if (outputPtr % 4 || outputBytes > module.HEAPU8.byteLength - outputPtr)
      throw new Error('WASM PLY decoder returned an invalid buffer.');
    const data = new Float32Array(module.HEAPU8.buffer, outputPtr, count * 14).slice();
    const min = Array.from({length: 3}, (_, i) => view.getFloat64(boundsPtr + i * 8, true));
    const max = Array.from({length: 3}, (_, i) => view.getFloat64(boundsPtr + (i + 3) * 8, true));
    const center = min.map((v, i) => v * 0.5 + max[i] * 0.5);
    let radius = Math.hypot(...min.map((v, i) => max[i] * 0.5 - v * 0.5));
    if (!(radius > 1e-6)) radius = 1;
    return {count, pointCloud:false, positions:data.subarray(0,3*count), colors:data.subarray(3*count,6*count),
      scales:data.subarray(6*count,9*count), opacities:data.subarray(9*count,10*count),
      rotations:data.subarray(10*count,14*count), bounds:{min,max,center,radius}};
  } finally {
    if (outputPtr) module._free(outputPtr);
    if (boundsPtr) module._free(boundsPtr);
    if (resultPtr) module._free(resultPtr);
    if (inputPtr) module._free(inputPtr);
  }
}
