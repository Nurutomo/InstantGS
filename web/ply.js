// Parser for binary little-endian Gaussian-splat PLY checkpoints.
// Pure ES module: runs in browsers and in Node (see test_parser.mjs).

export const SH_C0 = 0.28209479177387814;

export const PLY_REQUIRED_PROPERTIES = [
  'x', 'y', 'z',
  'f_dc_0', 'f_dc_1', 'f_dc_2',
  'opacity',
  'scale_0', 'scale_1', 'scale_2',
  'rot_0', 'rot_1', 'rot_2', 'rot_3',
];

// Byte size of each scalar type we can skip or read. "list" is rejected where it matters.
const TYPE_SIZES = {
  char: 1, int8: 1, uchar: 1, uint8: 1,
  short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4,
  float: 4, float32: 4,
  double: 8, float64: 8,
};

const isFloatType = (t) => t === 'float' || t === 'float32';
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

function parseHeader(bytes) {
  // PLY headers are ASCII; decode only as far as end_header (bounded at 1 MiB).
  const limit = Math.min(bytes.length, 1 << 20);
  let lineStart = 0;
  let lineNo = 0;
  let format = null;
  const elements = [];
  let current = null;
  let dataOffset = -1;
  const decoder = new TextDecoder('latin1');

  for (let i = 0; i <= limit; i++) {
    const atEnd = i === limit;
    if (!atEnd && bytes[i] !== 0x0a) continue;
    if (atEnd && lineStart === limit) break; // no newline before limit
    let end = i;
    if (end > lineStart && bytes[end - 1] === 0x0d) end--;
    const line = decoder.decode(bytes.subarray(lineStart, end));
    lineStart = i + 1;
    lineNo++;

    const text = line.trim();
    if (lineNo === 1) {
      if (text !== 'ply') throw new Error('Not a PLY file: first line must be "ply".');
      continue;
    }
    if (text === '' || text.startsWith('comment') || text.startsWith('obj_info')) continue;
    const tok = text.split(/\s+/);
    if (tok[0] === 'format') {
      format = tok[1];
      continue;
    }
    if (tok[0] === 'element') {
      if (tok.length !== 3) throw new Error(`Malformed PLY header at line ${lineNo}: "${line}".`);
      const count = Number(tok[2]);
      if (!Number.isSafeInteger(count) || count < 0) {
        throw new Error(`Malformed PLY header at line ${lineNo}: element count "${tok[2]}".`);
      }
      current = { name: tok[1], count, properties: [], stride: 0 };
      elements.push(current);
      continue;
    }
    if (tok[0] === 'property') {
      if (!current) throw new Error(`Malformed PLY header at line ${lineNo}: property before element.`);
      if (tok[1] === 'list') {
        throw new Error(
          `Unsupported PLY property list in element "${current.name}": this viewer expects scalar properties.`
        );
      }
      if (tok.length !== 3) throw new Error(`Malformed PLY header at line ${lineNo}: "${line}".`);
      const type = tok[1];
      if (!(Object.hasOwn(TYPE_SIZES, type))) {
        throw new Error(`Unsupported PLY property type "${type}" for "${tok[2]}".`);
      }
      if (current.properties.some((p) => p.name === tok[2])) {
        throw new Error(`Malformed PLY header: duplicate property "${tok[2]}" in element "${current.name}".`);
      }
      current.properties.push({ name: tok[2], type, offset: current.stride, size: TYPE_SIZES[type] });
      current.stride += TYPE_SIZES[type];
      continue;
    }
    if (tok[0] === 'end_header') {
      dataOffset = lineStart;
      break;
    }
    throw new Error(`Unsupported PLY header line ${lineNo}: "${line}".`);
  }

  if (format === null) throw new Error('Malformed PLY header: missing format line.');
  if (format !== 'binary_little_endian') {
    throw new Error(
      `Unsupported PLY format "${format}": only binary_little_endian 1.0 is supported.`
    );
  }
  if (dataOffset < 0) throw new Error('Malformed PLY header: missing end_header.');
  return { elements, dataOffset };
}

function quatNormalize(out, o, w, x, y, z) {
  const n = Math.hypot(w, x, y, z);
  if (!(n > 1e-12) || !Number.isFinite(n)) {
    out[o] = 1; out[o + 1] = 0; out[o + 2] = 0; out[o + 3] = 0;
    return;
  }
  out[o] = w / n; out[o + 1] = x / n; out[o + 2] = y / n; out[o + 3] = z / n;
}

/**
 * Parse Gaussian checkpoints or plain XYZ point clouds.
 * @param {ArrayBuffer|Uint8Array|DataView} input
 * @returns {{count:number, pointCloud:boolean, positions:Float32Array, colors:Float32Array,
 *            scales:Float32Array, opacities:Float32Array, rotations:Float32Array,
 *            bounds:{min:number[], max:number[], center:number[], radius:number}}}
 */
export function parsePly(input) {
  let bytes;
  if (input instanceof Uint8Array) bytes = input;
  else if (input instanceof ArrayBuffer) bytes = new Uint8Array(input);
  else if (ArrayBuffer.isView(input)) bytes = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  else throw new TypeError('parsePly expects an ArrayBuffer or Uint8Array.');

  const { elements, dataOffset } = parseHeader(bytes);

  // Locate the vertex element and account for any elements stored before it.
  let vertexIndex = -1;
  let vertex = null;
  let vertexStart = dataOffset;
  for (let i = 0; i < elements.length; i++) {
    const el = elements[i];
    const elBytes = el.count * el.stride;
    if (el.name === 'vertex' && vertexIndex < 0) {
      vertexIndex = i;
      vertex = el;
      break;
    }
    vertexStart += elBytes;
  }
  if (!vertex) throw new Error('Missing required PLY element: "vertex".');
  if (vertex.count === 0) throw new Error('PLY vertex element is empty (no vertices).');

  const byName = new Map(vertex.properties.map((p) => [p.name, p]));
  for (const el of elements) {
    if (el !== vertex && el.name === 'vertex') {
      throw new Error('PLY contains more than one "vertex" element.');
    }
  }

  // Never fill in missing attributes on a partial Gaussian checkpoint.
  const pointCloud = !vertex.properties.some(p => /^(f_dc_|f_rest_|opacity$|scale_|rot_)/.test(p.name));
  const required = pointCloud ? ['x', 'y', 'z'] : PLY_REQUIRED_PROPERTIES;
  if (pointCloud && vertex.properties.some(p => !['x', 'y', 'z', 'red', 'green', 'blue'].includes(p.name))) {
    throw new Error('Unsupported PLY point-cloud vertex property.');
  }
  if (pointCloud && vertex.properties.some(p => ['red', 'green', 'blue'].includes(p.name) && p.type !== 'uchar' && p.type !== 'uint8')) {
    throw new Error('PLY point-cloud RGB properties must be unsigned bytes.');
  }
  const missing = required.filter(name => !byName.has(name));
  if (missing.length) {
    throw new Error(
      `Missing required PLY vertex propert${missing.length === 1 ? 'y' : 'ies'}: ${missing.join(', ')}.`
    );
  }
  for (const name of required) {
    if (!isFloatType(byName.get(name).type)) {
      throw new Error(`PLY vertex property "${name}" must be float, got "${byName.get(name).type}".`);
    }
  }

  const vertexEnd = vertexStart + vertex.count * vertex.stride;
  if (vertexEnd > bytes.length) {
    throw new Error(
      `PLY vertex data is truncated: ${vertex.count} vertices need ${vertex.count * vertex.stride} bytes, ` +
      `only ${Math.max(0, bytes.length - vertexStart)} bytes available.`
    );
  }

  const count = vertex.count;
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const opacities = new Float32Array(count);
  const rotations = new Float32Array(count * 4);

  const view = new DataView(bytes.buffer, bytes.byteOffset + vertexStart, count * vertex.stride);
  const stride = vertex.stride;

  // Read every required property. All are float; guard against NaN/Inf where it would poison bounds/covariance.
  const off = {};
  for (const name of required) off[name] = byName.get(name).offset;
  const ox = off.x, oy = off.y, oz = off.z;
  const ofdc0 = off.f_dc_0, ofdc1 = off.f_dc_1, ofdc2 = off.f_dc_2;
  const oopacity = off.opacity;
  const oscale0 = off.scale_0, oscale1 = off.scale_1, oscale2 = off.scale_2;
  const orot0 = off.rot_0, orot1 = off.rot_1, orot2 = off.rot_2, orot3 = off.rot_3;
  const read = (rowBase, offset, name) => {
    const value = view.getFloat32(rowBase + offset, true);
    if (!Number.isFinite(value)) throw new Error(`PLY vertex property "${name}" contains a non-finite value.`);
    return value;
  };

  const rgb = ['red', 'green', 'blue'].map(name => byName.get(name));
  const hasRgb = rgb.every(p => p?.type === 'uchar' || p?.type === 'uint8');
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < count; i++) {
    const base = i * stride;
    const p3 = i * 3, p4 = i * 4;
    const x = read(base, ox, 'x'), y = read(base, oy, 'y'), z = read(base, oz, 'z');
    positions[p3] = x; positions[p3 + 1] = y; positions[p3 + 2] = z;
    if (x < min[0]) min[0] = x; if (x > max[0]) max[0] = x;
    if (y < min[1]) min[1] = y; if (y > max[1]) max[1] = y;
    if (z < min[2]) min[2] = z; if (z > max[2]) max[2] = z;
    if (pointCloud) {
      for (let c = 0; c < 3; c++) colors[p3 + c] = hasRgb ? view.getUint8(base + rgb[c].offset) / 255 : 0.8;
      opacities[i] = 1;
      rotations[p4] = 1;
      continue;
    }
    colors[p3] = clamp(0.5 + SH_C0 * read(base, ofdc0, 'f_dc_0'), 0, 1);
    colors[p3 + 1] = clamp(0.5 + SH_C0 * read(base, ofdc1, 'f_dc_1'), 0, 1);
    colors[p3 + 2] = clamp(0.5 + SH_C0 * read(base, ofdc2, 'f_dc_2'), 0, 1);
    opacities[i] = 1 / (1 + Math.exp(-clamp(read(base, oopacity, 'opacity'), -16, 16)));
    scales[p3] = Math.exp(clamp(read(base, oscale0, 'scale_0'), -16, 8));
    scales[p3 + 1] = Math.exp(clamp(read(base, oscale1, 'scale_1'), -16, 8));
    scales[p3 + 2] = Math.exp(clamp(read(base, oscale2, 'scale_2'), -16, 8));
    quatNormalize(rotations, p4,
      read(base, orot0, 'rot_0'), read(base, orot1, 'rot_1'),
      read(base, orot2, 'rot_2'), read(base, orot3, 'rot_3'));
  }

  for (let k = 0; k < 3; k++) {
    if (!Number.isFinite(min[k]) || !Number.isFinite(max[k])) {
      throw new Error('PLY vertex bounds exceed the supported finite range.');
    }
  }
  const center = [
    min[0] * 0.5 + max[0] * 0.5,
    min[1] * 0.5 + max[1] * 0.5,
    min[2] * 0.5 + max[2] * 0.5,
  ];
  const dx = max[0] * 0.5 - min[0] * 0.5;
  const dy = max[1] * 0.5 - min[1] * 0.5;
  const dz = max[2] * 0.5 - min[2] * 0.5;
  let radius = Math.hypot(dx, dy, dz);
  if (!center.every(Number.isFinite) || !Number.isFinite(radius)) {
    throw new Error('PLY vertex bounds exceed the supported finite range.');
  }
  if (!(radius > 1e-6)) radius = 1;

  if (pointCloud) scales.fill(radius / 300);
  return {
    count, pointCloud, positions, colors, scales, opacities, rotations,
    bounds: { min, max, center, radius },
  };
}
