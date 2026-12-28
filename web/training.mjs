import { spawn } from 'node:child_process';
import { randomBytes, randomUUID } from 'node:crypto';
import {
  closeSync, constants, createReadStream, fstatSync, lstatSync, mkdirSync, openSync,
  readSync, readdirSync, realpathSync,
} from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { pipeline } from 'node:stream';
import { PLY_REQUIRED_PROPERTIES } from './ply.js';

const API = '/api/training';
const LIMIT = 16 * 1024;

function json(res, code, value) {
  res.writeHead(code, { 'content-type': 'application/json' }).end(JSON.stringify(value));
}

function directory(path) {
  try {
    return realpathSync(path) === path && lstatSync(path).isDirectory();
  } catch { return false; }
}

function ensureOutput(path) {
  try {
    lstatSync(path);
  } catch (err) {
    if (err.code !== 'ENOENT' || dirname(path) === path) throw err;
    ensureOutput(dirname(path));
    mkdirSync(path, { mode: 0o700 });
  }
  if (!directory(path)) throw Error('Invalid output root');
}

function discover(root) {
  return readdirSync(root, { withFileTypes: true }).flatMap(entry => {
    const id = entry.name;
    if (!entry.isDirectory() || !/^[\w][\w. -]*$/.test(id)) return [];
    const dataset = join(root, id);
    if (!directory(join(dataset, 'sparse', '0'))) return [];
    const images = readdirSync(dataset).filter(name => /^images(?:_\d+)?$/.test(name) &&
      directory(join(dataset, name))).sort();
    return images.length ? [{ id, images }] : [];
  });
}

// Recheck after discovery, including files the native loader may open directly.
function safeInputs(dataset, images) {
  return ['sparse', 'sparse/0', images].every(name => {
    const folder = join(dataset, name);
    return directory(folder) && readdirSync(folder, { withFileTypes: true })
      .every(entry => entry.isFile() || entry.isDirectory());
  });
}

// Check the native writer's two binary layouts without decoding a large model in Node.
function validPly(fd, size) {
  const buffer = Buffer.alloc(8192);
  const text = buffer.toString('latin1', 0, readSync(fd, buffer, 0, buffer.length, 0));
  const end = /end_header\r?\n/.exec(text);
  if (!end) return false;
  const offset = end.index + end[0].length;
  const header = text.slice(0, offset).replaceAll('\r\n', '\n');
  const count = /^ply\nformat binary_little_endian 1\.0\nelement vertex ([1-9]\d*)\n/.exec(header);
  if (!count) return false;
  const rest = Array.from({ length: 45 }, (_, i) => `property char f_rest_${i}\n`).join('');
  const fields = PLY_REQUIRED_PROPERTIES.map(name => `property float ${name}\n`);
  const exponents = /element f_rest_exponent (\d+)\n/.exec(header);
  if (exponents) {
    if (Number(exponents[1]) !== Math.ceil(Number(count[1]) / 32)) return false;
    fields.splice(6, 0, rest);
  }
  const expected = count[0] + fields.join('') + (exponents ? exponents[0] + rest : '') + 'end_header\n';
  return header === expected && size === offset +
    Number(count[1]) * (exponents ? 101 : 56) + (exponents ? Number(exponents[1]) * 45 : 0);
}

function checkpoint(root, job) {
  const path = join(root, job.id, 'point_cloud', `iteration_${job.iterations}`, 'point_cloud.ply');
  let fd;
  try {
    if (realpathSync(path) !== path || !lstatSync(path).isFile()) return null;
    fd = openSync(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
    const stat = fstatSync(fd);
    if (stat.isFile() && stat.nlink === 1 && realpathSync(path) === path && validPly(fd, stat.size))
      return { fd, size: stat.size };
  } catch { /* Missing, unreadable or replaced checkpoint. */ }
  if (fd !== undefined) closeSync(fd);
  return null;
}

function lines(stream, emit) {
  let partial = '';
  stream.setEncoding('utf8');
  stream.on('data', chunk => {
    const parts = (partial + chunk).split(/[\r\n]/);
    partial = parts.pop().slice(0, LIMIT);
    for (const line of parts) if (line) emit(line.slice(0, LIMIT));
  });
  stream.on('end', () => { if (partial) emit(partial); });
}

function parseProgress(line, iterations) {
  if (line.startsWith('[TRAIN_PROGRESS] ')) {
    try {
      const data = JSON.parse(line.slice('[TRAIN_PROGRESS] '.length));
      if (Number.isInteger(data?.iteration) && data.iteration > 0 && data.iteration <= iterations) return data;
    } catch { /* Keep malformed records as ordinary log lines. */ }
  }
  const match = /^\[ITER (\d+)\] loss ([\d.eE+-]+) Gaussians (\d+)/.exec(line);
  if (match) return { iteration: +match[1], totalUpdates: iterations - 1, loss: +match[2], gaussians: +match[3] };
}

function event(name, data) {
  return `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;
}

function run(binary, root, dataset, options) {
  const id = randomUUID();
  const output = join(root, id);
  if (!directory(root)) throw Error('Output root changed');
  mkdirSync(output, { mode: 0o700 });
  if (!directory(output)) throw Error('Invalid output directory');
  const state = { id, ...options, status: 'running', progress: null, exitCode: null, checkpointUrl: null, error: null };
  const logs = [], clients = new Set();
  function broadcast(message) {
    for (const res of clients) {
      if (res.writableLength > 1024 * 1024) res.destroy();
      else res.write(message);
    }
  }
  function log(line) {
    logs.push(line);
    if (logs.length > 200) logs.shift();
    broadcast(event('log', { line }));
    const progress = parseProgress(line, options.iterations);
    // Native summaries can replay older iterations after live telemetry.
    if (progress && (!state.progress || progress.iteration > state.progress.iteration ||
        (progress.iteration === state.progress.iteration && line.startsWith('[TRAIN_PROGRESS]')))) {
      state.progress = progress;
      broadcast(event('progress', progress));
    }
  }
  const child = spawn(binary, ['train', dataset, '--images', options.images, '--iterations',
    String(options.iterations), '--model-path', output], { shell: false, stdio: ['ignore', 'pipe', 'pipe'] });
  lines(child.stdout, log);
  lines(child.stderr, log);
  child.on('error', err => { state.error = `Cannot start trainer (${err.code})`; log(state.error); });
  child.once('close', (code, signal) => {
    state.exitCode = code;
    if (code !== 0) state.error ??= `Trainer exited (${signal || code})`;
    if (!state.error) {
      const file = checkpoint(root, state);
      if (!file) state.error = 'Missing or invalid final checkpoint';
      else {
        closeSync(file.fd);
        state.checkpointUrl = `${API}/${id}/checkpoint.ply`;
      }
    }
    state.status = state.error ? 'failed' : 'completed';
    broadcast(event('state', state));
    for (const res of clients) res.end();
  });
  function subscribe(res) {
    res.writeHead(200, { 'content-type': 'text/event-stream', 'x-accel-buffering': 'no' });
    for (const line of logs) res.write(event('log', { line }));
    if (state.progress) res.write(event('progress', state.progress));
    res.write(event('state', state));
    if (state.status !== 'running') return res.end();
    clients.add(res);
    const timer = setInterval(() => res.write(': heartbeat\n\n'), 15000);
    res.on('close', () => { clearInterval(timer); clients.delete(res); });
  }
  return { state, logs, subscribe };
}

export function createTraining(flags) {
  const enabled = Object.keys(flags).length > 0;
  const train = flags['train-root'], output = flags['output-root'];
  let binary, token, datasets, root, current;
  if (enabled) {
    if (!train || !output || !flags.binary) throw Error('Specify --train-root, --output-root and --binary together');
    binary = realpathSync(flags.binary);
    root = resolve(output);
    if (!lstatSync(binary).isFile() || !directory(resolve(train))) throw Error('Invalid binary or training root');
    ensureOutput(root);
    datasets = discover(resolve(train));
    token = randomBytes(32).toString('hex');
  }
  return async (req, res, path) => {
    res.setHeader('cache-control', 'no-store');
    res.setHeader('cross-origin-resource-policy', 'same-origin');
    const fail = (code, error) => json(res, code, { error });
    const { host, origin } = req.headers;
    const port = req.socket.localPort;
    const suffix = port === 80 ? '' : `:${port}`;
    if (![ `127.0.0.1${suffix}`, `localhost${suffix}` ].includes(host) ||
        ((origin !== undefined || req.method === 'POST') && origin !== `http://${host}`))
      return fail(403, 'Local same-origin requests only');
    if (req.method === 'GET' && path === API) {
      if (!enabled) return json(res, 200, { enabled });
      return json(res, 200, { enabled, token, datasets, job: current ? { ...current.state, logs: current.logs } : null });
    }
    if (!enabled) return fail(403, 'Training disabled');
    if (req.method === 'POST' && path === API) {
      if (req.headers['x-training-token'] !== token) return fail(403, 'Invalid training token');
      if (!/^application\/json(?:\s*;\s*charset=utf-8)?$/i.test(req.headers['content-type']))
        return fail(415, 'Expected application/json');
      let body, length = 0;
      const chunks = [];
      try {
        for await (const chunk of req) {
          length += chunk.length;
          if (length > LIMIT) return fail(413, 'Body exceeds 16 KiB');
          chunks.push(chunk);
        }
        body = JSON.parse(Buffer.concat(chunks).toString());
      } catch { return fail(400, 'Invalid JSON'); }
      const { dataset, images, iterations } = body ?? {};
      if (!datasets.some(d => d.id === dataset && d.images.includes(images)) || Object.keys(body).length !== 3 ||
          !Number.isInteger(iterations) || iterations < 2 || iterations > 8192) return fail(400, 'Invalid training options');
      if (current?.state.status === 'running') return fail(409, 'Training already running');
      const folder = resolve(train, dataset);
      try {
        if (!safeInputs(folder, images)) return fail(400, 'Invalid dataset');
        current = run(binary, root, folder, { dataset, images, iterations });
        return json(res, 202, { job: { ...current.state, logs: [] } });
      } catch { return fail(500, 'Cannot start training'); }
    }
    if (req.method !== 'GET') return fail(405, 'Method not allowed');
    if (current && path === `${API}/${current.state.id}/events`) return current.subscribe(res);
    if (current && path === current.state.checkpointUrl) {
      const file = checkpoint(root, current.state);
      if (file) {
        res.writeHead(200, { 'content-type': 'application/octet-stream', 'content-length': file.size });
        return pipeline(createReadStream(null, { fd: file.fd }), res, () => {});
      }
    }
    return fail(404, 'Not found');
  };
}
