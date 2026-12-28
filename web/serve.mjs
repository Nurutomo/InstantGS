// Dependency-free static server for viewer files plus one fixed Bicycle example alias.
// Usage: node web/serve.mjs [port] [--train-root DIR --output-root DIR --binary FILE]
import http from 'node:http';
import { parseArgs } from 'node:util';
import { createTraining } from './training.mjs';
import { readFile, realpath, stat } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('.', import.meta.url));
const { values, positionals } = parseArgs({ allowPositionals: true, options: {
  'train-root': { type: 'string' }, 'output-root': { type: 'string' }, binary: { type: 'string' },
} });
if (positionals.length > 1) throw Error('Expected at most one port');
const PORT = Number(positionals[0] || process.env.PORT || 8137);
for (const folder of [values['train-root'], values['output-root']]) {
  if (folder && (resolve(folder) + sep).startsWith(ROOT)) throw Error('Keep training data outside the static web directory');
}
const training = createTraining(values);
const HOST = '127.0.0.1';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.ply': 'application/octet-stream',
  '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.md': 'text/markdown; charset=utf-8',
};

async function resolveFile(urlPath) {
  let pathname;
  try {
    pathname = decodeURIComponent(new URL(urlPath, 'http://localhost').pathname);
  } catch {
    return null; // malformed percent-encoding
  }
  if (pathname.includes('\0')) return null;
  const example = /^\/example\/(bicycle\.ply|cameras\.json|original\.png|splat\.png)$/.exec(pathname);
  const target = example ? resolve(ROOT, '../benchmarks/assets', example[1] === 'bicycle.ply' ? 'model.ply' : example[1])
    : resolve(ROOT, '.' + pathname);
  // Keep the resolved path inside ROOT (handles ../, absolute paths, symlinked spellings).
  if (!example && target !== ROOT.slice(0, -1) && !target.startsWith(ROOT.endsWith(sep) ? ROOT : ROOT + sep)) return null;
  try {
    if (await realpath(target) !== target) return null;
    const info = await stat(target);
    if (info.isDirectory()) {
      const index = resolve(target, 'index.html');
      return await realpath(index) === index && (await stat(index)).isFile() ? index : null;
    }
    if (!info.isFile()) return null;
    return target;
  } catch {
    return null;
  }
}

const server = http.createServer(async (req, res) => {
  res.setHeader('x-content-type-options', 'nosniff');
  res.setHeader('x-frame-options', 'DENY');
  const path = req.url.split('?')[0];
  if (path === '/api/training' || path.startsWith('/api/training/')) return training(req, res, path);
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, { allow: 'GET, HEAD' }).end('Method not allowed');
    return;
  }
  const file = await resolveFile(req.url || '/');
  if (!file) {
    res.writeHead(404, { 'content-type': 'text/plain; charset=utf-8' }).end('Not found');
    return;
  }
  try {
    const body = await readFile(file);
    res.writeHead(200, {
      'content-type': MIME[extname(file).toLowerCase()] || 'application/octet-stream',
      'content-length': body.length,
      'cache-control': 'no-cache',
    });
    res.end(req.method === 'HEAD' ? undefined : body);
  } catch {
    res.writeHead(500, { 'content-type': 'text/plain; charset=utf-8' }).end('Read error');
  }
});

server.listen(PORT, HOST, () => {
  console.log(`Splatfield viewer: http://${HOST}:${server.address().port}/`);
});

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => server.close(() => process.exit(0)));
}
