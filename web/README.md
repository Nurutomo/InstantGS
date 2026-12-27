# Splatfield web viewer

Static WebGL2 viewer for binary little-endian Gaussian PLY checkpoints. Files are parsed locally in the browser; the local Node server serves only the viewer assets.

## Run

From the repository root, use Node.js 18 or newer:

```sh
node web/serve.mjs
```

Open <http://127.0.0.1:8137/>. No npm install or external service is needed. Pass a port as an optional argument, such as `node web/serve.mjs 9000`.

## Test parser

```sh
node web/test_parser.mjs
```

The viewer supports standard scalar properties for unquantized Gaussian checkpoints and ignores higher-order spherical harmonics. It requires WebGL2.
