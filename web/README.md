# Splatfield web viewer

WebGL2 viewer for binary little-endian Gaussian PLY checkpoints. The native C++ PLY decoder is compiled to WebAssembly for Gaussian checkpoints; JavaScript keeps compatibility with point-cloud PLY variants. The local Node server serves the Bicycle example through a narrow same-origin alias.

## Run

From the repository root, use Node.js 18 or newer:

```sh
node web/serve.mjs
```

Open <http://127.0.0.1:8137/> and choose **Try Bicycle example**. No PLY download or npm install is needed; the server serves the repository's checkpoint only at `/example/bicycle.ply`. Pass a port as an optional argument, such as `node web/serve.mjs 9000`. To regenerate the WebAssembly decoder, use `bash web/build-wasm.sh` with an Emscripten SDK installed.

## Test parser

```sh
node web/test_parser.mjs
```

The viewer requires WebGL2. The WebAssembly decoder accepts native Gaussian PLY schemas; unsupported schemas fall back to the JavaScript parser. Higher-order SH is not drawn by the current WebGL2 path. Tests: `node web/test_parser.mjs`, `node web/test_wasm_adapter.mjs`, and `node benchmarks/test_report.mjs`.
