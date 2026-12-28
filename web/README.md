# Splatfield web viewer

WebGL2 viewer for binary little-endian Gaussian PLY checkpoints. The native C++ PLY decoder is compiled to WebAssembly for Gaussian checkpoints; JavaScript keeps compatibility with point-cloud PLY variants. The local Node server serves the Bicycle example through a narrow same-origin alias.

## Run

From the repository root, use Node.js 18 or newer:

```sh
node web/serve.mjs
```

Open <http://127.0.0.1:8137/> and choose **Try Bicycle example**. No PLY download or npm install is needed; the server serves the repository's checkpoint only at `/example/bicycle.ply`. Pass a port as an optional argument, such as `node web/serve.mjs 9000`. To regenerate the WebAssembly decoder, use `bash web/build-wasm.sh` with an Emscripten SDK installed.

Click the scene, then use **WASD** to move, **Q/E** for down/up, **Shift** for speed and drag or use the arrows to look. Orbit mode retains pan and zoom. Select **eval · _DSC8679** in Bicycle for the comparison slider. The example includes one image pair; the locally generated Bicycle benchmark report includes all 25 evaluation pairs. A standalone PLY has no camera manifest.

## Local training

After building the Vulkan trainer, run from the repository root:

```sh
node web/serve.mjs 9000 --train-root /path/to/datasets --output-root build/jobs --binary build/instantgs
```

Open <http://127.0.0.1:9000/> → **Local training** → **Start training**. Each trusted dataset must be an immediate child of the training root with `sparse/0` and `images` or `images_N`. Keep both roots outside `web/`. Only one job runs at a time. The loopback service streams logs, loss, Gaussian count and estimated update time remaining for jobs it launches. Reload to reconnect. GitHub Pages and the default viewer do not launch training.

The trainer saves PLY and optimizer state every 10 CPU or 100 GPU updates, plus the final checkpoint. The existing `N` iteration setting runs `N−1` updates on a fresh run. Check disk space before long runs: periodic checkpoints are retained under `build/jobs/<job-id>/point_cloud/`. Choose **Open trained PLY** after completion.

## Test parser

```sh
node web/test_parser.mjs
```

The viewer requires WebGL2. The WebAssembly decoder accepts native Gaussian PLY schemas; unsupported schemas fall back to the JavaScript parser. Higher-order SH is not drawn by the current WebGL2 path. Tests: `node web/test_parser.mjs`, `node web/test_wasm_adapter.mjs`, and `node benchmarks/test_report.mjs`.
