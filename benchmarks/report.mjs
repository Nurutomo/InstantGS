import {readFileSync, mkdirSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';

const [work, binary, output, mesa] = process.argv.slice(2);
const {GITHUB_SHA: commit, GITHUB_REPOSITORY: repo, GITHUB_RUN_ID: run} = process.env;
assert.match(commit, /^[0-9a-f]{40}$/);
assert.match(repo, /^[\w.-]+\/[\w.-]+$/);
assert.match(run, /^\d+$/);
assert.match(mesa, /^[\w.+:~-]+$/);
const times = readFileSync(`${work}/times`, 'utf8').trim().split('\n');
assert.equal(times.length, 12);
const results = [10,50,100].map(iterations => {
  const samples = [];
  for (let i = 0; i <= 3; ++i) {
    const [n, index, ms] = times.shift().split(' ').map(Number);
    assert(n === iterations && index === i && Number.isSafeInteger(ms) && ms > 0);
    const {PSNR, SSIM} = JSON.parse(readFileSync(`${work}/${n}-${i}/results.json`))[`ours_${n}`];
    assert(Number.isFinite(PSNR) && Number.isFinite(SSIM));
    if (i) samples.push({ms, PSNR, SSIM});
  }
  const median = key => samples.map(s => s[key]).sort((a,b) => a-b)[1];
  return {iterations, samples, ms:median('ms'), PSNR:median('PSNR'), SSIM:median('SSIM')};
});
const sha256 = createHash('sha256').update(readFileSync(binary)).digest('hex');
const url = `https://github.com/${repo}`;
const html = `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>InstantGS benchmark</title>
<style>body{margin:8vh auto;padding:0 16px;max-width:760px;font:16px/1.6 system-ui;background:#101d24;color:#e4efed}a,small{color:#8fe3c2}h1{font-size:clamp(30px,6vw,52px);line-height:1.1;letter-spacing:-.04em;margin:.45em 0}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:32px 0}td,th{text-align:right;padding:12px 2px;border-bottom:1px solid #39505c}th{color:#8fe3c2;font-size:14px}td:first-child,th:first-child{text-align:left}p{color:#bfd0d8}code{overflow-wrap:anywhere}</style>
<main><small>INSTANTGS &nbsp; / &nbsp; UBUNTU 24.04 · x86-64</small><h1>Training microbenchmark</h1>
<p>Vulkan on CPU using Mesa lavapipe ${mesa}, two worker threads. Synthetic COLMAP scene: four starting Gaussians, two training views and one held-out view, all 32 × 32 pixels.</p>
<table><thead><tr><th>Iterations</th><th>Time (ms)</th><th>PSNR (dB)</th><th>SSIM</th></tr></thead><tbody>${results.map(r=>`<tr><td>${r.iterations}</td><td>${r.ms}</td><td>${r.PSNR.toFixed(3)}</td><td>${r.SSIM.toFixed(4)}</td></tr>`).join('')}</tbody></table>
<h2>How to read these numbers</h2><p>Each row shows medians of three fresh processes after one warm-up. Wall time includes startup, scene loading, training, checkpoint writes and evaluation. The iteration setting includes the final checkpoint; updates run from 1 through N−1. This small test does not measure physical GPU performance or real-scene quality.</p>
<p><a href="${url}/actions/runs/${run}">Source build</a> · <a href="${url}/commit/${commit}">${commit.slice(0,7)}</a> · <a href="results.json">Raw measurements</a></p></main></html>`;
mkdirSync(output,{recursive:true});
writeFileSync(`${output}/results.json`, JSON.stringify({repo,commit,run,sha256,mesa,results},null,2)+'\n');
writeFileSync(`${output}/index.html`,html);
