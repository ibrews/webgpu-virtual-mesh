import assert from 'node:assert/strict';
import { difference, stereo, summary } from './check.js';

// A textured fronto-parallel plane, four pixels of disparity, positive IPD.
const width = 240, height = 100;
const projection = { 0: 1, 10: -1, 14: -0.05 };
const left = { width, height, depth: new Float32Array(width * height).fill(0.975),
  rgba: new Uint8Array(width * height * 4) };
let seed = 87;
for (let i = 0; i < left.rgba.length; i++) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  left.rgba[i] = seed >>> 24;
}
function shifted(x, y = 0) {
  const rgba = left.rgba.slice();
  const n = 4 * (y * width + x);
  rgba.copyWithin(Math.max(n, 0), Math.max(-n, 0));
  return { width, height, rgba };
}
const check = right => stereo(left, right, projection, 1/15, false);
const good = check(shifted(-4));
assert.ok(good.pass);
assert.equal(good.disparity.example.dx, -4);
assert.equal(good.disparity.example.dy, 0);
assert.ok(!check(shifted(4)).pass);
assert.ok(!check(shifted(-4, 3)).pass);
assert.ok(!check(left).pass);
assert.ok(!check({ ...left, rgba: new Uint8Array(left.rgba.length) }).pass);
assert.equal(difference(left, left), 0);
assert.deepEqual(summary([8, 3, 1, 4]), { count: 4, median: 3.5, p95: 8, max: 8, mean: 4 });
assert.equal(summary(Array.from({length: 20}, (_,i) => 20-i)).p95, 19);
console.log('PASS: signed stereo, vertical mismatch, duplicate/blank, RGB difference and timing summaries');
