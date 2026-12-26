// Distances in RGB levels per channel. Ignore alpha throughout.
export function difference(a, b) {
  if (a.width !== b.width || a.height !== b.height) throw Error('Inconsistent readback dimensions');
  let total = 0;
  for (let i = 0; i < a.rgba.length; i += 4) {
    for (let c = i; c < i + 3; c++) total += Math.abs(a.rgba[c] - b.rgba[c]);
  }
  return total / (a.width * a.height * 3);
}

function describe({ rgba, width, height }) {
  let sum = 0, squares = 0, guidePixels = 0;
  for (let i = 0; i < rgba.length; i += 4) {
    const r = rgba[i], g = rgba[i+1], b = rgba[i+2];
    const luma = (r + 2*g + b) / 4;
    sum += luma;
    squares += luma * luma;
    if (r > 250 && g < 5 && b > 250) guidePixels++;
  }
  const mean = sum / (width * height);
  return { mean, deviation: Math.sqrt(squares / (width * height) - mean ** 2), guidePixels };
}

// IWER's two cameras are parallel with identical intrinsics. Predict signed
// disparity independently from depth, then search both signs and vertical
// offsets. Reject ambiguous matches, flat patches and tracking-space guides.
export function parallax(left, right, projection, baseline) {
  const { width: w, height: h, depth, rgba: a } = left;
  const b = right.rgba;
  const focal = w * projection[0] / 2;
  const candidates = [];
  for (let y = 16; y < h - 16; y += 10) {
    for (let x = 64; x < w - 64; x += 10) {
      const z = projection[14] / (depth[y*w+x] + projection[10]);
      const predicted = focal * baseline / z;
      if (!(z > 0 && z < 30 && predicted >= 1.5 && predicted <= 48)) continue;
      let lo = 255, hi = 0, guide = false;
      for (let j = -6; j <= 6; j++) for (let i = -6; i <= 6; i++) {
        const k = 4 * ((y+j)*w + x+i);
        if (a[k] > 250 && a[k+1] < 5 && a[k+2] > 250) guide = true;
        lo = Math.min(lo, a[k+1]);
        hi = Math.max(hi, a[k+1]);
      }
      if (!guide && hi - lo > 32) candidates.push({ x, y, z, predicted, score: (hi-lo) / Math.sqrt(z) });
    }
  }
  candidates.sort((a,b) => b.score - a.score);
  const matches = [];
  for (const { x, y, z, predicted } of candidates.slice(0, 120)) {
    const search = [];
    for (let dy = -4; dy <= 4; dy++) for (let dx = -52; dx <= 52; dx++) {
      let error = 0;
      const shift = 4 * (dy*w + dx);
      for (let j = -6; j <= 6; j++) {
        const start = 4 * ((y+j)*w + x-6);
        for (let k = start; k < start + 52; k += 4) error += Math.abs(a[k+1] - b[k+shift+1]);
      }
      search.push({ dx, dy, mae: error / 169 });
    }
    search.sort((a,b) => a.mae - b.mae);
    const best = search[0];
    const rival = search.find(m => Math.abs(m.dx - best.dx) > 1 || Math.abs(m.dy - best.dy) > 1);
    if (best.mae > 14 || best.mae + 1 >= 0.8 * rival.mae) continue;
    const ok = best.dx < 0 && Math.abs(best.dy) <= 1 && Math.abs(best.dx + predicted) <= 1.25;
    matches.push({ x, y, trackingMetres: z, predictedRightMinusLeft: -predicted, ...best, ok });
  }
  const good = matches.filter(m => m.ok);
  return { focal, baseline, candidates: candidates.length, matched: matches.length,
    consistent: good.length, example: good[0] ?? matches[0] ?? null,
    pass: baseline > 0 && good.length >= 3 && good.length > matches.length / 2 };
}

export function stereo(left, right, projection, baseline, guides) {
  const eyes = [describe(left), describe(right)];
  const mae = difference(left, right);
  const disparity = parallax(left, right, projection, baseline);
  return { eyes, mae, disparity, pass: disparity.pass && mae > 0.1 &&
    eyes.every(e => e.deviation > 3 && (!guides || e.guidePixels > 30)) };
}

export function summary(values) {
  if (!values.length || values.some(v => !Number.isFinite(v) || v < 0)) throw Error('Missing or invalid timing data');
  const a = values.slice().sort((x,y) => x-y);
  const n = a.length;
  return { count: n, median: (a[Math.floor((n-1)/2)] + a[Math.floor(n/2)]) / 2,
    p95: a[Math.ceil(0.95*n)-1], max: a[n-1], mean: a.reduce((s,t) => s+t, 0) / n };
}
