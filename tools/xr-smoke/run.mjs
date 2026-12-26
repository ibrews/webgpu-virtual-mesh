import { mkdir, mkdtemp, rm, stat, writeFile } from 'node:fs/promises';
import { once } from 'node:events';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { createStaticServer } from '../static-server.mjs';

const profiles = {
  default: { bookmark: 'sanctum' },
  standard: { bookmark: 'statue_closeup', options: { antialias: 'standard', eyeWidthLimit: 1536 } },
  strong: { bookmark: 'statue_closeup', options: { antialias: 'strong', eyeWidthLimit: 1536 } },
  navigation: { bookmark: 'sanctum', options: { antialias: 'standard', eyeWidthLimit: 1536 }, navigation: true },
};
const { values } = parseArgs({ options: {
  scene: { type: 'string', default: process.env.CANYON_SCENE },
  out: { type: 'string' }, configs: { type: 'string', default: Object.keys(profiles).join(',') },
  chrome: { type: 'string', default: process.env.CHROME_PATH },
  'in-process': { type: 'boolean' }, headed: { type: 'boolean' },
} });
const selected = values.configs.split(',');
if (!values.scene || !values.out || selected.some(k => !Object.hasOwn(profiles, k))) {
  throw Error('Usage: node tools/xr-smoke/run.mjs --scene <static-assets> --out <directory> [--configs default,standard,strong,navigation] [--chrome <exe>] [--headed] [--in-process]');
}
const root = fileURLToPath(new URL('.', import.meta.url));
const out = resolve(values.out);
const scene = resolve(values.scene);
await mkdir(out, { recursive: true });
const scratch = await mkdtemp(join(out, 'xr-tmp-'));
process.env.TEMP = process.env.TMP = process.env.TMPDIR = scratch;
const chrome = values.chrome || join(process.env.ProgramFiles || '', 'Google', 'Chrome', 'Application', 'chrome.exe');
const viewport = { width: 3200, height: 1600 };
const report = { started: new Date(), chrome, scene, viewport, selected, runs: [], messages: [],
  pacing: 'IWER uses display-paced requestAnimationFrame. CPU and GPU timings cover host clears and both eyes, excluding IWER presentation.' };
function log(list, level, source, message) {
  const entry = list.find(m => m.level === level && m.source === source && m.message === message);
  if (entry) entry.count++;
  else list.push({ level, source, message, count: 1 });
  if (level === 'error') process.exitCode = 1;
}
async function buildPage(dir) {
  const { build, createLogger } = await import('vite');
  const customLogger = createLogger('error');
  customLogger.warn = customLogger.warnOnce = msg => log(report.messages, 'warning', 'vite', msg);
  const config = { root, configFile: false, publicDir: false, customLogger,
    build: { outDir: dir, emptyOutDir: false, target: 'es2022', chunkSizeWarningLimit: 1500 } };
  if (values['in-process']) {
    // For environments which cannot spawn esbuild or Vite's Windows net.exe probe.
    const { default: ts } = await import('typescript');
    const compile = () => ({ name: 'in-process-ts', enforce: 'pre', transform(code, id) {
      if (id.endsWith('.ts')) return ts.transpileModule(code, { compilerOptions: {
        target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext,
      } }).outputText;
    } });
    config.esbuild = config.build.minify = false;
    config.resolve = { preserveSymlinks: true };
    config.plugins = [compile()];
    config.worker = { plugins: () => [compile()] };
  }
  await build(config);
}
const servers = [];
async function serve(dir) {
  const server = createStaticServer(dir);
  servers.push(server);
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return 'http://127.0.0.1:' + server.address().port;
}

async function run(context, name, origin, assets) {
  const config = profiles[name];
  const run = { name, config, messages: [], files: [], responses: {} };
  report.runs.push(run);
  const page = await context.newPage();
  const problem = (source, msg) => log(run.messages, 'error', source, msg);
  page.on('pageerror', e => problem('pageerror', e.stack || e.message));
  page.on('crash', () => problem('page', 'Page crashed'));
  page.on('console', m => {
    if (['warning', 'error'].includes(m.type())) log(run.messages, m.type(), 'console', m.text());
  });
  page.on('requestfailed', r => {
    const reason = r.failure()?.errorText || 'Request failed';
    // The streamer cancels page ranges that no view wants any more (pruneStaleBatches).
    // Only those count as cancellations. Any other failure is an error.
    if (reason === 'net::ERR_ABORTED' && /\/vgs\/[^/?]+\.vgs\?r=\d+-\d+$/.test(r.url())) {
      log(run.messages, 'info', r.url(), 'Range request cancelled by the streamer');
    } else problem(r.url(), reason);
  });
  page.on('response', r => {
    if (r.status() >= 400) problem(r.url(), r.status() + ' ' + r.statusText());
    run.responses[r.status()] = (run.responses[r.status()] || 0) + 1;
  });
  // Include dedicated decode workers. Preserve the Range header and avoid all WAN access.
  const base = 'https://webgpu-virtual-mesh.neuralcolumn.com/static-assets/';
  await context.route('**/*', async route => {
    const req = route.request();
    const url = req.url();
    if (url.startsWith(origin + '/')) return route.continue();
    if (!url.startsWith(base)) return route.abort('blockedbyclient');
    try {
      const range = req.headers().range;
      const res = await fetch(assets + '/' + url.slice(base.length), { headers: range ? { range } : {} });
      const headers = { 'access-control-allow-origin': '*', 'accept-ranges': 'bytes' };
      for (const k of ['content-type', 'content-range']) if (res.headers.has(k)) headers[k] = res.headers.get(k);
      await route.fulfill({ status: res.status, headers, body: Buffer.from(await res.arrayBuffer()) });
    } catch (e) {
      problem(url, String(e));
      await route.abort().catch(() => {});
    }
  });
  let timeout;
  try {
    await page.exposeFunction('savePNG', async (shot, data) => {
      if (!/^[a-z]+-(left|right)$/.test(shot)) throw Error('Invalid image name');
      const file = name + '-' + shot + '.png';
      await writeFile(join(out, file), Buffer.from(data, 'base64'));
      run.files.push(file);
    });
    await page.goto(origin, { waitUntil: 'load' });
    await page.bringToFront();
    const result = await Promise.race([
      page.evaluate(c => window.runSmoke(c), config),
      new Promise((_, reject) => { timeout = setTimeout(() => reject(Error('Configuration exceeded 120 seconds')), 120000); }),
    ]);
    const { messages, ...metrics } = result;
    Object.assign(run, metrics);
    run.messages.push(...messages);
    if (run.sessions.some(s => s.final?.droppedPages !== 0)) problem('runner', 'Geometry pages were dropped');
    if (!run.control || !run.sessions[0]?.sample || !run.sessions[1]?.stereo || run.files.length !== 7) {
      problem('runner', 'Incomplete configuration');
    }
  } catch (e) {
    problem('runner', e.stack || String(e));
    run.partial = await Promise.race([page.evaluate(() => window.smokeReport).catch(() => null),
      new Promise(r => setTimeout(() => r(null), 1000))]);
  } finally {
    clearTimeout(timeout);
    await page.close();
    await context.unrouteAll({ behavior: 'wait' });
  }
  run.pass = !run.messages.some(m => m.level === 'error');
  if (!run.pass) process.exitCode = 1;
  console.log(name, run.pass ? 'PASS' : 'FAIL', run.sessions?.[0]?.sample || run.messages);
  await writeFile(join(out, name + '.json'), JSON.stringify(run, null, 2));
}

let context;
try {
  const dir = join(scratch, 'page');
  report.stage = 'build';
  await buildPage(dir);
  report.stage = 'serve';
  const origin = await serve(dir);
  const assets = await serve(scene);
  const index = await (await fetch(origin)).text();
  if (!index.includes('type="module"')) throw Error('Harness HTML missing');
  for (const key of ['meta/world_sanctum_canyon.wmeta.gz', 'tex/world_sanctum_canyon.wtex', 'vgs/cs_cliff_01.vgs']) {
    const r = await fetch(assets + '/' + key, { headers: { range: 'bytes=0-3' } });
    if (r.status !== 206 || (await r.arrayBuffer()).byteLength !== 4) throw Error(key + ' HTTP ' + r.status);
  }
  report.rangeCheck = '206 x 3';
  report.stage = 'Chrome launch';
  await stat(chrome);
  const { chromium } = await import('playwright-core');
  context = await chromium.launchPersistentContext(join(scratch, 'profile'), {
    executablePath: chrome, headless: !values.headed, viewport, serviceWorkers: 'block',
    chromiumSandbox: true, ignoreDefaultArgs: ['--enable-unsafe-swiftshader'],
    args: ['--disable-background-networking', '--no-first-run', '--disable-sync'],
  });
  report.version = context.browser()?.version();
  report.stage = 'configs';
  for (const name of selected) await run(context, name, origin, assets);
  report.stage = 'finished';
} catch (e) {
  log(report.messages, 'error', report.stage, e.stack || String(e));
  console.error(e);
} finally {
  const cleanupError = e => log(report.messages, 'error', 'cleanup', String(e));
  await context?.close().catch(cleanupError);
  for (const server of servers) {
    if (server.listening) await new Promise(done => { server.close(done); server.closeAllConnections(); });
  }
  await rm(scratch, { recursive: true, force: true, maxRetries: 3 }).catch(cleanupError);
  report.pass = report.stage === 'finished' && !process.exitCode;
  report.finished = new Date();
  await writeFile(join(out, 'results.json'), JSON.stringify(report, null, 2));
}
