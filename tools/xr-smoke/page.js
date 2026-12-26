import { XRDevice, metaQuest3, XRReferenceSpaceType } from 'iwer';
import { createCanyonRenderer, canyonSpawn, explorerNear } from '../../src/xr/canyon.ts';
import { capture, observe, timer, validationControl } from './gpu.js';
import { difference, stereo, summary } from './check.js';

function pose(headset, x = 0, yaw = 0) {
  headset.position.set(x, 1.6, 0);
  headset.quaternion.set(0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2));
}

async function sessionRun(headset, device, monitor, config, result, reentry, failed) {
  pose(headset);
  const session = await navigator.xr.requestSession('immersive-vr', { requiredFeatures: ['webgpu', 'local-floor'] });
  let renderer, clock;
  try {
    result.features = [...session.enabledFeatures];
    const space = await session.requestReferenceSpace(XRReferenceSpaceType.LocalFloor);
    const binding = new XRGPUBinding(session, device);
    const colorFormat = /** @type {GPUTextureFormat} */ (binding.getPreferredColorFormat());
    const depthStencilFormat = 'depth24plus';
    const near = config.options ? explorerNear : 0.05;
    const far = config.options ? 360 : 950; // the desktop demo's distance. The far cliffs start past 200 m.
    let layer;
    monitor.push();
    try {
      layer = binding.createProjectionLayer({ colorFormat, depthStencilFormat, scaleFactor: 1,
        textureUsage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING });
      session.updateRenderState({ layers: [layer], depthNear: near, depthFar: far });
      result.layer = { colorFormat, depthStencilFormat, width: layer.textureWidth, height: layer.textureHeight, near, far };
      renderer = await createCanyonRenderer(device, colorFormat, depthStencilFormat, config.bookmark, config.options);
      if (config.navigation) {
        const { eye, yaw } = canyonSpawn(config.bookmark);
        const scale = 1.5;
        const rig = { pos: [eye[0], eye[1] - scale * headset.position.y, eye[2]], yaw, scale };
        const lines = [-1, 1].map(sign => ({
          a: [sign * 0.22, 1.22, -1], b: [sign * 0.22, 1.45, -1], color: [1, 0, 1],
        }));
        renderer.setNavigation(rig, lines);
        result.navigation = { rig, lines };
      }
      if (!reentry) clock = timer(device);
      result.initial = renderer.getSceneStats();
    } finally { monitor.pop('initialization'); }
    await monitor.drain();
    if (failed()) throw Error('GPU initialization failed');
    monitor.push();
    try {
      result.frames = 0;
      let last;
      const cpu = [], intervals = [];
      // Never let an XRFrame, XRView or getViewSubImage call escape its callback.
      function frames(until, sampling = false, shot = '') {
        return new Promise((resolve, reject) => {
          let first;
          function draw(t, frame) {
            monitor.push();
            try {
              if (failed()) throw Error('GPU diagnostic failed');
              const viewer = frame.getViewerPose(space);
              if (!viewer || viewer.views.length !== 2) throw Error('Expected two XR views');
              const views = ['left', 'right'].map(eye => viewer.views.find(v => v.eye === eye));
              const subs = views.map(v => binding.getViewSubImage(layer, v));
              if (subs[0].imageIndex === subs[1].imageIndex) throw Error('Identical XR eye slices');
              first ??= t;
              const dt = last === undefined ? 0 : t - last;
              last = t;
              const start = performance.now();
              const clear = device.createCommandEncoder();
              const targets = subs.map((s, i) => {
                const desc = s.getViewDescriptor();
                const color = s.colorTexture.createView(desc);
                const depth = s.depthStencilTexture.createView(desc);
                clear.beginRenderPass({
                  timestampWrites: sampling && !i ? clock.start : undefined,
                  colorAttachments: [{ view: color, loadOp: 'clear', storeOp: 'store', clearValue: [0,0,0,1] }],
                  depthStencilAttachment: { view: depth, depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store' },
                }).end();
                return { color, depth };
              });
              device.queue.submit([clear.finish()]);
              for (let i = 0; i < 2; i++) {
                renderer.drawEye(i, viewer.transform, views[i], targets[i].color, targets[i].depth,
                  subs[i].viewport, dt / 1000, t / 1000);
              }
              if (sampling) {
                cpu.push(performance.now() - start);
                intervals.push(dt);
                clock.stop();
              }
              result.frames++;
              if (!result.eyes) result.eyes = subs.map((s, i) => {
                const { x, y, width, height } = s.viewport;
                const p = views[i].projectionMatrix;
                return { eye: views[i].eye, slice: s.imageIndex, requested: { x, y, width, height },
                  internal: renderer.internalViewports[i], projection: Array.from(p),
                  ndcAtNear: -p[10] + p[14] / near, pose: Array.from(views[i].transform.matrix) };
              });
              if (until(t - first)) {
                if (!shot) return resolve();
                (result.poses ??= {})[shot] = Array.from(viewer.transform.matrix);
                const both = shot === 'base' || shot === 'reentry';
                return resolve(Promise.all(subs.slice(0, both ? 2 : 1).map((s,i) =>
                  capture(device, s, shot + '-' + views[i].eye, both && i === 0))));
              }
              session.requestAnimationFrame(draw);
            } catch (e) { reject(e); }
            finally { monitor.pop('XR frame'); }
          }
          session.requestAnimationFrame(draw);
        });
      }
      let changed = 0, previous;
      await frames(ms => {
        const stats = renderer.getSceneStats();
        const key = [stats.residentPages, stats.pagesStreamed, stats.droppedPages].join('/');
        if (key !== previous) { changed = ms; previous = key; }
        const settled = stats.pagesStreamed > 0 && ms - changed >= 2500;
        result.warmup = { ms, stableMs: ms - changed, stats, settled };
        if (!settled && ms > 25000) throw Error('Streaming failed to settle within 25 s');
        return settled && ms >= (reentry ? 3000 : 8000);
      });
      if (!reentry) {
        await frames(ms => ms >= 30000, true);
        const gpu = await clock.results();
        const frameMs = summary(intervals);
        result.sample = { frameMs, averageFps: 1000 / frameMs.mean, cpuMs: summary(cpu),
          gpuMethod: clock.method, gpuMs: summary(gpu), stats: renderer.getSceneStats() };
        if (gpu.length !== cpu.length || !result.sample.gpuMs.mean) throw Error('Missing GPU timing');
      }
      const [left, right] = await frames(ms => ms >= 250, false, reentry ? 'reentry' : 'base');
      const [l, r] = result.eyes;
      result.stereo = stereo(left, right, l.projection, r.pose[12] - l.pose[12], config.navigation);
      if (!reentry) {
        const motion = result.motion = { turn: 0, translate: 0, return: 0, pass: false };
        for (const [name, x, yaw] of /** @type {const} */ ([['turn', 0, 0.28], ['translate', 0.35, 0], ['return', 0, 0]])) {
          pose(headset, x, yaw);
          const [image] = await frames(ms => ms >= (name === 'return' ? 3500 : 1500), false, name);
          motion[name] = difference(left, image);
        }
        const { base, turn, translate, return: back } = result.poses;
        motion.pass = Math.abs(turn[8] - base[8]) > 0.2 && translate[12] - base[12] > 0.3 &&
          back.every((v,i) => Math.abs(v - base[i]) < 1e-5) &&
          motion.turn > 4 && motion.translate > 1 && motion.return < Math.min(3, motion.turn / 4, motion.translate / 2);
      }
      result.final = renderer.getSceneStats();
    } finally { monitor.pop('session'); }
  } finally {
    await session.end();
    await device.queue.onSubmittedWorkDone();
    clock?.destroy();
    renderer?.destroy();
    await monitor.drain();
    result.cleanup = { active: !!headset.activeSession,
      canvases: document.querySelectorAll('canvas[data-iwer-webgpu-layer]').length,
      outstanding: monitor.outstanding() };
  }
}

window.runSmoke = async config => {
  const report = window.smokeReport = { profile: metaQuest3.name, sessions: [], messages: [],
    adapter: undefined, control: undefined };
  let device;
  const headset = new XRDevice(metaQuest3, { stereoEnabled: true });
  const failed = () => report.messages.some(m => m.level === 'error');
  const issue = (level, source, message) => {
    const entry = report.messages.find(m => m.level === level && m.source === source && m.message === message);
    if (entry) entry.count++;
    else report.messages.push({ level, source, message, count: 1 });
  };
  try {
    headset.installRuntime({ forceInstall: true });
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw Error('No WebGPU adapter available');
    const { vendor, architecture, description, device: id, isFallbackAdapter } = adapter.info;
    report.adapter = { vendor, architecture, description, id, isFallbackAdapter };
    if (isFallbackAdapter || ('isFallbackAdapter' in adapter && adapter.isFallbackAdapter) ||
        /swiftshader|software|llvmpipe|warp|basic render|lavapipe/i.test(
      [vendor, architecture, description, id].join(' '))) throw Error('Software adapter rejected');
    if (!vendor && !architecture && !description) throw Error('Cannot identify GPU');
    /** @type {Record<string, number>} */
    const requiredLimits = {};
    for (const key of ['maxStorageBufferBindingSize', 'maxBufferSize']) {
      requiredLimits[key] = Math.min(adapter.limits[key], 512 * 1024 * 1024);
    }
    device = await adapter.requestDevice({ requiredLimits,
      requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [] });
    const monitor = observe(device, report, issue);
    report.control = await validationControl(device);
    for (const reentry of [false, true]) {
      const session = { reentry };
      report.sessions.push(session);
      await sessionRun(headset, device, monitor, config, session, reentry, failed);
      const { active, canvases, outstanding } = session.cleanup;
      if (session.eyes.some(e => e.ndcAtNear < -0.5)) {
        issue('warning', 'projection', 'XR near plane maps to negative NDC depth. Session matrices passed through unchanged.');
      }
      if (active || canvases) issue('error', 'cleanup', 'XR session or presentation canvas still active');
      if (Object.keys(outstanding).length) issue('warning', 'explicit destruction', JSON.stringify(outstanding));
      if (reentry && Object.keys(outstanding).some(k => outstanding[k] > (report.sessions[0].cleanup.outstanding[k] || 0))) {
        issue('error', 'cleanup', 'Undestroyed GPU resource counts grew on re-entry');
      }
      if (failed()) break;
    }
    for (const s of report.sessions) {
      if (!s.stereo?.pass) issue('error', 'image check', 'Stereo or guides failed');
      if (!s.reentry && !s.motion?.pass) issue('error', 'image check', 'Head motion or return failed');
    }
  } catch (e) { issue('error', 'page', e.stack || String(e)); }
  finally {
    device?.destroy();
    headset.uninstallRuntime();
  }
  return report;
};
