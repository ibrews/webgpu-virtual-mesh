export async function validationControl(device) {
  device.pushErrorScope('validation');
  const encoder = device.createCommandEncoder({ label: 'negative control only' });
  encoder.beginRenderPass({ colorAttachments: [] }).end(); // invalid: no attachments
  encoder.finish();
  const error = await device.popErrorScope();
  if (!(error instanceof GPUValidationError)) throw Error('Validation control was not caught');
  return { type: error.constructor.name, message: error.message, count: 1 };
}

// Keep counts, not GPU objects. Explicit destruction is observable, driver memory is not.
export function observe(device, report, issue) {
  const pending = new Set();
  const live = new Map();
  function watch(promise) {
    pending.add(promise);
    promise.catch(e => issue('error', 'GPU promise', String(e))).finally(() => pending.delete(promise));
  }
  for (const kind of ['Texture', 'Buffer', 'QuerySet']) {
    const create = device['create' + kind].bind(device);
    device['create' + kind] = desc => {
      const obj = create(desc);
      const tag = kind + ' ' + (desc.label || '(unlabelled)');
      live.set(tag, (live.get(tag) || 0) + 1);
      const destroy = obj.destroy.bind(obj);
      obj.destroy = () => {
        obj.destroy = destroy;
        live.set(tag, live.get(tag) - 1);
        destroy();
      };
      return obj;
    };
  }
  const shader = device.createShaderModule.bind(device);
  report.shaderModules = 0;
  device.createShaderModule = desc => {
    const module = shader(desc);
    report.shaderModules++;
    watch(module.getCompilationInfo().then(({ messages }) => {
      for (const m of messages) issue(m.type, 'shader ' + module.label + ' ' + m.lineNum + ':' + m.linePos, m.message);
    }));
    return module;
  };
  device.addEventListener('uncapturederror', e => issue('error', e.error.constructor.name, e.error.message));
  device.lost.then(({ reason, message }) => {
    if (reason !== 'destroyed') issue('error', 'device lost ' + reason, message);
  });
  const filters = ['internal', 'out-of-memory', 'validation'];
  return {
    push() { for (const filter of filters) device.pushErrorScope(filter); },
    pop(stage) {
      for (let i = filters.length - 1; i >= 0; i--) {
        watch(device.popErrorScope().then(e => {
          if (e) issue('error', stage + ' ' + e.constructor.name, e.message);
        }));
      }
    },
    async drain() { await Promise.allSettled([...pending]); },
    outstanding() { return Object.fromEntries([...live].filter(([, n]) => n)); },
  };
}

// GPU timeline from first host clear through both submissions. No readback
// or synchronization in the sample loop. IWER presents after the callback.
export function timer(device) {
  const timestamps = device.features.has('timestamp-query');
  const values = [], pending = [];
  let queries, resolve, read, count = 0;
  if (timestamps) {
    queries = device.createQuerySet({ type: 'timestamp', count: 2 });
    resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    read = device.createBuffer({ size: 16384 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }
  return {
    method: timestamps ? 'GPU timestamp span' : 'queue.onSubmittedWorkDone latency after submission',
    start: timestamps ? { querySet: queries, beginningOfPassWriteIndex: 0 } : undefined,
    stop() {
      if (!timestamps) {
        const start = performance.now();
        pending.push(device.queue.onSubmittedWorkDone().then(() => values.push(performance.now() - start)));
        return;
      }
      if (count * 16 >= read.size) throw Error('Timestamp buffer exhausted');
      const encoder = device.createCommandEncoder();
      encoder.beginComputePass({ timestampWrites: { querySet: queries, endOfPassWriteIndex: 1 } }).end();
      encoder.resolveQuerySet(queries, 0, 2, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, read, count++ * 16, 16);
      device.queue.submit([encoder.finish()]);
    },
    async results() {
      await Promise.all(pending);
      if (timestamps) {
        await read.mapAsync(GPUMapMode.READ);
        const ns = new BigUint64Array(read.getMappedRange());
        for (let i = 0; i < count; i++) values.push(Number(ns[2*i+1] - ns[2*i]) / 1e6);
        read.unmap();
      }
      return values;
    },
    destroy() { queries?.destroy(); resolve?.destroy(); read?.destroy(); },
  };
}

// Start the copy inside the XR callback, using the actual array slice and viewport.
export async function capture(device, sub, name, needDepth) {
  const { width, height, x, y } = sub.viewport;
  const bytesPerRow = Math.ceil(width / 64) * 256;
  const size = height * bytesPerRow;
  const read = device.createBuffer({
    size: size + (needDepth ? width * height * 4 : 0),
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  let depth;
  try {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: sub.colorTexture, origin: [x, y, sub.imageIndex] },
      { buffer: read, bytesPerRow }, [width, height, 1]);
    // The IWER depth attachment supports sampling but not COPY_SRC.
    if (needDepth) {
      depth = device.createBuffer({ size: width * height * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const module = device.createShaderModule({ label: 'read XR depth', code: `
        @group(0) @binding(0) var src: texture_depth_2d;
        @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
        @compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id: vec3u) {
          if (id.x < ${width}u && id.y < ${height}u) {
            dst[id.y * ${width}u + id.x] = textureLoad(src, vec2i(id.xy) + vec2i(${x},${y}), 0);
          }
        }` });
      const pipe = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: sub.depthStencilTexture.createView(sub.getViewDescriptor()) },
        { binding: 1, resource: { buffer: depth } },
      ] }));
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
      pass.end();
      enc.copyBufferToBuffer(depth, 0, read, size, depth.size);
    }
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const buf = read.getMappedRange();
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let row = 0; row < height; row++) {
      rgba.set(new Uint8Array(buf, row * bytesPerRow, width * 4), row * width * 4);
    }
    if (sub.colorTexture.format.startsWith('bgra')) {
      for (let i = 0; i < rgba.length; i += 4) {
        const b = rgba[i]; rgba[i] = rgba[i+2]; rgba[i+2] = b;
      }
    }
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    canvas.getContext('2d').putImageData(new ImageData(rgba, width, height), 0, 0);
    const data = { rgba, width, height, depth: needDepth ? new Float32Array(buf, size).slice() : null };
    await window.savePNG(name, canvas.toDataURL('image/png').split(',')[1]);
    return data;
  } finally {
    read.destroy();
    depth?.destroy();
  }
}
