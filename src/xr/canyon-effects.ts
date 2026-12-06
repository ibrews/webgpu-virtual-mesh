import { mat4Multiply } from '../engine/math.ts';

export function createAntialias(device: GPUDevice, format: GPUTextureFormat, sampler: GPUSampler, strong: boolean) {
  const shader = device.createShaderModule({ label: 'Canyon FXAA', code: `
    struct Vertex { @builtin(position) position: vec4f, @location(0) uv: vec2f }
    @vertex fn vertex(@builtin(vertex_index) index: u32) -> Vertex {
      let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
      return Vertex(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
    }
    @group(0) @binding(0) var color: texture_2d<f32>;
    @group(0) @binding(1) var linearSampler: sampler;
    fn rgb(uv: vec2f) -> vec3f { return textureSampleLevel(color, linearSampler, uv, 0.0).rgb; }
    fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.299, 0.587, 0.114)); }
    @fragment fn fragment(input: Vertex) -> @location(0) vec4f {
      let uv = input.uv;
      let step = 1.0 / vec2f(textureDimensions(color));
      let center = rgb(uv);
      let m = luma(center);
      let nw = luma(rgb(uv + vec2f(-1.0, -1.0) * step));
      let ne = luma(rgb(uv + vec2f(1.0, -1.0) * step));
      let sw = luma(rgb(uv + vec2f(-1.0, 1.0) * step));
      let se = luma(rgb(uv + step));
      let lo = min(m, min(min(nw, ne), min(sw, se)));
      let hi = max(m, max(max(nw, ne), max(sw, se)));
      if (hi - lo < max(${strong ? '0.023, hi * 0.085' : '0.045, hi * 0.14'})) { return vec4f(center, 1.0); }
      let gradient = vec2f(sw + se - nw - ne, nw + sw - ne - se);
      let reduce = max((nw + ne + sw + se) * 0.03125, 0.0078125);
      let dir = clamp(gradient / (min(abs(gradient.x), abs(gradient.y)) + reduce),
        vec2f(-${strong ? '8.0' : '6.0'}), vec2f(${strong ? '8.0' : '6.0'})) * step;
      let a = 0.5 * (rgb(uv - dir / 6.0) + rgb(uv + dir / 6.0));
      let b = 0.5 * a + 0.25 * (rgb(uv - dir * 0.5) + rgb(uv + dir * 0.5));
      let lum = luma(b);
      return vec4f(select(b, a, lum < lo || lum > hi), 1.0);
    }
  ` });
  const pipeline = device.createRenderPipeline({
    label: 'Canyon FXAA', layout: 'auto',
    vertex: { module: shader, entryPoint: 'vertex' },
    fragment: { module: shader, entryPoint: 'fragment', targets: [{ format }] },
  });
  return {
    bind(source: GPUTextureView) {
      return device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: source }, { binding: 1, resource: sampler }],
      });
    },
    draw(encoder: GPUCommandEncoder, source: GPUBindGroup, target: GPUTextureView) {
      const pass = encoder.beginRenderPass({
        label: 'Canyon FXAA', colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, source);
      pass.draw(3);
      pass.end();
    },
  };
}

export interface GuideLine { a: number[]; b: number[]; color: number[] }

export function createNavigationGuides(device: GPUDevice, format: GPUTextureFormat, depthFormat: GPUTextureFormat) {
  const shader = device.createShaderModule({ label: 'Canyon navigation guides', code: `
    struct Vertex { @builtin(position) clip: vec4f, @location(0) color: vec3f }
    @vertex fn vertex(@location(0) clip: vec2f, @location(1) color: vec3f) -> Vertex {
      return Vertex(vec4f(clip, 0.0, 1.0), color);
    }
    @fragment fn fragment(input: Vertex) -> @location(0) vec4f {
      return vec4f(input.color, 1.0);
    }
  ` });
  const pipeline = device.createRenderPipeline({
    label: 'Canyon navigation guides', layout: 'auto',
    vertex: { module: shader, entryPoint: 'vertex', buffers: [{
      arrayStride: 20, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x2' },
        { shaderLocation: 1, offset: 8, format: 'float32x3' },
      ],
    }] },
    fragment: { module: shader, entryPoint: 'fragment', targets: [{ format }] },
    depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'always' },
  });
  const data = new Float32Array(128 * 6 * 5);
  const vertices = device.createBuffer({
    size: data.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.VERTEX,
  });
  const matrix = new Float32Array(16);
  return {
    draw(pass: GPURenderPassEncoder, lines: GuideLine[], projection: Float32Array, eyeFromTracking: Float32Array,
      width: number, height: number) {
      mat4Multiply(matrix, projection, eyeFromTracking);
      const project = ([x, y, z]: number[]) => {
        const w = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15];
        if (w < 0.055) return null;
        return [
          (matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]) / w,
          (matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]) / w,
        ];
      };
      let offset = 0;
      for (const line of lines) {
        const a = project(line.a), b = project(line.b);
        if (!a || !b) continue;
        const dx = (b[0] - a[0]) * width, dy = (b[1] - a[1]) * height;
        const length = Math.hypot(dx, dy);
        if (length < 0.001) continue;
        const nx = -dy * 0.0016 / length, ny = dx * 0.0016 * width / height / length;
        for (const [p, sign] of [[a, 1], [a, -1], [b, 1], [b, 1], [a, -1], [b, -1]] as const) {
          data[offset++] = p[0] + sign * nx;
          data[offset++] = p[1] + sign * ny;
          for (const channel of line.color) data[offset++] = channel;
        }
        if (offset === data.length) break;
      }
      if (!offset) return;
      device.queue.writeBuffer(vertices, 0, data, 0, offset);
      pass.setPipeline(pipeline);
      pass.setVertexBuffer(0, vertices);
      pass.draw(offset / 5);
    },
    destroy() { vertices.destroy(); },
  };
}
