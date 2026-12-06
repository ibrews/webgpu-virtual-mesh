import { buildSanctumOfTheSunCanyonScene } from '../world/canyon-scene.ts';
import { setStaticBasePath } from '../engine/static-range-source.ts';
import { getSharedDecodePool } from '../engine/decode-pool.ts';
import { VirtualMeshSceneRenderer } from '../engine/scene-renderer.ts';
import type { SceneCameraBookmark } from '../engine/scene-types.ts';
import { extractFrustumPlanesWebGPU, mat4Invert, mat4Multiply, OrbitCamera } from '../engine/math.ts';
import { HdrPostProcessor } from '../engine/postprocess.ts';
import type { EngineSettings } from '../engine/renderer.ts';
import { createAntialias, createNavigationGuides, type GuideLine } from './canyon-effects.ts';

const base = 'https://webgpu-virtual-mesh.neuralcolumn.com/static-assets';
const eyeWidthLimit = 1536;
const layerScaleFactor = 0.35;
export const explorerNear = 0.02;
const world = buildSanctumOfTheSunCanyonScene();
const settings: EngineSettings = {
  errorThresholdPx: 1, memoryBudgetMB: 56, visMode: 0,
  enableFrustumCulling: true, enableBackfaceCulling: true,
  // This renderer shares history between eyes, so do not reuse the previous eye's depth.
  enableOcclusionCulling: false, enablePrefetchFrustum: true, freezeLodCamera: false,
  netSim: { delayMs: 0, kbps: 0 },
};

export function describeCanyon(view: string | null) {
  const bookmark = world.bookmarks.find(({ id }) => id === view) ?? world.bookmarks[0];
  return { id: world.id, name: world.title, bookmark: bookmark.id, eyeWidthLimit, layerScaleFactor,
    poolMB: settings.memoryBudgetMB, lodErrorPx: settings.errorThresholdPx, temporalOcclusion: false };
}

interface RigidPose {
  matrix: Float32Array;
  inverse: { matrix: Float32Array };
}
interface CameraView { transform: RigidPose; projectionMatrix: Float32Array }
interface Rig { pos: number[]; yaw: number; scale: number }
interface Viewport { x: number; y: number; width: number; height: number }

export function canyonSpawn(bookmarkId: string) {
  const { eye, target } = world.bookmarks.find(({ id }) => id === bookmarkId) ?? world.bookmarks[0];
  const start = bookmarkId === 'canyon_gate' ? [eye[0], world.floorY + 1.65, eye[2]] : eye;
  return { eye: start, yaw: Math.atan2(eye[0] - target[0], eye[2] - target[2]) };
}

function setTrackingFromWorld(matrix: Float32Array, { pos, yaw, scale }: Rig) {
  const c = Math.cos(yaw) / scale, s = Math.sin(yaw) / scale;
  matrix.set([
    c, 0, s, 0, 0, 1 / scale, 0, 0, -s, 0, c, 0,
    -c * pos[0] + s * pos[2], -pos[1] / scale, -s * pos[0] - c * pos[2], 1,
  ]);
}

function makeTrackingFromWorld(initialHead: RigidPose, bookmark: SceneCameraBookmark) {
  const { matrix } = initialHead;
  const { eye, target } = bookmark;
  const yaw = Math.atan2(eye[0] - target[0], eye[2] - target[2]) - Math.atan2(matrix[8], matrix[10]);
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  return mat4Invert(new Float32Array(16), new Float32Array([
    c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0,
    eye[0] - c * matrix[12] - s * matrix[14], eye[1] - matrix[13],
    eye[2] + s * matrix[12] - c * matrix[14], 1,
  ]));
}

class EyeCamera extends OrbitCamera {
  private readonly worldFromEye = new Float32Array(16);
  private moved = true;

  setView(view: CameraView, trackingFromWorld: Float32Array, scale: number, explore: boolean) {
    const previousX = this.eyePos[0];
    const previousY = this.eyePos[1];
    const previousZ = this.eyePos[2];
    const previousForwardX = this.worldFromEye[8];
    const previousForwardY = this.worldFromEye[9];
    const previousForwardZ = this.worldFromEye[10];
    mat4Multiply(this.viewMatrix, view.transform.inverse.matrix, trackingFromWorld);
    // Use world units for renderer lighting, culling and LOD, while retaining
    // the XR projection's tracking-space depth after uniform rig scaling.
    if (scale !== 1) {
      for (const i of [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]) this.viewMatrix[i] *= scale;
    }
    const m = mat4Invert(this.worldFromEye, this.viewMatrix);
    for (let axis = 0; axis < 3; axis++) {
      this.eyePos[axis] = m[12 + axis];
      this.target[axis] = this.eyePos[axis] - 30 * m[8 + axis];
    }
    this.moved = Math.hypot(m[12] - previousX, m[13] - previousY, m[14] - previousZ) > 0.002 ||
      Math.hypot(m[8] - previousForwardX, m[9] - previousForwardY, m[10] - previousForwardZ) > 0.002;
    this.projMatrix.set(view.projectionMatrix);
    this.projMatrix[14] *= scale;
    if (explore) {
      this.near = explorerNear * scale;
      this.far = 360 * scale;
    }
    mat4Multiply(this.viewProjMatrix, this.projMatrix, this.viewMatrix);
    mat4Invert(this.invViewProjMatrix, this.viewProjMatrix);
    extractFrustumPlanesWebGPU(this.frustumPlanes, this.viewProjMatrix);
  }

  override update(): boolean { return this.moved; }
  override getProjScale(height: number): number { return 0.5 * height * this.projMatrix[5]; }
}

export async function createCanyonRenderer(
  device: GPUDevice, outputFormat: GPUTextureFormat, depthFormat: GPUTextureFormat, bookmarkId: string, options?: { antialias: 'off' | 'standard' | 'strong'; eyeWidthLimit: number },
) {
  setStaticBasePath(base);
  const scene = new VirtualMeshSceneRenderer(device, world);
  const bookmark = world.bookmarks.find(({ id }) => id === bookmarkId) ?? world.bookmarks[0];
  try {
    await getSharedDecodePool().warmUp();
    await scene.load(settings.memoryBudgetMB);
  } catch (error) {
    scene.destroy();
    throw error;
  }

  function getSceneStats() {
    const snapshot = scene.getTelemetrySnapshot(0, 0, 0, {
      supported: false, cullMs: 0, hizMs: 0, renderMs: 0, totalGpuMs: 0,
    }, 0, '', '');
    return {
      sourceTriangles: snapshot.sourceTriangles,
      totalPages: snapshot.totalPages,
      residentPages: snapshot.pool.residentPages,
      pagesStreamed: snapshot.streaming.pagesStreamed,
      droppedPages: snapshot.streaming.droppedPages,
    };
  }
  const initial = getSceneStats();
  if (!initial.sourceTriangles) {
    scene.destroy();
    throw new Error('The canyon geometry did not load.');
  }

  const sourceFormat = 'rgba8unorm';
  const post = new HdrPostProcessor(device, sourceFormat);
  const shader = device.createShaderModule({ label: 'Canyon transfer to XR layer', code: `
    struct Vertex { @builtin(position) position: vec4f, @location(0) uv: vec2f }
    @vertex fn vertex(@builtin(vertex_index) index: u32) -> Vertex {
      let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
      return Vertex(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
    }
    @group(0) @binding(0) var color: texture_2d<f32>;
    @group(0) @binding(1) var sceneDepth: texture_depth_2d;
    @group(0) @binding(2) var filtering: sampler;
    struct Pixel { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 }
    @fragment fn fragment(input: Vertex) -> Pixel {
      let size = textureDimensions(sceneDepth);
      let pixel = min(vec2u(input.uv * vec2f(size)), size - vec2u(1));
      let encoded = textureSample(color, filtering, input.uv);
      ${outputFormat.endsWith('-srgb') ? 'let linear = select(pow((encoded.rgb + 0.055) / 1.055, vec3f(2.4)), encoded.rgb / 12.92, encoded.rgb <= vec3f(0.04045)); let output = vec4f(linear, encoded.a);' : 'let output = encoded;'}
      return Pixel(output, textureLoad(sceneDepth, vec2i(pixel), 0));
    }
  ` });
  const copy = device.createRenderPipeline({
    label: 'Canyon XR layer composite',
    layout: 'auto',
    vertex: { module: shader, entryPoint: 'vertex' },
    fragment: { module: shader, entryPoint: 'fragment', targets: [{ format: outputFormat }] },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: 'always' },
  });
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  const antialias = options && options.antialias !== 'off'
    ? createAntialias(device, sourceFormat, sampler, options.antialias === 'strong') : undefined;
  const guides = options ? createNavigationGuides(device, outputFormat, depthFormat) : undefined;
  const cameras = [new EyeCamera(), new EyeCamera()];
  let trackingFromWorld: Float32Array | undefined;
  let scale = 1;
  let guideLines: GuideLine[] = [];
  let smoothed: GPUTexture | undefined;
  let smoothedView: GPUTextureView | undefined;
  let antialiasInput: GPUBindGroup | undefined;
  let source: GPUTexture | undefined;
  let colorView: GPUTextureView;
  let depthView: GPUTextureView | undefined;
  let input: GPUBindGroup;
  const internalViewports: Record<number, { width: number; height: number }> = {};

  return {
    internalViewports,
    getSceneStats,
    setNavigation(rig: Rig, lines: GuideLine[]) {
      scale = rig.scale;
      guideLines = lines;
      trackingFromWorld ??= new Float32Array(16);
      setTrackingFromWorld(trackingFromWorld, rig);
    },
    drawEye(index: number, head: RigidPose, view: CameraView, outColor: GPUTextureView, outDepth: GPUTextureView,
      viewport: Viewport, dt: number, time: number) {
      trackingFromWorld ??= makeTrackingFromWorld(head, bookmark);
      const width = Math.min(options?.eyeWidthLimit ?? eyeWidthLimit, viewport.width);
      const height = Math.max(1, Math.round(viewport.height * width / viewport.width));
      internalViewports[index] = { width, height };
      if (source?.width !== width || source?.height !== height) {
        source?.destroy();
        source = device.createTexture({
          label: 'Canyon eye color',
          size: [width, height], format: sourceFormat,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        colorView = source.createView();
        if (antialias) {
          smoothed?.destroy();
          smoothed = device.createTexture({
            label: 'Canyon antialiased eye color', size: [width, height], format: sourceFormat,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
          });
          smoothedView = smoothed.createView();
          antialiasInput = antialias.bind(colorView);
        }
        depthView = undefined;
      }
      const camera = cameras[index];
      camera.setView(view, trackingFromWorld, scale, Boolean(options));
      const encoder = device.createCommandEncoder({ label: `Canyon eye ${index}` });
      const result = scene.renderFrame(encoder, camera, width, height, dt, false, settings, post,
        colorView, time, null, false);
      if (antialiasInput && smoothedView) antialias?.draw(encoder, antialiasInput, smoothedView);
      const currentDepth = scene.getDepthView();
      if (!currentDepth) throw new Error('Canyon has no depth target after rendering.');
      if (currentDepth !== depthView) {
        depthView = currentDepth;
        input = device.createBindGroup({
          layout: copy.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: smoothedView ?? colorView }, { binding: 1, resource: depthView }, { binding: 2, resource: sampler }],
        });
      }
      const pass = encoder.beginRenderPass({
        label: 'Canyon to XR eye',
        colorAttachments: [{ view: outColor, loadOp: 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: outDepth, depthLoadOp: 'load', depthStoreOp: 'store' },
      });
      pass.setPipeline(copy);
      pass.setViewport(viewport.x, viewport.y, viewport.width, viewport.height, 0, 1);
      pass.setBindGroup(0, input);
      pass.draw(3);
      if (guideLines.length) guides?.draw(pass, guideLines, view.projectionMatrix, view.transform.inverse.matrix,
        viewport.width, viewport.height);
      pass.end();
      // Each eye submits ahead of the next eye's queue writes to the shared uniforms.
      device.queue.submit([encoder.finish()]);
      if (result.pendingFeedbackSlot >= 0) scene.beginFeedbackReadbacks(result.pendingFeedbackSlot, result.frameIndex);
    },
    destroy() {
      source?.destroy();
      smoothed?.destroy();
      guides?.destroy();
      post.destroy();
      scene.destroy();
    },
  };
}
