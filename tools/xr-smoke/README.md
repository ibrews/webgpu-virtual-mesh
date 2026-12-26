# WebXR smoke test

Runs `src/xr/canyon.ts` in a simulated Meta Quest 3 (IWER, WebGPU session) in the installed Chrome, on the real GPU.

```
node tools/xr-smoke/run.mjs --scene <static-assets directory> --out <output directory> [--configs default,standard,strong,navigation]
```

`--scene` needs `meta/world_sanctum_canyon.wmeta.gz`, `tex/world_sanctum_canyon.wtex` and the `vgs/cs_*.vgs` files that `npm run pack:static` writes. Allow about a minute per configuration, and run one at a time so the timings are not shared.

Each run checks both eyes for correct parallax, head turn, head movement and return, leaving and re-entering the session, dropped geometry, and every WebGPU, shader, page and request error. It first triggers one deliberate validation error to show that errors are caught. A software GPU fails the run.

- Frame rate is capped by the display, because the simulator uses the page's animation frames. Use the GPU time to judge cost.
- `info` messages about cancelled range requests are normal: the streamer drops requests no view needs.
- IWER 2.10.0 returns projection matrices with a -1 to 1 depth range, so geometry closer than about twice the near distance is clipped in the simulator. The test records this as a warning.
- The page that hosts the renderer chooses the view distance (`depthFar`). At 160 m the far cliffs disappear, so use at least 360 m.
- This does not show how the scene performs or feels on a headset.
