# CORTAO for Babylon.js

[CORTAO](https://github.com/theagentd/CORTAO) (Circular Occluder Ray-Traced Ambient Occlusion) by Daniel Isheden, running in Babylon.js 9 as WebGPU compute shaders. This fork adds a [working example](examples/babylonjs), a comparison with Babylon's SSAO2, and what we learned while integrating it into a larger Babylon.js scene.

**How CORTAO works, its parameters, benchmarks and HLSL/GLSL integration are explained in the [original repository](https://github.com/theagentd/CORTAO#readme).**

## CORTAO and SSAO2

**[Compare them with sliders](https://reutertu3.github.io/CORTAO-Babylonjs/)**

![The example scene with SSAO2 and with CORTAO, and the occlusion of each alone](images/babylonjs/demo-ssao2-vs-cortao.jpg)

*The example scene. Both: 1.5 m radius, 16 samples, full resolution, otherwise default settings.*

![Five details with baked occlusion only, with SSAO2 and with CORTAO](images/babylonjs/scenes-ssao2-vs-cortao.jpg)

*Test scenes, contact shadows off. SSAO2: 2 m, 12 samples, half resolution. CORTAO: 1.5 m, 16 samples. All three columns include baked occlusion.*

| | SSAO2 | CORTAO |
|---|---|---|
| Look | Faint; in our scenes hardly different from baked occlusion alone | Grounds cars, posts, walls and eaves |
| Applied to | The finished picture, sunlit faces too | Sky and environment light only (our material plugin) |
| Runs on | WebGL 2 and WebGPU | WebGPU only |
| Denoising | Built-in blur | Built-in blur, plus a temporal pass you add (included here) |
| Setup | One pipeline class | Compute passes and a material plugin |

## Try it

```bash
cd examples/babylonjs
npm install
npm run dev
```

Switch between off, SSAO2 and CORTAO at the top of the page. URL options: `?ao=off|ssao2|cortao`, `&view=ao`, `&material=pbr`, `&samples=8`.

## Use it in your project

Copy [cortao.ts](examples/babylonjs/src/cortao.ts), the lookup table [24x24x16x16_R16_UINT.bin](tables/occluder/24x24x16x16_R16_UINT.bin) and the [LICENSE](LICENSE).

```ts
import { HemisphericLight, Scene, StandardMaterial, UniversalCamera, Vector3, WebGPUEngine } from "@babylonjs/core";
import { Cortao, loadCortaoTable } from "./cortao";

const engine = new WebGPUEngine(canvas, { antialias: true });
await engine.initAsync();
const scene = new Scene(engine);
const camera = new UniversalCamera("camera", new Vector3(0, 2, -10), scene);
new HemisphericLight("sky", Vector3.Up(), scene); // the light CORTAO dims

const table = await loadCortaoTable("/24x24x16x16_R16_UINT.bin");
const cortao = new Cortao(scene, camera, table, { radius: 1.5, samples: 16 });

const wall = new StandardMaterial("wall", scene); // or a PBR material
cortao.attach(wall); // every lit material, before it is first drawn

cortao.strength = 0.8; // 0 to 1, at any time, builds no shaders
cortao.debug = true;   // shows the occlusion alone
```

`radius` is in world units, so set it to your scene's scale first. All options are in `CortaoOptions`.

The example expects a left-handed scene (Babylon's default), one perspective camera, and geometry that moves little. It draws the scene twice, once for depth and normals. [Going further](#going-further) removes both limits.

## How a frame runs

```mermaid
flowchart LR
  G["Geometry buffer<br>depth, normals"] --> A["Prepass<br>pack, mip levels"] --> B["Main<br>16 samples, 16 rays"] --> C["Filter<br>13 taps"] --> D["Temporal<br>3×3 mean, history"] --> E["Scene<br>materials read the result"]
```

Prepass, main and filter are ported from the reference shaders. The temporal pass and the material plugin are ours. In our test scene at 1080p on an RTX 4070 Ti:

| Prepass | Main | Filter | Temporal | Warp ([below](#going-further)) | Total |
|---|---|---|---|---|---|
| 0.03 ms | 0.29 to 0.33 ms | 0.09 ms | 0.10 ms | 0.08 ms | about 0.6 ms |

## Quirks we ran into

### Babylon.js

| Symptom | Cause | Fix |
|---|---|---|
| Occlusion trails every edge by a frame | `onAfterRenderTargetsRenderObservable` fires twice a frame, the first time before the geometry buffer is drawn | Wait for the geometry buffer's `onAfterUnbindObservable`, then run |
| Mip levels can't be written | Storage textures bind at mip 0 only | Put all levels in one texture 1.5 times as wide, the smaller ones stacked to the right |
| Occlusion on the wrong side of surfaces | CORTAO's view space is right-handed with z toward the eye, Babylon's is left-handed | Flip z of the normals; Babylon's depth is already positive |
| Occlusion upside down | Row 0 of Babylon's render textures is the bottom of the picture | Work with v going up. Don't flip in the material: Babylon already corrects `fragmentInputs.position.y` |
| Sky and far edges go dark | The geometry buffer clears depth to 0, "right at the eye" | `useSpecificClearForDepthTexture`, cleared to a far value |
| Dark stripes on distant walls | Its depth buffer has 16 bits by default | 32-bit depth buffer and 32-bit float linear depth |
| Dark patches on glass, water and clouds | See-through things are in the depth, or read the occlusion of what is behind them | `renderTransparentMeshes = false`, and no occlusion in blended materials |
| Stalls of 100 to 480 ms | Materials read the two history textures in turn | Copy the result into one texture that never changes |
| Freezes of up to 2 s on resize or toggling | Every lit material's shader is rebuilt when the occlusion comes or goes | Always bind a texture (white if there is none) and fade with a uniform |

### CORTAO

| Symptom | Cause | Fix |
|---|---|---|
| A grid of dots on flat walls | The filter's taps lie 3 pixels apart, so neighbours share none | Average 3×3 pixels of the same surface in the temporal pass |
| Grain that never settles | Hashed once, a pixel draws nearly the same random numbers every frame | Hash twice |
| Sunlit walls look dirty | Occlusion multiplied over the finished picture | Dim only hemispheric and environment light |
| Look changed after an update | Version 1.0.3 changed the defaults of `backfaceBoost` (0.5 to 0) and `filterNormalSensitivity` (16 to 128) | Set both yourself. The example uses the new values, our test scenes the old ones |

Two things made no visible difference for us: bent normals (left out, since our ambient light is a simple sky and ground blend) and the smaller mip levels at a 1.5 m radius.

## Going further

Our own integration goes beyond the example in two ways. Neither is in the example code.

**Draw the scene once.** Materials need the occlusion while the scene is drawn, but the occlusion needs the scene's depth. Instead of a second geometry pass:

1. After drawing, rebuild linear depth and normals from the scene's own depth buffer (WebGPU, no MSAA), then run CORTAO.
2. Before drawing the next frame, warp that result to where its surfaces are now. Reading it unmoved brings the trailing edges back.
3. Fill what has just come into view from the farther surface beside it.

| Test scene, 3072 × 1611 | Scene drawn twice | Drawn once, with warp | Draw calls |
|---|---|---|---|
| Town | 146 fps | 183 fps | 297 → 187 |
| Forest | 199 fps | 250 fps | 192 → 122 |
| Fight | 114 fps | 129 fps | 328 → 227 |

**Follow what moves.** The example's history follows only the camera. A moving object's history is rejected by depth or clamped to its 3×3 neighbourhood, which can leave grain or a slight trail. For first-person weapons and vehicles:

- Reproject each with its own previous matrix, and mark its pixels so its history never mixes with the world's.
- Keep the weapon from casting occlusion on the world, or it leaves ghosts round the muzzle.
- Tell the weapon apart by its outline. A single bounding box drags along the wall behind it.

**On slower graphics cards,** try 8 samples first. It saved us about 0.1 ms and looks slightly blotchier.

## Credits and licence

CORTAO is by [Daniel Isheden](https://github.com/theagentd/CORTAO), MIT licensed. The [LICENSE](LICENSE) must go along with every copy, including the ported shaders and the lookup table. The reference shaders, tables and generator in this fork are unchanged.
