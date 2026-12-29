/**
 * The demo: one scene without occlusion, with Babylon's SSAO2, or with CORTAO.
 * ?ao=off|ssao2|cortao  &view=ao (the occlusion alone)  &material=pbr  &samples=4..32
 */
import {
  ArcRotateCamera, Color3, Color4, DirectionalLight, HemisphericLight, type Material, MeshBuilder, PBRMetallicRoughnessMaterial,
  Scene, ShadowGenerator, SSAO2RenderingPipeline, StandardMaterial, Vector3, WebGPUEngine,
} from "@babylonjs/core";
import tableUrl from "../../../tables/occluder/24x24x16x16_R16_UINT.bin?url";
import { Cortao, enableAoGeometryBuffer, loadCortaoTable } from "./cortao";

const query = new URLSearchParams(location.search);
const ao = query.get("ao") ?? "cortao", aoOnly = query.get("view") === "ao", pbr = query.get("material") === "pbr";
const RADIUS = 1.5, SAMPLES = Number(query.get("samples") ?? 16);

async function start(): Promise<void> {
  if (!(await WebGPUEngine.IsSupportedAsync)) throw new Error("This demo needs a browser with WebGPU.");
  const canvas = document.querySelector("canvas")!;
  const engine = new WebGPUEngine(canvas, { antialias: true });
  await engine.initAsync();
  const scene = new Scene(engine);
  scene.clearColor = aoOnly ? new Color4(1, 1, 1, 1) : new Color4(0.62, 0.74, 0.88, 1);
  const camera = new ArcRotateCamera("camera", -1.05, 1.2, 13, new Vector3(0.2, 1.1, 0), scene);
  camera.fov = 0.8;
  camera.minZ = 0.1;
  camera.attachControl(canvas, true);

  const sky = new HemisphericLight("sky", Vector3.Up(), scene);
  sky.intensity = 0.6;
  sky.groundColor = new Color3(0.45, 0.45, 0.5);
  sky.specular = Color3.Black();
  const sun = new DirectionalLight("sun", new Vector3(0.55, -1, 0.75), scene);
  sun.position = new Vector3(-10, 18, -14);
  // Its own depth range: the camera's (10,000) would turn the shadow bias into metres.
  sun.shadowMinZ = 1;
  sun.shadowMaxZ = 60;
  sun.intensity = pbr ? 1.2 : 0.45;
  const shadows = new ShadowGenerator(2048, sun);
  shadows.usePercentageCloserFiltering = true;
  shadows.bias = 0.002;

  const cortao = ao === "cortao" ? new Cortao(scene, camera, await loadCortaoTable(tableUrl), { radius: RADIUS, samples: SAMPLES }) : null;
  if (cortao) cortao.debug = aoOnly;
  build(scene, shadows, (material) => cortao?.attach(material));

  if (ao === "ssao2") {
    enableAoGeometryBuffer(scene);
    const ssao = new SSAO2RenderingPipeline("ssao2", scene, { ssaoRatio: 1, blurRatio: 1 }, [camera], true);
    ssao.radius = RADIUS;
    ssao.samples = SAMPLES;
    ssao.textureSamples = 4;
    // Babylon hands this pass its camera only once the scene colour pass has drawn; until then WebGPU throws every frame.
    (ssao as unknown as { _thinSSAORenderingPipeline: { _ssaoPostProcess: { camera: unknown } } })._thinSSAORenderingPipeline._ssaoPostProcess.camera = camera;
    if (aoOnly) scene.postProcessRenderPipelineManager.disableEffectInPipeline("ssao2", ssao.SSAOCombineRenderEffect, camera);
  }

  engine.runRenderLoop(() => scene.render());
  addEventListener("resize", () => engine.resize());
  Object.assign(window, { demo: { scene, engine, camera, cortao } });
}

/** Posts, a roof with eaves, steps, crates and balls: the places where occlusion shows. */
function build(scene: Scene, shadows: ShadowGenerator, attach: (material: Material) => void): void {
  const material = (name: string, r: number, g: number, b: number) => {
    const color = new Color3(r, g, b);
    let m: Material;
    if (pbr) {
      const p = new PBRMetallicRoughnessMaterial(name, scene);
      p.baseColor = color.toLinearSpace();
      p.metallic = 0;
      p.roughness = 1;
      m = p;
    } else {
      const s = new StandardMaterial(name, scene);
      s.diffuseColor = color;
      s.specularColor = Color3.Black();
      m = s;
    }
    attach(m); // before the material is first drawn
    return m;
  };
  const ground = material("ground", 0.86, 0.87, 0.9), wall = material("wall", 0.86, 0.68, 0.36), roof = material("roof", 0.3, 0.33, 0.38);
  const wood = material("wood", 0.72, 0.36, 0.2), stone = material("stone", 0.66, 0.68, 0.7);
  const box = (w: number, h: number, d: number, x: number, y: number, z: number, m: Material, turn = 0) => {
    const mesh = MeshBuilder.CreateBox("box", { width: w, height: h, depth: d }, scene);
    mesh.position.set(x, y + h / 2, z);
    mesh.rotation.y = turn;
    mesh.material = m;
    mesh.receiveShadows = true;
    shadows.addShadowCaster(mesh);
  };
  const plane = MeshBuilder.CreateGround("ground", { width: 60, height: 60 }, scene);
  plane.material = ground;
  plane.receiveShadows = true;

  box(5, 2.6, 3, -1.5, 0, 2.5, wall);
  box(6.2, 0.25, 4.6, -1.5, 2.6, 2.3, roof); // eaves
  for (let i = 0; i < 4; i++) box(0.22, 2.6, 0.22, -4.3 + i * 1.85, 0, 0.2, wood); // porch posts
  for (let i = 0; i < 4; i++) box(1.6, 0.25 * (4 - i), 0.4, 2.2, 0, 3.4 - i * 0.4, stone); // steps
  box(0.9, 0.9, 0.9, 2.6, 0, -0.6, wood, 0.4);
  box(0.9, 0.9, 0.9, 3.7, 0, -0.3, wood, -0.2);
  box(0.8, 0.8, 0.8, 3.1, 0.9, -0.45, wood, 0.15);
  for (let i = 0; i < 6; i++) box(0.12, 1.1, 0.12, -4.6 + i * 0.62, 0, -2.2, stone); // fence
  box(3.4, 0.12, 0.08, -3.05, 0.75, -2.2, stone);
  for (const [x, z, d] of [[0.3, -2.1, 1.3], [1.25, -2.7, 0.8], [0.55, -3.2, 0.6]] as const) {
    const ball = MeshBuilder.CreateSphere("ball", { diameter: d, segments: 48 }, scene);
    ball.position.set(x, d / 2, z);
    ball.material = stone;
    ball.receiveShadows = true;
    shadows.addShadowCaster(ball);
  }
}

for (const link of document.querySelectorAll<HTMLAnchorElement>("nav a")) {
  const to = new URLSearchParams(location.search);
  for (const [key, value] of new URLSearchParams(link.search)) to.set(key, value);
  link.search = to.toString();
}
start().catch((error: Error) => {
  document.querySelector("#error")!.textContent = error.message;
  console.error(error);
});
