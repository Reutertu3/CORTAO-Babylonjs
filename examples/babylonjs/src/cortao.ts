/**
 * CORTAO (Circular Occluder Ray-Traced Ambient Occlusion, Daniel Isheden, MIT) for Babylon.js 9, WebGPU only.
 *
 * Prepass, main pass and filter are WGSL ports of the reference shaders in /src/shaders. The temporal pass and the
 * material plugin are additions: CORTAO leaves denoising over time and applying the result to the engine.
 *
 * Expects a left-handed scene (Babylon's default) and a perspective camera with a vertical field of view.
 */
import {
  type AbstractEngine, type BaseTexture, type Camera, ComputeShader, Constants, GeometryBufferRenderer, type Material,
  type MaterialDefines, MaterialPluginBase, Matrix, type Observer, RawTexture, type RenderTargetTexture, type Scene,
  ShaderLanguage, StorageBuffer, type SubMesh, type UniformBuffer, type WebGPUEngine,
} from "@babylonjs/core";

export interface CortaoOptions {
  /** How far occlusion reaches, in world units. */
  radius: number;
  /** The most of the screen's height the radius may cover. */
  maxScreenRadius: number;
  /** Samples a pixel, 4 to 32. Compiled into the shader. */
  samples: number;
  mipBias: number;
  maxSlopeCompensation: number;
  backfaceThreshold: number;
  backfaceBoost: number;
  filterDepthSensitivity: number;
  filterNormalSensitivity: number;
  /** The new frame's share of the result. 1 turns the temporal pass off and holds the noise still. */
  temporalBlend: number;
}

export const CORTAO_DEFAULTS: CortaoOptions = {
  radius: 1.5, maxScreenRadius: 0.2, samples: 16, mipBias: -4, maxSlopeCompensation: 4,
  backfaceThreshold: 0.5, backfaceBoost: 0, filterDepthSensitivity: 512, filterNormalSensitivity: 128, temporalBlend: 0.1,
};

/** Must match the lookup table (24x24x16x16_R16_UINT.bin). */
const RAYS = 16;
/** Levels of the packed buffer, the first one full size. */
const MIPS = 6;
/** The depth where nothing was drawn. Everything past half of it counts as sky. */
const SKY_DEPTH = 1e5;
/** How far a history pixel's depth may be off (share of its depth) and still be the same surface. */
const HISTORY_DEPTH = 0.03;
const PARAM_COUNT = 56;

const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : String(v));

const COMMON = /* wgsl */ `
struct Params {
  res: vec2u, seed: u32, normalBias: f32,
  radius: f32, maxApparent: f32, invMaxSlope: f32, backfaceThreshold: f32,
  unproject: vec4f,
  projection: vec4f,
  backfaceBoost: f32, depthSensitivity: f32, normalSensitivity: f32, mipBias: f32,
  reproject: mat4x4f,
  prevTan: vec2f, temporal: f32, historyValid: u32,
  mipOffset: array<vec2u, 8>,
}
const NB = 10u; // packed normal bits
const MIPS = ${MIPS};
fn seedOf(c: vec2u) -> u32 { let q = c * vec2u(1597334677u, 3812015801u); return q.x ^ q.y; }
fn hash(n: u32) -> u32 { return n * (n ^ (n >> 15u)); }
fn hash2(n: vec2u) -> vec2u { return n * (n ^ (n >> vec2u(15u))); }
fn unpack16(x: u32) -> vec2u { return vec2u(x & 0xFFFFu, x >> 16u); }
fn decodeNormal(p: u32) -> vec3f {
  let b = NB / 2u;
  let cmax = f32(((1u << b) - 1u) >> 1u);
  let v = (vec2i(i32(p)) << vec2u(32u - b, 32u - 2u * b)) >> vec2u(32u - b);
  let e = vec2f(v) / cmax;
  let z = fma(-e.x, e.x, fma(-e.y, e.y, 1.0));
  return vec3f(e * (2.0 * sqrt(max(z, 0.0))), fma(z, 2.0, -1.0));
}
`;

/** Depth and normal packed into one u32, and its mip chain (each level keeps one dithered pixel of 2x2, not an average). */
const PREPASS = /* wgsl */ `${COMMON}
@group(0) @binding(0) var depthTex: texture_2d<f32>;
@group(0) @binding(1) var normalTex: texture_2d<f32>;
@group(0) @binding(2) var packedOut: texture_storage_2d<r32uint, write>;
@group(0) @binding(3) var<storage, read> P: Params;
fn encodeNormal(n: vec3f, dither: vec2f) -> u32 {
  let b = NB / 2u;
  let mask = (1u << b) - 1u;
  let cmax = f32(mask >> 1u);
  let e = n.xy * inverseSqrt(max(fma(n.z, 2.0, 2.0), 1e-6));
  let v = vec2i(floor(fma(e, vec2f(cmax), dither)));
  return (u32(v.x) & mask) | ((u32(v.y) & mask) << b);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= P.res.x || id.y >= P.res.y) { return; }
  let depth = textureLoad(depthTex, vec2i(id.xy), 0).r;
  var packed = 0u;
  if (depth > 0.0 && depth < ${f(SKY_DEPTH / 2)}) {
    let m = textureLoad(normalTex, vec2i(id.xy), 0).xyz;
    let n = normalize(vec3f(m.x, m.y, -m.z)); // left-handed to CORTAO's right-handed view space
    let dither = vec2f(unpack16(hash(seedOf(id.xy) + P.seed))) * (1.0 / 65535.0);
    let mask = (1u << NB) - 1u;
    packed = (bitcast<u32>(depth) & ~mask) | (encodeNormal(n, dither) & mask);
  }
  textureStore(packedOut, vec2i(id.xy), vec4u(packed, 0u, 0u, 0u));
  var c = id.xy;
  var res = P.res;
  for (var level = 1; level < MIPS; level++) {
    let next = c >> vec2u(1u);
    let dither = vec2u(P.seed) >> vec2u(u32(level * 2), u32(level * 2 + 1));
    let wrong = (((c.x ^ next.y ^ dither.x) | (c.y ^ next.x ^ dither.y)) & 1u) != 0u;
    c = next;
    res = max(res >> vec2u(1u), vec2u(1u));
    if (wrong || c.x >= res.x || c.y >= res.y) { return; }
    textureStore(packedOut, vec2i(P.mipOffset[level] + c), vec4u(packed, 0u, 0u, 0u));
  }
}`;

/** The occlusion itself: circular occluders round each pixel cut against 16 rays through the lookup table. */
function mainPass(samples: number): string {
  // CORTAO's sample spiral (golden angle, skew 3.5), worked out here once.
  const spiral: string[] = [], weight: string[] = [];
  for (let i = 0; i < samples; i++) {
    const a = i * 2.3999632297286533, inner = (i / samples) ** 1.75, outer = ((i + 1) / samples) ** 1.75;
    spiral.push(`vec4f(${f(Math.cos(a) * inner)}, ${f(Math.sin(a) * inner)}, ${f(Math.cos(a) * outer)}, ${f(Math.sin(a) * outer)})`);
    weight.push(`vec2f(${f(Math.sqrt(outer * outer - inner * inner))}, ${f(Math.log2(outer))})`);
  }
  return /* wgsl */ `${COMMON}
@group(0) @binding(0) var packedTex: texture_2d<u32>;
@group(0) @binding(1) var normalTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> lut: array<u32>;
@group(0) @binding(3) var aoOut: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(4) var<storage, read> P: Params;
const SPIRAL = array<vec4f, ${samples}>(${spiral.join(", ")});
const WEIGHT = array<vec2f, ${samples}>(${weight.join(", ")});
const TWO_PI = 6.283185307179586;
fn samplePacked(uv: vec2f, mip: f32) -> u32 {
  let level = clamp(i32(floor(mip + 0.5)), 0, MIPS - 1);
  let res = max(P.res >> vec2u(u32(level)), vec2u(1u));
  let t = vec2i(floor(uv * vec2f(res)));
  if (any(t < vec2i(0)) || any(t >= vec2i(res))) { return 0u; }
  return textureLoad(packedTex, vec2i(P.mipOffset[level]) + t, 0).r;
}
fn sampleLut(c: vec3f) -> u32 {
  let t = clamp(vec3i(floor(c * vec3f(24.0, 24.0, 16.0))), vec3i(0), vec3i(23, 23, 15));
  let i = u32(t.x + 24 * (t.y + 24 * t.z));
  return (lut[i >> 1u] >> ((i & 1u) * 16u)) & 0xFFFFu;
}
fn unproject(uv: vec2f, depth: f32) -> vec3f { return vec3f(fma(uv, P.unproject.xy, P.unproject.zw), -1.0) * depth; }
fn basis(n: vec3f) -> mat2x3f {
  let a = 1.0 / (1.0 + n.z);
  let b = n.x * n.y * a;
  return mat2x3f(vec3f(fma(n.x * n.x, a, -1.0), b, n.x), vec3f(b, fma(n.y * n.y, a, -1.0), n.y));
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= P.res.x || id.y >= P.res.y) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(P.res);
  let depth = bitcast<f32>(samplePacked(uv, 0.0));
  if (depth == 0.0) { textureStore(aoOut, vec2i(id.xy), vec4f(1.0)); return; }
  let m = textureLoad(normalTex, vec2i(id.xy), 0).xyz;
  let normal = normalize(vec3f(m.x, m.y, -m.z));
  var viewPos = unproject(uv, depth);

  // Hashed twice: with one hash a pixel draws nearly the same numbers every frame, and its error never averages out.
  let random = hash2(hash2(seedOf(id.xy) + unpack16(P.seed)) + vec2u(2654435761u, 3266489917u));
  let rot = f32(random.x) * (TWO_PI / 4294967295.0);
  let dither = f32(random.y) * (1.0 / 4294967295.0);
  let tanRot = f32(random.x ^ random.y ^ P.seed) * (TWO_PI / 4294967295.0);

  let radius = min(P.radius, depth * P.maxApparent);
  let apparent = radius * inverseSqrt(depth * depth - radius * radius);
  let viewDir = -normalize(viewPos);
  let baseMip = log2(apparent * inverseSqrt(viewDir.z)) + P.mipBias;
  viewPos = fma(normal, vec3f(P.normalBias * depth), viewPos);
  let sr = vec2f(sin(rot), cos(rot)) * (apparent * depth);
  let rotScale = mat3x3f(sr.x, -sr.y, 0.0, sr.y, sr.x, 0.0, 0.0, 0.0, 1.0);
  let sb = basis(viewDir);
  var right = sb[0];
  if ((random.x & 1u) == 0u) { right = -right; }
  let proj = mat3x3f(P.projection.x, 0.0, 0.0, 0.0, P.projection.y, 0.0, P.projection.z, P.projection.w, -1.0);
  let offsetTransform = proj * (mat3x3f(right, sb[1], viewPos) * rotScale);

  let tb = basis(normal);
  let s = sin(tanRot);
  let c = cos(tanRot);
  let tbn = mat3x3f(c * tb[0] + s * tb[1], c * tb[1] - s * tb[0], normal);

  var bits = 0u;
  for (var i = 0u; i < ${samples}u; i++) {
    let sp = SPIRAL[i];
    let pc = offsetTransform * vec3f(fma(sp.zw - sp.xy, vec2f(dither), sp.xy), 1.0);
    let suv = pc.xy / pc.z;
    let packed = samplePacked(suv, baseMip + WEIGHT[i].y);
    let dPos = unproject(suv, bitcast<f32>(packed)) - viewPos;
    let l2 = dot(dPos, dPos);
    if (l2 < radius * radius && dot(dPos, normal) > 0.0) {
      let invL = inverseSqrt(l2);
      var dir = dPos * invL;
      let sn = decodeNormal(packed);
      let slope = inverseSqrt(max(dot(sn, viewDir), P.invMaxSlope));
      var occR = (radius * WEIGHT[i].x) * (slope * invL);
      if (dot(sn, dir) < P.backfaceThreshold) {
        dir = normalize(fma(sn, vec3f(-occR / max(1.0 - occR * occR * 0.5, 0.000001)), dir));
      } else {
        occR *= mix(1.0, slope, P.backfaceBoost);
      }
      let h = dir * tbn;
      let sm = fma(h.xy, vec2f(inverseSqrt(fma(h.z, 8.0, 8.0))), vec2f(0.5));
      let ob = sampleLut(vec3f(sm, occR * sqrt(0.5)));
      bits |= select(0u, ob, h.z > -0.99);
    }
  }
  let ao = fma(f32(countOneBits(bits)), -1.0 / ${f(RAYS)}, 1.0);
  textureStore(aoOut, vec2i(id.xy), vec4f(ao, ao, ao, 1.0));
}`;
}

/** CORTAO's sparse 13-tap blur by depth and normal, a 2x2 block a thread. */
const FILTER = /* wgsl */ `${COMMON}
@group(0) @binding(0) var packedTex: texture_2d<u32>;
@group(0) @binding(1) var aoTex: texture_2d<f32>;
@group(0) @binding(2) var aoOut: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<storage, read> P: Params;
fn inside(t: vec2i) -> bool { return all(t >= vec2i(0)) && all(t < vec2i(P.res)); }
fn loadP(t: vec2i) -> u32 { if (!inside(t)) { return 0u; } return textureLoad(packedTex, t, 0).r; }
fn loadA(t: vec2i) -> f32 { if (!inside(t)) { return 0.0; } return textureLoad(aoTex, t, 0).r; }
fn gatherP(p: vec2i) -> vec4u { return vec4u(loadP(p + vec2i(-1, 0)), loadP(p), loadP(p + vec2i(0, -1)), loadP(p - 1)); }
fn gatherA(p: vec2i) -> vec4f { return vec4f(loadA(p + vec2i(-1, 0)), loadA(p), loadA(p + vec2i(0, -1)), loadA(p - 1)); }
fn normalX(p: vec4u) -> vec4i { let b = NB / 2u; return (vec4i(p) << vec4u(32u - b)) >> vec4u(32u - b); }
fn normalY(p: vec4u) -> vec4i { let b = NB / 2u; return (vec4i(p) << vec4u(32u - 2u * b)) >> vec4u(32u - b); }
struct W { depthMul: vec4f, depthOffset: f32, dx: vec4f, dy: vec4f, cnx: vec4i, cny: vec4i, nmul: f32 }
fn weightOf(w: W, packed: vec4u, o: vec2i) -> vec4f {
  let sd = fma(bitcast<vec4f>(packed), w.depthMul, vec4f(w.depthOffset));
  let err = abs(fma(w.dx, vec4f(f32(o.x)), fma(w.dy, vec4f(f32(o.y)), sd)));
  let nx = normalX(packed) - w.cnx;
  let ny = normalY(packed) - w.cny;
  return exp2(-fma(vec4f(nx * nx + ny * ny), vec4f(w.nmul), err));
}
const OFFSETS = array<vec2i, 6>(vec2i(3, 0), vec2i(6, 0), vec2i(3, 3), vec2i(0, 3), vec2i(0, 6), vec2i(3, -3));
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i((id.xy << vec2u(1u)) | vec2u(1u));
  if (p.x > i32(P.res.x) || p.y > i32(P.res.y)) { return; }
  let dst = array<vec2i, 4>(p + vec2i(-1, 0), p, p + vec2i(0, -1), p - 1);
  let center = gatherP(p);
  var result = vec4f(1.0);
  if (any(center != vec4u(0u))) {
    let cd = bitcast<vec4f>(center);
    let icd = 1.0 / cd;
    var w: W;
    w.depthMul = P.depthSensitivity * icd;
    w.depthOffset = -P.depthSensitivity;
    w.dx = (cd.xxww - cd.yyzz) * icd * P.depthSensitivity;
    w.dy = (cd.wzzw - cd.xyyx) * icd * P.depthSensitivity;
    w.cnx = normalX(center);
    w.cny = normalY(center);
    w.nmul = P.normalSensitivity / f32(1u << (NB / 2u));
    var sum = gatherA(p);
    var total = vec4f(1.0);
    for (var i = 0; i < 6; i++) {
      let o = OFFSETS[i];
      let m = min(weightOf(w, gatherP(p - o), -o), weightOf(w, gatherP(p + o), o));
      total = fma(m, vec4f(2.0), total);
      sum += gatherA(p - o) * m + gatherA(p + o) * m;
    }
    result = select(vec4f(1.0), sum / total, center != vec4u(0u));
  }
  for (var i = 0; i < 4; i++) {
    if (inside(dst[i])) { textureStore(aoOut, dst[i], vec4f(result[i], result[i], result[i], 1.0)); }
  }
}`;

/** Averages with the frames before. Not part of CORTAO. Follows the camera only: see the README for things that move. */
const TEMPORAL = /* wgsl */ `${COMMON}
@group(0) @binding(0) var aoTex: texture_2d<f32>;
@group(0) @binding(1) var packedTex: texture_2d<u32>;
@group(0) @binding(2) var historyIn: texture_2d<f32>;
@group(0) @binding(3) var historyOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var resultOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<storage, read> P: Params;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= P.res.x || id.y >= P.res.y) { return; }
  let p = vec2i(id.xy);
  let depth = bitcast<f32>(textureLoad(packedTex, p, 0).r);
  var result = 1.0;
  if (depth > 0.0) {
    // The filter's taps lie 3 pixels apart, so neighbours share none and a lattice of dots is left. The 3x3 mean fills the gaps.
    var lo = 1.0;
    var hi = 0.0;
    var sum = 0.0;
    var count = 0.0;
    let last = vec2i(P.res) - 1;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let t = clamp(p + vec2i(dx, dy), vec2i(0), last);
        let a = textureLoad(aoTex, t, 0).r;
        lo = min(lo, a);
        hi = max(hi, a);
        if (abs(bitcast<f32>(textureLoad(packedTex, t, 0).r) - depth) < ${f(HISTORY_DEPTH)} * depth) { sum += a; count += 1.0; }
      }
    }
    result = sum / max(count, 1.0);
    if (P.historyValid != 0u) {
      let ndc = (vec2f(id.xy) + 0.5) / vec2f(P.res) * 2.0 - 1.0;
      let q = P.reproject * vec4f(ndc * -P.unproject.zw * depth, depth, 1.0);
      if (q.z > 0.0) {
        let fp = ((q.xy / (q.z * P.prevTan)) * 0.5 + 0.5) * vec2f(P.res) - 0.5;
        let w = fract(fp);
        var old = 0.0;
        var total = 0.0;
        for (var k = 0; k < 4; k++) {
          let o = vec2i(k & 1, k >> 1);
          let t = vec2i(floor(fp)) + o;
          if (any(t < vec2i(0)) || any(t > last)) { continue; }
          let h = textureLoad(historyIn, t, 0).rg;
          if (h.g <= 0.0 || abs(h.g - q.z) > ${f(HISTORY_DEPTH)} * q.z) { continue; } // another surface
          let bw = select(1.0 - w.x, w.x, o.x == 1) * select(1.0 - w.y, w.y, o.y == 1);
          old += h.r * bw;
          total += bw;
        }
        if (total > 0.01) { result = mix(clamp(old / total, lo, hi), result, P.temporal); }
      }
    }
  }
  textureStore(historyOut, p, vec4f(result, depth, 0.0, 1.0));
  textureStore(resultOut, p, vec4f(result, 0.0, 0.0, 1.0));
}`;

/** Fetches the 16-ray lookup table, tables/occluder/24x24x16x16_R16_UINT.bin. */
export async function loadCortaoTable(url: string): Promise<ArrayBuffer> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`CORTAO table: ${response.status} ${url}`);
  const table = await response.arrayBuffer();
  if (table.byteLength !== 24 * 24 * 16 * 2) throw new Error("CORTAO table: expected 24x24x16x16_R16_UINT.bin");
  return table;
}

/** The geometry buffer as CORTAO needs it. SSAO2 profits from the same settings. */
export function enableAoGeometryBuffer(scene: Scene): GeometryBufferRenderer {
  // 32 bits for both depths: the default 16-bit buffer lets far faces show through their neighbours.
  const gbuffer = scene.enableGeometryBufferRenderer(1, Constants.TEXTUREFORMAT_DEPTH32_FLOAT, {
    [GeometryBufferRenderer.DEPTH_TEXTURE_TYPE]: { textureType: Constants.TEXTURETYPE_FLOAT, textureFormat: Constants.TEXTUREFORMAT_RED },
  });
  if (!gbuffer) throw new Error("The geometry buffer is not supported here");
  // Cleared to 0 by default, which reads as "right in front of the eye".
  gbuffer.useSpecificClearForDepthTexture = true;
  (gbuffer as unknown as { _clearDepthColor: { r: number } })._clearDepthColor.r = SKY_DEPTH;
  // Glass, water and clouds would darken what is seen through them.
  gbuffer.renderTransparentMeshes = false;
  return gbuffer;
}

interface Textures { w: number; h: number; packed: RawTexture; raw: RawTexture; ao: RawTexture; history: [RawTexture, RawTexture]; result: RawTexture }

export class Cortao {
  readonly options: CortaoOptions;
  /** How much of the occlusion the materials take, 0 to 1. A uniform: changing it builds no shaders. */
  strength = 1;
  /** Shows the occlusion alone. */
  debug = false;

  private readonly prepass: ComputeShader;
  private readonly main: ComputeShader;
  private readonly filter: ComputeShader;
  private readonly temporal: ComputeShader;
  private readonly lut: StorageBuffer;
  private readonly params: StorageBuffer;
  private readonly data = new ArrayBuffer(PARAM_COUNT * 4);
  private readonly white: RawTexture;
  private textures: Textures | null = null;
  private ran = false;
  private drawn = false;
  private frame = 0;
  private prevView: Matrix | null = null;
  private prevTan: [number, number] = [1, 1];
  private readonly reproject = new Matrix();
  private readonly drawnObserver: Observer<RenderTargetTexture>;
  private readonly runObserver: Observer<Scene>;

  constructor(private readonly scene: Scene, private readonly camera: Camera, table: ArrayBuffer, options: Partial<CortaoOptions> = {}) {
    const engine = scene.getEngine() as WebGPUEngine;
    if (!engine.isWebGPU) throw new Error("CORTAO needs WebGPU");
    if (scene.useRightHandedSystem) throw new Error("This port expects a left-handed scene");
    this.options = { ...CORTAO_DEFAULTS, ...options };
    this.gbuffer = enableAoGeometryBuffer(scene);
    this.lut = new StorageBuffer(engine, table.byteLength);
    this.lut.update(new Uint32Array(table));
    this.params = new StorageBuffer(engine, this.data.byteLength);
    this.white = RawTexture.CreateRGBATexture(new Uint8Array([255, 255, 255, 255]), 1, 1, scene, false, false);

    const shader = (name: string, computeSource: string, names: string[]) =>
      new ComputeShader(name, engine, { computeSource }, { bindingsMapping: Object.fromEntries(names.map((n, binding) => [n, { group: 0, binding }])) });
    this.prepass = shader("cortaoPrepass", PREPASS, ["depthTex", "normalTex", "packedOut", "P"]);
    this.main = shader("cortaoMain", mainPass(this.options.samples), ["packedTex", "normalTex", "lut", "aoOut", "P"]);
    this.filter = shader("cortaoFilter", FILTER, ["packedTex", "aoTex", "aoOut", "P"]);
    this.temporal = shader("cortaoTemporal", TEMPORAL, ["aoTex", "packedTex", "historyIn", "historyOut", "resultOut", "P"]);

    // onAfterRenderTargetsRenderObservable fires twice a frame, first BEFORE the geometry buffer is drawn. Working at that
    // first call uses the last frame's depth, and the occlusion trails every edge by a frame. So wait for the drawing.
    this.drawnObserver = this.gbuffer.getGBuffer().onAfterUnbindObservable.add(() => void (this.drawn = true))!;
    this.runObserver = scene.onAfterRenderTargetsRenderObservable.add(() => {
      if (!this.drawn || scene.activeCamera !== camera) return;
      this.drawn = false;
      this.run();
    })!;
  }

  private readonly gbuffer: GeometryBufferRenderer;

  /** Lets a StandardMaterial or PBR material read the occlusion. Once a material, before it is first drawn. */
  attach(material: Material): void {
    new CortaoMaterialPlugin(material, this);
  }

  /** The occlusion in red, 1 is open. White until there is one, so the materials' shaders never change. */
  get result(): BaseTexture {
    return this.ran && this.textures ? this.textures.result : this.white;
  }

  private run(): void {
    const g = this.gbuffer.getGBuffer().textures;
    const depth = g[this.gbuffer.getTextureIndex(GeometryBufferRenderer.DEPTH_TEXTURE_TYPE)]!;
    const normal = g[this.gbuffer.getTextureIndex(GeometryBufferRenderer.NORMAL_TEXTURE_TYPE)]!;
    const { width: w, height: h } = depth.getSize();
    if (!w || !h) return;
    const t = this.sized(w, h);
    this.frame++;
    this.writeParams(w, h);
    const old = t.history[(this.frame + 1) & 1]!, next = t.history[this.frame & 1]!;

    this.prepass.setTexture("depthTex", depth, false);
    this.prepass.setTexture("normalTex", normal, false);
    this.prepass.setStorageTexture("packedOut", t.packed);
    this.main.setTexture("packedTex", t.packed, false);
    this.main.setTexture("normalTex", normal, false);
    this.main.setStorageBuffer("lut", this.lut);
    this.main.setStorageTexture("aoOut", t.raw);
    this.filter.setTexture("packedTex", t.packed, false);
    this.filter.setTexture("aoTex", t.raw, false);
    this.filter.setStorageTexture("aoOut", t.ao);
    this.temporal.setTexture("aoTex", t.ao, false);
    this.temporal.setTexture("packedTex", t.packed, false);
    this.temporal.setTexture("historyIn", old, false);
    this.temporal.setStorageTexture("historyOut", next);
    this.temporal.setStorageTexture("resultOut", t.result);
    for (const s of [this.prepass, this.main, this.filter, this.temporal]) s.setStorageBuffer("P", this.params);

    const x = Math.ceil(w / 8), y = Math.ceil(h / 8);
    // (dispatch returns false while a shader is still being compiled.)
    const ok = this.prepass.dispatch(x, y) && this.main.dispatch(x, y)
      && this.filter.dispatch(Math.ceil(((w >> 1) + 1) / 8), Math.ceil(((h >> 1) + 1) / 8)) && this.temporal.dispatch(x, y);
    if (ok) this.ran = true;
    else this.prevView = null;
  }

  /** As populate*Parameters in /src/CORTAOParameters.h, from the vertical field of view, with v going up. */
  private writeParams(w: number, h: number): void {
    const o = this.options, temporal = o.temporalBlend < 1;
    const ty = Math.tan(this.camera.fov / 2), tx = ty * (w / h), m = ty * o.maxScreenRadius * 2;
    const u = new Uint32Array(this.data), fl = new Float32Array(this.data);
    u.set([w, h, temporal ? Math.imul(this.frame, 2654435761) >>> 0 : 0]);
    fl[3] = (tx / w) * Math.SQRT2;
    fl.set([o.radius, m / Math.sqrt(m * m + 1), 1 / o.maxSlopeCompensation, o.backfaceThreshold], 4);
    fl.set([2 * tx, 2 * ty, -tx, -ty], 8);
    fl.set([0.5 / tx, 0.5 / ty, -0.5, -0.5], 12);
    fl.set([o.backfaceBoost, o.filterDepthSensitivity, o.filterNormalSensitivity, Math.log2((1 / ty) * h * 0.5) + o.mipBias], 16);
    const view = this.camera.getViewMatrix();
    const valid = temporal && this.prevView !== null;
    if (this.prevView) Matrix.Invert(view).multiplyToRef(this.prevView, this.reproject);
    fl.set(this.reproject.m, 20);
    fl.set([this.prevTan[0], this.prevTan[1], o.temporalBlend], 36);
    u[39] = valid ? 1 : 0;
    this.prevView = view.clone();
    this.prevTan = [tx, ty];
    // Babylon binds storage textures at mip 0 only, so the levels lie in one texture: level 0 at the origin, the others stacked to its right.
    for (let level = 0, y = 0; level < 8; level++) {
      u[40 + level * 2] = level ? w : 0;
      u[41 + level * 2] = y;
      if (level) y += Math.max(h >> level, 1);
    }
    this.params.update(u);
  }

  private sized(w: number, h: number): Textures {
    if (this.textures?.w === w && this.textures.h === h) return this.textures;
    this.disposeTextures();
    const make = (format: number, type: number, width = w) =>
      new RawTexture(null, width, h, format, this.scene, false, false, Constants.TEXTURE_NEAREST_SAMPLINGMODE, type, Constants.TEXTURE_CREATIONFLAG_STORAGE);
    const bytes = () => make(Constants.TEXTUREFORMAT_RGBA, Constants.TEXTURETYPE_UNSIGNED_BYTE);
    const halves = () => make(Constants.TEXTUREFORMAT_RGBA, Constants.TEXTURETYPE_HALF_FLOAT);
    const packed = make(Constants.TEXTUREFORMAT_R_INTEGER, Constants.TEXTURETYPE_UNSIGNED_INTEGER, w + Math.max(w >> 1, 1));
    // `result` is a texture of its own: materials reading the two history textures in turn stalled the GPU process.
    return (this.textures = { w, h, packed, raw: bytes(), ao: bytes(), history: [halves(), halves()], result: halves() });
  }

  private disposeTextures(): void {
    const t = this.textures;
    if (t) for (const x of [t.packed, t.raw, t.ao, ...t.history, t.result]) x.dispose();
    this.textures = null;
    this.ran = false;
    this.prevView = null;
  }

  /** Dispose the materials it is attached to first, or set `strength` to 0 instead. */
  dispose(): void {
    this.gbuffer.getGBuffer().onAfterUnbindObservable.remove(this.drawnObserver);
    this.scene.onAfterRenderTargetsRenderObservable.remove(this.runObserver);
    this.scene.disableGeometryBufferRenderer();
    this.disposeTextures();
    this.lut.dispose();
    this.params.dispose();
    this.white.dispose();
  }
}

/** Dims hemispheric lights and image-based diffuse light by the occlusion, never the sun or lamps. */
class CortaoMaterialPlugin extends MaterialPluginBase {
  constructor(material: Material, private readonly cortao: Cortao) {
    super(material, "Cortao", 200, { CORTAO: false });
    this.doNotSerialize = true;
    this._enable(true);
  }

  override isCompatible(language: ShaderLanguage): boolean {
    return language === ShaderLanguage.WGSL;
  }

  override prepareDefines(defines: MaterialDefines): void {
    // See-through materials would show the occlusion of what stands behind them.
    (defines as unknown as Record<string, boolean>).CORTAO = !this._material.needAlphaBlending();
  }

  override getSamplers(samplers: string[]): void {
    samplers.push("cortaoMap");
  }

  override getUniforms() {
    return { ubo: [{ name: "cortaoInfo", size: 4, type: "vec4" }] };
  }

  override bindForSubMesh(ubo: UniformBuffer, _scene: Scene, engine: AbstractEngine, _subMesh: SubMesh): void {
    ubo.updateFloat4("cortaoInfo", 1 / engine.getRenderWidth(), 1 / engine.getRenderHeight(), this.cortao.strength, this.cortao.debug ? 1 : 0);
    ubo.setTexture("cortaoMap", this.cortao.result);
  }

  override getCustomCode(shaderType: string): Record<string, string> | null {
    if (shaderType !== "fragment") return null;
    const hemispheric = "$0\n#ifdef CORTAO\ninfo.diffuse*=cortaoAo;\n#endif\n";
    const show = (color: string) => `#ifdef CORTAO\nif (uniforms.cortaoInfo.w>0.5) {${color}=vec4f(vec3f(cortaoAo),1.);}\n#endif`;
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: "#ifdef CORTAO\nvar cortaoMapSampler: sampler;\nvar cortaoMap: texture_2d<f32>;\n#endif",
      // (Babylon has already turned position.y for the canvas or a render target: no flip here.)
      CUSTOM_FRAGMENT_MAIN_BEGIN: `#ifdef CORTAO
let cortaoAo=mix(1.,textureSampleLevel(cortaoMap,cortaoMapSampler,fragmentInputs.position.xy*uniforms.cortaoInfo.xy,0.).r,uniforms.cortaoInfo.z);
#endif`,
      // StandardMaterial, then PBR: only the hemispheric light's own term.
      "!info=computeHemisphericLighting\\(.*?\\);": hemispheric,
      "!info\\.diffuse=computeHemisphericDiffuseLighting\\(.*?\\);": hemispheric,
      // PBR: the environment's diffuse light.
      "!finalIrradiance\\*=aoOut\\.ambientOcclusionColor;": "$0\n#ifdef CORTAO\nfinalIrradiance*=cortaoAo;\n#endif\n",
      CUSTOM_FRAGMENT_BEFORE_FRAGCOLOR: show(this._material.getClassName().startsWith("PBR") ? "finalColor" : "color"),
    };
  }
}
