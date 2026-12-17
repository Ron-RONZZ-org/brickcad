// The page's 3D viewer: a model standing on the page itself. The canvas is clear; only the parts and the shadow they
// cast are drawn, so the section's own colour is the paper. Each picture is the mean of several, every one lit from
// another point of the lamp and of the sky, so shadows are soft; while nothing moves it goes on getting finer.
import * as THREE from './vendor/three.module.min.js';

const V3 = THREE.Vector3, M4 = THREE.Matrix4;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const easeOut = (x) => 1 - (1 - x) ** 3;
const frac = (x) => x - Math.floor(x);

// ---------------------------------------------------------------- the file (scripts/site_models.py writes it)
export async function loadModel(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  let b = new Uint8Array(await r.arrayBuffer());
  if (b[0] === 0x1f && b[1] === 0x8b) {
    b = new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  }
  const hl = new DataView(b.buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(b.subarray(4, 4 + hl)));
  const types = { uint16: Uint16Array, int8: Int8Array, uint8: Uint8Array, float32: Float32Array };
  const A = {};
  for (const [name, type, shape, off] of head.arrays) {
    A[name] = new types[type](b.buffer, 4 + hl + off, shape.reduce((x, y) => x * y, 1));
  }
  return new Model(head, A);
}

// a turn about a line with a slide along it, part of the way (s) from pose a to pose b
const _q = new THREE.Quaternion(), _qa = new THREE.Quaternion(), _qb = new THREE.Quaternion();
const _u = new V3(), _t = new V3(), _p = new V3(), _c = new V3(), _one = new V3(1, 1, 1);
const _E = new M4(), _A = new M4();
function screw(w, i, j, s, out) {
  _qa.set(w[i], w[i + 1], w[i + 2], w[i + 3]);
  _qb.set(w[j], w[j + 1], w[j + 2], w[j + 3]);
  _A.compose(_p.set(w[i + 4], w[i + 5], w[i + 6]), _qa, _one);
  _q.copy(_qb).multiply(_qa.clone().invert());
  if (_q.w < 0) _q.set(-_q.x, -_q.y, -_q.z, -_q.w);
  _t.set(w[i + 4], w[i + 5], w[i + 6]).applyQuaternion(_q).negate();
  _t.x += w[j + 4]; _t.y += w[j + 5]; _t.z += w[j + 6];            // the way from a to b is x -> q x + t
  const half = Math.acos(clamp(_q.w, -1, 1));
  if (half < 1e-5) { _E.makeTranslation(_t.x * s, _t.y * s, _t.z * s); return out.multiplyMatrices(_E, _A); }
  _u.set(_q.x, _q.y, _q.z).normalize();
  const along = _u.dot(_t);
  _t.addScaledVector(_u, -along);
  _c.copy(_u).cross(_t).divideScalar(Math.tan(half)).add(_t).multiplyScalar(0.5);      // a point of the line
  _q.setFromAxisAngle(_u, 2 * half * s);
  _p.copy(_c).applyQuaternion(_q).negate().add(_c).addScaledVector(_u, along * s);
  _E.compose(_p, _q, _one);
  return out.multiplyMatrices(_E, _A);
}

const kind = (c) => c[3] < 1 ? (Math.min(c[0], c[1], c[2]) > 0.78 ? 'glass' : 'clear') : c[4] === 'rubber' ? 'rubber' : c[4] === 'chrome' || c[4] === 'metal' || c[4] === 'matte_metallic' ? 'metal' : c[4] === 'pearlescent' ? 'pearl' : 'plastic';
const LOOK = {
  plastic: { roughness: 0.34, metalness: 0 }, rubber: { roughness: 0.75, metalness: 0 },
  metal: { roughness: 0.28, metalness: 0.95 }, pearl: { roughness: 0.4, metalness: 0.45 },
  glass: { roughness: 0.06, metalness: 0, transparent: true, opacity: 0.17, depthWrite: false },
  clear: { roughness: 0.06, metalness: 0, transparent: true, opacity: 0.42, depthWrite: false },
};

export class Model {
  constructor(head, A) {
    this.head = head; this.A = A;
    this.n = A.mat.length / 12;
    const [lo, hi] = head.box;
    this.lo = new V3(lo[0], -head.floor, lo[2]); this.hi = new V3(hi[0], -lo[1], hi[2]);
    this.size = new V3(hi[0] - lo[0], head.floor - lo[1], hi[2] - lo[2]);
    this.radius = this.size.length() / 2;
    this.group = new THREE.Group();
    this.group.rotation.x = Math.PI;                                // LDraw's -y is up
    this.group.position.set(-(lo[0] + hi[0]) / 2, head.floor, (lo[2] + hi[2]) / 2);
    this.colours = head.colours.map((c) => new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace));
    this.motion = head.motions.length ? 0 : -1;
    this.q = 0; this.built = 1; this.xray = false;
    this.pics = this.pictures();
    this.geos = head.meshes.map((m) => this.geometry(m));
    this.schedule();
    this.assemble();
  }

  geometry(m) {
    const p = new Float32Array(m.nv * 3), n = new Float32Array(m.nv * 3), P = this.A.pos, N = this.A.nrm;
    for (let i = 0; i < m.nv; i++) {
      const a = (m.v + i) * 4;
      for (let k = 0; k < 3; k++) { p[i * 3 + k] = m.lo[k] + P[a + k] / 65535 * m.e[k]; n[i * 3 + k] = N[a + k] / 127; }
    }
    const pos = new THREE.BufferAttribute(p, 3), nrm = new THREE.BufferAttribute(n, 3);
    const idx = new THREE.BufferAttribute(this.A.idx.slice(m.i, m.i + m.ni), 1);
    return m.groups.map(([, start, count]) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', pos); g.setAttribute('normal', nrm); g.setIndex(idx); g.setDrawRange(start, count);
      return g;
    });
  }

  // stickers and prints, each with its picture
  pictures() {
    let at = 0;
    return (this.head.pics || []).map((n) => {
      const t = new THREE.Texture(); t.colorSpace = THREE.SRGBColorSpace; t.flipY = false; t.anisotropy = 8; t.generateMipmaps = true;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      const blob = new Blob([this.A.pics.slice(at, at + n)], { type: 'image/png' }); at += n;
      createImageBitmap(blob).then((im) => { t.image = im; t.needsUpdate = true; this.onPicture?.(); });
      return t;
    });
  }
  printed(m) {
    return (m.tex || []).map(([pic, start, count]) => {
      const g = new THREE.BufferGeometry(), p = this.A.tpos.slice(start * 3, (start + count) * 3);
      g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setAttribute('uv', new THREE.BufferAttribute(this.A.tuv.slice(start * 2, (start + count) * 2), 2));
      g.computeVertexNormals();
      return { g, pic };
    });
  }

  // which parts go into which drawn batch: one for each shape, each colour group of it and each kind of plastic
  assemble() {
    for (const c of [...this.group.children]) { this.group.remove(c); c.material.dispose(); c.dispose?.(); }
    this.batches = [];
    const by = new Map(), { inst } = this.A, body = this.motion >= 0 ? this.A[`body${this.motion}`] : null;
    for (let i = 0; i < this.n; i++) {
      const mesh = inst[i * 3], col = inst[i * 3 + 1], M = this.head.meshes[mesh], still = this.xray && (!body || body[i] === 255);
      M.groups.forEach(([gc], g) => {
        const c = gc < 0 ? col : gc, k = kind(this.head.colours[c]), key = `${mesh}/${g}/${k}/${still}`;
        if (!by.has(key)) by.set(key, { mesh, g, k, still, list: [], cols: [] });
        const b = by.get(key); b.list.push(i); b.cols.push(c);
      });
    }
    for (const b of by.values()) {
      const look = b.still ? { roughness: 1, transparent: true, opacity: 0.07, depthWrite: false } : LOOK[b.k];
      const mat = new THREE.MeshStandardMaterial({ ...look, side: this.head.meshes[b.mesh].double ? THREE.DoubleSide : THREE.FrontSide });
      const im = new THREE.InstancedMesh(this.geos[b.mesh][b.g], mat, b.list.length);
      im.frustumCulled = false; im.castShadow = !b.still && b.k !== 'clear' && b.k !== 'glass'; im.receiveShadow = !b.still;
      b.cols.forEach((c, n) => im.setColorAt(n, b.still ? new THREE.Color(0x0c1a2e) : this.colours[c]));
      im.renderOrder = b.still ? 3 : b.k === 'clear' || b.k === 'glass' ? 2 : 1;
      this.group.add(im); this.batches.push({ im, list: b.list });
    }
    this.prints ??= this.head.meshes.map((m) => this.printed(m));
    const where = this.prints.map(() => []);
    for (let i = 0; i < this.n; i++) if (this.prints[inst[i * 3]].length && !(this.xray && (!body || body[i] === 255))) where[inst[i * 3]].push(i);
    where.forEach((list, m) => {
      if (list.length) for (const { g, pic } of this.prints[m]) {
        const im = new THREE.InstancedMesh(g, new THREE.MeshStandardMaterial({ map: this.pics[pic], transparent: true, roughness: 0.4, side: THREE.DoubleSide }), list.length);
        im.frustumCulled = false; im.receiveShadow = true; im.renderOrder = 2;
        this.group.add(im); this.batches.push({ im, list });
      }
    });
    const rods = this.rods();
    this.rodMesh = null;
    if (rods.length) {
      const most = Math.max(...this.head.motions.map((m) => m.rods ? Math.max(...m.rods.map((f) => f.length)) : 0), rods.length);
      this.rodMesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 8), new THREE.MeshStandardMaterial({ color: 0x14161a, roughness: 0.8 }), most);
      this.rodMesh.frustumCulled = false; this.rodMesh.castShadow = true;
      this.group.add(this.rodMesh);
    }
    this.place();
  }

  setMotion(k) { if (k !== this.motion) { this.motion = k; this.q = 0; this.assemble(); } }
  setXray(on) { if (on !== this.xray) { this.xray = on; this.assemble(); } }
  get range() { return this.head.motions[this.motion].range; }

  // when each unit starts on its way and when it is in, in shares of the whole building time
  schedule() {
    const { steps, units } = this.head, at = new Float32Array(units.length), till = new Float32Array(units.length);
    let t = 0; this.stepEnd = [];
    for (const st of steps) {
      const gap = Math.max(0.05, Math.min(0.5, 2.6 / st.length));
      st.forEach((u, k) => { at[u] = t + k * gap; till[u] = at[u] + 1; });
      t += (st.length - 1) * gap + 1; this.stepEnd.push(t); t -= 0.35;
    }
    const total = this.stepEnd[this.stepEnd.length - 1] || 1;
    for (let u = 0; u < units.length; u++) { at[u] /= total; till[u] /= total; }
    this.stepEnd = this.stepEnd.map((x) => x / total);
    this.at = at; this.till = till;
  }
  stepAt(p) { let k = 0; while (k < this.stepEnd.length && this.stepEnd[k] <= p + 1e-6) k++; return k; }

  rods() {
    const m = this.head.motions[this.motion];
    if (!m || !m.rods) return this.head.strings || [];
    const { k, s } = this.frame(), a = m.rods[k], b = m.rods[Math.min(k + 1, m.rods.length - 1)];
    return a.length === b.length ? a.map((r, i) => r.map((x, j) => x + (b[i][j] - x) * s)) : a;
  }
  frame() {
    const q = this.head.motions[this.motion].q;
    let a = 0, b = q.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (q[m] <= this.q) a = m; else b = m; }
    return { k: a, s: clamp((this.q - q[a]) / Math.max(q[b] - q[a], 1e-9)) };
  }

  // every part where it belongs at this point of the motion and of the building
  place() {
    const { mat, inst } = this.A, m = this.motion >= 0 ? this.head.motions[this.motion] : null;
    const body = m && this.A[`body${this.motion}`], first = m && this.A[`first${this.motion}`], way = m && this.A[`way${this.motion}`];
    const D = [];
    if (m) {
      const { k, s } = this.frame(), F = m.q.length;
      for (let b = 0; b < m.bodies; b++) D.push(screw(way, (b * F + k) * 7, (b * F + Math.min(k + 1, F - 1)) * 7, s, new M4()));
    }
    const X = new M4(), p = this.built, lift = this.radius * 0.5 + 60;
    for (const { im, list } of this.batches) {
      list.forEach((i, n) => {
        const moves = body && body[i] !== 255, a = moves ? first : mat, o = i * 12;
        X.set(a[o], a[o + 1], a[o + 2], a[o + 3], a[o + 4], a[o + 5], a[o + 6], a[o + 7], a[o + 8], a[o + 9], a[o + 10], a[o + 11], 0, 0, 0, 1);
        if (moves) X.premultiply(D[body[i]]);
        if (p < 1) {
          const u = inst[i * 3 + 2], f = clamp((p - this.at[u]) / (this.till[u] - this.at[u])), d = this.head.units[u];
          if (f <= 0) X.makeScale(0, 0, 0);
          else if (f < 1) {
            // down in an arc to where it goes in from, then in along the way the kernel found
            const down = 1 - easeOut(clamp(f / 0.72)), into = 1 - clamp((f - 0.55) / 0.45) ** 2 * (3 - 2 * clamp((f - 0.55) / 0.45)), far = 46 * into;
            const s = clamp(f / 0.16), e = X.elements;
            e[12] += d[0] * far + down * lift * 0.35; e[13] += d[1] * far - down * lift; e[14] += d[2] * far - down * lift * 0.2;
            if (s < 1) X.scale(_one.clone().multiplyScalar(s));
          }
        }
        im.setMatrixAt(n, X);
      });
      im.instanceMatrix.needsUpdate = true;
    }
    if (this.rodMesh) {
      const rods = p < 1 ? [] : this.rods(), up = new V3(0, 1, 0), a = new V3(), b = new V3(), q = new THREE.Quaternion();
      this.rodMesh.count = rods.length;
      rods.forEach((r, n) => {
        a.set(r[0], r[1], r[2]); b.set(r[3], r[4], r[5]);
        const mid = a.clone().add(b).multiplyScalar(0.5), d = b.sub(a), l = d.length() || 1e-3;
        this.rodMesh.setMatrixAt(n, X.compose(mid, q.setFromUnitVectors(up, d.divideScalar(l)), new V3(r[6], l, r[6])));
      });
      this.rodMesh.instanceMatrix.needsUpdate = true;
    }
  }
}

// ---------------------------------------------------------------- the stage
const KEY = 0.6;                          // the lamp's share of the light on the paper; the rest is the sky's
const DONE = 72;                          // pictures to a finished one

function studio(renderer) {               // what the plastic mirrors: a big lamp, two strips and a pale room
  const s = new THREE.Scene(), box = new THREE.BoxGeometry();
  const room = new THREE.Mesh(new THREE.SphereGeometry(40, 24, 16), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.62, 0.63, 0.65), side: THREE.BackSide }));
  s.add(room);
  const lamp = (x, y, z, w, h, e) => { const m = new THREE.Mesh(box, new THREE.MeshBasicMaterial({ color: new THREE.Color(e, e, e) })); m.position.set(x, y, z); m.scale.set(w, h, 0.1); m.lookAt(0, 0, 0); s.add(m); };
  lamp(-14, 16, 14, 11, 11, 5); lamp(20, 8, 6, 4, 12, 2.6); lamp(2, 18, -16, 18, 4, 3.2);
  const floor = new THREE.Mesh(new THREE.CircleGeometry(38, 32), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.5, 0.48, 0.45) }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -6; s.add(floor);
  const g = new THREE.PMREMGenerator(renderer), t = g.fromScene(s, 0.02).texture;
  g.dispose();
  return t;
}

export class Stage {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.o = { yaw: 30, pitch: 14, fov: 24, room: 1.15, dx: 0, dy: 0, turnable: true, ...opts };
    this.yaw = this.o.yaw; this.pitch = this.o.pitch; this.zoom = 1;
    const r = this.r = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: false, powerPreference: 'high-performance' });
    r.setClearColor(0, 0); r.autoClear = false; r.outputColorSpace = THREE.LinearSRGBColorSpace;
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap;
    this.scene = new THREE.Scene(); this.scene.environment = studio(r); this.scene.environmentIntensity = 0.62;
    this.cam = new THREE.PerspectiveCamera(this.o.fov, 1, 1, 100);
    const small = Math.min(innerWidth, innerHeight) < 600;
    this.lights = ['key', 'sky'].map(() => {
      const l = new THREE.DirectionalLight(0xffffff, 1); l.castShadow = true;
      l.shadow.mapSize.setScalar(small ? 1024 : 2048); l.shadow.normalBias = 0.6; l.shadow.bias = -0.0004;
      this.scene.add(l, l.target); return l;
    });
    this.floor = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.paper());
    this.floor.rotation.x = -Math.PI / 2; this.floor.receiveShadow = true; this.floor.renderOrder = -1; this.scene.add(this.floor);
    const rt = (samples) => new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples, depthBuffer: samples > 0 });
    this.one = rt(4); this.sum = rt(0);
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
    this.qs = new THREE.Scene(); this.qs.add(this.quad); this.qc = new THREE.Camera();
    const vs = 'varying vec2 v; void main() { v = uv; gl_Position = vec4(position.xy, 0., 1.); }';
    this.add = new THREE.ShaderMaterial({ uniforms: { t: { value: this.one.texture }, f: { value: 1 } }, vertexShader: vs, depthTest: false, depthWrite: false, transparent: true,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor,
      fragmentShader: 'varying vec2 v; uniform sampler2D t; uniform float f; void main() { gl_FragColor = min(texture2D(t, v * f), vec4(8.)); }' });
    this.show = new THREE.ShaderMaterial({ uniforms: { t: { value: this.sum.texture }, n: { value: 1 }, f: { value: 1 } }, vertexShader: vs, depthTest: false, depthWrite: false,
      blending: THREE.NoBlending,
      fragmentShader: `varying vec2 v; uniform sampler2D t; uniform float n, f;
        void main() { vec4 c = texture2D(t, v * f) / n; float a = clamp(c.a, 0., 1.); vec3 x = c.rgb / max(a, 1e-4);
          x = mix(x, .72 + .28 * tanh((x - .72) / .28), step(.72, x));
          x = mix(1.055 * pow(max(x, 0.), vec3(1. / 2.4)) - .055, x * 12.92, vec3(lessThan(x, vec3(.0031308))));
          gl_FragColor = vec4(x * a, a); }` });
    this.k = 0; this.seen = false; this.per = this.per0 = small ? 2 : 4; this.most = this.per0 + 3; this.slow = 0; this.well = 0; this.f = 1; this.low = 1;
    new IntersectionObserver((e) => { this.seen = e[e.length - 1].isIntersecting; if (this.seen) this.wake(); }, { rootMargin: '80px' }).observe(canvas);
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.lost = true; });
    canvas.addEventListener('webglcontextrestored', () => { this.lost = false; this.scene.environment = studio(this.r); this.touch(); });
    if (this.o.turnable) this.drag();
  }

  // the paper: nothing of it is drawn but how much of the light on it is kept off
  paper() {
    const m = new THREE.ShadowMaterial({ color: 0x000000, opacity: 0.62 });
    m.onBeforeCompile = (s) => {
      const pars = THREE.ShaderChunk.shadowmask_pars_fragment.replace(/shadow \*= (receiveShadow \? getShadow\( directionalShadowMap\[ i \][^;]*);/,
        `shadow -= ( UNROLLED_LOOP_INDEX == 0 ? ${KEY.toFixed(2)} : ${(1 - KEY).toFixed(2)} ) * ( 1.0 - ( $1 ) );`);
      s.fragmentShader = s.fragmentShader.replace('#include <shadowmask_pars_fragment>', pars);
    };
    return m;
  }

  setModel(model) {
    if (this.model) this.scene.remove(this.model.group);
    this.model = model; model.onPicture = () => { if (this.model === model) this.touch(); }; this.scene.add(model.group);
    const R = model.radius;
    this.floor.scale.setScalar(R * 14);
    for (const l of this.lights) {
      const c = l.shadow.camera; c.left = c.bottom = -R * 1.25; c.right = c.top = R * 1.25; c.near = R * 2; c.far = R * 10; c.updateProjectionMatrix();
      l.target.position.set(0, model.size.y * 0.42, 0); l.target.updateMatrixWorld();
    }
    const tris = model.batches.reduce((n, { im, list }) => n + list.length * Math.min(im.geometry.drawRange.count, im.geometry.index ? im.geometry.index.count : im.geometry.attributes.position.count) / 3, 0);
    this.per = Math.max(1, Math.min(this.per0, Math.round(2.6e6 / (tris * 3)))); this.most = this.per0 + 3; this.slow = 0.016; this.low = 1;
    this.fit(); this.touch();
  }

  resize() {
    const b = this.canvas.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.round(b.width * d)), h = Math.max(2, Math.round(b.height * d));
    if (w === this.w && h === this.h) return;
    this.w = w; this.h = h;
    this.r.setPixelRatio(1); this.r.setSize(w, h, false); this.one.setSize(w, h); this.sum.setSize(w, h);
    this.o.onResize?.(this, b.width, b.height);
    this.fit(); this.touch();
  }

  // the nearest the camera stands with the whole model in the picture
  fit() {
    if (!this.model || !this.w) return;
    const { size } = this.model, asp = this.w / this.h, ty = Math.tan(this.o.fov * Math.PI / 360);
    const wide = this.o.wide || 1, tall = this.o.tall || 1;         // the part of the canvas the model may take
    const eye = new V3(), right = new V3(), up = new V3();
    let dist = 0; this.aim = new V3(0, size.y * 0.5, 0);
    // for every way the model can be turned, so it does not grow and shrink while it is
    for (let yaw = 0; yaw < 360; yaw += 30) {
      const y = yaw * Math.PI / 180, p = this.o.pitch * Math.PI / 180;
      eye.set(Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p)); right.set(Math.cos(y), 0, -Math.sin(y)); up.crossVectors(eye, right);
      for (const sx of [-0.5, 0.5]) for (const sy of [-0.5, 0.5]) for (const sz of [-0.5, 0.5]) {
        const c = new V3(size.x * sx, size.y * sy, size.z * sz), z = c.dot(eye);
        dist = Math.max(dist, z + Math.abs(c.dot(right)) / (ty * asp * wide), z + Math.abs(c.dot(up)) / (ty * tall));
      }
    }
    this.dist = dist * this.o.room;
  }

  touch() { this.k = 0; this.wake(); }
  wake() { if (!this.raf && this.seen) this.raf = requestAnimationFrame((t) => this.tick(t)); }

  tick(t) {
    this.raf = 0;
    if (!this.seen || this.lost || !this.model || !this.w) return;
    const gl = this.r.getContext();
    if (this.fence) {                                                // the last picture is still being drawn: no queue of them
      if (gl.getSyncParameter(this.fence, gl.SYNC_STATUS) !== gl.SIGNALED) { this.wake(); return; }
      gl.deleteSync(this.fence); this.fence = null;
    }
    const dt = Math.min(0.1, (t - (this.last ?? t)) / 1000); this.last = t;
    const moving = this.o.onFrame?.(dt, this) === true;
    if (moving) this.k = 0;
    // as many pictures a frame as this machine draws in time
    if (moving && dt > 0) { this.slow = this.slow * 0.9 + dt * 0.1; 
      if (this.slow > 0.034 && this.per === 1 && this.low === 1) { this.low = 0.6; this.slow = 0.018; }
      if (this.slow > 0.028 && this.per > 1) { this.most = this.per = this.per - 1; this.slow = 0.018; this.well = 0; } else if (this.slow < 0.019 && ++this.well > 45 && this.per < this.most) { this.per++; this.well = 0; } }
    if (this.k === 0) this.f = moving ? this.low : 1;
    const n = this.k === 0 ? this.per : Math.min(this.per, 4);
    for (let i = 0; i < n && this.k < DONE; i++) this.sample(this.k++);
    this.show.uniforms.n.value = this.k; this.show.uniforms.f.value = this.f; this.quad.material = this.show;
    this.r.setRenderTarget(null); this.r.clear(); this.r.render(this.qs, this.qc);
    this.fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); gl.flush();
    if (moving || this.k < DONE) this.wake(); else this.last = undefined;
  }

  sample(k) {
    const R = this.model.radius, a = (k + 0.5) * 0.7548776662, b = (k + 0.5) * 0.5698402910, [key, sky] = this.lights;
    const u = frac(a) - 0.5, v = frac(b) - 0.5, base = (this.o.yaw - 42) * Math.PI / 180, el = 46 * Math.PI / 180;
    const az = base + u * 0.36, e = el + v * 0.34;
    key.position.set(Math.sin(az) * Math.cos(e), Math.sin(e), Math.cos(az) * Math.cos(e)).multiplyScalar(R * 6).add(key.target.position);
    key.intensity = Math.PI * 0.86;
    const h = k < 8 ? 0.04 + 0.055 * k : frac(a + 0.31), ph = 2 * Math.PI * frac(b * 2.3 + 0.17), ce = Math.sqrt(1 - h * 0.93);          // more from above than from the side - the first few most of all, for what moves
    const se = Math.sqrt(1 - ce * ce);
    sky.position.set(Math.cos(ph) * se, ce, Math.sin(ph) * se).multiplyScalar(R * 6).add(sky.target.position);
    sky.intensity = Math.PI * 0.46;
    const y = this.yaw * Math.PI / 180, p = this.pitch * Math.PI / 180, c = this.cam, d = this.dist / this.zoom;
    c.aspect = this.w / this.h; c.near = Math.max(1, d - R * 3); c.far = d + R * 9; c.updateProjectionMatrix();
    c.position.set(Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p)).multiplyScalar(d).add(this.aim); c.lookAt(this.aim);
    const e2 = c.projectionMatrix.elements;                          // the lens shifted: the model beside the words, and a little each time
    e2[8] += -2 * this.o.dx + (frac(a * 1.7) - 0.5) * 2 / this.w; e2[9] += 2 * this.o.dy + (frac(b * 1.3) - 0.5) * 2 / this.h;
    c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
    // the first few shadows are blurred wide, so that what moves has no row of hard edges; what rests has 64 sharp ones over them
    key.shadow.radius = k < 8 ? 5 : 1.2; sky.shadow.radius = k < 8 ? 16 : 2;
    if (k === 0) for (const t of [this.one, this.sum]) t.viewport.set(0, 0, Math.round(this.w * this.f), Math.round(this.h * this.f));
    this.r.setRenderTarget(this.one); this.r.clear(); this.r.render(this.scene, c);
    this.r.setRenderTarget(this.sum); if (k === 0) this.r.clear();
    this.add.uniforms.f.value = this.f; this.quad.material = this.add; this.r.render(this.qs, this.qc);
  }

  drag() {
    const c = this.canvas; c.style.touchAction = 'pan-y'; c.style.cursor = 'grab';
    let on = null;
    c.addEventListener('pointerdown', (e) => { if (e.button) return; on = [e.clientX, e.clientY, this.yaw, this.pitch]; c.setPointerCapture(e.pointerId); c.style.cursor = 'grabbing'; });
    c.addEventListener('pointermove', (e) => {
      if (!on) return;
      this.yaw = on[2] - (e.clientX - on[0]) * 0.4; this.pitch = clamp(on[3] + (e.clientY - on[1]) * 0.25, 2, 78); this.touch();
    });
    const off = () => { on = null; c.style.cursor = 'grab'; };
    c.addEventListener('pointerup', off); c.addEventListener('pointercancel', off);
  }
}
