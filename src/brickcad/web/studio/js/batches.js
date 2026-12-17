// The parts drawn in batches: every part of one shape and colour is one instanced draw - an 8,000-part street of
// 230 kinds of part was 9,000 meshes, each a draw call of its own, for every frame.
//
// Each part keeps its own mesh, where it always was: the replay moves and shows them, a motion turns them, picking
// and the outline find them. Those meshes are only not drawn - they are on a layer the camera does not draw - and
// before a frame the batches take every one's place, and whether it is shown, from them. What a batch would not
// draw just as well stays a mesh drawn by itself: parts drawn see-through by blending (the instructions look's),
// printed ones, a shape and colour there is only one of - and a part outlined (picked, on its way in, the step's new parts), which the outline has to find
// in front of everything else.
//
// Glass - see-through plastic, drawn with transmission - is batched too (a campus of 375,000 parts had 5,416 window
// panes, each a draw call of its own, and the scene drawn again behind them: 11,500 draw calls a frame, round 36).
// Its batch stands scaled as the parts' own meshes stand (LDraw units to millimetres): the thickness light goes
// through is the part's own thickness scaled by where it stands, and so it stays.
import * as THREE from 'three';
import { MeshBVH } from 'three-mesh-bvh';

export const PART_LAYER = 1;
const ALONE = 1 << 0, BATCHED = 1 << PART_LAYER;      // (layer masks)
const _frustum = new THREE.Frustum(), _m4 = new THREE.Matrix4();

// While the view moves round a huge scene, the parts far from the camera are drawn with coarse copies of their
// shapes: a campus of 375,000 parts is 300 million triangles a frame, a third of a second on the GPU for every frame
// of a turn (round 36). Far enough away a coarse copy looks as the part does - its surface stands no more than
// COARSE_PX pixel from the part's own on the screen; nearer than that, a part keeps its own shape while the view
// moves (those in view: each frame, the parts near the camera and in front of it). Once the view is still,
// every part has its own shape again. (Round 36 first drew every part coarse while the view moved, the near ones
// too: close up, a brick went out of shape as soon as the view was turned - and came back when it stopped.)
//
// The copy gathers the shape's corners into cells COARSE_CELL LDU across and puts each cell's corners at one point:
// the one nearest, in least squares, to the planes of the faces they were on, each plane weighed by its face's area
// (vertex clustering with quadrics) - a box's corner, where three of its faces meet, stays where it was, and a face
// stays in its plane; only what is smaller than a cell is gathered (a stud's round becomes a few flat sides). Each
// corner keeps the way the part's own surface faced there, so the copy is lit as the part is. How far apart the two
// surfaces are, at most, is the copy's error (a brick's: 2 to 4 LDU): it sets how near the camera a part may be and
// still be drawn coarse - on a campus seen whole, none is that near; from a building's doorway, the street round it.
// Only a scene of more than COARSE_FROM parts in batches has coarse copies at all.
export const COARSE_FROM = 40000;
const COARSE_CELL = 6;
export const COARSE_PX = 1;                 // (CSS pixels)

// the eigenvalues and eigenvectors (V's columns) of a symmetric 3 x 3 matrix [a00, a01, a02, a11, a12, a22]: Jacobi
function eig3(q) {
  const A = [[q[0], q[1], q[2]], [q[1], q[3], q[4]], [q[2], q[4], q[5]]];
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 16; sweep++) {
    const off = A[0][1] * A[0][1] + A[0][2] * A[0][2] + A[1][2] * A[1][2];
    const on = A[0][0] * A[0][0] + A[1][1] * A[1][1] + A[2][2] * A[2][2];
    if (!(off > 1e-24 * on)) break;
    for (const [p, r] of [[0, 1], [0, 2], [1, 2]]) {
      if (A[p][r] === 0) continue;
      const th = (A[r][r] - A[p][p]) / (2 * A[p][r]);
      const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) { const x = A[k][p], y = A[k][r]; A[k][p] = c * x - s * y; A[k][r] = s * x + c * y; }
      for (let k = 0; k < 3; k++) { const x = A[p][k], y = A[r][k]; A[p][k] = c * x - s * y; A[r][k] = s * x + c * y; }
      for (let k = 0; k < 3; k++) { const x = V[k][p], y = V[k][r]; V[k][p] = c * x - s * y; V[k][r] = s * x + c * y; }
    }
  }
  return { w: [A[0][0], A[1][1], A[2][2]], V };
}

// the coarse copy of a geometry (indexed, positions and normals): a triangle whose corners fall in fewer than three
// cells goes, and so does one that gathering its corners turned more than 60 degrees from the way it faced; one vertex
// for each cell and way its corners faced (normal); userData.err - how far its surface is from the geometry's (LDU)
export function coarsen(geo, cell = COARSE_CELL) {
  const it = coarsening(geo, cell);
  for (;;) { const r = it.next(); if (r.done) return r.value; }
}

// the same, a step at a time (a generator: the page made to wait no more than a step - a 32 x 32 baseplate's copy
// is 49,000 triangles to search, a sixth of a second in one go)
function* coarsening(geo, cell = COARSE_CELL) {
  const P = geo.attributes.position.array, I = geo.index ? geo.index.array : null;
  const N = geo.attributes.normal ? geo.attributes.normal.array : null;
  const nv = P.length / 3, nt = I ? I.length / 3 : nv / 3;
  const v = (t, j) => (I ? I[3 * t + j] : 3 * t + j);
  if (!geo.boundingBox) geo.computeBoundingBox();
  const lo = geo.boundingBox.min, hi = geo.boundingBox.max;
  const nx = Math.floor((hi.x - lo.x) / cell) + 2, ny = Math.floor((hi.y - lo.y) / cell) + 2;
  const cellOf = new Int32Array(nv).fill(-1), ids = new Map();
  // each cell: its corners' sum and count, the box round them, and the quadric of the planes they were on
  // (a00 a01 a02 a11 a12 a22, b0 b1 b2: sum of area * n n' and of area * n d over the faces, n.x + d = 0 their planes)
  const sum = [], cnt = [], bx = [], Q = [];
  const at = (i) => {
    let c = cellOf[i];
    if (c >= 0) return c;
    const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
    const key = (Math.floor((z - lo.z) / cell) * ny + Math.floor((y - lo.y) / cell)) * nx + Math.floor((x - lo.x) / cell);
    c = ids.get(key);
    if (c === undefined) {
      c = cnt.length; ids.set(key, c);
      sum.push(0, 0, 0); cnt.push(0); bx.push(x, y, z, x, y, z); Q.push(0, 0, 0, 0, 0, 0, 0, 0, 0);
    }
    sum[3 * c] += x; sum[3 * c + 1] += y; sum[3 * c + 2] += z; cnt[c] += 1;
    const b = 6 * c;
    if (x < bx[b]) bx[b] = x; if (y < bx[b + 1]) bx[b + 1] = y; if (z < bx[b + 2]) bx[b + 2] = z;
    if (x > bx[b + 3]) bx[b + 3] = x; if (y > bx[b + 4]) bx[b + 4] = y; if (z > bx[b + 5]) bx[b + 5] = z;
    cellOf[i] = c;
    return c;
  };
  const tri = [], face = [];
  for (let t = 0; t < nt; t++) {
    const i0 = v(t, 0), i1 = v(t, 1), i2 = v(t, 2);
    const a = at(i0), b = at(i1), c = at(i2);
    // (the face's plane: its normal, and its area as its weight)
    const ax = P[3 * i0], ay = P[3 * i0 + 1], az = P[3 * i0 + 2];
    const ux = P[3 * i1] - ax, uy = P[3 * i1 + 1] - ay, uz = P[3 * i1 + 2] - az;
    const wx = P[3 * i2] - ax, wy = P[3 * i2 + 1] - ay, wz = P[3 * i2 + 2] - az;
    let n0 = uy * wz - uz * wy, n1 = uz * wx - ux * wz, n2 = ux * wy - uy * wx;
    const len = Math.hypot(n0, n1, n2);
    if (!(len > 0)) continue;
    n0 /= len; n1 /= len; n2 /= len;
    const area = len / 2, d = -(n0 * ax + n1 * ay + n2 * az);
    for (const k of (a === b ? (b === c ? [a] : [a, c]) : (a === c || b === c ? [a, b] : [a, b, c]))) {
      const q = 9 * k;
      Q[q] += area * n0 * n0; Q[q + 1] += area * n0 * n1; Q[q + 2] += area * n0 * n2;
      Q[q + 3] += area * n1 * n1; Q[q + 4] += area * n1 * n2; Q[q + 5] += area * n2 * n2;
      Q[q + 6] += area * n0 * d; Q[q + 7] += area * n1 * d; Q[q + 8] += area * n2 * d;
    }
    if (a === b || b === c || a === c) continue;
    tri.push(i0, i1, i2);
    face.push(n0, n1, n2);
  }
  // each cell's point: from the middle of its corners, as far as the planes fix it (directions they leave free -
  // along a face, along an edge - stay at the middle), kept within the box round its corners
  const M = new Float32Array(sum.length);
  for (let c = 0; c < cnt.length; c++) {
    const m0 = sum[3 * c] / cnt[c], m1 = sum[3 * c + 1] / cnt[c], m2 = sum[3 * c + 2] / cnt[c];
    const q = Q.slice(9 * c, 9 * c + 9);
    const g0 = q[0] * m0 + q[1] * m1 + q[2] * m2 + q[6];
    const g1 = q[1] * m0 + q[3] * m1 + q[4] * m2 + q[7];
    const g2 = q[2] * m0 + q[4] * m1 + q[5] * m2 + q[8];
    const { w, V } = eig3(q);
    const top = Math.max(w[0], w[1], w[2]);
    let x = m0, y = m1, z = m2;
    for (let k = 0; k < 3; k++) {
      if (!(w[k] > 1e-3 * top)) continue;
      const s = (V[0][k] * g0 + V[1][k] * g1 + V[2][k] * g2) / w[k];
      x -= s * V[0][k]; y -= s * V[1][k]; z -= s * V[2][k];
    }
    const b = 6 * c;
    M[3 * c] = Math.min(Math.max(x, bx[b]), bx[b + 3]);
    M[3 * c + 1] = Math.min(Math.max(y, bx[b + 1]), bx[b + 4]);
    M[3 * c + 2] = Math.min(Math.max(z, bx[b + 2]), bx[b + 5]);
  }
  // (a corner: its cell's point, facing as the part's own surface did there - one vertex for each)
  const pos = [], nrm = [], idx = [], vid = new Map(), seen = new Set();
  const vert = (i, f) => {
    const c = cellOf[i];
    const x = N ? N[3 * i] : face[f], y = N ? N[3 * i + 1] : face[f + 1], z = N ? N[3 * i + 2] : face[f + 2];
    const key = c * 1030301 + (Math.round(x * 50) + 50) * 10201 + (Math.round(y * 50) + 50) * 101 + Math.round(z * 50) + 50;
    let id = vid.get(key);
    if (id === undefined) {
      id = pos.length / 3;
      vid.set(key, id);
      pos.push(M[3 * c], M[3 * c + 1], M[3 * c + 2]);
      nrm.push(x, y, z);
    }
    return id;
  };
  for (let q = 0, f = 0; q < tri.length; q += 3, f += 3) {
    let i0 = tri[q], i1 = tri[q + 1], i2 = tri[q + 2];
    let a = cellOf[i0], b = cellOf[i1], c = cellOf[i2];
    const e1x = M[3 * b] - M[3 * a], e1y = M[3 * b + 1] - M[3 * a + 1], e1z = M[3 * b + 2] - M[3 * a + 2];
    const e2x = M[3 * c] - M[3 * a], e2y = M[3 * c + 1] - M[3 * a + 1], e2z = M[3 * c + 2] - M[3 * a + 2];
    const k0 = e1y * e2z - e1z * e2y, k1 = e1z * e2x - e1x * e2z, k2 = e1x * e2y - e1y * e2x;
    const len = Math.hypot(k0, k1, k2);
    if (!(len > 1e-6)) continue;
    let dot = (k0 * face[f] + k1 * face[f + 1] + k2 * face[f + 2]) / len;
    // (turned over by the gathering - a face of a thin wall gathered onto the other face's cells: turned back)
    if (dot < 0) { let s = b; b = c; c = s; s = i1; i1 = i2; i2 = s; dot = -dot; }
    if (dot < 0.5) continue;
    // (one of each: the same three cells the same way round)
    const r = a < b && a < c ? [a, b, c] : b < c ? [b, c, a] : [c, a, b];
    const key = `${r[0]},${r[1]},${r[2]}`;
    if (seen.has(key)) continue;
    seen.add(key);
    idx.push(vert(i0, f), vert(i1, f), vert(i2, f));
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
  g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(nrm), 3));
  g.setIndex(new THREE.BufferAttribute(pos.length / 3 > 65535 ? new Uint32Array(idx) : new Uint16Array(idx), 1));
  g.computeBoundingSphere();
  // (how far apart the two surfaces are, at most, both ways - how far a corner went is no measure of it: most slid
  // along their own faces, a brick's 8.7 LDU where its surface moved 2)
  g.userData.err = Math.max(yield* gap(geo, g), yield* gap(g, geo));
  return g;
}

// how far, at most, a geometry's surface stands from another's: from each of its corners and each of its triangles'
// middles to the nearest point of the other (found with three-mesh-bvh; a search that finds a point nearer than the
// furthest so far stops there)
function* gap(from, to) {
  const bvh = new MeshBVH(to, { indirect: true, setBoundingBox: false });
  yield;
  const P = from.attributes.position.array, I = from.index ? from.index.array : null;
  const n = I ? I.length : P.length / 3, p = new THREE.Vector3(), hit = { point: new THREE.Vector3() };
  let worst = 0, probes = 0;
  const probe = () => {
    const r = bvh.closestPointToPoint(p, hit, worst, Infinity);
    if (r && r.distance > worst) worst = r.distance;
    probes += 1;
  };
  const done = new Uint8Array(P.length / 3);         // (a corner of several triangles: once)
  for (let t = 0; t < n; t += 3) {
    const a = I ? I[t] : t, b = I ? I[t + 1] : t + 1, c = I ? I[t + 2] : t + 2;
    for (const k of [a, b, c]) {
      if (done[k]) continue;
      done[k] = 1;
      p.set(P[3 * k], P[3 * k + 1], P[3 * k + 2]);
      probe();
    }
    p.set((P[3 * a] + P[3 * b] + P[3 * c]) / 3, (P[3 * a + 1] + P[3 * b + 1] + P[3 * c + 1]) / 3,
      (P[3 * a + 2] + P[3 * b + 2] + P[3 * c + 2]) / 3);
    probe();
    if (probes >= 2048) { probes = 0; yield; }
  }
  return worst;
}

export class Batches {
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.name = 'part batches';
    this.group.matrixAutoUpdate = false;
    scene.add(this.group);
    // [{mesh: InstancedMesh, leaves: [Mesh], mirrored, geo, coarse, far, near}]: far and near - the batch while the
    // view moves, its parts far from the camera with the coarse copy and those near it in view with their own shape
    this.list = [];
    this.on = true;
    this.count = 0;                 // (parts in batches)
    this.coarseReady = false;       // (every batch has its coarse copy: made a few at a time once built)
    this._coarseOf = new Map();     // geometry id -> its coarse copy
    this._coarseJob = 0;
    this._isCoarse = false;
    this.view = null;               // {camera, canvas}: where the view is from (the stage's), for which parts are near
  }

  get parts() { return this.list.reduce((n, b) => n + b.leaves.length, 0); }

  clear() {
    clearTimeout(this._coarseJob);
    this.coarse(false);
    for (const b of this.list) {
      for (const im of [b.mesh, b.far, b.near]) if (im) { this.group.remove(im); im.dispose(); }
      for (const m of b.leaves) m.layers.mask = ALONE;
    }
    this.list = [];
    this.count = 0;
    this.coarseReady = false;
  }

  // while the view moves (on, every frame): the parts far from the camera drawn with their coarse copies, those near
  // it and in view with their own shapes; once it stands still (off), every part with its own
  coarse(on) {
    on = !!on && this.coarseReady;
    if (on) this._nearAndFar();
    if (on === this._isCoarse) return;
    for (const b of this.list) {
      b.mesh.visible = !on;
      b.far.visible = on;
      if (!on) b.near.visible = false;
    }
    this._isCoarse = on;
  }

  // a batch's twin, drawn in its place while the view moves: its parts' places given by the frame (count of them)
  _twin(b, geo) {
    const im = new THREE.InstancedMesh(geo, b.mesh.material, 0);
    im.instanceMatrix = new THREE.InstancedBufferAttribute(new Float32Array(b.leaves.length * 16), 16);
    im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    im.castShadow = true;
    im.receiveShadow = true;
    im.frustumCulled = false;
    im.raycast = () => {};
    im.matrixAutoUpdate = false;
    im.matrix.copy(b.mesh.matrix);
    im.userData.isBatch = true;
    im.visible = false;
    this.group.add(im);
    im.updateMatrixWorld(true);
    return im;
  }

  // where each part of a batch is, as a ball round it (world: centre, radius; -1 not shown), from its place in the
  // batch - again when the batch's parts have moved since (sync)
  _places(b) {
    const n = b.leaves.length, main = b.mesh.instanceMatrix.array;
    if (!b.cs) { b.cs = new Float32Array(4 * n); b.cls = new Uint8Array(n); }
    if (!b.geo.boundingSphere) b.geo.computeBoundingSphere();
    const g = b.geo.boundingSphere, gx = g.center.x, gy = g.center.y, gz = g.center.z;
    const s = 1 / b.inv, sx = b.mirrored ? -s : s, cs = b.cs;
    b.ballR = g.radius > 0 ? g.radius : 1;
    for (let i = 0; i < n; i++) {
      const e = 16 * i, q = 4 * i;
      if (main[e + 15] === 0) { cs[q + 3] = -1; continue; }
      cs[q] = sx * (main[e] * gx + main[e + 4] * gy + main[e + 8] * gz + main[e + 12]);
      cs[q + 1] = s * (main[e + 1] * gx + main[e + 5] * gy + main[e + 9] * gz + main[e + 13]);
      cs[q + 2] = s * (main[e + 2] * gx + main[e + 6] * gy + main[e + 10] * gz + main[e + 14]);
      const c0 = main[e] * main[e] + main[e + 1] * main[e + 1] + main[e + 2] * main[e + 2];
      const c1 = main[e + 4] * main[e + 4] + main[e + 5] * main[e + 5] + main[e + 6] * main[e + 6];
      const c2 = main[e + 8] * main[e + 8] + main[e + 9] * main[e + 9] + main[e + 10] * main[e + 10];
      cs[q + 3] = b.ballR * s * Math.sqrt(Math.max(c0, c1, c2));
    }
    // (every part far, to begin with: the far twin's places all the batch's own)
    b.far.instanceMatrix.array.set(main);
    b.far.instanceMatrix.clearUpdateRanges();
    b.far.instanceMatrix.needsUpdate = true;
    b.farWhole = true;                          // (all of it to go up, not a part)
    b.far.count = n;
    b.cls.fill(1);
    b.placesAt = b.moved;
  }

  // which parts are near the camera this frame - so near that a coarse copy's error would show (more than COARSE_PX
  // on the screen) - and of those, which are in view: the far twin draws all but the near ones, the near twin those
  // in view, its places given again each frame; a part's class: 1 far, 2 near and in view, 3 near and out of view
  _nearAndFar() {
    const v = this.view, cam = v && v.camera;
    let k = 0, px = 0, py = 0, pz = 0;
    const pl = this._planes || (this._planes = new Float64Array(24));
    if (cam && cam.isPerspectiveCamera) {
      cam.updateMatrixWorld();
      const h = (v.canvas && (v.canvas.clientHeight || v.canvas.height)) || 0;
      // (on the screen, a length L at distance D is L * k / D pixels)
      k = (h * cam.zoom) / (2 * COARSE_PX * Math.tan((cam.fov * Math.PI) / 360));
      const e = cam.matrixWorld.elements;
      px = e[12]; py = e[13]; pz = e[14];
      _frustum.setFromProjectionMatrix(_m4.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
      _frustum.planes.forEach((p, j) => { pl[4 * j] = p.normal.x; pl[4 * j + 1] = p.normal.y; pl[4 * j + 2] = p.normal.z; pl[4 * j + 3] = p.constant; });
    }
    for (const b of this.list) {
      if (b.placesAt !== b.moved) this._places(b);
      const n = b.leaves.length, cs = b.cs, cls = b.cls, main = b.mesh.instanceMatrix.array;
      const far = b.far.instanceMatrix.array, near = b.near.instanceMatrix.array;
      // (where a part stands its copy's error is err times its scale - its ball's radius r over the shape's - and
      // D from the camera that is err * r / ballR * k / D pixels: under COARSE_PX once D, from its ball, is over
      // f * r; near, nearer than that)
      const f = (k * (b.coarse.userData.err || 0)) / b.ballR;
      let lo = n, hi = -1, m = 0;
      for (let i = 0; i < n; i++) {
        const q = 4 * i, r = cs[q + 3];
        let c = 1;
        if (r >= 0 && f > 0) {
          const x = cs[q], y = cs[q + 1], z = cs[q + 2], dx = x - px, dy = y - py, dz = z - pz, lim = r * (1 + f);
          if (dx * dx + dy * dy + dz * dz < lim * lim) {
            c = 2;
            for (let j = 0; j < 24; j += 4) if (pl[j] * x + pl[j + 1] * y + pl[j + 2] * z + pl[j + 3] < -r) { c = 3; break; }
          }
        }
        if ((cls[i] === 1) !== (c === 1)) {
          const at = 16 * i;
          if (c === 1) for (let j = 0; j < 16; j++) far[at + j] = main[at + j];
          else far.fill(0, at, at + 16);
          if (i < lo) lo = i;
          if (i > hi) hi = i;
        }
        cls[i] = c;
        if (c === 2) {
          const at = 16 * i, to = 16 * m;
          for (let j = 0; j < 16; j++) near[to + j] = main[at + j];
          m += 1;
        }
      }
      if (hi >= lo && !b.farWhole) {
        const a = b.far.instanceMatrix;
        a.addUpdateRange(16 * lo, 16 * (hi - lo + 1));
        a.needsUpdate = true;
      }
      b.farWhole = false;
      if (m) {
        const a = b.near.instanceMatrix;
        a.clearUpdateRanges();
        a.addUpdateRange(0, 16 * m);
        a.needsUpdate = true;
      }
      b.near.count = m;
      b.near.visible = m > 0;
    }
  }

  // the coarse copies made a few at a time, the page let go between (a campus: 1,177 batches of 356 shapes); kept
  // from one build to the next - a part put down builds the batches again - and those of shapes no longer drawn let go
  _makeCoarse() {
    const todo = this.list.slice(), start = performance.now();
    let busy = 0, longest = 0, cur = null;          // (cur: the copy being made - its batch, and its steps)
    const step = () => {
      const t0 = performance.now();
      while ((todo.length || cur) && performance.now() - t0 < 12) {
        if (!cur) {
          const b = todo.pop();
          if (this._coarseOf.has(b.geo.id)) { b.coarse = this._coarseOf.get(b.geo.id); continue; }
          cur = { b, it: coarsening(b.geo) };
        }
        const r = cur.it.next();
        if (r.done) { this._coarseOf.set(cur.b.geo.id, r.value); cur.b.coarse = r.value; cur = null; }
      }
      const took = performance.now() - t0;
      busy += took;
      longest = Math.max(longest, took);
      if (todo.length || cur) { this._coarseJob = setTimeout(step, 0); return; }
      const used = new Set(this.list.map((b) => b.geo.id));
      for (const [id, g] of this._coarseOf) if (!used.has(id)) { g.dispose(); this._coarseOf.delete(id); }
      for (const b of this.list) { b.far = this._twin(b, b.coarse); b.near = this._twin(b, b.geo); }
      this.coarseReady = true;
      this.coarseMs = { busy: Math.round(busy), in_all: Math.round(performance.now() - start), longest: Math.round(longest) };
    };
    this._coarseJob = setTimeout(step, 0);
  }

  // the meshes of the parts (each a mesh, or a group of one for each of its colours) into batches; their places
  // (matrixWorld) as they are now
  build(instMeshes) {
    this.clear();
    if (!this.on) return;
    const by = new Map();
    for (const obj of instMeshes) {
      if (!obj) continue;
      for (const m of obj.isMesh ? [obj] : obj.children) {
        const mat = m.material;
        if (!m.isMesh || !mat || Array.isArray(mat) || mat.transparent || mat.map) continue;
        // (glass: the scale it stands at - the same along its three axes, or it is drawn by itself)
        let s = '';
        if (mat.transmission > 0) {
          const e = m.matrixWorld.elements;
          const sx = Math.hypot(e[0], e[1], e[2]), sy = Math.hypot(e[4], e[5], e[6]), sz = Math.hypot(e[8], e[9], e[10]);
          if (!(sx > 0) || Math.abs(sy / sx - 1) > 1e-6 || Math.abs(sz / sx - 1) > 1e-6) continue;
          s = `|${sx}`;
        }
        // (a part placed mirrored: its triangles wind the other way - a batch of its own, drawn mirrored)
        const k = `${m.geometry.id}|${mat.id}|${m.matrixWorld.determinant() < 0 ? 'm' : ''}${s}`;
        if (!by.has(k)) by.set(k, []);
        by.get(k).push(m);
      }
    }
    for (const [k, leaves] of by) {
      if (leaves.length < 2) continue;
      const im = new THREE.InstancedMesh(leaves[0].geometry, leaves[0].material, leaves.length);
      im.castShadow = true;
      im.receiveShadow = true;
      im.frustumCulled = false;                 // (its parts move: bounds worked out once would go stale)
      im.raycast = () => {};                    // (picking finds the part's own mesh)
      im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      im.matrixAutoUpdate = false;
      const mirrored = k.split('|')[2] === 'm';
      // (mirrored: the batch itself is - so the renderer turns its faces round - and each part's place is given
      // mirrored back, the two making the part's own; glass: the batch scaled as its parts stand, each part's place
      // given unscaled)
      const sc = leaves[0].material.transmission > 0 ? Number(k.split('|')[3]) : 1;
      if (mirrored || sc !== 1) { im.matrix.makeScale(mirrored ? -sc : sc, sc, sc); im.matrixWorldNeedsUpdate = true; }
      im.userData.isBatch = true;
      for (const m of leaves) m.layers.mask = BATCHED;
      this.group.add(im);
      this.list.push({ mesh: im, leaves, mirrored, inv: 1 / sc, geo: im.geometry, coarse: null, far: null, near: null,
        moved: 0, placesAt: -1 });
      this.count += leaves.length;
    }
    this.group.updateMatrixWorld(true);
    this.sync([]);
    if (this.count > COARSE_FROM) this._makeCoarse();
  }

  // every batched part where its own mesh is, and shown where that is shown (it and all its groups up to the
  // scene); a part under one of `outlined` is drawn by its own mesh instead
  sync(outlined) {
    if (!this.list.length) return;
    const sel = new Set();
    for (const o of outlined || []) o.traverse((c) => { if (c.isMesh) sel.add(c); });
    for (const b of this.list) {
      const arr = b.mesh.instanceMatrix.array;
      let changed = false;
      for (let i = 0; i < b.leaves.length; i++) {
        const m = b.leaves[i];
        const alone = sel.has(m);
        const mask = alone ? ALONE : BATCHED;
        if (m.layers.mask !== mask) m.layers.mask = mask;
        let shown = !alone, o = m;
        if (shown) {
          for (; o; o = o.parent) { if (!o.visible) break; if (o === this.scene) break; }
          shown = o === this.scene && o.visible;
        }
        const at = i * 16;
        if (!shown) {
          // (nothing: all its corners at one point)
          if (arr[at + 15] !== 0 || arr[at] !== 0 || arr[at + 5] !== 0) { arr.fill(0, at, at + 16); changed = true; }
          continue;
        }
        const e = m.matrixWorld.elements, inv = b.inv;
        for (let j = 0; j < 16; j++) {
          let v = b.mirrored && (j & 3) === 0 ? -e[j] : e[j];
          if (inv !== 1 && (j & 3) !== 3) v *= inv;
          if (arr[at + j] !== v) { arr[at + j] = v; changed = true; }
        }
      }
      if (changed) { b.mesh.instanceMatrix.needsUpdate = true; b.moved += 1; }
    }
  }

  // the path tracer takes the scene's meshes as they are (it would take a batch for one part where the batch
  // stands): while it builds its scene the batches are not there, and the parts' own meshes are what it finds
  hidden(fn) {
    const was = this.group.visible;
    this.group.visible = false;
    try { return fn(); } finally { this.group.visible = was; }
  }
}
