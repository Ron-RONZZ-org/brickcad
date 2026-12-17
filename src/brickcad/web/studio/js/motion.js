// A mechanism set going: the poses brickcad computed (motion.travel / drive) played back. Between two frames
// each part moves by the screw motion that takes it from one to the other - a gear turning on its axle or a
// crank's handle goes round its axis, not along the chord.
// One motion over, the next goes on from there: the model stays as the motions before left it (`stand`: where
// each part stands that is not where it was built - worked out by brickcad from the motions so far, and what
// the next motion's frames start from). It is the look of the model that is posed, not the model: its file,
// its building steps and what an agent works on are as they were.
import * as THREE from 'three';
import { b64floats, postJSON } from './api.js';

const _m0 = new THREE.Matrix4(), _m1 = new THREE.Matrix4(), _d = new THREE.Matrix4(), _inv = new THREE.Matrix4();
const _q = new THREE.Quaternion(), _t = new THREE.Vector3(), _s = new THREE.Vector3();
const _u = new THREE.Vector3(), _p = new THREE.Vector3(), _tp = new THREE.Vector3(), _c = new THREE.Vector3();
const _R = new THREE.Matrix4(), _out = new THREE.Matrix4();

function setFrom12(m, a, o) {
  // 12 numbers: the 3 x 4 of a 4 x 4, column by column (motions.py)
  m.set(a[o], a[o + 3], a[o + 6], a[o + 9],
        a[o + 1], a[o + 4], a[o + 7], a[o + 10],
        a[o + 2], a[o + 5], a[o + 8], a[o + 11],
        0, 0, 0, 1);
  return m;
}

// M0 moved by the fraction s of the screw motion that takes M0 to M1
function screw(M0, M1, s, out) {
  _inv.copy(M0).invert();
  _d.multiplyMatrices(M1, _inv);              // the motion in world space
  _d.decompose(_t, _q, _s);
  if (_q.w < 0) { _q.x = -_q.x; _q.y = -_q.y; _q.z = -_q.z; _q.w = -_q.w; }
  const phi = 2 * Math.acos(Math.min(1, _q.w));
  if (phi < 1e-6) {
    _R.makeTranslation(_t.x * s, _t.y * s, _t.z * s);
    return out.multiplyMatrices(_R, M0);
  }
  _u.set(_q.x, _q.y, _q.z).normalize();
  const dAlong = _u.dot(_t);
  _tp.copy(_t).addScaledVector(_u, -dAlong);                   // the part of the shift across the axis
  // the point of the axis: p = (t + cot(phi/2) u x t) / 2
  _c.crossVectors(_u, _tp).multiplyScalar(1 / Math.tan(phi / 2));
  _p.copy(_tp).add(_c).multiplyScalar(0.5);
  _R.makeRotationAxis(_u, phi * s);
  // x -> R (x - p) + p + s d u
  _c.copy(_p).applyMatrix4(_R).negate().add(_p).addScaledVector(_u, dAlong * s);
  _R.setPosition(_c);
  return out.multiplyMatrices(_R, M0);
}

export class MotionPlayer {
  constructor(app) {
    this.app = app;
    this.data = null;
    this.q = 0;
    this.playing = false;
    this.dir = 1;
    this.rods = [];
    this.rodGroup = new THREE.Group();
    this.rodGeo = new THREE.CylinderGeometry(1, 1, 1, 10, 1, false);
    this.rodMat = new THREE.MeshStandardMaterial({ color: 0x1d1d1f, roughness: 0.85 });
    this.onChange = null;
    this.onEnd = null;
    this.stand = new Map();       // instance -> 12 numbers: where it stands between two motions, when not as built
    this.standRods = null;        // the strings and belts as they run in that pose
    this.shown = true;            // false: the model is shown as built meanwhile (its building replayed)
    this.q0 = 0;
  }

  // pose: the motions made before this one, [{part, about, mode, q}] - it starts from where they left the model.
  // still(): false once another motion has been asked for meanwhile (this one's answer is then dropped)
  async load(m, pose = [], still = null) {
    const d = await postJSON('/api/motion', { part: m.part, about: m.about, mode: m.mode, model: this.app.model || '', pose });
    if (still && !still()) return null;
    // (the motions before it are kept even where this one cannot be made from there)
    this.setStand(d.stand || null);
    if (d.error) throw new Error(d.error);
    d.matsF = b64floats(d.mats);
    this.data = d;
    this.meta = m;
    this.q = this.q0 = d.free ? d.range[0] : (d.range[0] <= 0 && d.range[1] >= 0 ? 0 : d.range[0]);
    this.dir = 1;
    this.aim();
    this.apply();
    return d;
  }

  // the way it goes when set going: on from where it is, back from an end it stands at
  aim() {
    const d = this.data;
    if (!d || d.free) return;
    const [lo, hi] = d.range, eps = Math.max((hi - lo) * 1e-4, 1e-6);
    if (this.q >= hi - eps) this.dir = -1; else if (this.q <= lo + eps) this.dir = 1;
  }

  setStand(st) {
    this.stand = new Map();
    if (st && st.moved) {
      const A = b64floats(st.mats);
      st.moved.forEach((i, j) => this.stand.set(i, A.subarray(j * 12, j * 12 + 12)));
    }
    this.standRods = st && st.rods ? st.rods : null;
    this.rest();
  }

  // every part where it stands with no motion going: where the motions so far left it - or (built) as built
  rest(built = false) {
    const ms = this.app.instMeshes || [];
    for (let i = 0; i < ms.length; i++) {
      const mesh = ms[i];
      if (!mesh) continue;
      const a = built ? null : this.stand.get(i);
      if (a) setFrom12(mesh.matrix, a, 0); else mesh.matrix.fromArray(mesh.userData.inst.m);
      mesh.matrixWorldNeedsUpdate = true;
    }
    const rods = (!built && this.standRods) || (this.app.scene && this.app.scene.strings) || [];
    this.drawRods(rods, rods, 0);
    this.app.stage.sceneChanged();
  }

  get speed() {
    // the whole range in about six seconds - a long winch quicker, a short steering slower
    const d = this.data;
    const span = Math.abs(d.range[1] - d.range[0]) || 1;
    return span / THREE.MathUtils.clamp(span / (d.mode === 'slide' ? 60 : 120), 3, 9);
  }

  tick(dt) {
    if (!this.playing || !this.data || !this.shown) return false;
    const [lo, hi] = this.data.range;
    this.q += this.dir * this.speed * dt;
    // a motion with ends goes to its end and stays there - set going again it comes back; one with none
    // (a wheel, a crank) goes round until it is stopped
    if (this.data.free) {
      if (this.q > hi) this.q = lo + (this.q - hi);
    } else if (this.q >= hi && this.dir > 0) { this.q = hi; this.dir = -1; this.playing = false; }
    else if (this.q <= lo && this.dir < 0) { this.q = lo; this.dir = 1; this.playing = false; }
    this.apply();
    if (!this.playing && this.onEnd) this.onEnd();
    return true;
  }

  setQ(q) {
    if (!this.data) return;
    const [lo, hi] = this.data.range;
    this.q = Math.max(lo, Math.min(hi, q));
    this.apply();
  }

  apply() {
    const d = this.data;
    if (!d) return;
    const qs = d.q, n = qs.length, nm = d.moving.length;
    let k = 0, hiI = n - 1;
    if (this.q <= qs[0]) { k = 0; } else if (this.q >= qs[n - 1]) { k = n - 2; } else {
      while (hiI - k > 1) { const mid = (k + hiI) >> 1; if (qs[mid] <= this.q) k = mid; else hiI = mid; }
    }
    k = Math.max(0, Math.min(n - 2, k));
    const span = n > 1 ? qs[k + 1] - qs[k] : 1;
    const s = n > 1 ? THREE.MathUtils.clamp((this.q - qs[k]) / (span || 1), 0, 1) : 0;
    const A = d.matsF;
    for (let j = 0; j < nm; j++) {
      const mesh = this.app.instMeshes[d.moving[j]];
      if (!mesh) continue;
      setFrom12(_m0, A, (k * nm + j) * 12);
      if (n > 1) {
        setFrom12(_m1, A, ((k + 1) * nm + j) * 12);
        screw(_m0, _m1, s, _out);
        mesh.matrix.copy(_out);
      } else {
        mesh.matrix.copy(_m0);
      }
      mesh.matrixWorldNeedsUpdate = true;
    }
    if (d.rods) this.drawRods(d.rods[k] || [], d.rods[k + 1] || d.rods[k] || [], s);
    this.app.stage.sceneChanged();
    this.onChange && this.onChange(this.q);
  }

  drawRods(a, b, s) {
    if (!this.rodGroup.parent) this.app.stage.ldInner.add(this.rodGroup);
    const n = a.length;
    while (this.rods.length < n) {
      const m = new THREE.Mesh(this.rodGeo, this.rodMat);
      m.castShadow = true;
      this.rods.push(m);
      this.rodGroup.add(m);
    }
    const p = new THREE.Vector3(), q2 = new THREE.Vector3(), y = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3();
    for (let i = 0; i < this.rods.length; i++) {
      const m = this.rods[i];
      if (i >= n) { m.visible = false; continue; }
      const r0 = a[i], r1 = b.length === n ? b[i] : r0;
      p.set(r0[0] + (r1[0] - r0[0]) * s, r0[1] + (r1[1] - r0[1]) * s, r0[2] + (r1[2] - r0[2]) * s);
      q2.set(r0[3] + (r1[3] - r0[3]) * s, r0[4] + (r1[4] - r0[4]) * s, r0[5] + (r1[5] - r0[5]) * s);
      dir.subVectors(q2, p);
      const len = dir.length();
      if (len < 1e-3) { m.visible = false; continue; }
      m.visible = true;
      m.position.copy(p).add(q2).multiplyScalar(0.5);
      m.quaternion.setFromUnitVectors(y, dir.normalize());
      m.scale.set(r0[6], len, r0[6]);
    }
  }

  // the strings as the model stands (no motion going)
  showStatic(rods) {
    this.drawRods(rods || [], rods || [], 0);
  }

  // the motion let go of: the parts stay where it has them (the next motion goes on from there)
  release() {
    this.playing = false;
    this.data = null;
  }

  // no motion, none kept: the model as built
  clear() {
    this.playing = false;
    this.data = null;
    this.stand = new Map();
    this.standRods = null;
    this.rest(true);
  }

  // the model shown as built for a while (its building replayed), the pose kept for when it is shown again
  hide() {
    this.playing = false;
    this.shown = false;
    this.rest(true);
  }

  show() {
    this.shown = true;
    this.rest();
    if (this.data) this.apply();
  }
}
