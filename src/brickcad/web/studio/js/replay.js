// The building replayed: every part lies on the desk until its turn; then it is lifted, carried over in an arc
// while it turns to how it will sit, and pushed in along the way the assembly check found it goes in (down
// onto studs, along an axle, sideways under a ledge, round a corner).
import * as THREE from 'three';

const UP = new THREE.Vector3(0, -1, 0);          // LDraw: -y is up
const T_LIFT = 0.2, T_INSERT = 0.32, T_TURN = 0.18, T_HOLD = 0.05, T_STEP_GAP = 0.3;
const OVERLAP = 0.45;     // the next part of a step is picked up when the one before is this far along
const ease = (x) => x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
const easeOut = (x) => 1 - Math.pow(1 - x, 3);

function mat(a) { return new THREE.Matrix4().fromArray(a); }

export class Replay {
  constructor(app) {
    this.app = app;
    this.units = new Map();       // id -> {group, B, Binv, P, frm, turn, start, end, path, state}
    this.steps = [];
    this.stepEnds = [];
    this.time = 0;
    this.total = 0;
    this.playing = false;
    this.speed = 1;
    this.active = false;          // false: every part where it is built, no piles
    this.flying = null;
    this.onStep = null;           // (k, done): the step shown now (its parts on their way in, or the last finished), and
                                  // how many are finished
    this.stopAt = null;           // a step played by itself: the time it stops at (null: on to the end)
    this.onStop = null;
  }

  setPlan(plan, groups) {
    this.units.clear();
    this.plan = plan;
    let t = 0;
    this.steps = plan.steps;
    this.stepEnds = [];
    const v = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
    let stepEnd = 0;
    for (const st of plan.steps) {
      for (const id of st.units) {
        const p = plan.units[id], group = groups.get(id);
        if (!p || !group) continue;
        const B = mat(p.m), P0 = mat(p.pile);
        const rec = { id, group, B, Binv: B.clone().invert(), bag: p.bag || 0, frm: new THREE.Vector3(...p.frm).normalize(),
          turn: p.turn ? { far: p.turn[0], w: new THREE.Vector3(...p.turn[1]).normalize() } : null };
        // the frames of the way: on the desk, lifted, over the place it goes in from, in. (A unit placed
        // mirrored keeps its mirroring all the way: its scale's signs go with it.)
        B.decompose(v, q, s); rec.pB = v.clone(); rec.qB = q.clone(); rec.sB = s.clone();
        P0.decompose(v, q, s); rec.p0 = v.clone(); rec.q0 = q.clone();
        rec.P = new THREE.Matrix4().compose(rec.p0, rec.q0, rec.sB);
        const size = this.app.unitRadius(id);
        rec.p1 = rec.p0.clone().addScaledVector(UP, 30 + size * 0.6);
        const away = 24 + size * 0.9;
        if (rec.turn) {
          rec.pA2 = rec.pB.clone().addScaledVector(rec.frm, rec.turn.far + 4);
          rec.pA = rec.pA2.clone().addScaledVector(rec.turn.w, away);
        } else {
          rec.pA = rec.pB.clone().addScaledVector(rec.frm, away);
        }
        const dist = rec.p1.distanceTo(rec.pA);
        const top = Math.min(rec.p1.y, rec.pA.y) - Math.max(60, dist * 0.35);     // (-y is up)
        rec.ctrl = rec.p1.clone().add(rec.pA).multiplyScalar(0.5);
        rec.ctrl.y = top;
        rec.tTravel = THREE.MathUtils.clamp(0.35 + dist / 1100, 0.35, 0.95);
        rec.start = t;
        rec.end = t + T_LIFT + rec.tTravel + (rec.turn ? T_TURN : 0) + T_INSERT + T_HOLD;
        t = rec.start + (rec.end - rec.start) * OVERLAP;
        stepEnd = Math.max(stepEnd, rec.end);
        rec.state = null;
        this.units.set(id, rec);
      }
      t = Math.max(t, stepEnd);
      this.stepEnds.push(t);
      t += T_STEP_GAP;
    }
    this.total = this.stepEnds.length ? this.stepEnds[this.stepEnds.length - 1] : 0;
    this.time = this.total;
    this.stopAt = null;
  }

  // the same plan again, its parts drawn anew (another look: their sizes, and so the times of their ways, change a
  // little): the replay stays at the same point of the same step
  replan(plan, groups) {
    const t = this.time, k = this.stepAt(t), n = this.nSteps;
    const stop = this.stopAt === null ? -1 : this.stepEnds.indexOf(this.stopAt);
    const span = (e) => [k === 0 ? 0 : e[k - 1], k < n ? e[k] : e[n - 1] ?? 0];
    const [a, b] = span(this.stepEnds);
    const f = b > a ? (t - a) / (b - a) : 0;
    this.setPlan(plan, groups);
    if (this.nSteps !== n) return;
    const [a2, b2] = span(this.stepEnds);
    this.time = Math.min(this.total, a2 + f * (b2 - a2));
    this.stopAt = stop >= 0 ? this.stepEnds[stop] : null;
  }

  get nSteps() { return this.stepEnds.length; }

  stepAt(t = this.time) {
    // how many steps are finished at time t
    let k = 0;
    while (k < this.stepEnds.length && this.stepEnds[k] <= t + 1e-6) k++;
    return k;
  }

  // the step shown at time t (numbered from 1): the one whose parts are on their way in - from the moment the step
  // before is finished - else the last one finished; 0: none yet
  currentStep(t = this.time) {
    const k = this.stepAt(t);
    const done = k === 0 ? 0 : this.stepEnds[k - 1];
    return k < this.nSteps && t > done + 1e-6 ? k + 1 : k;
  }

  setActive(on) {
    this.active = on;
    if (!on) { this.playing = false; this.stopAt = null; }
    this.apply(on ? this.time : this.total, true);
  }

  goStep(k) {
    k = Math.max(0, Math.min(this.nSteps, k));
    this.playing = false;
    this.stopAt = null;
    this.setActive(true);
    this.time = k === 0 ? 0 : this.stepEnds[k - 1];
    this.apply(this.time, true);
  }

  // one step by itself, for building along: the model as the step before left it, the step's parts brought in,
  // then a stop
  playStep(k) {
    if (!this.nSteps) return;
    k = Math.max(1, Math.min(this.nSteps, k));
    this.setActive(true);
    this.time = k === 1 ? 0 : this.stepEnds[k - 2];
    this.apply(this.time, true);
    this.stopAt = this.stepEnds[k - 1];
    this.playing = true;
  }

  // the whole building, on to the end (from the start once it is finished)
  play() {
    if (!this.nSteps) return;
    this.setActive(true);
    this.stopAt = null;
    if (this.time >= this.total - 1e-6) { this.time = 0; this.apply(0, true); }
    this.playing = true;
  }

  pause() { this.playing = false; this.stopAt = null; }

  tick(dt) {
    if (!this.playing) return false;
    const end = this.stopAt ?? this.total;
    this.time = Math.min(end, this.time + dt * this.speed);
    this.apply(this.time, false);
    if (this.time >= end) {
      this.playing = false;
      this.stopAt = null;
      this.onStop && this.onStop();
    }
    return true;
  }

  // every unit where it is at time t
  apply(t, all) {
    const F = new THREE.Matrix4();
    let flying = null;
    // the bag open now: that of the first part not yet in place (the later bags' parts are not on the desk)
    let bag = Infinity;
    for (const rec of this.units.values()) if (t < rec.end && rec.bag < bag) bag = rec.bag;
    const bagChanged = bag !== this.bag;
    this.bag = bag;
    if (bagChanged && this.active && this.onBag) setTimeout(() => this.onBag(bag), 0);
    for (const rec of this.units.values()) {
      let state;
      if (!this.active || t >= rec.end) state = 'built';
      else if (t <= rec.start) state = 'pile';
      else state = 'moving';
      const show = state !== 'pile' || rec.bag === bag;
      if (rec.group.visible !== show) rec.group.visible = show;
      if (state === rec.state && state !== 'moving' && !all && !bagChanged) continue;
      rec.state = state;
      if (state === 'built') {
        rec.group.matrix.identity();
      } else if (state === 'pile') {
        rec.group.matrix.multiplyMatrices(rec.P, rec.Binv);
      } else {
        this.pose(rec, t - rec.start, F);
        rec.group.matrix.multiplyMatrices(F, rec.Binv);
        flying = rec;
      }
      rec.group.matrixWorldNeedsUpdate = true;
    }
    if (flying !== this.flying) {
      this.flying = flying;
      this.app.highlightUnit(flying ? flying.id : null);
    }
    const k = this.stepAt(t), cur = this.currentStep(t);
    if (k !== this._lastStep || cur !== this._lastCur) {
      this._lastStep = k;
      this._lastCur = cur;
      this.onStep && this.onStep(cur, k);
      // strings and belts go on last: shown once the model is finished
      this.app.motion && (this.app.motion.rodGroup.visible = !this.active || k >= this.nSteps);
    }
    this.app.stage.sceneChanged();
  }

  pose(rec, tt, out) {
    const p = new THREE.Vector3();
    const q = new THREE.Quaternion();
    if (tt < T_LIFT) {
      const x = ease(tt / T_LIFT);
      p.lerpVectors(rec.p0, rec.p1, x);
      q.copy(rec.q0);
    } else if ((tt -= T_LIFT) < rec.tTravel) {
      const x = ease(tt / rec.tTravel);
      // a quadratic arc from over the pile to over the place it goes in from
      const a = rec.p1, c = rec.ctrl, b = rec.pA;
      p.set(0, 0, 0).addScaledVector(a, (1 - x) * (1 - x)).addScaledVector(c, 2 * x * (1 - x)).addScaledVector(b, x * x);
      q.slerpQuaternions(rec.q0, rec.qB, x);
    } else if (rec.turn && (tt -= rec.tTravel) < T_TURN) {
      p.lerpVectors(rec.pA, rec.pA2, ease(tt / T_TURN));
      q.copy(rec.qB);
    } else {
      if (!rec.turn) tt -= rec.tTravel; else tt -= T_TURN;
      const from = rec.turn ? rec.pA2 : rec.pA;
      const x = Math.min(tt / T_INSERT, 1);
      p.lerpVectors(from, rec.pB, easeOut(x));
      q.copy(rec.qB);
    }
    out.compose(p, q, rec.sB);
    return out;
  }
}
