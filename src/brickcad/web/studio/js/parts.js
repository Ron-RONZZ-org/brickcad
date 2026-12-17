// Part meshes: fetched once per part (and quality), shared by every instance of the part.
import * as THREE from 'three';
import { getMesh } from './api.js';

const GAP = 0.25;   // LDU taken off each face of a part, as real bricks stand a hair apart (0.1 mm)

export class Parts {
  constructor(materials) {
    this.materials = materials;
    this.quality = 'photo';
    this.seams = true;
    this.lines = false;
    this.cache = new Map();          // key -> Promise<{geometry, edges, head}>
    this.matArrays = new Map();
  }

  key(k) { return `${this.quality}|${this.seams ? 1 : 0}|${this.lines ? 1 : 0}|${k}`; }

  load(k) {
    const ck = this.key(k);
    if (!this.cache.has(ck)) this.cache.set(ck, getMesh(k, this.quality, this.lines).then((m) => this.build(m)));
    return this.cache.get(ck);
  }

  build({ head, arrays }) {
    const g = new THREE.BufferGeometry();
    if (head.missing || !arrays.pos || arrays.pos.length === 0) return { geometry: null, edges: null, head };
    const pos = new Float32Array(arrays.pos);     // (a copy: it is changed below)
    const tpos = arrays.tpos ? new Float32Array(arrays.tpos) : null;
    if (this.seams && head.bbox) {
      // shrink the part towards the middle of its box by GAP on every side: the seams between bricks show
      const lo = head.bbox[0], hi = head.bbox[1];
      const c = [0, 1, 2].map((i) => (lo[i] + hi[i]) / 2);
      const s = [0, 1, 2].map((i) => {
        const e = hi[i] - lo[i];
        return e > 8 * GAP ? (e - 2 * GAP) / e : 1;
      });
      for (const a of tpos ? [pos, tpos] : [pos]) {
        for (let i = 0; i < a.length; i += 3) {
          a[i] = c[0] + (a[i] - c[0]) * s[0];
          a[i + 1] = c[1] + (a[i + 1] - c[1]) * s[1];
          a[i + 2] = c[2] + (a[i + 2] - c[2]) * s[2];
        }
      }
    }
    const posAttr = new THREE.BufferAttribute(pos, 3);
    const n8 = arrays.nrm;
    const nrm = new Float32Array(n8.length);
    for (let i = 0; i < n8.length; i++) nrm[i] = n8[i] / 127;
    const nrmAttr = new THREE.BufferAttribute(nrm, 3);
    // one geometry for each colour of the part, sharing the vertices: a mesh of several materials is not
    // something the path tracer can take (it gave every material after such a mesh to the wrong triangles)
    const subs = head.groups.map((gr) => {
      const sg = new THREE.BufferGeometry();
      sg.setAttribute('position', posAttr);
      sg.setAttribute('normal', nrmAttr);
      sg.setIndex(new THREE.BufferAttribute(arrays.idx.slice(gr.start, gr.start + gr.count), 1));
      sg.computeBoundingBox();
      sg.computeBoundingSphere();
      return { geometry: sg, color: gr.color };
    });
    // the pictures it is drawn with (a sticker's print): their own triangles, a geometry for each picture and
    // colour, a hair in front of the face they lie on
    if (tpos && head.tex) {
      const tn8 = arrays.tnrm, tuv = arrays.tuv;
      for (const tg of head.tex) {
        const n = tg.count;
        const p3 = tpos.slice(tg.start * 3, (tg.start + n) * 3);
        const nr = new Float32Array(n * 3);
        const uv = new Float32Array(n * 2);
        for (let i = 0; i < n; i++) {
          for (let k = 0; k < 3; k++) nr[i * 3 + k] = tn8[(tg.start + i) * 3 + k] / 127;
          // (LDraw: v from the picture's top down; three.js: from its foot up)
          uv[i * 2] = tuv[(tg.start + i) * 2];
          uv[i * 2 + 1] = 1 - tuv[(tg.start + i) * 2 + 1];
          for (let k = 0; k < 3; k++) p3[i * 3 + k] += nr[i * 3 + k] * 0.02;
        }
        const sg = new THREE.BufferGeometry();
        sg.setAttribute('position', new THREE.BufferAttribute(p3, 3));
        sg.setAttribute('normal', new THREE.BufferAttribute(nr, 3));
        sg.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
        sg.computeBoundingBox();
        sg.computeBoundingSphere();
        subs.push({ geometry: sg, color: tg.color, texture: tg });
      }
    }
    g.setAttribute('position', posAttr);
    g.computeBoundingBox();
    g.computeBoundingSphere();
    let edges = null;
    if (arrays.lines && arrays.lines.length) {
      edges = new THREE.BufferGeometry();
      edges.setAttribute('position', new THREE.BufferAttribute(arrays.lines, 3));
      edges.userData.colors = arrays.line_colors;
    }
    return { geometry: g, subs, edges, head, radius: g.boundingSphere ? g.boundingSphere.radius : 10 };
  }

  // one part as placed, in the LDraw frame (its matrix set by the caller): a mesh, or a group of one mesh for
  // each of its colours
  instance(built, inst) {
    const meshes = built.subs.map((sub) => {
      // (paint: the colour a piece of a one-part assembly has in the assembly's file - a shock absorber's spring)
      const code = sub.color === 16 ? (inst.paint ?? inst.color) : sub.color;
      const m = new THREE.Mesh(sub.geometry, sub.texture ? this.materials.textured(sub.texture, code)
        : this.materials.get(code, built.head.double));
      m.castShadow = true;
      m.receiveShadow = true;
      m.userData.inst = inst;
      return m;
    });
    let obj;
    if (meshes.length === 1) {
      obj = meshes[0];
    } else {
      obj = new THREE.Group();
      for (const m of meshes) { m.matrixAutoUpdate = false; m.userData.owner = obj; obj.add(m); }
    }
    obj.matrixAutoUpdate = false;
    obj.userData.inst = inst;
    obj.userData.radius = built.radius;
    if (built.edges && this.lines) {
      const ln = new THREE.LineSegments(built.edges, this.materials.line(24, inst.paint ?? inst.color));
      ln.raycast = () => {};
      ln.userData.isEdge = true;
      obj.add(ln);
    }
    return obj;
  }

  clear() {
    this.cache.clear();
    this.matArrays.clear();
  }
}
