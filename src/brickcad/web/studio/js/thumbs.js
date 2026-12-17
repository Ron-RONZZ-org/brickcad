// Pictures of parts for the step's parts box, as building instructions show them: each part by itself in its
// colour, seen from the front, a little from the right and from above - a sticker straight at its print. Drawn once for each part and colour, by a
// small renderer of their own (the view's renderer has the desk and the path tracer to draw).
import * as THREE from 'three';

const SIZE = 128;                                             // pixels drawn; shown at half that, sharp on a retina screen
const FROM = new THREE.Vector3(0.62, 0.66, 0.86).normalize(); // where the camera stands (three's frame: +y up, +z the front)

export class Thumbs {
  constructor(app) {
    this.app = app;
    this.cache = new Map();          // `${mesh key}|${colour}` -> Promise<data URL | null>
    this.mats = new Map();
    this.r = null;
  }

  setup() {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = SIZE;
    const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    r.setPixelRatio(1);
    r.setSize(SIZE, SIZE, false);
    r.setClearColor(0x000000, 0);
    r.outputColorSpace = THREE.SRGBColorSpace;
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x4a4e56, 1.7));
    const key = new THREE.DirectionalLight(0xffffff, 2.3);
    key.position.set(-0.5, 1.7, 1.1);
    const fill = new THREE.DirectionalLight(0xffffff, 0.8);
    fill.position.set(1.5, 0.4, 0.5);
    this.scene.add(key, fill);
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1000);
    this.holder = new THREE.Group();
    this.holder.rotation.x = Math.PI;                          // LDraw: -y up, -z the front
    this.scene.add(this.holder);
    this.r = r;
  }

  mat(code) {
    let m = this.mats.get(code);
    if (!m) {
      const c = this.app.materials.colour(code);
      const color = new THREE.Color().setRGB(c.rgb[0], c.rgb[1], c.rgb[2], THREE.SRGBColorSpace);
      const metal = /chrome|metal|pearl/.test(c.material || '');
      m = new THREE.MeshStandardMaterial({
        color, roughness: metal ? 0.3 : 0.45, metalness: metal ? 0.35 : 0, side: THREE.DoubleSide,
        transparent: c.alpha < 1, opacity: c.alpha < 1 ? 0.6 : 1, depthWrite: c.alpha >= 1,
      });
      this.mats.set(code, m);
    }
    return m;
  }

  // a picture of the part (its mesh key) in the colour: a data URL, or null when it cannot be drawn
  get(key, color) {
    const k = `${key}|${color}`;
    if (!this.cache.has(k)) this.cache.set(k, this.draw(key, color).catch((e) => { console.warn('thumbnail', key, e); return null; }));
    return this.cache.get(k);
  }

  async draw(key, color) {
    const built = await this.app.parts.load(key);
    if (!built || !built.subs || !built.subs.length) return null;
    if (!this.r) this.setup();
    const h = this.holder;
    const meshes = built.subs.map((sub) => {
      const code = sub.color === 16 ? color : sub.color;
      return new THREE.Mesh(sub.geometry, sub.texture ? this.app.materials.textured(sub.texture, code) : this.mat(code));
    });
    const waits = meshes.map((m) => m.material.userData.ready).filter(Boolean);
    if (waits.length) await Promise.race([Promise.all(waits), new Promise((res) => setTimeout(res, 5000))]);
    // (from here to the picture nothing waits: the holder is this part's alone - thumbnails are drawn side by side)
    for (const m of meshes) h.add(m);
    h.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(h);
    const c = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const reach = size.length() / 2 + 1;
    // a sticker - a film with a picture - lies print up (LDraw's -y): seen from straight above, its top away
    const film = waits.length > 0 && size.y < 1.0;
    const cam = this.camera;
    cam.up.set(0, film ? 0 : 1, film ? -1 : 0);
    cam.position.copy(c).addScaledVector(film ? new THREE.Vector3(0, 1, 0) : FROM, reach * 3);
    cam.lookAt(c);
    cam.updateMatrixWorld(true);
    // framed tight: the box's corners as the camera sees them
    let w = 1;
    const p = new THREE.Vector3(), cc = c.clone().applyMatrix4(cam.matrixWorldInverse);
    for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
      p.set(x, y, z).applyMatrix4(cam.matrixWorldInverse).sub(cc);
      w = Math.max(w, Math.abs(p.x), Math.abs(p.y));
    }
    w *= 1.04;
    Object.assign(cam, { left: -w, right: w, top: w, bottom: -w, near: reach, far: reach * 5 });
    cam.updateProjectionMatrix();
    this.r.render(this.scene, cam);
    const url = this.r.domElement.toDataURL('image/png');
    for (const m of [...h.children]) h.remove(m);
    return url;
  }
}
