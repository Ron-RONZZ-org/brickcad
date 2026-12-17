// The stage: a desk in a room, the camera, the lights, the post-processing - and the path tracer that takes
// over whenever the view stands still. World units are millimetres; the model sits in an LDraw frame
// (LDU, -y up) turned and scaled into it.
import * as THREE from 'three';
import { OrbitControls, HDRLoader, EffectComposer, RenderPass, OutputPass, GTAOPass, OutlinePass } from 'three/addons';
import { WebGLPathTracer, PhysicalCamera } from 'three-gpu-pathtracer';
import { Batches } from './batches.js';

export const LDU = 0.4;                  // mm
const ENV_URL = (name) => `static/assets/${name}_1k.hdr`;

export class Stage {
  constructor(canvas, hud) {
    this.canvas = canvas;
    this.hud = hud;
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true,
      powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.outputColorSpace = THREE.SRGBColorSpace;
    // Khronos PBR Neutral: colours as they are (LEGO's yellow stays yellow; AgX turned it beige)
    r.toneMapping = THREE.NeutralToneMapping;
    r.toneMappingExposure = 1.0;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.VSMShadowMap;
    // drawn again only when what casts shadows has changed, or the sun has (loop, fitShadow): a turn of the view
    // leaves the shadows where they are - on an 8,000-part street they were 16,000 of a frame's 41,000 draw calls
    r.shadowMap.autoUpdate = false;
    r.shadowMap.needsUpdate = true;
    r.localClippingEnabled = true;

    this.scene = new THREE.Scene();
    this.camera = new PhysicalCamera(30, 1, 5, 60000);
    this.camera.fStop = 5.6;
    this.camera.apertureBlades = 6;
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.dragging = false;
    // (a drag, the wheel - the view taken hold of - stops a camera on its way somewhere)
    this.controls.addEventListener('start', () => { this.dragging = true; this.fly = null; });
    this.controls.addEventListener('end', () => { this.dragging = false; });
    this.controls.screenSpacePanning = true;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03;
    this.controls.minDistance = 12;
    this.controls.maxDistance = 6000;
    // (the view's centre stays over the desk and round it: the model cannot be lost off the screen)
    this.controls.maxTargetRadius = 2000;
    // a left-drag turns the view (or moves it: setDrag('move')); a right-drag or a middle-drag moves it, and so does
    // a left-drag with Shift (or Ctrl, Cmd) held; the wheel or a pinch zooms toward the pointer (wireNavigation)
    this.controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.PAN };
    this.controls.addEventListener('change', () => this.touchView());
    this.dragMode = 'turn';
    this.fly = null;
    this.pointUnder = null;            // (set by the page: the point of a shown part under a point of the page)

    // the model's frame: LDraw units, -y up, the floor of the model on the desk at y = 0
    this.ld = new THREE.Group();
    this.ld.rotation.x = Math.PI;
    this.ld.scale.setScalar(LDU);
    this.scene.add(this.ld);
    this.ldInner = new THREE.Group();
    this.ld.add(this.ldInner);
    // the parts drawn a batch for each shape and colour (batches.js); the page hands it the parts' meshes, and the
    // view is from this camera (which parts are near it, while the view moves)
    this.batches = new Batches(this.scene);
    this.batches.view = { camera: this.camera, canvas: this.canvas };

    this.key = new THREE.DirectionalLight(0xfff2e0, 1.5);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(4096, 4096);
    this.key.shadow.radius = 6;
    this.key.shadow.blurSamples = 16;
    this.key.shadow.bias = -0.0004;
    this.key.shadow.normalBias = 0.25;
    this.scene.add(this.key, this.key.target);

    this.envName = 'artist_workshop';
    this.envRotDeg = 0;
    this.envCache = new Map();
    this.desk = null;
    this.contentBox = new THREE.Box3(new THREE.Vector3(-100, 0, -100), new THREE.Vector3(100, 100, 100));

    // post-processing for the real-time view
    const rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(r, rt);
    this.renderPass = new RenderPass(this.scene, this.camera);
    this.composer.addPass(this.renderPass);
    this.gtao = new GTAOPass(this.scene, this.camera, 4, 4);
    this.gtao.updateGtaoMaterial({ radius: 12.0, distanceExponent: 1.2, thickness: 4.0, scale: 1.2, samples: 16 });
    this.gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 16 });
    this.gtao.blendIntensity = 1.0;
    this.composer.addPass(this.gtao);
    this.outline = new OutlinePass(new THREE.Vector2(4, 4), this.scene, this.camera);
    // (sky blue: it stands out on every common LEGO colour - an amber one vanished on yellow)
    this.outline.edgeStrength = 6;
    this.outline.edgeGlow = 0;
    this.outline.edgeThickness = 1.5;
    this.outline.visibleEdgeColor.set('#33c4ff');
    this.outline.hiddenEdgeColor.set('#1b5f85');
    this.composer.addPass(this.outline);
    this.composer.addPass(new OutputPass());
    // a selection's outline over the path-traced picture: the picture goes into this chain's input, the outline is
    // drawn on it, and the result is tone mapped as the path tracer itself would (renderToCanvasCallback below)
    this.ptComposer = new EffectComposer(r, new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType }));
    this.ptComposer.addPass(this.outline);
    this.ptComposer.addPass(new OutputPass());

    // the path tracer: when nothing has moved for a moment the picture converges, sample by sample - once the
    // person turns it on (the Path tracing button): the page opens real-time, the GPU resting while nothing moves
    this.pt = new WebGLPathTracer(r);
    this.pt.tiles.set(2, 2);
    this.pt.renderDelay = 0;
    this.pt.minSamples = 1;
    this.pt.fadeDuration = 350;
    this.pt.rasterizeScene = false;
    this.pt.filterGlossyFactor = 0.4;
    this.pt.bounces = 6;
    this.pt.transmissiveBounces = 8;
    this.pt.renderToCanvasCallback = (target, renderer, quad) => {
      const ac = renderer.autoClear;
      renderer.autoClear = false;
      if (this.outline.selectedObjects.length) {
        const op = quad.material.opacity;
        quad.material.opacity = 1;                       // (the fade-in is over the canvas; this is a fresh buffer)
        renderer.setRenderTarget(this.ptComposer.readBuffer);
        renderer.clear();
        quad.render(renderer);
        renderer.setRenderTarget(null);
        quad.material.opacity = op;
        this.batches.sync(this.outline.selectedObjects);   // (the outlined parts drawn by themselves: see batches.js)
        this.ptComposer.render();
      } else {
        quad.render(renderer);                           // (what the path tracer does by itself)
      }
      renderer.autoClear = ac;
    };
    this.ptEnabled = false;
    this.ptSceneDirty = true;
    this.ptCameraDirty = true;
    this.ptBuilding = false;
    this.ptActive = false;
    this.lastTouch = performance.now();
    this.idleMs = 450;
    // the path tracer's scene is built again (a second's work on a big model, the page held meanwhile) once the
    // model has stopped changing for this long - not between two edits made one after the other
    this.lastSceneChange = 0;
    this.sceneIdleMs = 1800;
    this.ptMaxSamples = 1500;           // (then the picture is as good as it gets: the GPU rests)

    this.dirty = true;
    this.partsDirty = true;             // (something in the scene may have changed since the last frame: touch())
    this._casterSig = null;             // what cast the shadows last drawn (casterSignature)
    this._camSig = '';                  // where the camera stood for the last frame
    this._fullMs = 0;                   // how long the last frame with ambient occlusion took
    this._fastAt = 0;                   // when a frame was drawn without it, the view moving (0: none waiting)
    this.tickers = new Set();
    this.timer = new THREE.Timer();
    this.onAfterRender = null;
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    this.wireNavigation();
    this.loop = this.loop.bind(this);
    requestAnimationFrame(this.loop);
  }

  // ------------------------------------------------------------------ the room and the desk
  async setEnvironment(name) {
    this.envName = name;
    let tex = this.envCache.get(name);
    if (!tex) {
      if (name === 'studio') {
        const { RoomEnvironment } = await import('three/addons');
        const pm = new THREE.PMREMGenerator(this.renderer);
        const rt = pm.fromScene(new RoomEnvironment(), 0.04);
        tex = await this._equirectFromCube(rt.texture);
        pm.dispose();
      } else {
        const loader = new HDRLoader();
        loader.setDataType(THREE.FloatType);
        tex = await loader.loadAsync(ENV_URL(name));
      }
      tex.mapping = THREE.EquirectangularReflectionMapping;
      tex.userData.sun = brightestDirection(tex);
      this.envCache.set(name, tex);
    }
    this.scene.environment = tex;
    this.scene.background = tex;
    this.scene.backgroundBlurriness = 0.32;
    this.scene.backgroundIntensity = 0.85;
    this.applyEnvRotation();
    this.ptSceneDirty = true;
    this.touch();
  }

  async _equirectFromCube(cubeTex) {
    // the studio light as a small equirect float texture (the path tracer reads equirect maps)
    const w = 256, h = 128;
    const rt = new THREE.WebGLRenderTarget(w, h, { type: THREE.FloatType });
    const mat = new THREE.ShaderMaterial({
      uniforms: { env: { value: cubeTex } },
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: `uniform samplerCube env; varying vec2 vUv;
        void main(){ float phi = (vUv.x - 0.5) * 6.2831853; float lat = (vUv.y - 0.5) * 3.14159265;
          vec3 d = vec3(cos(lat) * cos(phi), sin(lat), cos(lat) * sin(phi));
          gl_FragColor = vec4(textureLod(env, d, 0.0).rgb, 1.0); }`,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
    const sc = new THREE.Scene(); sc.add(quad);
    const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.renderer.setRenderTarget(rt);
    this.renderer.render(sc, cam);
    const px = new Float32Array(w * h * 4);
    this.renderer.readRenderTargetPixels(rt, 0, 0, w, h, px);
    this.renderer.setRenderTarget(null);
    rt.dispose(); mat.dispose();
    const tex = new THREE.DataTexture(px, w, h, THREE.RGBAFormat, THREE.FloatType);
    tex.minFilter = THREE.LinearFilter; tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    return tex;
  }

  applyEnvRotation() {
    const tex = this.scene.environment;
    if (!tex) return;
    // turn the room so that its window lights the model from the front left, as the camera first sees it -
    // then by as much as the person asks
    const sun = tex.userData.sun || new THREE.Vector3(0.3, 0.8, 0.5).normalize();
    const az = Math.atan2(sun.z, sun.x);
    const want = THREE.MathUtils.degToRad(125);
    const rot = az - want + THREE.MathUtils.degToRad(this.envRotDeg);
    this.scene.environmentRotation.set(0, rot, 0);
    this.scene.backgroundRotation.set(0, rot, 0);
    const d = sun.clone().applyAxisAngle(new THREE.Vector3(0, 1, 0), rot);
    d.y = Math.max(d.y, 0.35);
    d.normalize();
    this.sunDir = d;
    this.fitShadow();
    this.ptSceneDirty = true;
    this.touch();
  }

  makeDesk(textures) {
    if (this.desk) { this.scene.remove(this.desk); }
    const W = 2400, D = 1600;
    const g = new THREE.Group();
    const loader = new THREE.TextureLoader();
    const tex = (name, srgb) => {
      const t = loader.load(`static/assets/${name}`, () => { this.ptSceneDirty = true; this.touch(); });
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.repeat.set(W / 1830, D / 1830);
      t.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      return t;
    };
    this.deskSize = [W, D];
    const top = new THREE.Mesh(new THREE.PlaneGeometry(W, D), new THREE.MeshPhysicalMaterial({
      map: tex(textures.color, true), roughnessMap: tex(textures.rough, false), normalMap: tex(textures.normal, false),
      roughness: 1.0, metalness: 0, normalScale: new THREE.Vector2(0.6, 0.6),
      // (no clear coat: the path tracer draws a clear-coated textured surface black)
    }));
    top.rotation.x = -Math.PI / 2;
    top.receiveShadow = true;
    top.userData.isDesk = true;
    g.add(top);
    const body = new THREE.Mesh(new THREE.BoxGeometry(W, 30, D), new THREE.MeshStandardMaterial({ color: 0x6b4a2e, roughness: 0.7 }));
    body.position.y = -15.2;
    body.receiveShadow = true;
    body.userData.isDesk = true;
    g.add(body);
    this.desk = g;
    this.scene.add(g);
    this.ptSceneDirty = true;
  }

  setDeskVisible(v) {
    if (this.desk) this.desk.visible = v;
    this.ptSceneDirty = true;
    this.touch();
  }

  // ------------------------------------------------------------------ framing, shadows
  setContentBox(box) {
    this.contentBox.copy(box);
    this.fitShadow();
  }

  fitShadow() {
    const b = this.contentBox;
    const c = b.getCenter(new THREE.Vector3());
    const r = Math.max(b.getSize(new THREE.Vector3()).length() / 2, 50);
    const d = this.sunDir || new THREE.Vector3(-0.4, 0.8, 0.45).normalize();
    this.key.position.copy(c).addScaledVector(d, r * 4);
    this.key.target.position.copy(c);
    const sc = this.key.shadow.camera;
    sc.left = -r * 1.15; sc.right = r * 1.15; sc.top = r * 1.15; sc.bottom = -r * 1.15;
    sc.near = r * 1.5; sc.far = r * 7;
    sc.updateProjectionMatrix();
    this.key.shadow.needsUpdate = true;
    this.renderer.shadowMap.needsUpdate = true;
  }

  view(kind, box = null) {
    const b = box || this.modelBox || this.contentBox;
    const c = b.getCenter(new THREE.Vector3());
    const size = b.getSize(new THREE.Vector3());
    const r = Math.max(size.length() / 2, 20);
    const el = (deg) => THREE.MathUtils.degToRad(deg);
    const dirs = {
      iso: [Math.sin(0.62) * Math.cos(0.5), Math.sin(0.5), Math.cos(0.62) * Math.cos(0.5)],
      build: [Math.sin(0.55) * Math.cos(el(42)), Math.sin(el(42)), Math.cos(0.55) * Math.cos(el(42))],
      front: [0, 0.12, 1], side: [1, 0.12, 0], top: [0.0001, 1, 0.08], fit: null,
    };
    let dir = dirs[kind];
    if (!dir) dir = this.camera.position.clone().sub(this.controls.target).normalize().toArray();
    const v = new THREE.Vector3(...dir).normalize();
    // the nearest the camera can stand along v with every corner of the box in the picture
    const up = Math.abs(v.y) > 0.99 ? new THREE.Vector3(0, 0, -1) : new THREE.Vector3(0, 1, 0);
    const right = new THREE.Vector3().crossVectors(up, v).normalize();
    const upv = new THREE.Vector3().crossVectors(v, right).normalize();
    // (the side panels cover the edges of the canvas: fit into the part of it between them)
    const covered = this.coveredWidth ? this.coveredWidth() : 0;
    const el2 = this.canvas.parentElement;
    const visW = Math.max(el2.clientWidth - covered, el2.clientWidth * 0.5);
    const tv = Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2), th = tv * this.camera.aspect * visW / el2.clientWidth;
    let fit = 0;
    for (const x of [b.min.x, b.max.x]) for (const y of [b.min.y, b.max.y]) for (const z of [b.min.z, b.max.z]) {
      const p = new THREE.Vector3(x, y, z).sub(c);
      const toward = p.dot(v);
      fit = Math.max(fit, toward + Math.abs(p.dot(right)) / th, toward + Math.abs(p.dot(upv)) / tv);
    }
    fit = Math.max(fit * 1.06, 40);
    this.stopFly();
    this.controls.target.copy(c);
    this.camera.position.copy(c).addScaledVector(v, fit);
    this.fitClip(true);
    this.controls.update();
    this.focus();
    this.touch();
  }

  focus() {
    // the depth of field is focused on the middle of what is looked at
    this.camera.focusDistance = this.camera.position.distanceTo(this.controls.target);
  }

  // the near and far planes kept to the distance looked from (close in on a stud, or the whole desk from afar)
  fitClip(always = false) {
    const cam = this.camera, d = cam.position.distanceTo(this.controls.target);
    const near = THREE.MathUtils.clamp(d / 200, 0.5, 20), far = Math.max(d * 60, 8000);
    if (always || Math.abs(near / cam.near - 1) > 0.15 || Math.abs(far / cam.far - 1) > 0.15) {
      cam.near = near;
      cam.far = far;
      cam.updateProjectionMatrix();
    }
  }

  // ------------------------------------------------------------------ the camera: turn, move, zoom
  // A left-drag turns the view round its centre (with the Move mode on, it moves the view); a right-drag, a
  // middle-drag or a Shift-drag moves it - the point grabbed stays under the pointer; the wheel or a pinch zooms
  // toward what is under the pointer, which stays where it is in the picture; a double-click centres the view on the
  // point clicked. The view's centre (what a turn goes round) follows: to the depth of what was zoomed or grabbed.
  wireNavigation() {
    const cv = this.canvas, host = cv.parentElement;
    // the wheel: zoomed here, not by the controls (theirs goes only toward the view's centre, 5% a notch)
    let last = { t: 0, x: -1e9, y: -1e9, P: null }, pinching = false;
    host.addEventListener('wheel', (e) => {
      if (e.target !== cv || !this.controls.enabled) return;
      e.preventDefault();
      e.stopPropagation();
      if (pinching) return;                         // (Safari's pinch comes as gesture events too)
      let dy = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 100 : 1);
      if (!dy) return;
      const now = performance.now();
      // (the point zoomed toward is found once for a run of wheel events at one place of the page)
      if (!last.P || now - last.t > 160 || Math.hypot(e.clientX - last.x, e.clientY - last.y) > 3) {
        last.P = this.worldAt(e.clientX, e.clientY);
      }
      Object.assign(last, { t: now, x: e.clientX, y: e.clientY });
      // a notch of a mouse's wheel: 14% nearer; a pinch (Ctrl held: the browser's sign of one) as the fingers go
      dy = THREE.MathUtils.clamp(dy, -300, 300);
      this.zoomAt(e.clientX, e.clientY, Math.exp(dy * (e.ctrlKey ? 0.01 : 0.0015)), last.P);
    }, { capture: true, passive: false });
    // Safari's pinch on a trackpad
    let g0 = 1;
    cv.addEventListener('gesturestart', (e) => { e.preventDefault(); pinching = true; g0 = 1; last.P = this.worldAt(e.clientX, e.clientY); });
    cv.addEventListener('gesturechange', (e) => {
      e.preventDefault();
      if (!(e.scale > 0)) return;
      this.zoomAt(e.clientX, e.clientY, g0 / e.scale, last.P);
      g0 = e.scale;
    });
    cv.addEventListener('gestureend', (e) => { e.preventDefault(); pinching = false; });
    // a drag that moves the view: the view's centre first brought to the depth of the point grabbed (the picture
    // does not change) - then that point stays under the pointer as it goes
    host.addEventListener('pointerdown', (e) => {
      if (e.target !== cv || !this.controls.enabled) return;
      this.stopFly();
      const mb = this.controls.mouseButtons, M = THREE.MOUSE;
      const act = e.pointerType === 'mouse' || e.pointerType === 'pen'
        ? ({ 0: mb.LEFT, 1: mb.MIDDLE, 2: mb.RIGHT })[e.button]
        : (this.controls.touches.ONE === THREE.TOUCH.PAN ? M.PAN : M.ROTATE);
      let pan = act === M.PAN;
      if ((act === M.PAN || act === M.ROTATE) && (e.ctrlKey || e.metaKey || e.shiftKey)) pan = !pan;   // (as the controls do)
      if (pan) this.anchorAt(e.clientX, e.clientY);
    }, { capture: true });
    // a double-click: the view slides so that the point clicked is its centre (what a turn then goes round)
    cv.addEventListener('dblclick', (e) => {
      const P = this.pointUnder ? this.pointUnder(e.clientX, e.clientY) : null;
      if (P) this.centreOn(P);
    });
  }

  // the point under a point of the page: of a part (pointUnder), else of the desk's top, else at the depth of the
  // view's centre
  worldAt(x, y) {
    const hit = this.pointUnder ? this.pointUnder(x, y) : null;
    if (hit) return hit.clone();
    const rect = this.canvas.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((x - rect.left) / rect.width) * 2 - 1, -((y - rect.top) / rect.height) * 2 + 1), this.camera);
    const o = ray.ray.origin, d = ray.ray.direction;
    const c = this.controls, fwd = c.target.clone().sub(o).normalize();
    const depth = c.target.clone().sub(o).dot(fwd);
    if (d.y < -1e-4 && o.y > 0) {
      const t = -o.y / d.y, p = o.clone().addScaledVector(d, t);
      const [W, D] = this.deskSize || [2400, 1600];
      if (Math.abs(p.x) <= W / 2 && Math.abs(p.z) <= D / 2 && t * d.dot(fwd) < depth * 4) return p;
    }
    return o.clone().addScaledVector(d, depth / Math.max(d.dot(fwd), 1e-3));
  }

  // where a zoom by f (below 1: nearer) toward the point P leaves the camera and the view's centre: the camera goes
  // along the line to P - P stays where it is in the picture - and the centre comes to P's depth
  zoomedTo(P, f) {
    const c = this.controls, cam = this.camera.position;
    const fwd = c.target.clone().sub(cam).normalize();
    const to = P.clone().sub(cam);
    const dist = to.length(), depth = to.dot(fwd);
    if (!(dist > 1e-6) || depth < 1e-3) return null;
    const cos = depth / dist;
    let nd = THREE.MathUtils.clamp(dist * f, c.minDistance / cos, c.maxDistance / cos);
    if ((f < 1 && nd > dist) || (f > 1 && nd < dist)) nd = dist;     // (as near, or as far, as it goes)
    const pos = cam.clone().addScaledVector(to, 1 - nd / dist);
    return { pos, target: pos.clone().addScaledVector(fwd, nd * cos) };
  }

  zoomAt(x, y, f, P = null) {
    const z = this.zoomedTo(P || this.worldAt(x, y), f);
    if (!z) return;
    this.fly = null;
    this.controls.dispatchEvent({ type: 'start' });
    this.camera.position.copy(z.pos);
    this.controls.target.copy(z.target);
    this.fitClip();
    this.controls.update();
    this.focus();
    this.touch();
    this.controls.dispatchEvent({ type: 'end' });
  }

  // a step of zoom (the + and − buttons, keys) toward what is in the middle of the view
  zoomStep(f) {
    const r = this.canvas.getBoundingClientRect();
    const base = this.fly ? this.fly : null;
    if (base) { this.camera.position.copy(base.p1); this.controls.target.copy(base.t1); this.fly = null; }
    const z = this.zoomedTo(this.worldAt(r.left + r.width / 2, r.top + r.height / 2), f);
    if (z) this.flyTo(z.pos, z.target, 220);
  }

  // the view moved across by shares of what it shows (dx right, dy up), or turned round its centre by degrees
  nudge(dx, dy) {
    const c = this.controls, cam = this.camera;
    if (this.fly) { cam.position.copy(this.fly.p1); c.target.copy(this.fly.t1); cam.lookAt(c.target); this.fly = null; }
    cam.updateMatrixWorld();
    const h = 2 * cam.position.distanceTo(c.target) * Math.tan(THREE.MathUtils.degToRad(cam.fov) / 2);
    const v = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0).multiplyScalar(dx * h)
      .addScaledVector(new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1), dy * h);
    this.flyTo(cam.position.clone().add(v), c.target.clone().add(v), 160);
  }

  turn(degAround, degUp) {
    const c = this.controls, cam = this.camera;
    if (this.fly) { cam.position.copy(this.fly.p1); c.target.copy(this.fly.t1); this.fly = null; }
    const s = new THREE.Spherical().setFromVector3(cam.position.clone().sub(c.target));
    s.theta += THREE.MathUtils.degToRad(degAround);
    s.phi = THREE.MathUtils.clamp(s.phi - THREE.MathUtils.degToRad(degUp), Math.max(c.minPolarAngle, 0.02), c.maxPolarAngle);
    this.flyTo(c.target.clone().add(new THREE.Vector3().setFromSpherical(s)), c.target.clone(), 160, true);
  }

  // the view's centre to the depth of the point under (x, y): the picture does not change
  anchorAt(x, y) {
    const c = this.controls, cam = this.camera.position;
    const fwd = c.target.clone().sub(cam).normalize();
    const depth = this.worldAt(x, y).sub(cam).dot(fwd);
    if (depth > c.minDistance && depth < c.maxDistance) {
      // (a turn still coasting on would now go round another centre: it is stopped - the view was taken hold of)
      if (c._sphericalDelta) c._sphericalDelta.set(0, 0, 0);
      if (c._panOffset) c._panOffset.set(0, 0, 0);
      c.target.copy(cam).addScaledVector(fwd, depth);
      this.focus();
    }
  }

  centreOn(P) {
    const c = this.controls, cam = this.camera.position;
    const fwd = c.target.clone().sub(cam).normalize();
    const depth = Math.max(P.clone().sub(cam).dot(fwd), c.minDistance);
    this.flyTo(P.clone().addScaledVector(fwd, -depth), P.clone(), 320);
  }

  // the camera and the view's centre taken to where they are to be over ms milliseconds (round the centre: an arc)
  flyTo(pos, target, ms = 250, arc = false) {
    const c = this.controls;
    if (c._sphericalDelta) c._sphericalDelta.set(0, 0, 0);
    if (c._panOffset) c._panOffset.set(0, 0, 0);
    c.dispatchEvent({ type: 'start' });
    this.fly = { p0: this.camera.position.clone(), t0: c.target.clone(), p1: pos.clone(), t1: target.clone(),
      start: performance.now(), ms, arc };
  }

  stepFly() {
    const f = this.fly;
    if (!f) return;
    const u = Math.min((performance.now() - f.start) / f.ms, 1);
    const e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
    this.controls.target.lerpVectors(f.t0, f.t1, e);
    if (f.arc) {
      // (a turn: round the centre at the same distance, not along the chord)
      const a = new THREE.Spherical().setFromVector3(f.p0.clone().sub(f.t0));
      const b = new THREE.Spherical().setFromVector3(f.p1.clone().sub(f.t1));
      let dt = b.theta - a.theta;
      if (dt > Math.PI) dt -= 2 * Math.PI; else if (dt < -Math.PI) dt += 2 * Math.PI;
      const s = new THREE.Spherical(a.radius + (b.radius - a.radius) * e, a.phi + (b.phi - a.phi) * e, a.theta + dt * e);
      this.camera.position.copy(this.controls.target).add(new THREE.Vector3().setFromSpherical(s));
    } else {
      this.camera.position.lerpVectors(f.p0, f.p1, e);
    }
    this.fitClip();
    this.focus();
    this.touchView();
    if (u >= 1) {
      this.fly = null;
      this.controls.dispatchEvent({ type: 'end' });
    }
  }

  // (a camera on its way somewhere stopped where it is - and the view no longer counted as being moved)
  stopFly() {
    if (!this.fly) return;
    this.fly = null;
    this.controls.dispatchEvent({ type: 'end' });
  }

  setDrag(mode) {
    this.dragMode = mode === 'move' ? 'move' : 'turn';
    const move = this.dragMode === 'move';
    this.controls.mouseButtons.LEFT = move ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
    this.controls.touches.ONE = move ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE;
    this.canvas.parentElement.classList.toggle('cam-move', move);
  }

  setFStop(f) {
    this.camera.fStop = f > 0 ? f : 64;
    this.ptCameraDirty = true;
    this.touch();
  }

  // ------------------------------------------------------------------ the loop
  touch() {
    this.dirty = true;
    this.partsDirty = true;
    this.ptCameraDirty = true;
    this.lastTouch = performance.now();
  }

  // the view moved and nothing in the scene did (a drag, the wheel, a flight to a part): the frame leaves the
  // batches and the shadow casters' signature as they are - on a scene of 375,000 parts, most of a frame (round 36)
  touchView() {
    this.dirty = true;
    this.ptCameraDirty = true;
    this.lastTouch = performance.now();
  }

  // what casts shadows, as a string: each visible caster's place, turn and shape, in the order they stand in the
  // scene - a part moved (an edit, a motion, a replay), shown, hidden, added or given another mesh changes it
  casterSignature() {
    let n = 0, s = 0, g = 0;
    this.scene.traverseVisible((o) => {
      if (!o.isMesh || !o.castShadow) return;
      const e = o.matrixWorld.elements;
      n += 1;
      const w = (n % 89) + 1;
      s += w * (e[12] + 1.37 * e[13] + 1.91 * e[14] + 3.1 * e[0] + 3.7 * e[5] + 4.3 * e[10] + 5.3 * e[4] +
                6.1 * e[8] + 7.3 * e[1] + 8.9 * e[2] + 9.7 * e[6] + 11.3 * e[9]);
      g += w * (o.geometry ? o.geometry.id : 0);
    });
    return `${n}:${s}:${g}`;
  }

  sceneChanged() {
    this.ptSceneDirty = true;
    this.lastSceneChange = performance.now();
    this.touch();
  }

  resize() {
    const el = this.canvas.parentElement;
    const w = Math.max(el.clientWidth, 1), h = Math.max(el.clientHeight, 1);
    this.renderer.setSize(w, h, false);
    const pr = this.renderer.getPixelRatio();
    this.composer.setSize(w, h);
    this.composer.setPixelRatio(pr);
    this.ptComposer.setSize(w, h);
    this.ptComposer.setPixelRatio(pr);
    this.gtao.setSize(w * pr, h * pr);
    this.outline.setSize(w * pr, h * pr);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.touch();
  }

  loop(ts) {
    requestAnimationFrame(this.loop);
    this.timer.update(ts);
    const dt = Math.min(this.timer.getDelta(), 0.1);
    this.stepFly();
    this.controls.update();
    this.settleCoast();
    // (the camera stays above the desk's top: a move down along it slides over it)
    const lift = 1 - this.camera.position.y;
    if (lift > 0) { this.camera.position.y += lift; this.controls.target.y += lift; this.controls.update(); }
    for (const t of this.tickers) if (t(dt)) this.touch();
    const now = performance.now();
    // (a frame drawn without ambient occlusion while the view moved: once it has stood still a moment, one with it)
    if (this._fastAt && now - this._fastAt > 150) this.dirty = true;
    if (this.dirty) {
      this.dirty = false;
      this.ptActive = false;
      if (this.partsDirty) {
        this.partsDirty = false;
        this.scene.updateMatrixWorld();
        this.batches.sync(this.outline.selectedObjects);
        const sig = this.casterSignature();
        if (sig !== this._casterSig) {
          this._casterSig = sig;
          this.renderer.shadowMap.needsUpdate = true;
        }
      } else {
        // the view alone moved: the model's frame - every part in it, 375,000 of them in a campus - stands as it
        // stood, and only the rest of the scene (the light, the desk, a measurement) is brought up to date; the
        // renderer, which would go through every part again for each pass, is told so below (round 36)
        for (const o of this.scene.children) if (o !== this.ld) o.updateMatrixWorld();
      }
      // a big model while the view moves: the ambient occlusion pass - every part drawn a second time - waits
      // until the view is still (only where a frame with it takes over 30 ms: an 8,000-part street, not a car)
      const c = this.camera;
      const cam = `${c.position.x},${c.position.y},${c.position.z},${c.quaternion.x},${c.quaternion.y},` +
                  `${c.quaternion.z},${c.quaternion.w},${c.zoom},${c.fov}`;
      const moving = cam !== this._camSig;
      this._camSig = cam;
      const skipAO = moving && this.gtao.enabled && this._fullMs > 30;
      // (and a huge scene's parts far from the camera drawn with their coarse shapes while it moves, those near it
      // with their own - not while the shadows are being drawn again: those stay as the parts are)
      const coarse = moving && this.batches.coarseReady && !this.renderer.shadowMap.needsUpdate;
      const t0 = performance.now();
      if (skipAO) this.gtao.enabled = false;
      if (coarse) this.batches.coarse(true);
      this.scene.matrixWorldAutoUpdate = false;           // (brought up to date above)
      try {
        this.composer.render();
      } finally {
        this.scene.matrixWorldAutoUpdate = true;
        if (coarse) this.batches.coarse(false);
        if (skipAO) this.gtao.enabled = true;
      }
      if (skipAO || coarse) this._fastAt = now;
      else {
        this._fastAt = 0;
        if (this.gtao.enabled) this._fullMs = performance.now() - t0;
      }
      this.onAfterRender && this.onAfterRender();
      this.setHud('Real-time', '');
      return;
    }
    // (what the path tracer cannot draw - a measurement's line, a section - keeps the view real-time; ptHeld says why)
    const held = this.stillWanted || !this.ptHeld ? '' : this.ptHeld();
    const settled = !this.ptSceneDirty || this.stillWanted || now - this.lastSceneChange > this.sceneIdleMs;
    // (path traced when the person has turned it on, or for a still being rendered)
    const tracing = this.ptEnabled || this.stillWanted;
    if (tracing && !held && settled && now - this.lastTouch > this.idleMs) this.pathTrace();
    else if (this.ptEnabled && held && this._hudExtra !== held) this.setHud('Real-time', held);
  }

  // after a drag the camera coasts on (damping), ever slower, for a second or two; once what is left of the turn is
  // a fraction of a degree it is dropped - the path tracer starts then instead of after the creep
  settleCoast() {
    const c = this.controls, d = c._sphericalDelta, p = c._panOffset;
    if (this.dragging || !c.enableDamping || !d) return;
    const turn = Math.abs(d.theta) + Math.abs(d.phi), pan = p ? p.length() : 0;
    if ((turn > 0 || pan > 0) && turn < 0.004 && pan < 0.5) {
      d.set(0, 0, 0);
      if (p) p.set(0, 0, 0);
    }
  }

  async pathTrace() {
    if (this.ptBuilding) return;
    if (this.ptSceneDirty) {
      this.ptBuilding = true;
      this.setHud('Path tracing', 'preparing…');
      this.focus();
      this.camera.updateMatrixWorld();
      await new Promise((r) => setTimeout(r, 30));          // (let the HUD say so before the build blocks)
      if (this.dirty) { this.ptBuilding = false; return; }
      try {
        const t0 = performance.now();
        this.batches.hidden(() => this.pt.setScene(this.scene, this.camera));
        this.ptBuildMs = performance.now() - t0;
      } catch (e) {
        console.error(e);
        this.ptEnabled = false;
        this.setHud('Real-time', 'path tracing failed');
      }
      this.ptBuilding = false;
      this.ptSceneDirty = false;
      this.ptCameraDirty = false;
      return;
    }
    if (this.ptCameraDirty) {
      this.focus();
      this.pt.updateCamera();
      this.ptCameraDirty = false;
    }
    // (converged: the GPU rests - but a picture the real-time view drew over is drawn again first)
    if (this.pt.samples >= this.ptMaxSamples && this.ptActive && !this.stillWanted) {
      this.setHud('Path tracing', `${Math.floor(this.pt.samples)} samples · done`);
      return;
    }
    this.pt.renderSample();
    this.ptActive = true;
    this.onAfterRender && this.onAfterRender();
    this.setHud('Path tracing', `${Math.floor(this.pt.samples)} samples`);
  }

  setHud(mode, extra) {
    if (!this.hud) return;
    if (this._hudMode !== mode) {
      this.hud.mode.textContent = mode;
      this.hud.mode.classList.toggle('pt', mode === 'Path tracing');
      this._hudMode = mode;
    }
    if (this._hudExtra !== extra) {
      this.hud.extra.textContent = extra;
      this._hudExtra = extra;
    }
  }

  setPathTracing(on) {
    this.ptEnabled = on;
    this.touch();
  }

  // a still of what is on the canvas now
  snapshot(name = 'brickcad') {
    this.canvas.toBlob((b) => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(b);
      a.download = `${name}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    }, 'image/png');
  }

  // keep path tracing until `samples`, then save the picture: a photo - path traced even while a tool would hold
  // the real-time view, and without a selection's outline; path tracing off, the view is real-time again after
  renderStill(samples, name, onProgress) {
    return new Promise((resolve) => {
      this.stillWanted = true;
      const kept = this.outline.selectedObjects;
      this.outline.selectedObjects = [];
      this.ptActive = false;                             // (drawn again, without the outline)
      const t = () => {
        if (this.dirty || this.ptBuilding || this.pt.samples < samples) {
          onProgress && onProgress(this.pt.samples, samples);
          return false;
        }
        this.tickers.delete(t);
        this.snapshot(name);
        this.stillWanted = false;
        if (!this.outline.selectedObjects.length) this.outline.selectedObjects = kept;
        this.ptActive = false;
        if (!this.ptEnabled) this.touch();
        resolve();
        return false;
      };
      this.tickers.add(t);
    });
  }
}

// the direction of the brightest patch of an equirect environment (its window or lamp), in three.js's
// equirect convention, for the real-time key light and its shadows
function brightestDirection(tex) {
  const img = tex.image;
  if (!img || !img.data) return new THREE.Vector3(0.3, 0.8, 0.5).normalize();
  const { width: w, height: h, data } = img;
  const step = Math.max(1, Math.floor(w / 256));
  let best = -1, bu = 0.5, bv = 0.75;
  const ch = data.length / (w * h);
  for (let y = 0; y < h; y += step) {
    // rows as the texture is sampled: v from the bottom
    const v = tex.flipY ? 1 - (y + 0.5) / h : (y + 0.5) / h;
    if (v < 0.52) continue;                       // (only above the horizon: windows, lamps, not floor patches)
    for (let x = 0; x < w; x += step) {
      const i = (y * w + x) * ch;
      let r = data[i], g = data[i + 1], b = data[i + 2];
      if (data instanceof Uint16Array) {
        r = THREE.DataUtils.fromHalfFloat(r); g = THREE.DataUtils.fromHalfFloat(g); b = THREE.DataUtils.fromHalfFloat(b);
      }
      const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      if (l > best) { best = l; bu = (x + 0.5) / w; bv = v; }
    }
  }
  const phi = (bu - 0.5) * Math.PI * 2;
  const lat = (bv - 0.5) * Math.PI;
  return new THREE.Vector3(Math.cos(lat) * Math.cos(phi), Math.sin(lat), Math.cos(lat) * Math.sin(phi)).normalize();
}
