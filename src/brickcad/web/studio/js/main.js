// brickcad studio: the page. A model on a desk, its building replayed, its mechanisms set going.
import * as THREE from 'three';
import { getJSON, postJSON, followEvents } from './api.js';
import { Materials } from './materials.js';
import { Parts } from './parts.js';
import { Stage, LDU } from './stage.js';
import { Replay } from './replay.js';
import { MotionPlayer } from './motion.js';
import { Editor } from './edit.js';
import { Thumbs } from './thumbs.js';

const $ = (id) => document.getElementById(id);
const DESK = { color: 'oak_veneer_01_diff_2k.jpg', rough: 'oak_veneer_01_rough_1k.jpg', normal: 'oak_veneer_01_nor_gl_1k.jpg' };

const app = {
  stage: null, materials: null, parts: null, scene: null, plan: null,
  instMeshes: [], unitGroups: new Map(), heads: new Map(),
  selected: [], tool: 'select', tab: 'build', look: 'photo', cameraMoved: false,
  // pose: the motions made so far, [{part, about, mode, q}], each from where the one before left the model -
  // the next motion goes on from there (none: the model as built)
  pose: [], motionSeq: 0,
  loadedRev: null, loadedSession: null,
  // selIds: what the edits act on (a part's id; a whole submodel's as placed); model: a submodel shown by itself
  // (null: the whole model, main); hidden: the ids hidden by Hide / Isolate, kept when the model is drawn again
  selIds: [], model: null, main: null, models: [], hidden: new Set(), busy: false, editor: null,
  // folder: where this brickcad works (an agent's project), from /api/session
  folder: '',
  // building along: the parts the step the replay waits at brought in (outlined while nothing is picked)
  stepOutlined: [],
};
window.brickcadStudio = app;              // (for the console, and for checks)

// ---------------------------------------------------------------- small helpers
let toastTimer = null;
function toast(msg, err = false, ms = 3200) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.toggle('err', err);
  t.classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('on'), ms);
}
function loading(text, frac = null) {
  const el = $('loading');
  if (text === null) { el.classList.add('done'); return; }
  el.classList.remove('done');
  $('loading-text').textContent = text;
  $('loading-bar').style.width = frac === null ? '0%' : `${Math.round(frac * 100)}%`;
}
const fmt = (x, d = 1) => (Math.round(x * 10 ** d) / 10 ** d).toLocaleString();
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
// (the model shown, when it is a submodel by itself)
const mq = () => (app.model ? `?model=${encodeURIComponent(app.model)}` : '');

// ---------------------------------------------------------------- loading the model
// a model being built (an agent at work) is planned once it has been still this long: the plan is seconds of work
// in the process the agent works in, to be done again at its next change
// (after the person's own edit: sooner - the plan of a few hundred parts is a second's work)
const QUIET_MS = 15000, OWN_QUIET_MS = 4000;
const BIG_SCENE = 40000;     // parts: a scene bigger has its motions worked out when asked for, its studs no logos
let planTimer = null;

async function loadModel({ fit = true, live = false, keep = undefined, own = false } = {}) {
  // live: the same model again, changed by whoever works on it - redrawn without the loading screen; what is picked
  // stays picked (keep: the ids to pick instead)
  const st = app.stage;
  const wasEmpty = !app.scene || !app.scene.n_parts;
  const framed = st.modelBox ? st.modelBox.clone() : null;
  const keepIds = keep !== undefined && keep !== null ? keep : (live ? app.selIds.slice() : []);
  if (!live) { loading('Reading the model…', 0); app.hidden.clear(); }
  let sc;
  try {
    sc = await getJSON(`/api/scene${mq()}`);
  } catch (e) {
    if (!app.model) throw e;
    app.model = null;                                   // (the submodel shown is gone: the whole model again)
    sc = await getJSON('/api/scene');
  }
  app.scene = sc;
  app.loadedRev = sc.rev;
  if (!app.model) app.main = sc.model;
  if (live && app.replay.active) app.replay.setActive(false);
  $('model-name').textContent = `${sc.model}${sc.source ? '' : ''}`;
  $('model-name').title = sc.source || sc.model;
  showName();
  // where the model stands: the middle of its footprint at the origin, its lowest point on the desk - when it is
  // opened; one being changed stays where it stands (a part moved one stud moves one stud on the desk, the rest
  // stays put), only lifted if a part would go into the desk
  const lo = sc.bbox[0], hi = sc.bbox[1];
  const at = st.ldInner.position;
  if (!live || wasEmpty || !sc.n_parts) at.set(-(lo[0] + hi[0]) / 2, -sc.floor_y, -(lo[2] + hi[2]) / 2);
  else if (at.y > -sc.floor_y) at.y = -sc.floor_y;
  if (await buildParts(live) === false || app.scene !== sc) return;   // (another model came meanwhile)
  applyHidden();
  if (!live) st.lastSceneChange = 0;                     // (a model opened: path traced, when on, as soon as the view is still)
  // (no parts yet: a patch of desk 18 cm across is framed, and the page says why it is empty)
  const box = sc.n_parts ? modelBox() : new THREE.Box3(new THREE.Vector3(-90, 0, -90), new THREE.Vector3(90, 30, 90));
  $('empty-hint').classList.toggle('hidden', !!sc.n_parts);
  st.modelBox = box;
  st.setContentBox(box);
  // a model is framed when it is opened; one being built is framed again when its first parts come and when it
  // grows out of the view - unless the person has moved the camera since
  const grew = framed && !framed.clone().expandByScalar(4).containsBox(box);
  if (fit || (live && wasEmpty && sc.n_parts)) { st.view('iso', live ? roomy(box) : box); app.cameraMoved = false; }
  else if (live && grew && !app.cameraMoved) st.view('fit', roomy(box));
  facts();
  bom();
  await showModels();
  selectIds(keepIds);
  app.editor.modelChanged();
  if (!live) loading(null);
  app.motionsList = null;
  $('m-list').innerHTML = '<option value="">Mechanisms…</option>';
  clearMotion();
  clearTimeout(planTimer);
  if (live) {
    // (the motions are worked out when the Motion tab is opened)
    app.plan = null;
    setBuildEnabled(false, own ? 'the build is planned again in a moment…' : 'the model is being built…');
    planTimer = setTimeout(() => {
      if (app.scene !== sc) return;
      planBuild(sc);
      if (app.tab === 'motion') loadMotions();
    }, own ? OWN_QUIET_MS : QUIET_MS);
    return;
  }
  await planBuild(sc);
  if (app.tab === 'motion') loadMotions();
  // (a huge scene's motions need its whole check and its mechanism - minutes at 375,000 parts: worked out when the
  // Motion tab is opened, not ahead, so the rest the page asks for is not held up behind it)
  if ((sc.n_parts || 0) <= BIG_SCENE) prefetchMotions(sc.rev);
}

// a model being built framed with room round it while it is small (the first brick is not the whole view)
function roomy(box, min = 70) {
  const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3());
  const hx = Math.max(s.x, min) / 2, hz = Math.max(s.z, min) / 2;
  return new THREE.Box3(new THREE.Vector3(c.x - hx, box.min.y, c.z - hz),
    new THREE.Vector3(c.x + hx, Math.max(box.max.y, box.min.y + min / 3), c.z + hz));
}

function applyHidden() {
  for (const m of app.instMeshes) if (m) m.visible = !app.hidden.has(m.userData.inst.id);
}

// the folder this brickcad works in (an agent's project, where its models are saved): with several agents at work,
// each with a page of its own, the pages are told apart by it - in the top bar and the browser tab
const folderName = () => (app.folder ? app.folder.split(/[\\/]/).filter(Boolean).pop() || app.folder : '');
function showName() {
  const base = folderName();
  $('folder').textContent = base;
  $('folder').title = app.folder ? `Working in ${app.folder} - a model saved by name goes here` : '';
  $('folder').classList.toggle('hidden', !base);
  if (app.scene) document.title = `${base ? `${base} · ` : ''}${app.scene.model} — brickcad studio`;
}

// the models of the file, to show one by itself (a submodel: its parts are then edited one by one)
async function showModels() {
  try {
    const info = await getJSON('/api/session');
    if (info.folder !== undefined && info.folder !== app.folder) { app.folder = info.folder; showName(); }
    app.main = info.model;
    app.models = info.models || [];
    const many = app.models.length > 1;
    $('show-row').classList.toggle('hidden', !many);
    if (!many) return;
    const shown = app.model || info.model;
    const names = [info.model, ...app.models.filter((n) => n !== info.model)];
    $('show-model').innerHTML = names.map((n) => `<option value="${esc(n)}"${n === shown ? ' selected' : ''}>${esc(n)}${n === info.model ? ' (the whole model)' : ''}</option>`).join('');
  } catch (e) { /* (an older server) */ }
}

function showModel(name) {
  app.model = !name || name === app.main ? null : name;
  app.hidden.clear();
  select([]);
  redraw({ fit: true, live: false });
}

async function planBuild(sc) {
  // the building, planned in the background (the way each part goes in is worked out by the assembly check)
  setBuildEnabled(false, 'planning the build…');
  try {
    const plan = await getJSON(`/api/build${mq()}`);
    if (app.scene !== sc) return;                       // (the model changed meanwhile)
    if (!plan.steps.length) { setBuildEnabled(false, 'no parts yet'); return; }
    app.plan = plan;
    regroup();
    app.replay.setPlan(plan, app.unitGroups);
    setBuildEnabled(true);
    updateBuildUI(app.replay.nSteps);
    facts();
  } catch (e) {
    setBuildEnabled(false, 'no build plan');
    console.error(e);
  }
}

async function prefetchMotions(rev) {
  // what moves, and the first motion's frames, worked out while the person looks at the model (the server
  // keeps them): the Motion tab then opens at once
  try {
    const r = await getJSON(`/api/motions${mq()}`);
    if (!app.scene || app.scene.rev !== rev) return;
    app.motionsPrefetched = r;
    for (const m of r.motions.slice(0, 2)) {
      if (!app.scene || app.scene.rev !== rev) return;
      await postJSON('/api/motion', { part: m.part, about: m.about, mode: m.mode, model: app.model || '', ahead: true }).catch(() => {});
    }
  } catch (e) { /* the Motion tab asks again */ }
}

async function buildParts(quiet = false) {
  const st = app.stage, sc = app.scene;
  // a huge scene is drawn without the logo on its studs, unless the person has asked for it: seven times fewer
  // triangles (a campus of 375,000 parts: 2,163 million with them, 301 million without - with them a frame took
  // 850 ms while the view turned)
  if (!app.logosChosen) {
    const want = (sc.n_parts || sc.instances.length) > BIG_SCENE ? 'smooth' : 'photo';
    app.parts.quality = want;
    $('set-logos').checked = want === 'photo';
  }
  for (const g of app.unitGroups.values()) st.ldInner.remove(g);
  app.unitGroups.clear();
  app.instMeshes = new Array(sc.instances.length);
  const keys = [...new Set(sc.instances.map((r) => r.key))];
  let done = 0;
  const built = new Map();
  const queue = keys.slice();
  const worker = async () => {
    while (queue.length) {
      const k = queue.shift();
      try {
        built.set(k, await app.parts.load(k));
      } catch (e) {
        console.warn(k, e);
      }
      done++;
      if (!quiet) loading(`Loading parts… ${done} / ${keys.length}`, done / keys.length);
    }
  };
  await Promise.all([...Array(Math.min(6, keys.length || 1))].map(worker));
  for (const [k, b] of built) app.heads.set(k, b.head);
  // (placed a slice at a time, the page let go between slices: a scene of 375,000 parts held the page for
  // seconds on end here, the loading text standing still)
  const n = sc.instances.length, SLICE = 25000;
  for (let at = 0; at < n; at += SLICE) {
    if (n > SLICE) {
      if (!quiet) loading(`Placing parts… ${at.toLocaleString()} / ${n.toLocaleString()}`, at / n);
      await new Promise((r) => setTimeout(r, 0));
      if (app.scene !== sc) return false;                // (another model was opened meanwhile)
    }
    for (let k = at; k < Math.min(n, at + SLICE); k++) {
      const inst = sc.instances[k];
      const b = built.get(inst.key);
      if (!b || !b.subs || !b.subs.length) continue;
      const mesh = app.parts.instance(b, inst);
      mesh.matrix.fromArray(inst.m);
      app.instMeshes[inst.i] = mesh;
    }
  }
  if (n > SLICE && !quiet) { loading('Drawing the parts…', 1); await new Promise((r) => setTimeout(r, 0)); }
  regroup();
  if (app.motion) app.motion.showStatic(sc.strings);
  st.scene.updateMatrixWorld(true);
  st.batches.build(app.instMeshes);
  st.sceneChanged();
  return true;
}

// a part as it is counted and named: a piece of a one-part assembly (a shock absorber's piston, cylinder and
// spring are drawn each by itself, to move as they do) stands for the assembly - its first piece does
const partOf = (inst) => inst.of || inst.part;
const counted = (inst) => !inst.piece;

// the meshes in groups, one for each thing the replay brings in (a part, a submodel - or, inside a big
// submodel, its own parts): a group's matrix moves its parts from where they are built
function regroup() {
  const st = app.stage;
  for (const g of app.unitGroups.values()) {
    st.ldInner.remove(g);
    // (its parts let go of all at once: taken out one by one by add() below, each out of a list of thousands,
    // a scene of 375,000 parts held the page for 2.5 s when its build plan came; round 36)
    for (const c of g.children) c.parent = null;
    g.children.length = 0;
  }
  app.unitGroups.clear();
  const units = app.plan && app.plan.rev === app.scene.rev ? Object.entries(app.plan.units).map(([id, u]) => [id, u.parts])
    : app.scene.units.map((u) => [u.id, u.parts]);
  const placed = new Set();
  for (const [id, parts] of units) {
    const g = new THREE.Group();
    g.matrixAutoUpdate = false;
    for (const i of parts) {
      const m = app.instMeshes[i];
      if (m && !placed.has(i)) { g.add(m); placed.add(i); }
    }
    st.ldInner.add(g);
    app.unitGroups.set(id, g);
  }
  const rest = new THREE.Group();
  rest.matrixAutoUpdate = false;
  app.instMeshes.forEach((m, i) => { if (m && !placed.has(i)) rest.add(m); });
  if (rest.children.length) { st.ldInner.add(rest); app.unitGroups.set('_rest', rest); }
  // (the same parts where they were, in other groups: nothing to draw again - buildParts, which makes new ones,
  // says the scene changed)
}

function modelBox() {
  const st = app.stage, sc = app.scene;
  st.scene.updateMatrixWorld(true);
  const b = new THREE.Box3();
  const lo = sc.bbox[0], hi = sc.bbox[1];
  for (const x of [lo[0], hi[0]]) for (const y of [lo[1], hi[1]]) for (const z of [lo[2], hi[2]]) {
    b.expandByPoint(new THREE.Vector3(x, y, z).applyMatrix4(st.ldInner.matrixWorld));
  }
  return b;
}

app.unitRadius = (id) => {
  const g = app.unitGroups.get(id);
  let r = 10;
  if (g) for (const m of g.children) r = Math.max(r, m.userData.radius || 10);
  return r;
};

// ---------------------------------------------------------------- panels
function facts() {
  const sc = app.scene;
  const lo = sc.bbox[0], hi = sc.bbox[1];
  const w = (hi[0] - lo[0]) / 20, d = (hi[2] - lo[2]) / 20, h = (hi[1] - lo[1]);
  const rows = [
    ['Parts', sc.n_parts], ['Different parts', sc.n_meshes],
    // (the steps the build bar goes through: the file's own, a big one split - with the file's count beside them)
    ['Steps', app.plan && app.plan.rev === sc.rev && app.plan.steps.length !== sc.steps.length
      ? `${app.plan.steps.length} (file: ${sc.steps.length})` : sc.steps.length],
    ['Footprint', `${fmt(w)} × ${fmt(d)} studs`], ['Height', `${fmt(h / 24, 1)} bricks · ${fmt(h * LDU / 10)} cm`],
    ['Size', `${fmt((hi[0] - lo[0]) * LDU / 10)} × ${fmt((hi[2] - lo[2]) * LDU / 10)} × ${fmt(h * LDU / 10)} cm`],
  ];
  if (sc.strings && sc.strings.length) rows.push(['Strings / belts', `${sc.strings.length} runs`]);
  $('facts').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
}

function bom() {
  const sc = app.scene, mats = app.materials;
  const rows = new Map();
  for (const inst of sc.instances) {
    if (!counted(inst)) continue;
    const k = `${partOf(inst)}|${inst.color}`;
    if (!rows.has(k)) rows.set(k, { part: partOf(inst), color: inst.color, key: inst.key, title: inst.of_title, ids: [] });
    rows.get(k).ids.push(inst.i);
  }
  const list = [...rows.values()].sort((a, b) => b.ids.length - a.ids.length || a.part.localeCompare(b.part));
  $('bom-count').textContent = `${list.length} lots`;
  $('bom').innerHTML = list.map((r, i) => {
    const h = app.heads.get(r.key);
    const title = r.title || (h ? h.title : r.part);
    const num = r.part.replace(/\.dat$/, '');
    return `<li data-i="${i}" title="${title} — ${mats.colour(r.color).name.replace(/_/g, ' ')}">
      <span class="sw" style="background:${mats.css(r.color)}"></span><span class="n">${r.ids.length}×</span>
      <span class="t"><small>${num}</small>${title}</span></li>`;
  }).join('');
  $('bom').querySelectorAll('li').forEach((li) => li.addEventListener('click', () => {
    const r = list[+li.dataset.i];
    $('bom').querySelectorAll('li.on').forEach((x) => x.classList.remove('on'));
    li.classList.add('on');
    const ids = new Set(r.ids.map((i) => sc.instances[i].id));        // (every piece of an assembly with it)
    select(app.instMeshes.filter((m) => m && ids.has(m.userData.inst.id)));
  }));
}

// ---------------------------------------------------------------- selection
function select(meshes, ids = null) {
  app.selected = meshes;
  // (the ids the edits act on: the parts' own - or, picked whole, a submodel's as placed)
  app.selIds = ids || [...new Set(meshes.map((m) => m.userData.inst.id))];
  document.querySelectorAll('#step-parts .tile.on').forEach((t) => t.classList.remove('on'));
  refreshOutline();
  const box = $('sel');
  $('sel-empty').classList.toggle('hidden', meshes.length > 0);
  $('sel-actions').classList.toggle('hidden', meshes.length === 0);
  subRow();
  app.editor.selectionChanged();
  if (!meshes.length) { box.innerHTML = ''; postSelection(); return; }
  const mats = app.materials;
  // (the pieces of one assembly - a shock absorber - are the one part)
  const first = meshes.find((m) => !m.userData.inst.piece) || meshes[0];
  const onePart = meshes.length === 1 || (first.userData.inst.of && meshes.every((m) => m.userData.inst.id === first.userData.inst.id));
  const whole = app.selIds.length === 1 && !app.selIds[0].includes('.') && meshes.length > 1 && !onePart;
  if (whole) {
    const unit = app.scene.units.find((u) => u.id === app.selIds[0]);
    box.innerHTML = `<dt>Id</dt><dd>${esc(app.selIds[0])}</dd><dt>Submodel</dt><dd>${esc(unit ? unit.name : '')}</dd>
      <dt>What</dt><dd>${esc(unit ? unit.title : '')}</dd><dt>Parts</dt><dd>${meshes.length}</dd>`;
  } else if (onePart) {
    const inst = first.userData.inst;
    const h = inst.of ? { title: inst.of_title } : (app.heads.get(inst.key) || {});
    const unit = app.scene.units.find((u) => u.id === inst.unit);
    // the step of the replay the part comes in (inside a big submodel: that submodel's own steps)
    const pu = app.plan && Object.entries(app.plan.units).find(([, u]) => u.parts.includes(inst.i));
    const stepNo = pu ? app.replay.steps.findIndex((st) => st.units.includes(pu[0])) : -1;
    const c = mats.colour(inst.color);
    const m = inst.m;
    const at = [m[12], m[13], m[14]].map((v) => fmt(v, 0)).join(', ');
    box.innerHTML = `<dt>Id</dt><dd>${inst.id}</dd><dt>Part</dt><dd>${partOf(inst).replace(/\.dat$/, '')}</dd>
      <dt>What</dt><dd>${h.title || ''}</dd>
      <dt>Colour</dt><dd><span class="sw" style="background:${mats.css(inst.color)}"></span> ${c.name.replace(/_/g, ' ')}</dd>
      <dt>Step</dt><dd>${stepNo >= 0 ? stepNo + 1 : (unit ? unit.step : '')}${unit && unit.parts.length > 1 ? ` (in ${unit.id}: ${unit.title || unit.name})` : ''}</dd>
      <dt>At</dt><dd>${at} LDU</dd>`;
  } else {
    const parts = meshes.filter((m) => counted(m.userData.inst));
    const kinds = new Set(parts.map((m) => partOf(m.userData.inst)));
    box.innerHTML = `<dt>Parts</dt><dd>${parts.length}</dd><dt>Kinds</dt><dd>${kinds.size}</dd>
      <dt>Ids</dt><dd class="small">${parts.slice(0, 24).map((m) => m.userData.inst.id).join(' ')}${parts.length > 24 ? ' …' : ''}</dd>`;
  }
  postSelection();
}

function postSelection() {
  postJSON('/api/selection', { ids: app.selIds, model: app.model || '' }).catch(() => {});
}

// select by id: a part's own id, or a submodel's as placed (all of its parts)
function selectIds(ids) {
  ids = ids || [];
  const inSel = (id) => ids.find((i) => id === i || id.startsWith(`${i}.`));
  const meshes = ids.length ? app.instMeshes.filter((m) => m && inSel(m.userData.inst.id)) : [];
  const found = ids.filter((i) => meshes.some((m) => m.userData.inst.id === i || m.userData.inst.id.startsWith(`${i}.`)));
  select(meshes, found);
}

// a part inside a placed submodel: an edit changes the submodel (every copy of it) - or the whole of it is picked
function subRow() {
  const row = $('sub-row'), ids = app.selIds;
  let html = '';
  if (ids.length === 1 && app.scene) {
    const id = ids[0], top = id.split('.')[0];
    const unit = app.scene.units.find((u) => u.id === top);
    if (unit && app.models.includes(unit.name)) {
      const copies = app.scene.units.filter((u) => u.name === unit.name).length;
      html = id.includes('.')
        ? `Inside <b>${esc(unit.name)}</b>, placed as ${esc(top)}: an edit here changes ${copies > 1 ? `all ${copies} copies of it` : 'that submodel'}.
          <div><button data-sub="whole" data-id="${esc(top)}">Pick all of ${esc(top)}</button> <button data-sub="open" data-name="${esc(unit.name)}">Show ${esc(unit.name)} by itself</button></div>`
        : `<div><button data-sub="open" data-name="${esc(unit.name)}">Show ${esc(unit.name)} by itself</button></div>`;
    }
  }
  row.innerHTML = html;
  row.classList.toggle('hidden', !html);
}

// the outline: round the part on its way in; else round what is picked; else - building along, the replay waiting
// at a step - round the parts the step brought in
function refreshOutline() {
  const r = app.replay, st = app.stage;
  const fly = r && r.flying ? app.unitGroups.get(r.flying.id) : null;
  st.outline.selectedObjects = fly ? fly.children : app.selected.length ? app.selected : app.stepOutlined;
  // (the outline is drawn over the path-traced picture too: one being path traced is drawn again with it)
  if (st.ptActive) st.ptActive = false; else st.dirty = true;
  // (what is outlined is drawn apart from its batch: the batches are put right on the next frame - a frame where only
  // the view moved leaves them as they are)
  st.partsDirty = true;
}
app.highlightUnit = () => refreshOutline();

function pick(ev) {
  const st = app.stage, rect = st.canvas.getBoundingClientRect();
  const v = new THREE.Vector2(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
  const ray = new THREE.Raycaster();
  ray.setFromCamera(v, st.camera);
  ray.layers.enableAll();          // (a part drawn in a batch: its own mesh is on a layer the camera does not draw)
  const objs = [];
  st.ldInner.traverseVisible((o) => { if (o.isMesh && o.userData.inst) objs.push(o); });
  const hits = ray.intersectObjects(objs, false).map((h) => {
    // (a part of several colours is a group of meshes: what is picked is the part)
    if (h.object.userData.owner) h.object = h.object.userData.owner;
    return h;
  });
  if (app.materials.clipping.length) {
    const pl = app.materials.clipping[0];
    return hits.find((h) => pl.distanceToPoint(h.point) >= 0) || null;
  }
  return hits[0] || null;
}
// (what F fits: the parts selected - null: none, then the model)
function selectionBox() {
  const b = new THREE.Box3();
  for (const m of app.selected) if (m) b.expandByObject(m);
  return b.isEmpty() ? null : b;
}
function camKeys(show) {
  $('cam-keys').classList.toggle('hidden', !show);
  $('cam-help').classList.toggle('on', show);
}
// (for the console, and for checks: the id of the part at a point of the page)
app.pickAt = (x, y) => { const h = pick({ clientX: x, clientY: y }); return h ? h.object.userData.inst.id : null; };

// ---------------------------------------------------------------- tools
const measure = { points: [], line: null, label: null };
function setTool(t) {
  app.tool = t;
  if (t !== 'select') app.editor.clearSeats();
  app.editor.selectionChanged();
  document.querySelectorAll('#toolbar button').forEach((b) => b.classList.toggle('on', b.dataset.tool === t));
  $('section-box').classList.toggle('hidden', t !== 'section');
  $('measure-box').classList.toggle('hidden', t !== 'measure');
  if (t !== 'measure') clearMeasure();
  if (t === 'section') applySection(); else app.materials.setClipping([]);
  app.stage.sceneChanged();
}

function clearMeasure() {
  measure.points = [];
  if (measure.line) { app.stage.scene.remove(measure.line); measure.line = null; }
  if (measure.label) { measure.label.remove(); measure.label = null; }
  $('measure-out').innerHTML = '';
  app.stage.touch();
}

function addMeasurePoint(p) {
  if (measure.points.length >= 2) clearMeasure();
  measure.points.push(p.clone());
  if (measure.points.length === 2) {
    const [a, b] = measure.points;
    const g = new THREE.BufferGeometry().setFromPoints([a, b]);
    measure.line = new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0xffb63c, depthTest: false }));
    measure.line.renderOrder = 10;
    app.stage.scene.add(measure.line);
    const mm = a.distanceTo(b);
    const ldu = mm / LDU;
    measure.label = document.createElement('div');
    measure.label.className = 'mlabel';
    measure.label.textContent = `${fmt(mm)} mm · ${fmt(ldu)} LDU · ${fmt(ldu / 20, 2)} studs`;
    $('labels').appendChild(measure.label);
    $('measure-out').innerHTML = `<div>${fmt(mm, 2)} mm</div><div>${fmt(ldu, 1)} LDU</div><div>${fmt(ldu / 20, 2)} studs</div>
      <div class="muted small">along: x ${fmt(Math.abs(b.x - a.x) / LDU)}, up ${fmt(Math.abs(b.y - a.y) / LDU)}, z ${fmt(Math.abs(b.z - a.z) / LDU)} LDU</div>`;
  }
  app.stage.touch();
}

function placeLabels() {
  if (measure.label && measure.points.length === 2) {
    const st = app.stage;
    const mid = measure.points[0].clone().add(measure.points[1]).multiplyScalar(0.5).project(st.camera);
    const rect = st.canvas.getBoundingClientRect();
    measure.label.style.left = `${(mid.x + 1) / 2 * rect.width}px`;
    measure.label.style.top = `${(1 - mid.y) / 2 * rect.height}px`;
  }
}

const section = { axis: 'x', pos: 0.5, flip: false, plane: new THREE.Plane() };
function applySection() {
  const b = app.stage.modelBox;
  if (!b) return;
  const i = { x: 0, y: 1, z: 2 }[section.axis];
  const lo = b.min.getComponent(i), hi = b.max.getComponent(i);
  const at = lo + (hi - lo) * section.pos;
  const n = new THREE.Vector3(); n.setComponent(i, section.flip ? 1 : -1);
  section.plane.set(n, section.flip ? -at : at);
  app.materials.setClipping([section.plane]);
  app.stage.touch();
}

// ---------------------------------------------------------------- build / motion tabs
function setBuildEnabled(on, why = '') {
  ['b-start', 'b-prev', 'b-again', 'b-play', 'b-next', 'b-end', 'b-slider'].forEach((id) => { $(id).disabled = !on; });
  if (!on) { $('b-label').textContent = why; stepBox(0); stepOutline(0); }
}

// k: the step shown (its parts on their way in, or the last one finished)
function updateBuildUI(k = app.replay.currentStep()) {
  const r = app.replay, n = r.nSteps;
  $('b-slider').max = String(n);
  $('b-slider').value = String(k);
  const np = k > 0 ? stepInsts(k).length : 0;
  $('b-label').textContent = !n ? '' : !r.active ? `${n} steps` : k === 0 ? `Start · ${n} steps to build` :
    `Step ${k} / ${n} · ${np} part${np === 1 ? '' : 's'}`;
  $('b-play').innerHTML = r.playing && r.stopAt === null ? '&#10074;&#10074;' : '&#9654;';
  stepBox(k);
  stepOutline(k);
}

// the parts a step brings in, as they are counted (an assembly's pieces: the one part), in the order they come
function stepInsts(k) {
  const st = app.replay.steps[k - 1], sc = app.scene, plan = app.plan;
  const out = [];
  if (!st || !plan || plan.rev !== sc.rev) return out;
  for (const id of st.units) {
    const u = plan.units[id];
    if (u) for (const i of u.parts) { const inst = sc.instances[i]; if (inst && counted(inst)) out.push(inst); }
  }
  return out;
}

// building along: the step shown - its number, and the parts it needs, pictured as building instructions show
// them (a picture is drawn the first time its part and colour are needed: until then, the colour)
let stepShown = null;
function stepBox(k) {
  const r = app.replay;
  const on = app.tab === 'build' && r.active && r.nSteps > 0 && !$('b-next').disabled;
  $('step-box').classList.toggle('hidden', !on);
  document.body.classList.toggle('along', on);
  $('view-step').classList.toggle('hidden', !on || k < 1);
  if (!on) { stepShown = null; return; }
  const shown = `${app.scene.rev}|${app.model || ''}|${k}`;
  if (stepShown === shown) return;
  stepShown = shown;
  const n = r.nSteps, mats = app.materials, insts = k ? stepInsts(k) : [];
  $('step-box').querySelector('.step-k').textContent = k ? 'Step' : 'Start';
  $('step-no').textContent = k ? String(k) : '';
  $('step-of').textContent = k ? `/ ${n}` : `${n} steps to build`;
  $('step-count').textContent = k ? `${insts.length} part${insts.length === 1 ? '' : 's'}` : '';
  const lots = new Map();
  for (const inst of insts) {
    const key = `${partOf(inst)}|${inst.color}`;
    if (!lots.has(key)) lots.set(key, { part: partOf(inst), color: inst.color, key: inst.key, title: inst.of_title, ids: [] });
    lots.get(key).ids.push(inst.id);
  }
  const list = [...lots.values()];
  const box = $('step-parts');
  box._lots = list;
  box.innerHTML = list.map((l, i) => {
    const h = app.heads.get(l.key);
    const num = l.part.replace(/\.dat$/, '');
    const what = `${l.ids.length} × ${num} ${l.title || (h ? h.title : '')} — ${mats.colour(l.color).name.replace(/_/g, ' ')}`;
    return `<button class="tile" data-i="${i}" title="${esc(what)}"><img alt=""><span class="ph" style="background:${mats.css(l.color)}"></span>` +
      `<span class="cnt">${l.ids.length}×</span><span class="num">${esc(num)}</span></button>`;
  }).join('');
  list.forEach((l, i) => app.thumbs.get(l.key, l.color).then((url) => {
    const img = url && stepShown === shown && box.querySelector(`.tile[data-i="${i}"] img`);
    if (img) img.src = url;
  }));
  // a submodel brought in whole: built first, then put on
  const nCounted = (u) => u.parts.filter((i) => app.scene.instances[i] && counted(app.scene.instances[i])).length;
  const subs = k ? r.steps[k - 1].units.map((id) => app.plan.units[id]).filter((u) => u && nCounted(u) > 1) : [];
  $('step-note').textContent = k === 0 ? 'Next step brings in the parts of step 1 from the desk.'
    : subs.length ? `Built first, then put on: ${subs.map((u) => `${u.name.replace(/\.(ldr|mpd|dat)$/i, '')} (${nCounted(u)} parts)`).join(', ')}` : '';
}

// building along: the camera closed in on where the step's parts go (from the side it looks from now), with some of
// the model round them
function stepView() {
  const r = app.replay, k = r.currentStep(), st = app.stage;
  if (!r.active || k < 1 || !r.steps[k - 1]) return;
  st.ldInner.updateMatrixWorld(true);
  const box = new THREE.Box3(), b = new THREE.Box3(), M = new THREE.Matrix4();
  for (const id of r.steps[k - 1].units) {
    const g = app.unitGroups.get(id);
    if (g) for (const obj of g.children) {
      M.multiplyMatrices(st.ldInner.matrixWorld, obj.matrix);   // (where it is built, wherever it is now)
      obj.traverse((m) => {
        if (!m.isMesh || !m.geometry) return;
        if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
        box.union(b.copy(m.geometry.boundingBox).applyMatrix4(m === obj ? M : M.clone().multiply(m.matrix)));
      });
    }
  }
  if (box.isEmpty()) return;
  const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3());
  const half = new THREE.Vector3(Math.max(s.x, 100), Math.max(s.y, 40), Math.max(s.z, 100)).multiplyScalar(0.5);
  st.view('step', new THREE.Box3(c.clone().sub(half), c.clone().add(half)));
}

// building along: the parts the step brought in, outlined while the replay waits at it
function stepOutline(k) {
  const r = app.replay, meshes = [];
  if ($('step-outline').checked && app.tab === 'build' && r.active && !r.playing && k > 0 && r.stepAt() === k && r.steps[k - 1]) {
    for (const id of r.steps[k - 1].units) { const g = app.unitGroups.get(id); if (g) meshes.push(...g.children); }
  }
  app.stepOutlined = meshes;
  refreshOutline();
}

function setTab(tab) {
  app.tab = tab;
  document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === tab));
  $('build-ctrl').classList.toggle('hidden', tab !== 'build');
  $('motion-ctrl').classList.toggle('hidden', tab !== 'motion');
  if (tab === 'motion') {
    app.replay.setActive(false);
    updateBuildUI(app.replay.nSteps);
    pilesBox(false);
    app.motion.show();                      // (as the motions made before left it)
    loadMotions();
  } else {
    // its building is replayed with the model as built; the pose is kept for when Motion is opened again
    app.motion.hide();
    $('m-play').innerHTML = '&#9654;';
  }
}

function frameBuild() {
  // the model's place and the bag of parts beside it: a builder's view of the desk, from a little higher
  app.stage.view('build', pilesBox(true));
}

function pilesBox(on) {
  // the shadows and the framing take in the parts on the desk when they are there (the open bag's)
  const st = app.stage;
  const b = st.modelBox.clone();
  if (on) {
    st.ldInner.updateMatrixWorld(true);
    for (const g of app.unitGroups.values()) if (g.visible) b.expandByObject(g);
  }
  st.setContentBox(b);
  return b;
}

async function loadMotions() {
  if (app.motionsList) return;
  const n = (app.scene && app.scene.n_parts) || 0;
  $('m-info').textContent = n > BIG_SCENE
    ? `finding what can move… (a scene of ${n.toLocaleString()} parts: several minutes)` : 'finding what can move…';
  try {
    const r = app.motionsPrefetched && app.motionsPrefetched.rev === app.scene.rev && app.motionsPrefetched.model === app.scene.model
      ? app.motionsPrefetched : await getJSON(`/api/motions${mq()}`);
    app.motionsList = r.motions;
    const sel = $('m-list');
    sel.innerHTML = r.motions.length ? r.motions.map((m, i) => {
      const what = m.kind === 'turns freely' ? `${m.title} (turns freely)` : `${m.part} → ${m.n_parts} parts move`;
      return `<option value="${i}">${m.mode === 'slide' ? 'Slide' : 'Turn'} ${m.part}: ${what}</option>`;
    }).join('') : '<option value="">Nothing in this model moves</option>';
    $('m-info').textContent = r.motions.length ? `${r.degrees_of_freedom} ways to move` : '';
    if (r.motions.length) chooseMotion(0);
  } catch (e) {
    $('m-info').textContent = e.message;
  }
}

// One motion over, the next goes on from there: what the last one made of the model stays (a boom raised
// stays up while the jib goes out) - fresh: from the model as built, the motions so far let go of
async function chooseMotion(i, { fresh = false, play = true } = {}) {
  const m = app.motionsList && app.motionsList[i];
  if (!m) return;
  const mo = app.motion;
  const pose = fresh ? [] : app.pose.slice();
  if (!fresh && mo.data && Math.abs(mo.q - mo.q0) > 1e-4) {
    pose.push({ part: mo.meta.part, about: mo.meta.about || null, mode: mo.meta.mode, q: +mo.q.toFixed(3) });
  }
  app.pose = pose;
  const seq = ++app.motionSeq;
  if (fresh) mo.clear(); else mo.release();
  $('m-play').innerHTML = '&#9654;';
  $('m-label').textContent = '';
  $('m-info').textContent = `working out the motion of ${m.part} ${pose.length ? 'from where the model stands now' : '(the whole way, both ends)'}…`;
  $('m-play').disabled = true;
  motionUI();
  try {
    const d = await mo.load(m, pose, () => seq === app.motionSeq);
    if (!d) return;                                   // (another one was asked for meanwhile)
    const unit = d.unit === 'ldu' ? 'LDU' : '°';
    $('m-slider').min = String(d.range[0]);
    $('m-slider').max = String(d.range[1]);
    $('m-slider').step = String(Math.max((d.range[1] - d.range[0]) / 2000, 0.01));
    $('m-slider').value = String(mo.q);
    const ends = (d.ends || []).map((e) => e.at === null || e.at === undefined ? 'free' : `${fmt(e.at)}${unit}`).join(' … ');
    const lost = (d.pose || []).find((p) => p.error);
    $('m-info').textContent = `${m.what || m.title} · ${d.free ? 'turns freely (goes round)' : `from ${ends}`}` +
      (pose.length ? ` · after ${pose.length} motion${pose.length > 1 ? 's' : ''} kept` : '') +
      (lost ? ` · ${lost.part} could not be kept where it was: ${lost.error}` : '');
    $('m-play').disabled = false;
    mo.playing = play && d.range[1] > d.range[0];
    $('m-play').innerHTML = mo.playing ? '&#10074;&#10074;' : '&#9654;';
  } catch (e) {
    if (seq !== app.motionSeq) return;
    $('m-info').textContent = `cannot be set going${pose.length ? ' from where the model stands now' : ''}: ${e.message}`;
  }
  motionUI();
}

// the model as built: no motion going, none kept
function clearMotion() {
  app.pose = [];
  app.motionSeq = (app.motionSeq || 0) + 1;
  if (!app.motion) return;
  app.motion.clear();
  $('m-play').innerHTML = '&#9654;';
  $('m-label').textContent = '';
  motionUI();
}

function motionUI() {
  // "as built" can be gone back to once a motion has been made, or one is part of the way
  const mo = app.motion;
  $('m-reset').disabled = !(app.pose.length || (mo && mo.data && Math.abs(mo.q - mo.q0) > 1e-4));
}

// ---------------------------------------------------------------- looks and settings
async function setLook(look) {
  app.look = look;
  document.querySelectorAll('#look button').forEach((b) => b.classList.toggle('on', b.dataset.look === look));
  const st = app.stage;
  app.materials.setLook(look);
  app.parts.lines = look === 'instructions';
  app.parts.seams = look === 'photo' && $('set-seams').checked;
  app.parts.matArrays.clear();
  if (look === 'instructions') {
    st.scene.background = new THREE.Color(0xf4f3ef);
    st.setDeskVisible(false);
    st.setPathTracing(false);
    $('btn-pt').classList.remove('on');
  } else {
    st.scene.background = st.scene.environment;
    st.setDeskVisible($('set-table').checked);
    const on = $('btn-pt').dataset.want === '1';       // (off until the person turns it on)
    st.setPathTracing(on);
    $('btn-pt').classList.toggle('on', on);
  }
  loading('Redrawing…', 0);
  const keepUnits = new Map([...app.unitGroups].map(([id, g]) => [id, g.matrix.clone()]));
  if (await buildParts() === false) return;              // (another model came meanwhile)
  applyHidden();
  app.stage.lastSceneChange = 0;
  for (const [id, m] of keepUnits) { const g = app.unitGroups.get(id); if (g) g.matrix.copy(m); }
  // (the replay stays where it was: the step shown, a step being played)
  const r = app.replay;
  if (app.plan) r.replan(app.plan, app.unitGroups);
  r.apply(r.active ? r.time : r.total, true);
  updateBuildUI();
  selectIds(app.selIds.slice());
  loading(null);
}

function wireSettings() {
  $('btn-settings').addEventListener('click', () => $('settings').classList.toggle('hidden'));
  $('set-env').addEventListener('change', async (e) => { await app.stage.setEnvironment(e.target.value); if (app.look !== 'photo') app.stage.scene.background = new THREE.Color(0xf4f3ef); });
  $('set-envrot').addEventListener('input', (e) => { app.stage.envRotDeg = +e.target.value; app.stage.applyEnvRotation(); });
  $('set-exposure').addEventListener('input', (e) => { app.stage.renderer.toneMappingExposure = Math.pow(2, +e.target.value); app.stage.sceneChanged(); });
  $('set-dof').addEventListener('change', (e) => app.stage.setFStop(+e.target.value));
  $('set-table').addEventListener('change', (e) => app.stage.setDeskVisible(e.target.checked && app.look === 'photo'));
  $('set-ao').addEventListener('change', (e) => { app.stage.gtao.enabled = e.target.checked; app.stage.touch(); });
  $('set-logos').addEventListener('change', async (e) => {
    app.logosChosen = true;
    app.parts.quality = e.target.checked ? 'photo' : 'smooth';
    await setLook(app.look);
  });
  $('set-seams').addEventListener('change', async () => { await setLook(app.look); });
}

// ---------------------------------------------------------------- the model to show
async function wireExamples() {
  try {
    const info = await getJSON('/api/session');
    if (info.shared) {
      // the page shows the model an agent is working on: opening another one here would take it away
      const sel = $('examples');
      sel.innerHTML = '<option>Live: the agent’s model</option>';
      sel.disabled = true;
      sel.title = 'This page shows the model an agent is working on: ask the agent to open another one.';
      return;
    }
  } catch (e) { /* (an older server) */ }
  try {
    // the models in the folder brickcad works in (newest first), then brickcad's own examples (in a working copy)
    const r = await getJSON('/api/examples');
    const sel = $('examples');
    const opt = (x, label) => `<option value="${esc(x.path)}" title="${esc(x.path)}">${esc(label)}</option>`;
    const base = (r.folder || '').split(/[\\/]/).filter(Boolean).pop() || r.folder || 'this folder';
    sel.innerHTML = '<option value="">Open…</option><option value="?">A file on this computer…</option>' +
      ((r.here || []).length ? `<optgroup label="In ${esc(base)}">${r.here.map((x) => opt(x, x.name)).join('')}</optgroup>` : '') +
      ((r.examples || []).length ? `<optgroup label="brickcad’s examples">${r.examples.map((x) => opt(x, x.run)).join('')}</optgroup>` : '');
  } catch (e) { /* no examples */ }
  $('examples').addEventListener('change', async (e) => {
    let path = e.target.value;
    e.target.value = '';
    if (!path) return;
    if (path === '?') path = window.prompt('Path of an .ldr or .mpd file:');
    if (!path) return;
    try {
      loading('Opening…', 0);
      await postJSON('/api/open', { path });
      app.model = null;
      await loadModel({ fit: true });
    } catch (err) {
      loading(null);
      toast(err.message, true);
    }
  });
}

let reloadTimer = null;

// one redraw at a time: a change that comes in while the page is redrawing is drawn after it (the promise: done
// when the redraws asked for so far are)
let redrawing = false, redrawNext = null, redrawDone = Promise.resolve();
function redraw(opts) {
  if (redrawing) {
    const n = redrawNext;
    redrawNext = n ? { fit: n.fit || opts.fit, live: n.live && opts.live, own: n.own || opts.own,
      keep: opts.keep !== undefined && opts.keep !== null ? opts.keep : n.keep } : opts;
    return redrawDone;
  }
  redrawing = true;
  redrawDone = (async () => {
    let o = opts;
    while (o) {
      try { await loadModel(o); } catch (e) { console.error(e); }
      o = redrawNext;
      redrawNext = null;
    }
    redrawing = false;
  })();
  return redrawDone;
}
// after the person's own edit: drawn at once (not when the server's next event says so)
function redrawNow(keep) {
  return redraw({ fit: false, live: true, own: true, keep });
}
function followSession() {
  followEvents((ev) => {
    const other = app.loadedSession !== null && ev.session !== app.loadedSession;
    const changed = other || (app.loadedRev !== null && ev.rev !== app.loadedRev);
    app.loadedSession = ev.session;
    if (!changed || !app.scene) return;
    clearTimeout(reloadTimer);
    reloadTimer = setTimeout(() => {
      if (!other && ev.rev === app.loadedRev) return;          // (drawn already: an edit made on this page)
      const same = !other && (ev.model === app.main || app.main === null);
      if (!same) { app.model = null; toast(`Now showing ${ev.model}`); }
      redraw({ fit: !same, live: same });
    }, 350);
  }, (ok) => $('live').classList.toggle('on', ok));
}

// ---------------------------------------------------------------- start
async function boot() {
  const st = app.stage = new Stage($('view'), { mode: $('hud-mode'), extra: $('hud-samples') });
  // (?batches=0: every part a mesh drawn by itself, as before batches.js - to compare)
  if (new URLSearchParams(location.search).get('batches') === '0') st.batches.on = false;
  st.onAfterRender = placeLabels;
  st.ptHeld = () => (app.editor && app.editor.ghost ? 'path tracing waits while a part is being placed'
    : app.editor && app.editor.faceMark ? 'path tracing waits while the sticker\'s face is shown'
    : app.tool === 'select' ? '' : `path tracing waits while ${app.tool === 'measure' ? 'Measure' : 'Section'} is on`);
  st.controls.addEventListener('start', () => { app.cameraMoved = true; });   // (then a growing model is not re-framed)
  // (what the camera zooms toward, grabs, is centred on: the point of a shown part under the pointer)
  st.pointUnder = (x, y) => { const h = pick({ clientX: x, clientY: y }); return h ? h.point : null; };
  st.coveredWidth = () => {
    // what the panels take from the two sides of the view (the wider of them, on both sides: centred)
    const l = $('left'), r = $('right');
    const lw = l && l.offsetParent ? l.offsetWidth + 20 : 0, rw = r && r.offsetParent ? r.offsetWidth + 20 : 0;
    return 2 * Math.max(lw, rw);
  };
  loading('Setting up the room…', 0);
  st.makeDesk(DESK);
  await st.setEnvironment($('set-env').value);
  const colours = await getJSON('/api/colours');
  app.materials = new Materials(colours);
  app.materials.onTexture = () => st.sceneChanged();
  app.parts = new Parts(app.materials);
  app.replay = new Replay(app);
  app.replay.onStep = (k) => updateBuildUI(k);
  app.replay.onStop = () => updateBuildUI();
  app.replay.onBag = () => pilesBox(true);
  app.thumbs = new Thumbs(app);
  app.motion = new MotionPlayer(app);
  app.editor = new Editor(app, { toast, redrawNow, selectIds });
  app.motion.onChange = (q) => {
    $('m-slider').value = String(q);
    const d = app.motion.data;
    if (d) $('m-label').textContent = `${d.part} · ${fmt(q, d.unit === 'ldu' ? 1 : 0)}${d.unit === 'ldu' ? ' LDU' : '°'}`;
    motionUI();
  };
  app.motion.onEnd = () => { $('m-play').innerHTML = '&#9654;'; };
  st.tickers.add((dt) => app.replay.tick(dt));
  st.tickers.add((dt) => app.motion.tick(dt));
  st.setFStop(+$('set-dof').value);
  wireUI();
  wireSettings();
  await loadModel({ fit: true });
  wireExamples();
  followSession();
}

function wireUI() {
  const st = app.stage;
  // views and tools
  document.querySelectorAll('#viewbar button[data-view]').forEach((b) => b.addEventListener('click', () => {
    app.cameraMoved = false;
    if (b.dataset.view === 'step') { stepView(); return; }
    st.view(b.dataset.view, app.replay.active && app.tab === 'build' ? pilesBox(true) : st.modelBox);
  }));
  // the camera: what a drag does (turn or move the view), a step of zoom, the controls told
  document.querySelectorAll('#cam-drag button').forEach((b) => b.addEventListener('click', () => {
    st.setDrag(b.dataset.drag);
    document.querySelectorAll('#cam-drag button').forEach((x) => x.classList.toggle('on', x.dataset.drag === st.dragMode));
  }));
  $('cam-in').addEventListener('click', () => st.zoomStep(1 / 1.6));
  $('cam-out').addEventListener('click', () => st.zoomStep(1.6));
  $('cam-help').addEventListener('click', () => camKeys(!!$('cam-keys').classList.contains('hidden')));
  st.canvas.addEventListener('pointerdown', () => camKeys(false));
  document.querySelectorAll('#toolbar button').forEach((b) => b.addEventListener('click', () => setTool(b.dataset.tool)));
  document.querySelectorAll('#look button').forEach((b) => b.addEventListener('click', () => setLook(b.dataset.look)));
  document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
  $('btn-pt').addEventListener('click', () => {
    if (app.look !== 'photo') { toast('Path tracing is for the photo look'); return; }
    const on = $('btn-pt').dataset.want !== '1';
    $('btn-pt').dataset.want = on ? '1' : '0';
    $('btn-pt').classList.toggle('on', on);
    st.setPathTracing(on);
  });
  $('btn-shot').addEventListener('click', () => st.snapshot(app.scene ? app.scene.model.replace(/\.\w+$/, '') : 'brickcad'));
  $('btn-render').addEventListener('click', async () => {
    if (app.look !== 'photo') await setLook('photo');
    const name = `${app.scene.model.replace(/\.\w+$/, '')}-render`;
    $('btn-render').disabled = true;
    await st.renderStill(256, name, (s, n) => { $('btn-render').textContent = `Rendering ${Math.floor(s)} / ${n}`; });
    $('btn-render').textContent = 'Render still';
    $('btn-render').disabled = false;
    toast('Saved the render');
  });
  // section
  document.querySelectorAll('#sec-axis button').forEach((b) => b.addEventListener('click', () => {
    section.axis = b.dataset.axis;
    document.querySelectorAll('#sec-axis button').forEach((x) => x.classList.toggle('on', x === b));
    applySection();
  }));
  $('sec-pos').addEventListener('input', (e) => { section.pos = +e.target.value / 1000; applySection(); });
  $('sec-flip').addEventListener('change', (e) => { section.flip = e.target.checked; applySection(); });
  // selection actions
  $('act-isolate').addEventListener('click', () => {
    const keep = new Set(app.selected);
    app.hidden = new Set(app.instMeshes.filter((m) => m && !keep.has(m)).map((m) => m.userData.inst.id));
    applyHidden();
    st.sceneChanged();
  });
  $('act-hide').addEventListener('click', () => {
    for (const m of app.selected) app.hidden.add(m.userData.inst.id);
    applyHidden();
    select([]);
    st.sceneChanged();
  });
  $('act-show').addEventListener('click', () => { app.hidden.clear(); applyHidden(); st.sceneChanged(); });
  $('sub-row').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-sub]');
    if (!b) return;
    if (b.dataset.sub === 'whole') selectIds([b.dataset.id]);
    else showModel(b.dataset.name);
  });
  $('show-model').addEventListener('change', (e) => showModel(e.target.value));
  $('act-copy').addEventListener('click', async () => {
    const ids = app.selIds.join(' ');
    try { await navigator.clipboard.writeText(ids); toast(`Copied: ${ids}`); } catch (e) { toast(ids); }
  });
  // picking: a click that did not drag
  let down = null;
  st.canvas.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  st.canvas.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    const hit = pick(e);
    if (app.tool === 'measure') { if (hit) addMeasurePoint(hit.point); return; }
    if (!hit) { select([]); return; }
    if (e.shiftKey || e.metaKey) {
      // (a part added to the pick or taken out of it; a submodel picked whole stays whole - its parts one by one
      // would edit the submodel, every copy of it - and a click on it takes it out)
      const id = hit.object.userData.inst.id;
      const whole = app.selIds.find((i) => id.startsWith(`${i}.`));
      selectIds(whole ? app.selIds.filter((i) => i !== whole)
        : app.selIds.includes(id) ? app.selIds.filter((i) => i !== id) : [...app.selIds, id]);
    } else {
      select([hit.object]);
    }
  });
  // build controls: the whole building played on to the end - or, building along, a step at a time: the next step
  // played by itself, then a stop (one on its way in is finished at once); this step again; back a step
  const r = app.replay;
  const begin = () => { r.goStep(0); frameBuild(); };          // (every part on the desk, the camera on them)
  $('b-play').addEventListener('click', () => {
    if (r.playing && r.stopAt === null) { r.pause(); } else {
      if (!r.active || r.time >= r.total - 1e-6) begin();
      r.play();                                                 // (a step playing by itself: on to the end)
    }
    updateBuildUI();
  });
  $('b-next').addEventListener('click', () => {
    if (!r.active) begin();                                     // (the model shown built: from step 1)
    const k = r.currentStep() + 1;
    if (k <= r.nSteps) { r.playStep(k); updateBuildUI(k); return; }
    if (r.stepAt() < r.nSteps) r.goStep(r.nSteps);              // (the last step, on its way in: finished)
    else toast('That was the last step: ⏮ goes back to the start');
    updateBuildUI();
  });
  $('b-again').addEventListener('click', () => {
    if (!r.active) begin();
    const k = Math.max(1, r.currentStep());
    r.playStep(k);
    updateBuildUI(k);
  });
  $('b-prev').addEventListener('click', () => { r.goStep(Math.max(0, r.currentStep() - 1)); updateBuildUI(); });
  $('b-start').addEventListener('click', () => { begin(); updateBuildUI(); });
  $('b-end').addEventListener('click', () => { r.goStep(r.nSteps); updateBuildUI(); });
  $('b-slider').addEventListener('input', (e) => {
    if (!r.active) pilesBox(true);
    r.goStep(+e.target.value);
    updateBuildUI();
  });
  $('b-speed').addEventListener('change', (e) => { r.speed = +e.target.value; e.target.blur(); });
  // (a button clicked keeps no focus: Space and the arrows then go to the replay, not to the button)
  document.querySelectorAll('#build-ctrl button').forEach((b) => b.addEventListener('click', () => b.blur()));
  $('step-outline').addEventListener('change', (e) => { e.target.blur(); stepOutline(r.currentStep()); });
  $('step-parts').addEventListener('click', (e) => {
    // a part of the step picked out: where it went (again: let go of)
    const t = e.target.closest('.tile'), l = t && ($('step-parts')._lots || [])[+t.dataset.i];
    if (!l) return;
    const was = t.classList.contains('on');
    if (was) { select([]); return; }
    const ids = new Set(l.ids);
    select(app.instMeshes.filter((m) => m && ids.has(m.userData.inst.id)));
    t.classList.add('on');
  });
  // motion controls
  $('m-list').addEventListener('change', (e) => { if (e.target.value !== '') chooseMotion(+e.target.value); });
  $('m-play').addEventListener('click', () => {
    const m = app.motion;
    if (!m.data) return;
    m.playing = !m.playing;
    if (m.playing) m.aim();                 // (from an end: back the other way)
    $('m-play').innerHTML = m.playing ? '&#10074;&#10074;' : '&#9654;';
  });
  $('m-reset').addEventListener('click', () => {
    const i = +$('m-list').value;
    if (app.motionsList && app.motionsList[i] && $('m-list').value !== '') chooseMotion(i, { fresh: true, play: false });
    else clearMotion();
  });
  $('m-slider').addEventListener('input', (e) => {
    app.motion.playing = false;
    $('m-play').innerHTML = '&#9654;';
    app.motion.setQ(+e.target.value);
  });
  // keys
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
    if (app.editor.key(e)) return;
    // the camera: ⌥ + arrows move the view, ⌥⇧ + arrows turn it round its centre; + and − zoom
    const arrow = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (arrow && e.altKey && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      if (e.shiftKey) st.turn(-arrow[0] * 15, arrow[1] * 10); else st.nudge(arrow[0] * 0.12, arrow[1] * 0.12);
      return;
    }
    if (['+', '=', '-', '_'].includes(e.key) && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      st.zoomStep(e.key === '+' || e.key === '=' ? 1 / 1.6 : 1.6);
      return;
    }
    // building along: → the next step, R this step again, ← back a step; Home / End: the start, the model finished
    const keyed = { ArrowRight: 'b-next', ArrowLeft: 'b-prev', r: 'b-again', R: 'b-again', Home: 'b-start', End: 'b-end' }[e.key];
    if (e.key === ' ') { e.preventDefault(); (app.tab === 'build' ? $('b-play') : $('m-play')).click(); }
    else if (keyed && app.tab === 'build' && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      if (!$(keyed).disabled) $(keyed).click();
    }
    else if ((e.key === 'f' || e.key === 'F') && !e.metaKey && !e.ctrlKey) st.view('fit', selectionBox());
    else if (e.key === 'Escape') { select([]); clearMeasure(); camKeys(false); }
  });
}

boot().catch((e) => {
  console.error(e);
  loading(null);
  toast(`Could not start: ${e.message}`, true, 15000);
});
