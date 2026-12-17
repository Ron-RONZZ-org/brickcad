// Editing by hand: the Selection panel's buttons (move, turn, snap, swing, colour, delete), "Add a part" (find a part,
// put it on a seat of the selected parts - each seat drawn as a ghost - or beside the model), "Sticker" (words
// printed on a face of the picked part; a sticker picked: drawn again), undo and redo, check, save, and their keys. Every edit goes to the server (/api/edit) as one step of the session's history: an agent
// working on the same model finds it with changes(since=rev). The page then draws the model again.
import * as THREE from 'three';
import { postJSON } from './api.js';

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fmt = (x, d = 1) => (Math.round(x * 10 ** d) / 10 ** d).toLocaleString();

// a joint count as words: {stud: 8, pin: 1} -> "8 studs, 1 pin"
function kindsText(ks) {
  return Object.entries(ks || {}).map(([k, n]) => {
    const near = k.includes('~');
    const w = k.replace(/~.*/, '').replace(/_/g, ' ');
    return `${n} ${w}${n > 1 && !w.endsWith('s') ? 's' : ''}${near ? ' (nearly)' : ''}`;
  }).join(', ');
}

// The desk's directions as the person sees them, in the model's frame (LDraw: -y up): `right` the axis of the
// model nearest to the screen's right, `away` the one nearest to straight ahead along the desk
export function deskAxes(camera) {
  camera.updateMatrixWorld();
  const e = camera.matrixWorld.elements;
  const ld = (x, y, z) => [x, -y, -z];                   // (the model's frame is the world turned over x)
  const r = ld(e[0], e[1], e[2]);
  let f = ld(-e[8], -e[9], -e[10]);
  if (Math.hypot(f[0], f[2]) < 0.3) f = ld(e[4], e[5], e[6]);   // looking down: ahead is the screen's up
  const right = Math.abs(r[0]) >= Math.abs(r[2]) ? [Math.sign(r[0]) || 1, 0, 0] : [0, 0, Math.sign(r[2]) || 1];
  const away = right[0] ? [0, 0, Math.sign(f[2]) || 1] : [Math.sign(f[0]) || 1, 0, 0];
  return { right, away };
}

const MOVES = { left: 'left', right: 'right', away: 'away from you', near: 'toward you', up: 'up', down: 'down' };

export class Editor {
  constructor(app, h) {
    this.app = app;
    this.h = h;                 // the page's helpers: toast, redrawNow(keepIds), selectIds(ids), partTitle(inst)
    this.chosen = null;         // the part to add: {part, title}
    this.addColour = 4;         // (red)
    this.results = [];
    this.seats = null;          // {list, key, part}
    this.seatI = -1;
    this.ghost = null;
    this.problems = [];
    this.verdictTimer = null;
    this.verdictFor = '';
    // the Sticker panel: its colours (codes, or "#RRGGBB"/"clear" as a sticker was drawn), the part it goes on or
    // the sticker drawn again, the faces of that part, and the face drawn on the part while the panel is pointed at
    this.stk = { bg: 15, ink: 0, on: null, replace: null, faces: [], for: '', hover: false };
    this.faceMark = null;
    this.wire();
  }

  // ------------------------------------------------------------------ the server
  // a read: nothing changes, nothing waits for it
  async query(op, body = {}) {
    try {
      return await postJSON('/api/edit', { op, model: this.app.model || '', ...body });
    } catch (e) {
      this.h.toast(e.message, true, 6000);
      return null;
    }
  }

  // an edit: one at a time; the model is drawn again before the next one (keep: the ids to select then, or a
  // function of the reply)
  async call(op, body = {}, keep = undefined) {
    const app = this.app;
    if (app.busy) return null;
    app.busy = true;
    document.body.classList.add('busy');
    try {
      const r = await postJSON('/api/edit', { op, model: app.model || '', ...body });
      if (r.rev !== undefined && r.rev !== app.loadedRev) {
        await this.h.redrawNow(typeof keep === 'function' ? keep(r) : keep);
      }
      return r;
    } catch (e) {
      this.h.toast(e.message, true, 6000);
      return null;
    } finally {
      app.busy = false;
      document.body.classList.remove('busy');
    }
  }

  // what the edited parts do now, in a few words: joins p1 (8 studs) · collides with p3
  verdictText(v, ids = this.app.selIds) {
    if (!v) return '';
    if (v.error) return `<span class="bad">${esc(v.error)}</span>`;
    // (the first part of a model joins nothing, and there is nothing to say about it)
    if (this.app.scene && this.app.scene.n_parts <= 1 && !(v.collisions || []).length) return '';
    const mine = (o) => ids.some((i) => o === i || o.startsWith(`${i}.`) || i.startsWith(`${o}.`));
    const j = Object.entries(v.joined || {});
    const out = [];
    if (j.length) {
      out.push(`joins ${j.slice(0, 5).map(([o, ks]) => `<b>${esc(o)}</b> (${esc(kindsText(ks))})`).join(', ')}${j.length > 5 ? ` and ${j.length - 5} more` : ''}`);
    } else {
      out.push(`joins nothing${v.not_joined_yet ? `: ${esc(v.not_joined_yet)}` : ''}`);
    }
    const hit = [...new Set((v.collisions || []).map((c) => (mine(c.a) ? c.b : c.a)))];
    if (hit.length) out.push(`<span class="bad">collides with ${hit.slice(0, 4).map(esc).join(', ')}${hit.length > 4 ? ' …' : ''}</span>`);
    return out.join(' · ');
  }

  async edit(op, body, said, keep = undefined) {
    const r = await this.call(op, body, keep);
    if (!r) return null;
    const v = r.verdict ? this.verdictText(r.verdict, body.ids || (r.id ? [r.id] : [])) : '';
    const text = typeof said === 'function' ? said(r) : said;
    if (text) this.h.toast(v ? `${text} · ${v.replace(/<[^>]+>/g, '')}` : text, !!(r.verdict && r.verdict.collisions && r.verdict.collisions.length));
    return r;
  }

  // ------------------------------------------------------------------ the selection's edits
  ids() { return this.app.selIds; }
  who(ids = this.ids()) { return ids.length === 1 ? ids[0] : `${ids.length} parts`; }

  move(dir) {
    const ids = this.ids();
    if (!ids.length) return;
    const [h, v] = $('move-step').value.split(',').map(Number);
    const ax = deskAxes(this.app.stage.camera);
    const by = {
      left: ax.right.map((x) => -x * h), right: ax.right.map((x) => x * h),
      away: ax.away.map((x) => x * h), near: ax.away.map((x) => -x * h),
      up: [0, -v, 0], down: [0, v, 0],
    }[dir];
    const far = dir === 'up' || dir === 'down' ? `${v} LDU` : (h === 20 ? 'a stud' : `${h} LDU`);
    return this.edit('move', { ids, by }, `Moved ${this.who(ids)} ${MOVES[dir]} ${far}`);
  }

  rotate(kind) {
    const ids = this.ids();
    if (!ids.length) return;
    const ax = deskAxes(this.app.stage.camera);
    const [axis, deg, what] = {
      ccw: [[0, -1, 0], 90, 'a quarter turn left'], cw: [[0, -1, 0], -90, 'a quarter turn right'],
      tip: [ax.right, 90, 'toward you'], roll: [ax.away, 90, 'to the right'],
    }[kind];
    return this.edit('rotate', { ids, axis, deg }, `Turned ${this.who(ids)} ${what}`);
  }

  remove() {
    const ids = this.ids();
    if (!ids.length) return;
    return this.edit('remove', { ids }, `Deleted ${this.who(ids)} (⌘Z brings ${ids.length > 1 ? 'them' : 'it'} back)`, []);
  }

  snap() {
    const ids = this.ids();
    if (ids.length !== 1) { this.h.toast('Snap moves one part: pick one', true); return; }
    return this.edit('snap', { ids }, (r) => {
      const s = r.snap || {};
      return s.moved_by ? `Snapped ${ids[0]}: moved ${fmt(s.moved_by)} LDU${s.turned ? ', turned' : ''}` : `${ids[0]} stays: it already sits where it joins`;
    });
  }

  swing(deg) {
    const ids = this.ids();
    const about = $('swing-about').value;
    if (ids.length !== 1 || !about) return;
    return this.edit('swing', { ids, about, deg }, (r) => {
      const t = r.turn || {};
      return `Turned ${ids[0]} ${fmt(t.turned ?? deg, 1)}° on its joint with ${about}${t.moved && t.moved.length > 1 ? ` (and ${t.moved.length - 1} parts with it)` : ''}${t.stopped_by_contact ? ': it stops against ' + (t.touched || []).join(', ') : ''}`;
    });
  }

  recolour(code) {
    const ids = this.ids();
    if (!ids.length) return;
    return this.edit('recolor', { ids, color: code }, (r) => `${this.who(ids)} now ${String(r.colour || '').replace(/_/g, ' ')}`);
  }

  // (what the undo brought back or changed is picked: a part deleted by mistake is there again, picked)
  async undo() {
    const r = await this.call('undo', {}, (x) => (x.touched && x.touched.length ? x.touched : undefined));
    if (r) this.h.toast(r.ok ? `Undone${r.touched && r.touched.length ? `: ${r.touched.slice(0, 6).join(' ')}` : ''}` : 'Nothing to undo');
  }

  async redo() {
    const r = await this.call('redo', {}, (x) => (x.touched && x.touched.length ? x.touched : undefined));
    if (r) this.h.toast(r.ok ? `Redone${r.touched && r.touched.length ? `: ${r.touched.slice(0, 6).join(' ')}` : ''}` : 'Nothing to redo');
  }

  async save() {
    let r = await this.query('save');
    if (r && r.need_path) {
      const path = window.prompt('Save the model as (a name alone: in the folder brickcad works in)', r.suggest);
      if (!path) return;
      r = await this.query('save', { path });
      // (another file of that name there already: replaced only if the person says so)
      if (r && r.exists) {
        if (!window.confirm(`${r.path} is there already. Replace it?`)) return;
        r = await this.query('save', { path, replace: true });
      }
    }
    if (r && r.saved) this.h.toast(`Saved: ${r.saved}`);
  }

  // ------------------------------------------------------------------ what is picked
  selectionChanged() {
    const app = this.app, ids = this.ids();
    const on = ids.length > 0 && app.tool === 'select';
    $('edit-box').classList.toggle('hidden', !on);
    $('sel-joins').innerHTML = '';
    $('swing-row').classList.add('hidden');
    this.updateAdd();
    this.updateSticker();
    if (!on) return;
    // the colour of what is picked (several: the first one's, said to be mixed)
    const cols = [...new Set(app.selected.map((m) => m.userData.inst.color))];
    this.paintColour($('act-colour'), cols[0], cols.length > 1 ? 'mixed' : null);
    // what it joins - asked once the picking has stopped for a moment
    clearTimeout(this.verdictTimer);
    if (ids.length > 40) return;
    const key = `${app.loadedRev}|${ids.join(' ')}`;
    this.verdictTimer = setTimeout(async () => {
      this.verdictFor = key;
      const r = await this.query('verdict', { ids });
      if (!r || this.verdictFor !== key || `${app.loadedRev}|${this.ids().join(' ')}` !== key) return;
      $('sel-joins').innerHTML = this.verdictText(r.verdict, ids);
      // a part on a pin, an axle, a hinge: it can swing on that joint
      const pivots = ids.length === 1 ? Object.entries(r.verdict.joined || {})
        .filter(([, ks]) => Object.keys(ks).some((k) => !k.startsWith('stud') && !k.startsWith('align'))).map(([o]) => o) : [];
      $('swing-row').classList.toggle('hidden', !pivots.length);
      if (pivots.length) $('swing-about').innerHTML = pivots.map((o) => `<option value="${esc(o)}">on ${esc(o)}</option>`).join('');
    }, 120);
  }

  paintColour(btn, code, label = null) {
    const c = code === undefined || code === null ? null : this.app.materials.colour(code);
    btn.querySelector('.sw').style.background = c ? this.app.materials.css(code) : 'transparent';
    btn.querySelector('.nm').textContent = label || (c ? c.name.replace(/_/g, ' ') : '');
  }

  // ------------------------------------------------------------------ the colour palette
  async openPalette(anchor, part, onPick) {
    const pal = $('palette');
    if (!pal.classList.contains('hidden') && this.paletteAnchor === anchor) { this.closePalette(); return; }
    this.paletteAnchor = anchor;
    this.onPick = onPick;
    $('palette-title').textContent = part ? `Colours ${part.replace(/\.dat$/, '')} is made in` : 'Colours';
    $('palette-common').innerHTML = '<span class="muted small">…</span>';
    // (beside the panel the button is in, at the button's height)
    const sr = $('stage').getBoundingClientRect(), br = anchor.getBoundingClientRect();
    const panel = anchor.closest('.panel');
    const left = panel ? panel.getBoundingClientRect().left : br.left;
    pal.style.left = 'auto';
    pal.style.right = `${Math.max(10, sr.right - left + 8)}px`;
    pal.style.top = `${Math.max(10, Math.min(br.top - sr.top - 10, sr.height - 260))}px`;
    pal.classList.remove('hidden');
    const r = await this.query('colours', { part: (part || '').replace(/\.dat$/, ''), limit: 48 });
    if (this.paletteAnchor !== anchor) return;
    const list = (r && r.colours) || [];
    $('palette-common').innerHTML = list.length ? list.map((c) => `<button data-code="${c.code}" style="background:${c.rgb}"
      title="${esc(c.name.replace(/_/g, ' '))}${c.sets ? ` · in ${c.sets} sets` : ''}"></button>`).join('')
      : '<span class="muted small">none known: pick one below</span>';
  }

  closePalette() {
    $('palette').classList.add('hidden');
    this.paletteAnchor = null;
  }

  fillAllColours() {
    const all = Object.entries(this.app.materials.colours).map(([code, c]) => [+code, c.name])
      .filter(([code]) => code >= 0 && code !== 16 && code !== 24).sort((a, b) => a[1].localeCompare(b[1]));
    $('palette-all').innerHTML = '<option value="">All colours…</option>' +
      all.map(([code, name]) => `<option value="${code}">${esc(name.replace(/_/g, ' '))}</option>`).join('');
  }

  // ------------------------------------------------------------------ adding a part
  async search() {
    const text = $('add-q').value.trim();
    if (!text) { this.results = []; $('add-results').innerHTML = ''; return; }
    const r = await this.query('search', { q: text, limit: 30 });
    if (!r || $('add-q').value.trim() !== text) return;
    this.results = r.parts || [];
    $('add-results').innerHTML = this.results.length ? this.results.map((p, i) => `<li data-i="${i}"
      title="${esc(p.part)}: ${esc(p.title)}${p.also ? ` (${esc(p.also)})` : ''}"><small>${esc(p.part)}</small>${esc(p.title)}</li>`).join('')
      : '<li class="muted">nothing by that name</li>';
  }

  choose(p) {
    this.chosen = p;
    this.results = [];
    $('add-results').innerHTML = '';
    $('add-name').innerHTML = `<b>${esc(p.part)}</b>${esc(p.title)}`;
    $('add-name').title = `${p.part}: ${p.title}`;
    $('add-chosen').classList.remove('hidden');
    this.paintColour($('add-colour'), this.addColour);
    this.clearSeats();
    this.updateAdd();
  }

  updateAdd() {
    const empty = !this.app.scene || !this.app.scene.n_parts;
    $('add-seats').classList.toggle('hidden', empty);
    $('add-seats').disabled = !this.ids().length;
    $('add-seats').title = this.ids().length ? 'Where it can go on the selected parts: point at one to see it there, click to put it there'
      : 'Pick the part to put it on first';
    $('add-free').textContent = empty ? 'Put it down' : 'Beside the model';
  }

  async listSeats() {
    const ids = this.ids();
    if (!this.chosen) return;
    if (!ids.length) { this.h.toast('Pick the part to put it on first', true); return; }
    this.clearSeats();
    $('seat-list').innerHTML = '<li class="muted">finding where it fits…</li>';
    const r = await this.query('seats', { part: this.chosen.part, color: this.addColour, ids });
    if (!r) { $('seat-list').innerHTML = ''; return; }
    if (!r.seats.length) {
      $('seat-list').innerHTML = `<li class="muted">it fits nowhere on ${esc(this.who(ids))}${r.why ? `: ${esc(r.why)}` : ''}</li>`;
      return;
    }
    this.seats = { list: r.seats, key: r.key, rev: r.rev };
    $('seat-list').innerHTML = r.seats.map((s) => `<li data-i="${s.i}">${s.i + 1}. ${esc(kindsText(s.kinds))} on ${esc(s.to.join(', '))}</li>`).join('') +
      '<li class="muted small">point at a seat to see it there · click (or Enter) to put it there · ↑↓ · Esc</li>';
    this.showSeat(0);
  }

  async showSeat(i) {
    if (!this.seats || !this.seats.list[i]) return;
    this.seatI = i;
    document.querySelectorAll('#seat-list li[data-i]').forEach((li) => li.classList.toggle('on', +li.dataset.i === i));
    const s = this.seats.list[i];
    let built;
    try { built = await this.app.parts.load(this.seats.key); } catch (e) { return; }
    if (!this.seats || this.seatI !== i) return;
    this.clearGhost(false);
    if (!built || !built.subs) return;
    const g = new THREE.Group();
    g.matrixAutoUpdate = false;
    g.matrix.fromArray(s.m);
    const rgb = this.app.materials.colour(this.addColour).rgb;
    const col = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
    const mat = new THREE.MeshStandardMaterial({ color: col, roughness: 0.35, metalness: 0, transparent: true, opacity: 0.62,
      emissive: col.clone().multiplyScalar(0.3), depthWrite: false });
    for (const sub of built.subs) {
      const m = new THREE.Mesh(sub.geometry, mat);
      m.matrixAutoUpdate = false;
      m.raycast = () => {};
      m.renderOrder = 5;
      g.add(m);
    }
    this.app.stage.ldInner.add(g);
    this.ghost = g;
    this.app.stage.touch();
  }

  clearGhost(touch = true) {
    if (!this.ghost) return;
    this.app.stage.ldInner.remove(this.ghost);
    for (const m of this.ghost.children) m.material.dispose();
    this.ghost = null;
    if (touch) this.app.stage.touch();
  }

  clearSeats(note = '') {
    this.seats = null;
    this.seatI = -1;
    this.clearGhost();
    $('seat-list').innerHTML = note ? `<li class="muted">${esc(note)}</li>` : '';
  }

  async attach(i = this.seatI) {
    if (!this.seats || i < 0) return;
    const r = await this.edit('attach', { seat: i, color: this.addColour }, (x) => `Put ${this.chosen.part} on as ${x.id}`, (x) => [x.id]);
    if (r) this.clearSeats();
  }

  async putDown() {
    if (!this.chosen) return;
    this.clearSeats();
    await this.edit('add', { part: this.chosen.part, color: this.addColour },
      (x) => `${this.chosen.part} is ${x.id}${this.app.scene && this.app.scene.n_parts > 1 ? ': move it into place, or Snap' : ''}`, (x) => [x.id]);
  }

  // ------------------------------------------------------------------ stickers
  // one part picked - a solid part, or a sticker (then how it was drawn, to draw it again)
  stickerPick() {
    const app = this.app, ids = this.ids();
    if (ids.length !== 1 || app.tool !== 'select' || app.selected.length !== 1) return null;
    const inst = app.selected[0].userData.inst;
    return ['part', 'chain', 'sticker'].includes(inst.role) && !inst.of ? inst : null;
  }

  updateSticker() {
    const inst = this.stickerPick();
    clearTimeout(this.stkTimer);
    if (!inst) {
      $('sticker-box').classList.add('hidden');
      this.stk.for = '';
      this.clearFaceMark();
      return;
    }
    $('sticker-box').classList.remove('hidden');
    const key = `${this.app.loadedRev}|${inst.id}`;
    if (this.stk.for === key) return;
    this.stk.for = key;
    this.stk.faces = [];
    this.clearFaceMark();
    $('stk-face').innerHTML = '<option value="">…</option>';
    $('stk-note').innerHTML = '';
    // (asked once the picking has stopped for a moment)
    this.stkTimer = setTimeout(async () => {
      const r = await this.query('sticker_faces', { ids: [inst.id] });
      if (!r || this.stk.for !== key) return;
      this.fillSticker(inst, r);
    }, 140);
  }

  fillSticker(inst, r) {
    const s = r.sticker;
    this.stk.faces = r.faces || [];
    this.stk.replace = s ? inst.id : null;
    this.stk.on = s ? (s.on || null) : inst.id;
    const sz = (v) => (v ? `${fmt(v[0], 0)} × ${fmt(v[1], 0)}` : '');
    if (s) {
      const d = s.design || {}, c = s.colours || {};
      $('stk-what').innerHTML = `Sticker <b>${esc(inst.id)}</b>, ${sz(s.size)} LDU${s.on ? ` on <b>${esc(s.on)}</b>` : ''}` +
        (s.design ? ': draw it again - its words, its colours, another face' : ': one of LDraw\'s - one of your own put on instead');
      if (s.design) {
        $('stk-text').value = d.text || '';
        this.stk.bg = c.background ?? 15;
        this.stk.ink = c.ink ?? 0;
        $('stk-font').value = ['sans', 'serif', 'mono'].includes(d.font) ? d.font : 'sans';
        $('stk-border').checked = !!d.border;
        $('stk-vertical').checked = !!d.vertical;
      }
      $('stk-put').textContent = 'Draw it again';
    } else {
      $('stk-what').innerHTML = `Printed on a face of <b>${esc(inst.id)}</b>: a shop's name, a number, a sign. It goes with the part wherever it is moved.`;
      $('stk-put').textContent = 'Put it on';
    }
    this.paintStk($('stk-bg'), this.stk.bg);
    this.paintStk($('stk-ink'), this.stk.ink);
    const faces = this.stk.faces;
    $('stk-face').innerHTML = faces.length ? faces.map((f) => `<option value="${esc(f.face)}">${esc(f.name)} · ${sz(f.free)}` +
      `${f.covered_by ? ' · covered' : ''}${f.between_studs ? ' · between studs' : ''}</option>`).join('')
      : `<option value="">${esc(r.none || 'no face for a sticker')}</option>`;
    const pick = (s && s.face) || r.default;
    if (pick) $('stk-face').value = pick;
    $('stk-put').disabled = !faces.length;
    const on = r.stickers_on_it || [];
    $('stk-note').innerHTML = s && !s.on ? '<span class="bad">it lies on no part: move it onto one, or delete it</span>'
      : !s && on.length ? `on it already: ${on.slice(0, 6).map(esc).join(', ')}` : '';
    if (this.stk.hover) this.showFaceMark();
  }

  paintStk(btn, v) {
    if (typeof v === 'number') { this.paintColour(btn, v); return; }
    const hex = typeof v === 'string' && v.startsWith('#');
    btn.querySelector('.sw').style.background = hex ? v : 'transparent';
    btn.querySelector('.nm').textContent = hex ? v : 'clear';
  }

  // the face the sticker goes on, drawn on the part (a thin frame and a light fill over the free area)
  showFaceMark() {
    this.clearFaceMark(false);
    const f = this.stk.faces.find((x) => x.face === $('stk-face').value);
    if (!f || !f.middle) { this.app.stage.touch(); return; }
    const n = new THREE.Vector3(...f.looks), up = new THREE.Vector3(...f.up);
    const right = new THREE.Vector3().crossVectors(up, n).normalize();
    const [w, h] = f.free;
    // the free area as points (a, b) in -1..1 across and up it: on a round face bent round its axis (the frame
    // and the fill follow it), on a flat one straight
    let at = (a, b) => new THREE.Vector3(...f.middle).addScaledVector(n, 0.6).addScaledVector(right, a * w / 2)
      .addScaledVector(up, b * h / 2);
    let across = 1, upward = 1;
    if (f.round) {
      const r = f.round.radius;
      const axis = Array.isArray(f.round.axis) ? new THREE.Vector3(...f.round.axis)
        : new THREE.Vector3(...{ x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1] }[f.round.axis.slice(-1)]);
      const widthRound = Math.abs(axis.dot(up)) > 0.7;            // (an upright one: its width goes round)
      const tang = widthRound ? right : up, ax = widthRound ? up : right;
      const c = new THREE.Vector3(...f.middle).addScaledVector(n, -r);
      const [lr, la] = widthRound ? [w, h] : [h, w];
      at = (a, b) => {
        const [s, t] = widthRound ? [a, b] : [b, a];
        const phi = s * lr / 2 / r;
        return c.clone().addScaledVector(n, (r + 0.6) * Math.cos(phi)).addScaledVector(tang, (r + 0.6) * Math.sin(phi))
          .addScaledVector(ax, t * la / 2);
      };
      const k = Math.max(2, Math.ceil(lr / r / 0.15));
      if (widthRound) across = k; else upward = k;
    }
    const pts = [];
    for (let i = 0; i <= across; i++) pts.push(at(-1 + 2 * i / across, -1));
    for (let j = 1; j <= upward; j++) pts.push(at(1, -1 + 2 * j / upward));
    for (let i = across - 1; i >= 0; i--) pts.push(at(-1 + 2 * i / across, 1));
    for (let j = upward - 1; j >= 1; j--) pts.push(at(-1, -1 + 2 * j / upward));
    const g = new THREE.Group();
    const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0xffb347, depthTest: false, transparent: true, opacity: 0.95 }));
    // (with its normals: the real-time view's ambient occlusion reads them, and draws a face without any black)
    const tri = [];
    for (let i = 0; i < across; i++) {
      for (let j = 0; j < upward; j++) {
        const a0 = -1 + 2 * i / across, a1 = -1 + 2 * (i + 1) / across;
        const b0 = -1 + 2 * j / upward, b1 = -1 + 2 * (j + 1) / upward;
        tri.push(at(a0, b0), at(a1, b0), at(a1, b1), at(a0, b0), at(a1, b1), at(a0, b1));
      }
    }
    const fg = new THREE.BufferGeometry().setFromPoints(tri);
    fg.computeVertexNormals();
    const fill = new THREE.Mesh(fg, new THREE.MeshBasicMaterial({ color: 0xffa53a, transparent: true, opacity: 0.4,
      depthWrite: false, depthTest: false, side: THREE.DoubleSide }));          // (a face at the back: seen through)
    for (const o of [line, fill]) { o.renderOrder = 6; o.raycast = () => {}; g.add(o); }
    this.app.stage.ldInner.add(g);
    this.faceMark = g;
    this.app.stage.touch();
  }

  clearFaceMark(touch = true) {
    if (!this.faceMark) return;
    this.app.stage.ldInner.remove(this.faceMark);
    for (const o of this.faceMark.children) { o.geometry.dispose(); o.material.dispose(); }
    this.faceMark = null;
    if (touch) this.app.stage.touch();
  }

  async putSticker() {
    const text = $('stk-text').value.replace(/\s+$/, '');
    const face = $('stk-face').value;
    if (!face) return;
    const colour = (v) => (typeof v === 'number' ? String(v) : v);
    const body = { text, face, background: colour(this.stk.bg), ink: colour(this.stk.ink), font: $('stk-font').value,
      border: $('stk-border').checked, vertical: $('stk-vertical').checked };
    if (this.stk.replace) body.replace = this.stk.replace;
    if (this.stk.on) body.on = this.stk.on;
    const again = !!this.stk.replace;
    const r = await this.edit('sticker', body, (x) => {
      const said = again ? `Drew the sticker again as ${x.id}` : `Sticker ${x.id} on ${body.on}`;
      return `${said} (${fmt(x.size[0], 0)} × ${fmt(x.size[1], 0)} LDU)`;
    }, (x) => [x.id]);
    if (!r) return;
    const warn = [];
    if (r.covered_by) warn.push(`covered by ${r.covered_by.slice(0, 4).map(esc).join(', ')}`);
    if (r.overhang) warn.push('past the edge of the face');
    if (r.over_stickers) warn.push(`over ${r.over_stickers.map(esc).join(', ')}`);
    if (r.characters_no_font_has) warn.push(`no font has ${esc(r.characters_no_font_has)}`);
    if (warn.length) {
      this.h.toast(`Sticker ${r.id}: ${warn.join(' · ').replace(/<[^>]+>/g, '')}`, true, 6000);
      setTimeout(() => { $('stk-note').innerHTML = `<span class="bad">${warn.join(' · ')}</span>`; }, 400);
    }
  }

  sheet() {
    window.open(`/api/sticker-sheet?model=${encodeURIComponent(this.app.model || '')}`, '_blank');
  }

  // ------------------------------------------------------------------ check
  async check() {
    $('check-sum').textContent = 'checking…';
    const r = await this.query('check');
    if (!r) { $('check-sum').textContent = ''; return; }
    this.showProblems(r.check);
  }

  showProblems(c) {
    const rows = [];
    for (const x of c.collisions || []) {
      rows.push({ ids: [x.a, x.b], html: `<span class="bad">${esc(x.a)} ✕ ${esc(x.b)}</span> overlap ${fmt(x.depth)} LDU${x.why ? ` <small>${esc(x.why)}</small>` : ''}` });
    }
    for (const x of c.misaligned || []) {
      rows.push({ ids: [x.a, x.b], html: `<span class="bad">${esc(x.a)} ∠ ${esc(x.b)}</span> not quite lined up${x.why ? ` <small>${esc(x.why)}</small>` : ''}` });
    }
    const iso = c.isolated || [];
    if (iso.length) rows.push({ ids: iso, html: `${iso.length} joined to nothing: ${iso.slice(0, 10).map(esc).join(' ')}${iso.length > 10 ? ' …' : ''}` });
    for (const p of (c.loose || []).slice(0, 6)) {
      const ids = Array.isArray(p) ? p : [p];
      if (ids.length && !ids.every((i) => iso.includes(i))) rows.push({ ids, html: `a loose piece: ${ids.slice(0, 8).map(esc).join(' ')}${ids.length > 8 ? ' …' : ''}` });
    }
    this.problems = rows;
    const n = (c.collisions || []).length;
    $('check-sum').innerHTML = c.ok ? '<span class="good">all joined, nothing collides</span>'
      : `${n ? `${n} collision${n > 1 ? 's' : ''} · ` : ''}${c.pieces > 1 ? `${c.pieces} pieces` : 'one piece'}`;
    $('problems').innerHTML = rows.map((x, i) => `<li data-i="${i}" title="Select them">${x.html}</li>`).join('') +
      (c.hints || []).slice(0, 3).map((t) => `<li class="muted small">${esc(t)}</li>`).join('');
    $('problems').classList.toggle('hidden', !rows.length && !(c.hints || []).length);
  }

  // ------------------------------------------------------------------ the model was drawn again
  modelChanged() {
    if (this.seats) this.clearSeats('the model changed: list the seats again');
    this.updateAdd();
    // (a check on show is done again for the model as it is now)
    if (!$('problems').classList.contains('hidden') || $('check-sum').textContent) {
      clearTimeout(this.checkTimer);
      this.checkTimer = setTimeout(() => this.check(), 300);
    }
  }

  // ------------------------------------------------------------------ keys: true if the key was an edit's
  key(e) {
    const app = this.app;
    const mod = e.metaKey || e.ctrlKey;
    if (mod && (e.key === 'z' || e.key === 'Z')) { e.preventDefault(); if (e.shiftKey) this.redo(); else this.undo(); return true; }
    if (mod && (e.key === 'y' || e.key === 'Y')) { e.preventDefault(); this.redo(); return true; }
    if (mod || e.altKey) return false;
    if (this.seats) {
      // looking through the seats of the part being added
      const n = this.seats.list.length;
      if (e.key === 'ArrowDown' || e.key === 'ArrowRight') { e.preventDefault(); this.showSeat((this.seatI + 1) % n); return true; }
      if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') { e.preventDefault(); this.showSeat((this.seatI + n - 1) % n); return true; }
      if (e.key === 'Enter') { e.preventDefault(); this.attach(); return true; }
      if (e.key === 'Escape') { this.clearSeats(); return true; }
    }
    if (e.key === 'Escape' && !$('palette').classList.contains('hidden')) { this.closePalette(); return true; }
    // the selection: moved by the arrows unless the building is being replayed (then they step through it)
    if (!this.ids().length || app.tool !== 'select') return false;
    if (app.tab === 'build' && app.replay.active) return false;
    const moves = { ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'away', ArrowDown: 'near', PageUp: 'up', PageDown: 'down' };
    if (moves[e.key]) { e.preventDefault(); this.move(moves[e.key]); return true; }
    if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); this.remove(); return true; }
    if (e.key === 'r' || e.key === 'R') { this.rotate(e.shiftKey ? 'cw' : 'ccw'); return true; }
    return false;
  }

  // ------------------------------------------------------------------ the buttons
  wire() {
    document.querySelectorAll('#edit-box [data-move]').forEach((b) => b.addEventListener('click', () => this.move(b.dataset.move)));
    document.querySelectorAll('#edit-box [data-rot]').forEach((b) => b.addEventListener('click', () => this.rotate(b.dataset.rot)));
    document.querySelectorAll('#edit-box [data-swing]').forEach((b) => b.addEventListener('click', () => this.swing(+b.dataset.swing)));
    $('act-snap').addEventListener('click', () => this.snap());
    $('act-delete').addEventListener('click', () => this.remove());
    $('act-colour').addEventListener('click', () => {
      const parts = [...new Set(this.app.selected.map((m) => m.userData.inst.of || m.userData.inst.part))];
      this.openPalette($('act-colour'), parts.length === 1 ? parts[0] : '', (code) => this.recolour(code));
    });
    $('btn-undo').addEventListener('click', () => this.undo());
    $('btn-redo').addEventListener('click', () => this.redo());
    $('btn-save').addEventListener('click', () => this.save());
    $('btn-check').addEventListener('click', () => this.check());
    $('problems').addEventListener('click', (e) => {
      const li = e.target.closest('li[data-i]');
      if (li) this.h.selectIds(this.problems[+li.dataset.i].ids);
    });
    // the palette
    $('palette-common').addEventListener('click', (e) => {
      const b = e.target.closest('button[data-code]');
      if (!b) return;
      const pick = this.onPick;
      this.closePalette();
      if (pick) pick(+b.dataset.code);
    });
    $('palette-all').addEventListener('change', (e) => {
      const v = e.target.value;
      e.target.value = '';
      if (v === '') return;
      const pick = this.onPick;
      this.closePalette();
      if (pick) pick(+v);
    });
    document.addEventListener('pointerdown', (e) => {
      if ($('palette').classList.contains('hidden')) return;
      if (!e.target.closest('#palette') && !e.target.closest('.colour-btn')) this.closePalette();
    });
    // adding
    let t = null;
    $('add-q').addEventListener('input', () => { clearTimeout(t); t = setTimeout(() => this.search(), 250); });
    $('add-q').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { clearTimeout(t); this.search(); }
      if (e.key === 'Escape') e.target.blur();
      if (e.key === 'ArrowDown' && this.results.length) { e.preventDefault(); this.choose(this.results[0]); }
    });
    $('add-q').addEventListener('focus', () => { if (!this.results.length && $('add-q').value.trim()) this.search(); });
    $('add-results').addEventListener('click', (e) => {
      const li = e.target.closest('li[data-i]');
      if (li) this.choose(this.results[+li.dataset.i]);
    });
    $('add-colour').addEventListener('click', () => this.openPalette($('add-colour'), this.chosen ? this.chosen.part : '', (code) => {
      this.addColour = code;
      this.paintColour($('add-colour'), code);
      if (this.seats && this.seatI >= 0) this.showSeat(this.seatI);
    }));
    // stickers
    $('stk-bg').addEventListener('click', () => this.openPalette($('stk-bg'), '', (code) => {
      this.stk.bg = code;
      this.paintStk($('stk-bg'), code);
    }));
    $('stk-ink').addEventListener('click', () => this.openPalette($('stk-ink'), '', (code) => {
      this.stk.ink = code;
      this.paintStk($('stk-ink'), code);
    }));
    $('stk-put').addEventListener('click', () => this.putSticker());
    $('stk-sheet').addEventListener('click', () => this.sheet());
    $('stk-face').addEventListener('change', () => this.showFaceMark());
    $('stk-text').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); this.putSticker(); }
    });
    // (the face drawn on the part while the face is being chosen: pointed at, or its list open)
    $('stk-face-row').addEventListener('pointerenter', () => { this.stk.hover = true; this.showFaceMark(); });
    $('stk-face-row').addEventListener('pointerleave', () => {
      this.stk.hover = false;
      if (document.activeElement !== $('stk-face')) this.clearFaceMark();
    });
    $('stk-face').addEventListener('focus', () => this.showFaceMark());
    $('stk-face').addEventListener('blur', () => { if (!this.stk.hover) this.clearFaceMark(); });
    $('add-seats').addEventListener('click', () => this.listSeats());
    $('add-free').addEventListener('click', () => this.putDown());
    $('seat-list').addEventListener('mouseover', (e) => {
      const li = e.target.closest('li[data-i]');
      if (li && +li.dataset.i !== this.seatI) this.showSeat(+li.dataset.i);
    });
    $('seat-list').addEventListener('click', (e) => {
      const li = e.target.closest('li[data-i]');
      if (li) this.attach(+li.dataset.i);
    });
    this.fillAllColours();
  }
}
