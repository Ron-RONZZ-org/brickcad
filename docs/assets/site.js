import { Stage, loadModel } from './viewer.js';
const HERE = new URL('.', import.meta.url).href;   // the page may live at another path than its files

const $ = (s, at = document) => at.querySelector(s), $$ = (s, at = document) => [...at.querySelectorAll(s)];
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const num = (n) => n.toLocaleString('en-US');
const REPO = 'https://github.com/yuezhouhu/brickcad';
const files = new Map();
const model = (name) => { if (!files.has(name)) files.set(name, loadModel(`${HERE}models/${name}.bin`).catch((e) => { files.delete(name); throw e; })); return files.get(name); };
const near = (e, f, margin = '600px') => { const o = new IntersectionObserver((r) => { if (r.some((x) => x.isIntersecting)) { o.disconnect(); f(); } }, { rootMargin: margin }); o.observe(e); };

// ---------------------------------------------------------------- copying
for (const b of $$('[data-copy]')) b.addEventListener('click', async () => {
  const text = $(b.dataset.copy).textContent.split('\n').filter((l) => !l.trim().startsWith('#')).join('\n').trim();
  try { await navigator.clipboard.writeText(text); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren($(b.dataset.copy)); b.textContent = 'Press ⌘C'; }
  setTimeout(() => { b.textContent = 'Copy'; }, 1800);
});

// ---------------------------------------------------------------- films: fetched when near, played only while they can be seen
const tall = () => innerWidth / innerHeight <= 1.05;
const SMALL = innerWidth * Math.min(devicePixelRatio, 2) <= 1100;       // a phone: smaller films, fewer and smaller pictures
const sources = (name) => { const at = SMALL ? `${name}-small` : name;
  return [el('source', { src: `${HERE}video/${at}.av1.mp4`, type: 'video/mp4; codecs="av01.0.09M.10"' }), el('source', { src: `${HERE}video/${at}.mp4`, type: 'video/mp4' })]; };
function film(v) {
  const f = { v, on: false, set(on) { if (on === f.on) return; f.on = on; if (on && !calm && !f.held) v.play().catch(() => {}); else v.pause(); } };
  near(v, () => { v.append(...sources(v.dataset.film)); v.load(); if (f.on && !calm) v.play().catch(() => {}); }, '900px');
  new IntersectionObserver((r) => f.set(r[r.length - 1].isIntersecting), { threshold: 0.15 }).observe(v); return f;
}
const loops = Object.fromEntries($$('video[data-film]').map((v) => [v.dataset.film, film(v)]));

// ---------------------------------------------------------------- pictures that follow the hand: every few first, then the ones between
class Pictures {
  constructor(canvas, name, n, place) { Object.assign(this, { canvas, name, n, place, at: 0, got: new Array(n), x: canvas.getContext('2d') }); addEventListener('resize', () => this.draw()); }
  async fetch(i, priority = 'low') { if (this.got[i]) return; const im = new Image(); im.fetchPriority = priority; im.src = `${HERE}seq/${this.name}/${String(i).padStart(3, '0')}.webp`; try { await im.decode(); this.got[i] = im; if (Math.abs(i - this.at) < 9) this.draw(); } catch { /* the neighbours stand in */ } }
  async load(first = []) {
    const order = [...first]; for (const step of [16, 8, 4, 2, 1]) for (let i = 0; i < this.n; i += step) if (!order.includes(i)) order.push(i);
    const next = async () => { for (let i; (i = order.shift()) !== undefined;) await this.fetch(i); };
    await Promise.all([next(), next(), next(), next(), next(), next()]);
  }
  show(f) { const at = clamp(f) * (this.n - 1); if (Math.round(at) !== Math.round(this.at)) { this.at = at; this.draw(); } else this.at = at; }
  size() { const c = this.canvas, q = Math.min(devicePixelRatio, 2), W = Math.round(c.clientWidth * q), H = Math.round(c.clientHeight * q); if (c.width !== W || c.height !== H) { c.width = W; c.height = H; } return [W, H]; }
  nearest() { const k = Math.round(this.at); for (let d = 0; d < this.n; d++) { const im = this.got[k - d] || this.got[k + d]; if (im) return im; } return null; }
  draw() {
    const im = this.nearest(); if (!im) return;
    const [W, H] = this.size(), iw = im.width, ih = im.height, x = this.x;
    if (W / H > 1.1) { const s = Math.max(W / iw, H / ih); x.drawImage(im, (W - iw * s) / 2, (H - ih * s) / 2, iw * s, ih * s); return; }
    const { zoom, fx } = this.place(this.at / (this.n - 1)), s = W / iw * zoom, h = ih * s, y = H - h, left = clamp(fx * iw * s - W / 2, 0, iw * s - W) / s;      // on a tall screen the picture stands at the foot and its sky goes on above
    const t = this.sky ||= el('canvas', { width: 6, height: 1 }); t.getContext('2d').drawImage(im, left, 0, W / s, 6, 0, 0, 6, 1); x.drawImage(t, 0, 0, W, y + 2); x.drawImage(im, left, 0, W / s, ih, 0, y, W, h);
  }
}
const mix = (a, b, t) => a + (b - a) * clamp(t);
const follow = (pics, want) => { let on = false; const go = () => { const gap = want.f - pics.f; if (Math.abs(gap) < 5e-4) { pics.f = want.f; on = false; } else { pics.f += calm ? gap : gap * 0.2; requestAnimationFrame(go); } pics.show(pics.f); want.moved?.(pics.f); }; pics.f = 0; return () => { if (!on) { on = true; requestAnimationFrame(go); } }; };

// ---------------------------------------------------------------- the cover: one shot, rendered twice, for wide windows and for tall ones. The letters' bricks fly into the campus, the camera follows, and it gets light.
const cover = $('#top'), stage0 = $('.cover-stage'), says = $('#cover-says'), capt = $('#cover-cap'), fin = $('#cover-end'), still = $('.cover-still'), top0 = $('.cover-top');
class Shot extends Pictures {
  draw() {                                             // the picture fills the window; where it is cut, the letters' side stays
    const [W, H] = this.size(), im = this.nearest(), big = this.at < 0.5 && still.complete && still.naturalWidth === this.big ? still : im; if (!im) return;
    const { x, y, w, h } = this.box(W, H); this.x.drawImage(big, x, y, w, h);
  }
  box(W, H, at = this.at) {                            // a window between the two shapes: first the letters keep clear of the links, then the tower is in the middle
    const [iw, ih] = this.of, k = Math.max(W / iw, H / ih), w = iw * k, h = ih * k, t = clamp(at / this.n / 0.87 - 0.15), q = W / this.canvas.clientWidth;
    if (this.name === 'cover') return { x: clamp(0.78 * W - 0.715 * w, W - w, 0) * t, y: (H - h) * 0.45, w, h };
    const top = clamp(Math.max(76, H / q * 0.1) * q - 0.178 * h, H - h, 0); return { x: (W - w) / 2, y: top + ((H - h) * 0.45 - top) * t, w, h };
  }
}
const shots = { wide: Object.assign(new Shot($('#cover'), 'cover', 121), { of: [1920, 1080], big: 2880 }), tall: Object.assign(new Shot($('#cover'), 'cover-tall', 73), { of: [900, 1800], big: 1080 }) };
let shot0 = null; const way0 = { f: 0 };
const fade = (e, o, y) => { e.style.opacity = o.toFixed(3); e.style.visibility = o < 0.01 ? 'hidden' : 'visible'; e.style.transform = y ? `translateY(${y.toFixed(1)}px)` : ''; };
function words(f) {
  const out = clamp((f - 0.015) / 0.1), come = clamp((f - 0.84) / 0.11);
  fade(says, 1 - out, -26 * out); fade(capt, 1 - out, 0); fade(fin, come, 26 * (1 - come)); top0.classList.toggle('day', f > 0.56);
}
const drive = { pics: null, show(f) { shot0?.show(f); } }, wake0 = follow(drive, Object.assign(way0, { moved: words }));
function lay() {                                        // which of the two shots, and where its picture lies: the words stand by it
  const s = tall() ? shots.tall : shots.wide; for (const q of Object.values(shots)) if (q !== s) q.draw = () => {}; delete s.draw;
  if (s !== shot0) { shot0 = s; s.at = drive.f * (s.n - 1); if (begun) s.load(); }
  const b = s.box(stage0.clientWidth, stage0.clientHeight, 0); still.style.objectPosition = `${b.x.toFixed(1)}px ${b.y.toFixed(1)}px`; for (const k of 'xywh') stage0.style.setProperty(`--${k}`, `${b[k].toFixed(1)}px`); s.draw();
}
const read0 = () => { const r = cover.getBoundingClientRect(), f = clamp(-r.top / (r.height - innerHeight)); way0.f = calm ? +(f > 0.5) : clamp(f / 0.94); $('#bar').classList.toggle('on', r.bottom < 60); $('#toc').classList.toggle('on', r.bottom < innerHeight * 0.4 && $('footer').getBoundingClientRect().top > innerHeight * 0.75); };
let begun = false, opening = false;
lay(); addEventListener('resize', lay); words(0);
(async () => {                                          // the first thing seen: the bricks come out of the campus and spell the name. If they are slow to arrive, the finished picture stands instead
  const n = shot0.n - 1, from = 0.27, last = Math.round(from * n), ready = () => { let k = 0; for (let i = 0; i <= last; i += 2) k += !!shot0.got[i]; return k >= last / 2 - 1; };
  const put = () => { $('#cover').classList.add('on'); }, rest = () => { begun = true; shot0.load(); };
  read0();
  if (calm || scrollY > 40) { await still.decode().catch(() => {}); still.classList.add('on'); await Promise.all([shot0.fetch(Math.round(way0.f * n), 'high')]); drive.f = way0.f; shot0.at = way0.f * n; shot0.draw(); words(way0.f); put(); rest(); return; }
  const t0 = performance.now(), get = []; get.push(shot0.fetch(last, 'high')); for (let i = last - 2; i >= 0; i -= 2) get.push(shot0.fetch(i, 'high')); for (let i = last - 1; i >= 0; i -= 2) get.push(shot0.fetch(i, 'auto'));
  const slow = new Promise((r) => setTimeout(r, 1700));
  shot0.at = last; await Promise.race([Promise.all(get), slow]);
  if (!ready() || scrollY > 40) { shot0.at = way0.f * n; still.classList.add('on'); await still.decode().catch(() => {}); await shot0.fetch(0); shot0.draw(); put(); rest(); wake0(); return; }
  shot0.draw(); put(); opening = true; const t1 = performance.now();
  (function go(t) {
    if (!opening) return; const u = clamp((t - t1) / 2300), e = 1 - (1 - u) ** 2.2; shot0.show(from * (1 - e));
    if (u < 1) requestAnimationFrame(go); else { opening = false; still.decode().then(() => shot0.draw()).catch(() => {}); wake0(); }
  }(t1));
  rest();
})();
addEventListener('scroll', () => { read0(); if (opening && scrollY > 4) { opening = false; drive.f = shot0.at / (shot0.n - 1); } if (!opening) wake0(); }, { passive: true });

// ---------------------------------------------------------------- where you are: a stud for every section
const parts = $$('[data-toc]'), toc = $('#toc');
toc.append(...parts.map((s) => el('a', { href: `#${s.id}` }, el('i'), el('span', { textContent: s.dataset.toc }))));
const here = () => { let k = 0; parts.forEach((s, i) => { if (s.getBoundingClientRect().top < innerHeight * 0.45) k = i; }); [...toc.children].forEach((a, i) => { a.classList.toggle('on', i === k); if (i === k) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); }); };
addEventListener('scroll', here, { passive: true }); here();

// ---------------------------------------------------------------- from one tool call to 2,658,209 pieces. counts.json: how many had landed at each picture
const rise = $('#rise-box'), arts = $$('article', rise);
const CALLS = [[['add_part', '("3958", "Green")', 'p1 placed'], ['attach', '("3031", onto="p1")', 'p2, 16 joints'], ['attach', '("3003", onto="p2")', 'p3, 4 joints'], ['attach', '("3003", onto="p3")', 'p4, 4 joints'], ['attach', '("3003", onto="p4")', 'p5, 4 joints']],
  [['attach', '("4150p03", onto="p8")', 'p10, 2 joints'], ['add_part', '("3003", at=[0, -170, 0])', ''], ['', 'COLLISION with p8, p9: 4 LDU deep', null], ['undo', '()', 'removed p11'], ['attach', '("3003", onto="p8..p9")', 'p11, 4 joints']]];
// at: the second of the film at which each brick lands
const calls = [['#rise-calls', [0, 0.95, 1.6, 2.1, 2.45]], ['#rise-calls2', [0, 4.75, 5.2, 6.05, 6.5]]].map(([id, at], i) => { const rows = CALLS[i].map(([f, a, r]) => { const s = el('span', {}, f ? el('div', {}, el('b', { textContent: f }), a) : el('em', { textContent: a })); if (r) s.append(el('i', { textContent: r })); return s; }); $(id).append(...rows); return { rows, at }; });
near(rise, async () => {
  const pics = new Pictures($('#rise'), SMALL ? 'rise-small' : 'rise', SMALL ? 75 : 150, (f) => f < 0.318 ? { zoom: 1.9, fx: 0.71 } : { zoom: mix(1.7, 1.12, (f - 0.5) / 0.3), fx: mix(0.5, 0.54, (f - 0.5) / 0.3) });
  const counts = await (await fetch(`${HERE}seq/counts.json`)).json(), tallies = $$('.tally b', rise), want = { f: 0, moved: (f) => tallies.forEach((t) => { t.textContent = num(counts[Math.round(f * 149)]); }) }, wake = follow(pics, want);
  const read = () => {
    const r = rise.getBoundingClientRect(), f = clamp(-r.top / (r.height - innerHeight));
    want.f = clamp(f / 0.9); wake();
    let on = 0; arts.forEach((a, i) => { if (f >= +a.dataset.from) on = i; }); arts.forEach((a, i) => { a.classList.toggle('on', i === on); a.classList.toggle('gone', i < on); });
    for (const { rows, at } of calls) rows.forEach((s, i) => { s.style.visibility = f >= at[i] * 0.0285 - 0.004 ? '' : 'hidden'; });
  };
  addEventListener('scroll', read, { passive: true }); addEventListener('resize', read); read(); want.moved(0); pics.load();
}, '1500px');
arts[0].classList.add('on');

// ---------------------------------------------------------------- Wheeler Hall: its floors, pulled apart by hand
near($('#lift'), () => {
  const r = $('#lift-range'), c = $('#lift'), pics = new Pictures(c, SMALL ? 'lift-small' : 'lift', SMALL ? 23 : 45, () => ({ zoom: 1, fx: 0.5 })), want = { f: 0 }, wake = follow(pics, want); let held = false, from = null;
  const to = (f) => { want.f = +(r.value = clamp(f)); wake(); };
  r.addEventListener('input', () => { held = true; want.f = +r.value; wake(); });
  c.addEventListener('pointerdown', (e) => { if (e.pointerType === 'touch') return; held = true; from = [e.clientY, want.f]; c.setPointerCapture(e.pointerId); });
  c.addEventListener('pointermove', (e) => { if (from) to(from[1] + (from[0] - e.clientY) / innerHeight * 1.6); });
  for (const e of ['pointerup', 'pointercancel']) c.addEventListener(e, () => { from = null; });
  pics.load();
  const once = new IntersectionObserver((x) => { if (!x.some((y) => y.isIntersecting)) return; once.disconnect(); if (calm) return; const t0 = performance.now(); (function go(t) { if (held) return; const u = clamp((t - t0 - 250) / 2600); to(u * u * (3 - 2 * u) * 0.8); if (u < 1) requestAnimationFrame(go); }(t0)); }, { threshold: 0.6 }); once.observe(c);
}, '1200px');

// ---------------------------------------------------------------- Times Square, from noon to night: one camera, 31 pictures, each fading into the next
near($('#hours'), () => {
  const c = $('#hours'), r = $('#hour'), x = c.getContext('2d'), pics = new Pictures(c, SMALL ? 'hours-small' : 'hours', 31), f = loops['times-square'], want = { f: 1 };
  pics.draw = () => { const k = Math.floor(pics.at), a = pics.got[k] || pics.got.find(Boolean), b = pics.got[k + 1]; if (!a) return; x.globalAlpha = 1; x.drawImage(a, 0, 0, 1600, 900); if (b && a !== b) { x.globalAlpha = pics.at - k; x.drawImage(b, 0, 0, 1600, 900); } };
  pics.show = (v) => { pics.at = clamp(v) * 30; pics.draw(); };
  const wake = follow(pics, want); pics.f = 1;
  r.addEventListener('input', () => { want.f = +r.value; if (!f.held) { f.held = true; c.classList.add('on'); f.v.pause(); } wake(); });
  const set = f.set; f.set = (on) => { if (!on && f.held) { f.held = false; c.classList.remove('on'); r.value = want.f = pics.f = 1; } set(on); };
  pics.load();
}, '300px');

// ---------------------------------------------------------------- the cinema: five films, with sound
const FILMS = [['berkeley', 'UC Berkeley', '2:11'], ['times-square', 'Times Square', '1:38'], ['dumbo', 'DUMBO, Brooklyn', '1:20'], ['high-line', 'The High Line', '1:38'], ['cinema-paradiso', 'Cinema Paradiso', '1:34']];
const PRINTS = [`${HERE}films/`, 'https://yuezhouhu.github.io/images/projects/brickcad/films/'];        // the whole films are kept with the website, not with the code
const cinema = $('#cinema'), feature = $('#feature'), house = $('.house'), fplay = $('#f-play'), fat = $('#f-at');
let showing = null;
// what the screen shows lights the house
const glare = $('.house-light canvas').getContext('2d');
const shine = (from, all) => { glare.globalAlpha = all ? 1 : 0.3; glare.drawImage(from, 0, 0, 6, 4); };
setInterval(() => { if (!feature.paused && feature.readyState > 1) shine(feature); }, 60);
for (const [id, name, long] of FILMS) { const b = el('button', { className: 'ticket', type: 'button' }, name, el('span', { textContent: long })); b.dataset.id = id; b.addEventListener('click', () => watch(id)); $('#bill').append(b); }
function put(id) { if (showing === id) return; showing = id; feature.poster = `${HERE}img/${id}-still.webp`; const pic = new Image(); pic.onload = () => { if (feature.paused) shine(pic, true); }; pic.src = feature.poster; feature.replaceChildren(...PRINTS.flatMap((at) => [el('source', { src: `${at}${id}.av1.mp4`, type: 'video/mp4; codecs="av01.0.09M.10"' }), el('source', { src: `${at}${id}.mp4`, type: 'video/mp4' })])); feature.load(); fat.value = 0; $$('.ticket').forEach((b) => b.setAttribute('aria-pressed', b.dataset.id === id)); }
function enter(id) { put(id); if (!cinema.open) { cinema.showModal(); document.documentElement.style.overflow = 'hidden'; } }
function watch(id) { enter(id); feature.play().catch(() => {}); fplay.focus(); }
for (const b of $$('[data-watch]')) b.addEventListener('click', () => watch(b.dataset.watch));
const flip = () => { if (feature.paused) feature.play().catch(() => {}); else feature.pause(); };
for (const b of [$('#house-play'), fplay, feature]) b.addEventListener('click', flip);
for (const e of ['play', 'pause', 'ended']) feature.addEventListener(e, () => { house.classList.toggle('playing', !feature.paused); fplay.textContent = feature.paused ? 'Play' : 'Pause'; });
feature.addEventListener('timeupdate', () => { if (feature.duration) fat.value = feature.currentTime / feature.duration; });
fat.addEventListener('input', () => { if (feature.duration) feature.currentTime = fat.value * feature.duration; });
$('#f-full').addEventListener('click', () => { const go = feature.requestFullscreen || feature.webkitEnterFullscreen; feature.controls = true; go?.call(feature); feature.play().catch(() => {}); });
document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement) feature.controls = false; });
$('#c-close').addEventListener('click', () => cinema.close());
cinema.addEventListener('close', () => { feature.pause(); document.documentElement.style.overflow = ''; if (location.hash === '#films') history.replaceState(null, '', location.pathname); });
const films = () => { if (location.hash === '#films') enter('berkeley'); }; addEventListener('hashchange', films); films();

// ---------------------------------------------------------------- a handle to turn: calls back with the degrees it was turned by
function crank(box, turned) {
  box.append(el('div', { className: 'arm' }), el('div', { className: 'hub' }));
  Object.assign(box, { tabIndex: 0 }); box.setAttribute('role', 'slider'); box.setAttribute('aria-valuemin', '-9999'); box.setAttribute('aria-valuemax', '9999');
  let a = 0, last = null;
  const show = () => { box.style.setProperty('--a', `${a}deg`); box.setAttribute('aria-valuenow', Math.round(a)); box.setAttribute('aria-valuetext', `${Math.round(a)} degrees`); };
  const by = (d) => { const went = turned(d, true); a += went; show(); };
  const at = (e) => { const r = box.getBoundingClientRect(); return Math.atan2(e.clientY - r.top - r.height / 2, e.clientX - r.left - r.width / 2) * 180 / Math.PI; };
  box.addEventListener('pointerdown', (e) => { last = at(e); box.setPointerCapture(e.pointerId); box.classList.remove('nudge'); api.held = true; });
  box.addEventListener('pointermove', (e) => { if (last === null) return; const n = at(e); let d = n - last; if (d > 180) d -= 360; if (d < -180) d += 360; last = n; by(d); });
  const off = () => { last = null; }; box.addEventListener('pointerup', off); box.addEventListener('pointercancel', off);
  box.addEventListener('keydown', (e) => { const d = { ArrowRight: 12, ArrowUp: 12, ArrowLeft: -12, ArrowDown: -12 }[e.key]; if (d) { e.preventDefault(); api.held = true; by(d); } });
  const api = { held: false, follow(d) { a += d; show(); } };
  show(); return api;
}

// turns a model's motion by so many degrees of the handle; gives back how many it went
function turn(m, d, per, limits) {
  const [lo, hi] = limits || m.range, was = m.q, free = m.head.motions[m.motion].free;
  let q = was + d / 360 * per;
  if (free) { const n = hi - lo; q = lo + ((q - lo) % n + n) % n; m.q = q; m.place(); return d; }
  m.q = clamp(q, lo, hi); if (m.q !== was) m.place();
  return (m.q - was) / per * 360;
}

// ---------------------------------------------------------------- the windmill: goes together when it is first seen, then is turned by hand
near($('#mill'), async () => {
  let m, wait = true;
  const handle = crank($('#build-crank'), (d) => { if (!m || m.built < 1) return d; const went = turn(m, d, 120); s.touch(); return went; });
  const s = new Stage($('#build-canvas'), {
    yaw: 28, pitch: 12, room: 1.06, dy: 0.02,
    onResize(st, w, h) { const r = $('#mill').getBoundingClientRect(), q = $('.ask').getBoundingClientRect(); st.o.wide = r.width / w; st.o.tall = r.height / h; st.o.dx = (r.left + r.width / 2 - q.left) / w - 0.5; st.o.dy = (r.top + r.height / 2 - q.top) / h - 0.5; },
    onFrame(dt) {
      if (wait) return false;
      if (m.built < 1) { m.built = calm ? 1 : Math.min(1, m.built + dt / 7); m.place(); s.yaw += dt * 360 / 7 * !calm; return true; }
      if (handle.held || calm) return false;
      const d = dt * 40; turn(m, d, 120); handle.follow(d); return true;
    },
  });
  m = await model('windmill'); m.built = 0; m.place(); s.setModel(m); $('#build-crank').classList.add('nudge');
  const o = new IntersectionObserver((r) => { if (r.some((x) => x.isIntersecting)) { o.disconnect(); wait = false; s.touch(); } }, { threshold: 0.45 }); o.observe($('#build-canvas'));
}, '900px');

// ---------------------------------------------------------------- the wall
const WALL = [
  { id: 'cars', model: 'supercar', name: 'Supercars', title: 'Ember GT', size: 'w', paper: '#8fc7e8', parts: 192, time: '27 minutes', cost: '$12.26', sub: '192 and 230 parts',
    ask: 'Build a sports car in the style of Speed Champions. Design it yourself, don’t copy a real one. One minifigure at the wheel.', yaw: -34, pitch: 12 },
  { id: 'bookshop', name: 'Corner bookshop', size: 'h', paper: '#f5a58d', parts: 2437, time: '61 minutes', cost: '$12.43',
    ask: 'Build a corner bookshop in the style of the modular buildings: a standard 32 × 32 base, three floors, every floor furnished. The floors lift off, and it lines up with the other buildings in the street.', note: ' It was saved without building steps; these are brickcad’s own.', yaw: 32, pitch: 12 },
  { id: 'rover', name: 'Off-roader', paper: '#f9cf57', parts: 262, time: '59 minutes', cost: '$12.77',
    ask: 'Build a Technic off-roader: front wheels that steer from a knob on the roof or a steering wheel, suspension on all four, and rear wheels that drive an engine whose piston moves.', yaw: -38, pitch: 14 },
  { id: 'fighter', name: 'VX-7 Peregrine', paper: '#22355a', ink: '#f5efe1', parts: 151, time: '34 minutes', cost: '$7.45',
    ask: 'Build a space fighter at minifigure scale. Design it yourself, don’t copy a ship from the films. The cockpit seats one minifigure. Make a display stand for it.', yaw: 38, pitch: 14 },
  { id: 'treehouse', name: 'Tree house', size: 'w h', paper: '#ffcf8a', parts: 1654, time: '116 minutes', cost: '$14.19',
    ask: 'A tree house for the shelf: a thick, bent trunk with its roots over the ground and a crown in several greens. Two or three small huts at different heights with a rope bridge and stairs between them. One roof comes off to show a bed, a bookshelf and a table. A swing, a ladder, flowers, a small pond, and three or four minifigures.', yaw: 28, pitch: 11 },
  { id: 'bouquet', name: 'Bouquet', size: 'h', paper: '#c9b8ea', parts: 352, time: '39 minutes', cost: '$12.28',
    ask: 'Build a bunch of flowers: a few roses, one sunflower and some small ones, in a vase. It has to stand up by itself.', yaw: 10, pitch: 10 },
  { id: 'pagoda', name: 'Qixia Pagoda', size: 'h', paper: '#9ed0c8', parts: 1298, time: '38 minutes', cost: '$8.22',
    ask: 'An old wooden pagoda of five storeys, eight-sided or six-sided, each storey with a ring of upturned eaves, smaller toward the top. A golden spire, a name board over the door, a stone terrace with steps and railings, a pine, a stone lantern and a minifigure or two.', yaw: 30, pitch: 9 },
  { id: 'castle', name: 'Griffin Castle', size: 'w', paper: '#b9d99a', parts: 3567, time: '80 minutes', cost: '$14.63',
    ask: 'A large medieval castle: walls you can walk along, four corner towers, a gatehouse with a drawbridge on a crank and an iron portcullis. Inside, a three-storey keep, a smithy, a stable and a well. A moat all round, flags on the towers, at least twelve minifigures and a horse.', yaw: 30, pitch: 17 },
  { id: 'ramen', name: 'Ramen shop', paper: '#e8705a', parts: 1017, time: '46 minutes', cost: '$10.62',
    ask: 'A two-storey wooden ramen shop: a cloth curtain with the word for ramen on it, a menu board, two red lanterns, a counter with stools and an open kitchen. The owner’s room upstairs has a balcony with washing on it. The roof comes off. A bicycle outside, and four minifigures.', yaw: 30, pitch: 14 },
  { id: 'cabin', name: 'Winter cabin', paper: '#bcd9ee', parts: 1081, time: '43 minutes', cost: '$8.05',
    ask: 'A log cabin on a snowy hillside: a stone chimney, snow on the roof, warm light in the windows. Pines with snow on them, a frozen pond with a skater, a snowman, a sledge and a stack of firewood. The roof comes off.', yaw: 30, pitch: 16 },
];
for (const w of WALL) {
  const b = el('button', { className: `tile ${w.size || ''}`, type: 'button' },
    el('img', { src: `${HERE}img/${w.id}.webp`, loading: 'lazy', alt: '' }),
    el('span', { className: 'tile-text' }, el('strong', { textContent: w.name }), el('span', { textContent: w.sub || `${num(w.parts)} parts` })),
    el('span', { className: 'tile-open', textContent: 'Open it' }));
  b.style.setProperty('--t', w.paper); if (w.ink) b.style.setProperty('--c', w.ink);
  b.setAttribute('aria-label', `${w.name}, ${w.sub || `${num(w.parts)} parts`}. Open the model`);
  b.addEventListener('click', () => open(w)); $('#wall').append(b);
}

// ---------------------------------------------------------------- one model, close up
const box = $('#viewer'), range = $('#v-range'), step = $('#v-step');
let view = null, cur = null, playing = 0;
const told = () => { const k = cur.stepAt(+range.value), n = cur.head.steps.length; step.textContent = +range.value >= 1 ? `${n} steps` : `Step ${Math.min(n, k + 1)} of ${n}`; };
async function open(w) {
  box.style.setProperty('--paper', w.paper); box.style.setProperty('--c', w.ink || 'inherit');
  $('#v-name').textContent = w.title || w.name; $('#v-ask').textContent = w.ask; $('#v-note').textContent = `The request, shortened and translated from Chinese.${w.note || ''}`; $('#v-facts').textContent = `${num(w.parts)} parts, ${w.time}, ${w.cost}`;
  $('#v-file').href = `${REPO}/raw/main/docs/assets/models/${w.model || w.id}.mpd`;
  const wait = $('#v-wait'); wait.hidden = false; wait.textContent = 'Fetching the parts…'; $('#v-canvas').classList.add('loading');
  box.showModal(); document.documentElement.style.overflow = 'hidden'; playing = 0; $('#v-play').textContent = 'Build it'; range.value = 1; step.textContent = '';
  view ||= new Stage($('#v-canvas'), {
    onResize(st, wd) { Object.assign(st.o, wd <= 760 ? { dx: 0, dy: 0.03, wide: 0.96, tall: 0.62 } : { dx: 0.13, dy: 0, wide: 0.64, tall: 0.8 }); },
    onFrame(dt) {
      if (!playing || !cur) return false;
      const v = Math.min(1, +range.value + dt * playing); range.value = v; cur.built = v; cur.place(); told();
      if (v >= 1) { playing = 0; $('#v-play').textContent = 'Build it again'; }
      return true;
    },
  });
  try { cur = await model(w.model || w.id); } catch { wait.textContent = 'The model could not be fetched. Try again in a moment.'; return; }
  if (!box.open) return;
  wait.hidden = true; cur.built = 1; cur.place(); Object.assign(view.o, { yaw: w.yaw, pitch: w.pitch }); view.yaw = w.yaw; view.pitch = w.pitch;
  view.setModel(cur); told(); $('#v-canvas').classList.remove('loading');
}
range.addEventListener('input', () => { playing = 0; $('#v-play').textContent = 'Go on'; cur.built = +range.value; cur.place(); told(); view.touch(); });
$('#v-play').addEventListener('click', () => {
  if (!cur) return;
  if (playing) { playing = 0; $('#v-play').textContent = 'Go on'; return; }
  if (+range.value >= 1) range.value = 0;
  playing = 1 / clamp(6 + cur.head.steps.length * 0.12, 9, 26); $('#v-play').textContent = 'Stop'; view.touch();
});
$('#v-close').addEventListener('click', () => box.close());
box.addEventListener('close', () => { document.documentElement.style.overflow = ''; playing = 0; if (view?.model) { view.scene.remove(view.model.group); view.model = null; } });

// a row of tabs: the arrow keys go along it
function tabs(list, pick) {
  list.forEach((b, i) => b.addEventListener('keydown', (e) => { const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key]; if (d) { e.preventDefault(); const n = list[(i + d + list.length) % list.length]; n.focus(); n.click(); } }));
  list.forEach((b) => { b.setAttribute('role', 'tab'); b.addEventListener('click', () => { list.forEach((x) => { x.setAttribute('aria-selected', x === b); x.tabIndex = x === b ? 0 : -1; }); pick(b); }); });
}

// ---------------------------------------------------------------- what the theme skills learned: rules from skills/lego-*/SKILL.md, colours by share of parts from theme()
const THEMES = [
  { name: 'City', skill: 'city', sets: 825, years: '2005 to 2026', from: '558 sets since 2015', model: 'firestation',
    rules: ['Cars are six studs wide. Eight is Speed Champions.', 'Buildings stay open at the back.', 'Signs and stripes are stickers. Only 1.5% of the parts are printed.'],
    made: 'A fire station whose engine drives out. On its first try it matched the official sets on 9 of 14 measures. It fixed what was off and got to 13.',
    plate: '1b2a34*11 969696*8 f4f4f4*7 646464*7 b40000*4 fac80a*2 1e5aa8*2 d7ba8c*1 d67923*1 5f3109*1 19325a*1 aee9ef*1 00852b*1 a5ca18*1' },
  { name: 'Modular Buildings', skill: 'modular-buildings', sets: 22, years: '2007 to 2026', from: '22 sets', model: 'bookshop',
    rules: ['One 32 × 32 base, and storeys that lift off one by one.', 'A pin hole nine studs from the front and nine from the back locks each building to the next.', 'One white lamp post on the pavement.'],
    made: 'A corner bookshop with every floor furnished.',
    plate: '969696*11 f4f4f4*7 1b2a34*6 646464*6 d7ba8c*5 5f3109*3 897d62*2 fcfcfc*2 720012*1 91501c*1 aa7d55*1 77774e*1 19325a*1 708e7c*1' },
  { name: 'Technic', skill: 'technic', sets: 578, years: '1977 to 2026', from: '224 sets since 2015', model: 'rover',
    rules: ['Friction pins hold the frame, smooth pins go only where something turns. The Bugatti Chiron has 1,380 and 15.', 'A car is six to seven and a half tyres long.', 'The frame is black and grey. Colour goes on the panels.'],
    made: 'An off-roader that steers, springs and turns its engine as it rolls.',
    plate: '1b2a34*19 969696*7 1e5aa8*7 b40000*5 646464*4 fac80a*2 f4f4f4*2 d7ba8c*1 d67923*1' },
  { name: 'Speed Champions', skill: 'speed-champions', sets: 102, years: '2015 to 2026', from: '67 sets since 2020', model: 'supercar',
    rules: ['Eight studs wide since 2020. Six before that.', 'Hardly any bricks, 2% of the parts. The body hangs sideways on brackets.', 'One body colour, over a lot of black.'],
    made: 'Ember GT, a car of the agent’s own design.',
    plate: '1b2a34*22 969696*5 646464*4 b40000*4 f4f4f4*3 1e5aa8*2 fac80a*2 d67923*1 d7ba8c*1 a5ca18*1 19325a*1 68c3e2*1 00852b*1' },
  { name: 'Architecture', skill: 'architecture', sets: 66, years: '2008 to 2026', from: '37 sets since 2016', model: 'tower',
    rules: ['A single landmark is about 1:400 to 1:600. A skyline is 1:2,000, the same for every building in it.', 'The base is black, with the name on a 1 × 8 tile.', 'Tan, white and grey, the colours of stone.'],
    made: 'Sather Tower in Berkeley. The agent tore down its first shaft because the sets don’t build one that way. The second fits on all 14 measures.',
    plate: 'd7ba8c*16 f4f4f4*10 969696*5 1b2a34*4 646464*4 897d62*2 fcfcfc*1 aee9ef*1 708e7c*1 00451a*1 00852b*1 5f3109*1 635f52*1' },
  { name: 'Botanicals', skill: 'botanicals', sets: 52, years: '2021 to 2026', from: '52 sets', model: 'bouquet',
    rules: ['Flowers are life size.', 'Petals are other things: mudguards, steering wheels, shoulder armour.', 'A stem is a row of sleeves on hidden axles, so it can be any length.'],
    made: 'Roses, a sunflower and some small ones, in a vase that stands by itself.',
    plate: '1b2a34*6 5f3109*5 00451a*5 f4f4f4*5 00852b*5 b40000*4 58ab41*3 fac80a*3 d7ba8c*2 708e7c*2 aa7d55*2 ff9ecd*2 a5ca18*2 897d62*2' },
  { name: 'Star Wars', skill: 'star-wars', sets: 903, years: '1999 to 2026', from: '555 sets since 2015', model: 'fighter',
    rules: ['Grey, black and white make up 71% of the parts. Colour comes in stripes.', 'Plates and wedges over a hidden Technic core. Bricks are only 5%.', 'A canopy is four studs wide.'],
    made: 'VX-7 Peregrine, not from any film. It fits on all 14 measures.',
    plate: '969696*14 1b2a34*9 646464*9 f4f4f4*5 d7ba8c*2 5f3109*2 1e5aa8*1 897d62*1 b40000*1 720012*1 fac80a*1 c91a09*1 898788*1' },
  { name: 'Trains', skill: 'trains', sets: 186, years: '1966 to 2026', from: '26 sets since 2006', model: 'train',
    rules: ['Six studs wide, most often on a base 28 studs long.', 'Each carriage rides on two short bogies, with axles three studs apart.', 'Bases stand three studs apart, so there is room on the curves.'],
    made: 'A diesel with a container wagon and a coal wagon. It gets round its own oval.',
    plate: '1b2a34*11 646464*9 969696*8 b40000*5 f4f4f4*4 fac80a*3 00852b*1 d7ba8c*1 1e5aa8*1 5f3109*1 635f52*1 fcfcfc*1 19325a*1 a5ca18*1' },
];
const MORE = [
  { id: 'firestation', title: 'Fire station', paper: '#22346b', ink: '#f5efe1', parts: 779, time: '29 minutes', cost: '$7.39',
    ask: 'Build a fire station in the style of LEGO City: two storeys, a fire engine in the garage that can drive out, a stretch of street and pavement in front, and a few firefighters.', yaw: 32, pitch: 16 },
  { id: 'tower', title: 'Sather Tower', paper: '#22346b', ink: '#f5efe1', parts: 332, time: '31 minutes', cost: '$7.96',
    ask: 'Build a miniature of Sather Tower, the Berkeley campanile, in the style of LEGO Architecture, with a base and a name plate.', yaw: 30, pitch: 10 },
  { id: 'train', title: 'Freight train', paper: '#22346b', ink: '#f5efe1', parts: 387, time: '25 minutes', cost: '$11.36',
    ask: 'Build a freight train in the style of LEGO City: an engine and two wagons, on a piece of track with straights and curves. It has to run on the track.', yaw: 30, pitch: 24 },
];
const themes = $('#theme-picks'), shot = $('#theme-shot');
THEMES.forEach((t) => themes.append(el('button', { textContent: t.name, type: 'button' })));
tabs([...themes.children], (b) => {
  const t = THEMES[[...themes.children].indexOf(b)], it = [...WALL, ...MORE].find((w) => (w.model || w.id) === t.model);
  $('#theme-sets').textContent = num(t.sets); $('#theme-years').textContent = `official sets, ${t.years}`;
  $('#theme-rules').replaceChildren(...t.rules.map((r) => el('li', { textContent: r })));
  $('#theme-plate').replaceChildren(...t.plate.split(' ').flatMap((c) => { const [hex, n] = c.split('*'); return Array.from({ length: +n }, () => { const s = el('i'); s.style.setProperty('--s', `#${hex}`); return s; }); }));
  $('#theme-plate').setAttribute('aria-label', `The commonest colours of ${t.name}`); $('#theme-from').textContent = `The colours of ${t.from}, by share of parts`;
  $('#theme-made').textContent = t.made; $('#theme-skill').href = `${REPO}/blob/main/skills/lego-${t.skill}/SKILL.md`;
  shot.alt = `${it.title}, built by an agent with the ${t.name} skill`; shot.src = `${HERE}img/theme-${t.skill}.webp`; $('#theme-open').onclick = () => open(it);
});
shot.loading = 'lazy'; themes.children[0].click();

// ---------------------------------------------------------------- the crank bench. per: how far the motion goes for one turn of the handle on the page
const BENCH = [
  { id: 'ferris', name: 'Ferris wheel', what: 'Five turns of the handle take the wheel round once, and the cabins hang level all the way.', parts: 104, yaw: 28, pitch: 11, m: [{ per: 72, speed: 70, says: 'no stop in 1 turn: it goes on round' }] },
  { id: 'bird', name: 'Bird', what: 'A crank, a push rod and a yoke: one turn of the handle, one beat of both wings.', parts: 74, yaw: 24, pitch: 12, m: [{ per: 360, speed: 110, says: 'no stop in 4 turns: it goes on round' }] },
  { id: 'scissorlift', name: 'Scissor lift', what: 'The handle drives a linear actuator, and the platform rises 7.5 cm and stays level.', parts: 91, yaw: 34, pitch: 12, m: [{ per: 1440, speed: 70, says: 'it stays: the screw of the actuator p12 holds it wherever it is left (a lead screw cannot be pushed back by its load)' }] },
  { id: 'clock', name: 'Clock', what: 'Both hands turn on one shaft. Twelve turns of the long one, one of the short one.', parts: 142, yaw: 24, pitch: 10, m: [{ per: 360, speed: 60, limits: [0, 4320], says: 'no stop in 13 turns: it goes on round' }] },
  { id: 'carousel', name: 'Carousel', what: 'A worm and a turntable: 24 turns of the real handle to one round, and the horses rise and fall on the way.', parts: 207, yaw: 30, pitch: 14, m: [{ per: 1080, speed: 70, says: 'it stays: the worm p34 holds it wherever it is left (a worm cannot be turned from its gear, whatever the weight on it)' }] },
  { id: 'excavator', name: 'Excavator', what: 'Two handles, two linear actuators: one for the boom, one for the arm.', parts: 85, yaw: -40, pitch: 12, m: [{ name: 'Boom', per: 1440, speed: 60, says: 'p59 is at the end of its travel (60 LDU from end to end)' }, { name: 'Arm', per: 1440, speed: 60, says: 'it stays: the screw of the actuator p75 holds it wherever it is left (a lead screw cannot be pushed back by its load)' }] },
  { id: 'ropebridge', name: 'Castle drawbridge', what: 'Two ropes on a winch pull the deck up. brickcad knows how long they are, what they run over and when they are tight.', parts: 152, yaw: 36, pitch: 16, m: [{ per: -1440, speed: 60, limits: [-7740.5, 0], says: 'the string chain_R has pulled p140 up against p10: it cannot be wound in further' }] },
  { id: 'rover', name: 'Off-roader', what: 'The rear wheels drive a one-cylinder engine through a differential. A knob on the roof steers the front ones.', parts: 262, yaw: -38, pitch: 15, m: [{ name: 'Engine', per: 360, speed: 90, says: 'no stop in 2 turns: it goes on round' }, { name: 'Steering', per: 180, speed: 22, says: null }] },
];
const picks = $('#picks'), xray = $('#xray');
let bench = null, mo = null, lab = null, way = 1;
const grip = crank($('#lab-crank'), (d) => { if (!lab) return 0; const went = turn(lab, d, mo.per, mo.limits); stage.touch(); return went; });
let stage = null;
function motion(k) {
  mo = bench.m[k]; way = 1; lab.setMotion(k); if (mo.limits) lab.q = mo.limits[1] > 0 ? 0 : clamp(0, ...mo.limits);
  lab.q = clamp(lab.q, ...(mo.limits || lab.range)); lab.place();
  $('#lab-gear').textContent = Math.abs(mo.per) > 360 ? `One turn here is ${Math.abs(mo.per) / 360} of the real handle.` : ''; $('#lab-kernel').textContent = ''; if (mo.says) $('#lab-kernel').append('The kernel: ', el('q', { textContent: mo.says }));
  $$('#lab-motions button').forEach((b, i) => b.setAttribute('aria-pressed', i === k)); grip.held = false; stage.touch();
}
async function pick(b) {
  bench = b; $('#lab-what').textContent = b.what; $('#lab-canvas').classList.add('loading');
  let m; try { m = await model(b.id); } catch { $('#lab-kernel').textContent = 'This model could not be fetched. Try another one.'; return; }
  if (bench !== b) return;
  lab = m; lab.built = 1; lab.setXray(xray.getAttribute('aria-pressed') === 'true');
  $('#lab-motions').replaceChildren(...(b.m.length > 1 ? b.m.map((x, i) => { const c = el('button', { className: 'chip', textContent: x.name, type: 'button' }); c.addEventListener('click', () => motion(i)); return c; }) : []));
  Object.assign(stage.o, { yaw: b.yaw, pitch: b.pitch }); stage.yaw = b.yaw; stage.pitch = b.pitch;
  motion(0); stage.setModel(lab); $('#lab-canvas').classList.remove('loading');
}
BENCH.forEach((b) => picks.append(el('button', { textContent: b.name, type: 'button' })));
tabs([...picks.children], (b) => pick(BENCH[[...picks.children].indexOf(b)]));
xray.addEventListener('click', () => { const on = xray.getAttribute('aria-pressed') !== 'true'; xray.setAttribute('aria-pressed', on); lab?.setXray(on); stage?.touch(); });
near($('#mechanisms'), () => {
  stage = new Stage($('#lab-canvas'), {
    room: 0.97,
    onFrame(dt) {
      if (!lab || grip.held || calm) return false;
      const d = way * dt * mo.speed, went = turn(lab, d, mo.per, mo.limits); grip.follow(went);
      if (Math.abs(went) < Math.abs(d) * 0.5) way = -way;             // at a stop: back again
      return true;
    },
  });
  picks.children[0].click(); $('#lab-crank').classList.add('nudge');
});

// ---------------------------------------------------------------- what an agent asks, and what it is told (each call made on the model named)
const QA = [
  ['Where can this part go?', 'seats(part="3647", onto=["p100"])', `{"n": 1, "seats": [{
   "joints": 1, "kinds": {"axle": 1},
   "at": [200.0, -334.0, 192.0],
   "axis": [0.0, 0.0, 1.0], "offset": -8.0,
   "slide": [[-72.0, -8.0]], …}]}`, 'The windmill with its small gear taken out. One answer: onto the shaft, with 64 LDU to slide along it. An LDU is 0.4 mm.'],
  ['What happens if I turn this?', 'travel(part="p27")', `{"range": [-2148.5, 0.0], "unit": "degrees",
 "bodies": [
   {"what": "3706 Technic Axle 6, 4716 Technic Worm Gear 2L, …",
    "does": "turns", "ratio": "1"},
   {"what": "3028 Plate 6 x 12, 3708 Technic Axle 12, …",
    "does": "turns", "at_the_ends": [89.5, 0.0], "ratio": "-1/24"}, …],
 "gravity": {"let_go": "==it stays: the worm p28 holds it wherever it is left=="}}`, 'A drawbridge on a worm gear. Six turns of the handle open it to 89.5 degrees, and it will not fall shut.'],
  ['Does the train get all the way round?', 'ride(train=["p404", "p405", "p406"], studs=400)', `{"says": "==it runs 400 studs -x clear of everything==;
  p404.p5 in p404 (Electric Power Functions Train Motor)
  has no wheels on an axle tube: it rides on nothing there
  - an axle 6 (3706) goes through each of its two tubes
  and a train wheel 55423 on each end, as the motor comes.",
 "clear_for_studs": 400.0, "runs_into": [], …}`, 'The freight train from the Trains theme. It does get round. It also gets told that its motor is missing a set of wheels.'],
  ['Will it hold together?', 'sturdiness()', `{"grade": "holds",
 "summary": "it stands and takes a light touch; …
   a poke tips it over: 0.94 N at its top;
   nothing slides out or off",
 "parts": 176, "mass_kg": 0.328,
 "seams_weighed": 21, "studs": 626,
 "least_push_n": 0.94, "least_tilt_deg": 37.18}`, 'The windmill. 328 grams, and a push of about the weight of an apple at the top tips it over.'],
  ['Was it ever made in orange?', 'colours(part="50950", query="orange")', `{"n": 2, "colours": [
  {"code": 25, "name": "Orange",
   "used": 3781, "sets": 85},
  {"code": 191, "name": "Bright_Light_Orange",
   "used": 2135, "sets": 52}]}`, 'The curved slope on the sports car’s nose. Yes: in 85 sets. A part nobody can buy is no use in a model somebody wants to build.'],
  ['Is it finished?', 'review()', `{"ok": true, "must_fix": [],
 "look_at": [
  {"n": 8, "what": "8 parts reach past the base (16 x 16 studs)", …},
  {"what": "geared shafts that can shift along their holes
    before something stops them …",
   "how": "move a bush, the knob or a gear up against the frame"}, …]}`, 'The windmill again. Nothing has to be fixed. The sails reach past the base, as sails do, and one shaft has a little play.'],
];
const ask = $('#questions'), answer = $('#answer');
QA.forEach(([q]) => ask.append(el('button', { textContent: q, type: 'button' })));
tabs([...ask.children], (b) => {
  const [, call, reply, say] = QA[[...ask.children].indexOf(b)], pre = el('pre'), name = call.slice(0, call.indexOf('('));
  pre.append(el('b', { textContent: name }), el('span', { textContent: call.slice(name.length), style: 'color:#f5efe1' }), '\n\n');
  reply.split('==').forEach((t, i) => pre.append(i % 2 ? el('mark', { textContent: t }) : t));
  answer.replaceChildren(pre, el('p', { textContent: say }));
});
ask.children[0].click();
let told120 = false; $('#tools-box').addEventListener('toggle', async () => { if (told120) return; told120 = true;
  const says = $('#tool-says'), list = await (await fetch(`${HERE}tools.json`)).json();
  const tell = ([n, d]) => says.replaceChildren(el('b', { textContent: n }), ` ${d}`);
  $('#tools').append(...list.map((t) => { const b = el('button', { type: 'button', textContent: t[0] }); for (const e of ['pointerenter', 'focus', 'click']) b.addEventListener(e, () => tell(t)); return el('li', {}, b); }));
});

// ---------------------------------------------------------------- the commands for each client
tabs($$('.tabs button'), (b) => {
  $('[data-client-name]').textContent = b.textContent; $('[data-client-flag]').textContent = b.dataset.client === 'codex' ? ' --client codex' : '';
});
