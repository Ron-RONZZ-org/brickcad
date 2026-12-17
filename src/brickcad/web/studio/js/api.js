// Talking to the studio server (brickcad/studio/server.py).
const POST_HEADERS = { 'X-Brickcad': '1', 'Content-Type': 'application/json' };

export async function getJSON(url) {
  const r = await fetch(url);
  let j;
  try { j = await r.json(); } catch (e) { throw new Error(`${url}: ${r.status} ${r.statusText}`); }
  if (!r.ok) throw new Error(j && j.error ? j.error : `${url}: ${r.status}`);
  return j;
}

export async function postJSON(url, body) {
  const r = await fetch(url, { method: 'POST', headers: POST_HEADERS, body: JSON.stringify(body || {}) });
  let j;
  try { j = await r.json(); } catch (e) { throw new Error(`${url}: ${r.status} ${r.statusText}`); }
  if (!r.ok) throw new Error(j && j.error ? j.error : `${url}: ${r.status}`);
  return j;
}

const TYPES = { float32: Float32Array, int8: Int8Array, uint8: Uint8Array, int16: Int16Array, uint16: Uint16Array,
  int32: Int32Array, uint32: Uint32Array };

// a packed mesh: b"BCM1", u32 header length, JSON header, then the arrays (meshes.pack)
export function unpack(buf) {
  const magic = new TextDecoder().decode(new Uint8Array(buf, 0, 4));
  if (magic !== 'BCM1') throw new Error('not a brickcad mesh');
  const hl = new DataView(buf).getUint32(4, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hl)));
  const base = 8 + hl;
  const arrays = {};
  for (const a of head.arrays || []) {
    const T = TYPES[a.dtype];
    if (!T) continue;
    const n = a.shape.reduce((x, y) => x * y, 1);
    arrays[a.name] = new T(buf, base + a.offset, n);
  }
  return { head, arrays };
}

export async function getMesh(key, quality, lines = false) {
  const url = `/api/mesh?key=${encodeURIComponent(key)}&q=${quality}${lines ? '&lines=1' : ''}`;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`mesh ${key}: ${r.status}`);
  return unpack(await r.arrayBuffer());
}

export function b64floats(s) {
  const bin = atob(s);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

// the session's revision, pushed by the server whenever the model changes (an agent building it)
export function followEvents(onChange, onState) {
  let es = null;
  const open = () => {
    es = new EventSource('/api/events');
    es.onopen = () => onState && onState(true);
    es.onmessage = (ev) => { try { onChange(JSON.parse(ev.data)); } catch (e) { /* keep-alive */ } };
    es.onerror = () => { onState && onState(false); };
  };
  open();
  return () => es && es.close();
}
