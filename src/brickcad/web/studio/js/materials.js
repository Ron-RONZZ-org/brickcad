// LDraw colours as materials. Photo: physically based ABS plastic (and the transparent, chrome, metallic,
// pearl and rubber colours LDConfig marks); instructions: flat colours under black edges.
import * as THREE from 'three';

const ABS = { roughness: 0.22, ior: 1.54, specularIntensity: 1.0 };

export class Materials {
  constructor(colours) {
    this.colours = colours;          // code -> {name, rgb, edge, alpha, material}
    this.look = 'photo';
    this.cache = new Map();
    this.clipping = [];              // shared clipping planes (section view)
    this.lineCache = new Map();
    this.onTexture = null;           // (a picture came in: the path tracer's scene is built again)
  }

  colour(code) {
    return this.colours[String(code)] || { name: `#${code}`, rgb: [0.8, 0.2, 0.8], edge: [0.2, 0.2, 0.2], alpha: 1, material: '' };
  }

  css(code) {
    const c = this.colour(code).rgb;
    return `rgb(${Math.round(c[0] * 255)}, ${Math.round(c[1] * 255)}, ${Math.round(c[2] * 255)})`;
  }

  get(code, double = false) {
    const k = `${this.look}|${code}|${double ? 2 : 1}`;
    let m = this.cache.get(k);
    if (!m) {
      m = this.make(code, double);
      this.cache.set(k, m);
    }
    return m;
  }

  make(code, double) {
    const c = this.colour(code);
    const color = new THREE.Color().setRGB(c.rgb[0], c.rgb[1], c.rgb[2], THREE.SRGBColorSpace);
    const side = double ? THREE.DoubleSide : THREE.FrontSide;
    let m;
    if (this.look === 'instructions') {
      m = new THREE.MeshStandardMaterial({
        color, roughness: 0.75, metalness: 0, side, clippingPlanes: this.clipping,
        transparent: c.alpha < 1, opacity: c.alpha < 1 ? 0.5 : 1, depthWrite: c.alpha >= 1,
        polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      });
    } else {
      const p = { ...ABS, color, metalness: 0, side, clippingPlanes: this.clipping };
      const kind = c.material || '';
      if (c.alpha < 1) {
        // see-through plastic: light goes through it and is tinted by the colour on its way
        const tint = color.clone().lerp(new THREE.Color(1, 1, 1), 0.35);
        Object.assign(p, { color: tint, transmission: 1, thickness: 1.6, roughness: 0.03, ior: 1.58,
          attenuationColor: color, attenuationDistance: 6.0, side: THREE.DoubleSide });
      } else if (kind === 'chrome') {
        Object.assign(p, { metalness: 1, roughness: 0.08 });
      } else if (kind === 'metal' || kind === 'matte_metallic') {
        Object.assign(p, { metalness: 0.95, roughness: kind === 'metal' ? 0.3 : 0.45 });
      } else if (kind === 'pearlescent') {
        Object.assign(p, { metalness: 0.55, roughness: 0.3 });
      } else if (kind === 'rubber') {
        Object.assign(p, { roughness: 0.78, specularIntensity: 0.45 });
      }
      m = new THREE.MeshPhysicalMaterial(p);
    }
    m.userData.code = code;
    m.name = c.name;
    return m;
  }

  // a picture laid on a part (a sticker's print, TEXMAP): the server lays it over the part's colour
  // (/api/texture); printed ink on film is a little less glossy than the plastic
  textured(tex, code) {
    const k = `${this.look}|tex|${tex.name}|${tex.digest || ''}|${code}`;
    let m = this.cache.get(k);
    if (!m) {
      const c = this.colour(code);
      const url = `/api/texture?name=${encodeURIComponent(tex.name)}&color=${code}&d=${tex.digest || ''}`;
      let done;
      const ready = new Promise((res) => { done = res; });       // (a thumbnail waits for the picture)
      const map = new THREE.TextureLoader().load(url, () => { m.needsUpdate = true; done(); this.onTexture && this.onTexture(); },
        undefined, () => done());
      map.colorSpace = THREE.SRGBColorSpace;
      map.anisotropy = 8;
      const clear = c.alpha < 1;
      const p = { map, color: 0xffffff, side: THREE.FrontSide, clippingPlanes: this.clipping,
        transparent: clear, alphaTest: clear ? 0.04 : 0, depthWrite: !clear,
        polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 };
      m = this.look === 'instructions'
        ? new THREE.MeshStandardMaterial({ ...p, roughness: 0.75, metalness: 0 })
        : new THREE.MeshPhysicalMaterial({ ...p, roughness: 0.35, ior: 1.5, specularIntensity: 0.8, metalness: 0 });
      m.userData.code = code;
      m.userData.texture = tex.name;
      m.userData.ready = ready;
      m.name = `${c.name} + ${tex.name}`;
      this.cache.set(k, m);
    }
    return m;
  }

  line(code, inherit) {
    // LDraw edge colour 24: the edge colour of the colour the part is in; other codes are colours of their own
    const k = `${code}|${inherit}`;
    let m = this.lineCache.get(k);
    if (!m) {
      const rgb = code === 24 ? this.colour(inherit).edge : this.colour(code).rgb;
      const col = this.look === 'instructions' ? new THREE.Color(0x141414) : new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
      m = new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.75, clippingPlanes: this.clipping });
      this.lineCache.set(k, m);
    }
    return m;
  }

  setLook(look) {
    this.look = look;
    for (const m of this.lineCache.values()) m.dispose();
    this.lineCache.clear();
  }

  setClipping(planes) {
    this.clipping.length = 0;
    for (const p of planes) this.clipping.push(p);
    for (const m of this.cache.values()) m.needsUpdate = true;
    for (const m of this.lineCache.values()) m.needsUpdate = true;
  }
}
