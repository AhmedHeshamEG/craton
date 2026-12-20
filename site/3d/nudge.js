// What the Field does to ETAS, in 3D: 1,050 columns, one per square of central Italy. Height is how many
// M3+ quakes tomorrow's forecast expects there (log scale); colour is the Field's multiplier on ETAS (blue: it
// lowered ETAS, orange: it raised it). The columns grow from ETAS's heights into the Field's and back. The day's
// real quakes are white dots above their squares. Data: explain.json (the trained Field, CB-02, seed 0).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const box = document.getElementById('nudge3d');
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const E = await window.EXPLAIN;
const G = E.grid, NX = G.n_lon, NZ = G.n_lat, CLO = (G.lon_min + G.lon_max) / 2, CLA = (G.lat_min + G.lat_max) / 2;
const K = 10, CO = Math.cos(CLA * Math.PI / 180), X = (lon) => (lon - CLO) * K * CO, Z = (lat) => -(lat - CLA) * K;
const FLOOR = -4.4, SPAN = 5.6, HMAX = 3.6, height = (l10) => 0.03 + HMAX * Math.max(0, l10 - FLOOR) / SPAN;

const R = new THREE.WebGLRenderer({ antialias: true, alpha: true });
R.setPixelRatio(Math.min(2, devicePixelRatio));
box.prepend(R.domElement);
const S = new THREE.Scene(), cam = new THREE.PerspectiveCamera(32, 16 / 9, 0.1, 400);
cam.position.set(4, 30, 33);
const ctl = new OrbitControls(cam, R.domElement);
ctl.target.set(0, 0, 1.2); ctl.enableDamping = true; ctl.minDistance = 10; ctl.maxDistance = 70; ctl.maxPolarAngle = Math.PI * 0.6;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
ctl.autoRotate = !still; ctl.autoRotateSpeed = 0.35;
S.add(new THREE.HemisphereLight(0xffffff, 0x404048, 1.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.7); sun.position.set(-10, 30, 14); S.add(sun);

const cw = G.cell_deg * K, n = NX * NZ;
const cols = new THREE.InstancedMesh(new THREE.BoxGeometry(cw * CO * 0.86, 1, cw * 0.86), new THREE.MeshStandardMaterial({ roughness: 0.55 }), n);
S.add(cols);
const coastM = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.55 });
for (const ring of E.coast) S.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(ring.map(([lo, la]) => new THREE.Vector3(X(lo), 0, Z(la)))), coastM));
{ const p = [[G.lon_min, G.lat_min], [G.lon_max, G.lat_min], [G.lon_max, G.lat_max], [G.lon_min, G.lat_max], [G.lon_min, G.lat_min]].map(([a, b]) => new THREE.Vector3(X(a), 0.01, Z(b)));
  S.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(p), new THREE.LineDashedMaterial({ color: 0x888888, dashSize: 0.4, gapSize: 0.3 })).computeLineDistances()); }

const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.11, 14, 10), new THREE.MeshBasicMaterial(), 400);
S.add(dots);

const o = new THREE.Object3D(), c = new THREE.Color();
let day = null, from = null, to = null, t0 = 0, showField = false;
const lo = new THREE.Color(), mid = new THREE.Color(), hi = new THREE.Color(), base = new THREE.Color();
function palette() { lo.set(css('--down')); mid.set(css('--faint')); hi.set(css('--accent')); base.set(css('--faint')); coastM.color.set(css('--muted')); dots.material.color.set(css('--ink')); }

function setColours(m) {
  for (let k = 0; k < n; k++) {
    const u = Math.max(-1, Math.min(1, (m.field[k] - m.etas[k]) / Math.log10(4)));
    if (u < 0) c.copy(mid).lerp(lo, Math.pow(-u, 0.7)); else c.copy(mid).lerp(hi, Math.pow(u, 0.7));
    // where ETAS expects almost nothing, the multiplier does not matter: fade it to the ground colour
    cols.setColorAt(k, c.lerp(base, 1 - Math.max(0.1, Math.min(1, (m.etas[k] + 4.6) / 2.6))));
  }
  cols.instanceColor.needsUpdate = true;
}
function place(h) {
  for (let j = 0, k = 0; j < NZ; j++) for (let i = 0; i < NX; i++, k++) {
    o.position.set(X(G.lon_min + (i + 0.5) * G.cell_deg), h[k] / 2, Z(G.lat_min + (j + 0.5) * G.cell_deg));
    o.scale.set(1, h[k], 1); o.updateMatrix(); cols.setMatrixAt(k, o.matrix);
  }
  cols.instanceMatrix.needsUpdate = true;
}
const heights = (m, field) => Float32Array.from(field ? m.field : m.etas, height);
let cur = new Float32Array(n);

function setDay(d) {
  day = d; const m = E.maps[d]; setColours(m);
  const q = m.quakes.slice(0, dots.count);
  q.forEach(([la, lo2, mg], i) => {
    const ii = Math.floor((lo2 - G.lon_min) / G.cell_deg), jj = Math.floor((la - G.lat_min) / G.cell_deg), k = jj * NX + ii;
    const top = Math.max(height(m.etas[k]), height(m.field[k]));
    o.position.set(X(lo2), top + 0.35 + 0.05 * (i % 5), Z(la)); o.scale.setScalar(0.7 + 0.35 * (mg - 3)); o.updateMatrix(); dots.setMatrixAt(i, o.matrix);
  });
  dots.count = q.length; dots.instanceMatrix.needsUpdate = true;
  go(showField);
}
function go(field) { showField = field; from = cur.slice(); to = heights(E.maps[day], field); t0 = performance.now(); window.dispatchEvent(new CustomEvent('nudge-state', { detail: { field, day } })); }

palette(); dots.count = 400;
window.addEventListener('nudge-day', (e) => setDay(e.detail));
window.addEventListener('nudge-show', (e) => { auto = false; go(e.detail); });
let auto = !still, last = performance.now();
cur = heights(E.maps['2016-10-31'], false); place(cur); setDay('2016-10-31');
matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => { palette(); setColours(E.maps[day]); });
R.domElement.addEventListener('pointerdown', () => { ctl.autoRotate = false; });

function size() { const w = box.clientWidth, h = box.clientHeight; R.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
new ResizeObserver(size).observe(box); size();
let on = true; new IntersectionObserver(([e]) => { on = e.isIntersecting; }).observe(box);
R.setAnimationLoop((now) => {
  if (!on) return;
  if (auto && now - last > 3600) { last = now; go(!showField); }
  if (from) {
    const u = Math.min(1, (now - t0) / 1100), e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    for (let k = 0; k < n; k++) cur[k] = from[k] + (to[k] - from[k]) * e;
    place(cur); if (u >= 1) from = null;
  }
  ctl.update(); R.render(S, cam);
});
