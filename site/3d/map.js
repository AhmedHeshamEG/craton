// Central Italy in 3D, as the Field reads it: 1,050 squares (columns = M2.5+ quakes per square, 1985-2008),
// real quakes at their depth under the map, the coast as a line. Drag to turn; "Replay L'Aquila 2009" plays
// the sequence day by day. Data: 3d/italy.json (INGV catalogue, Natural Earth coast).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const box = document.getElementById('map3d');
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const D = await (await fetch('3d/italy.json')).json();
const [LO0, LA0, LO1, LA1] = D.box, CLO = (LO0 + LO1) / 2, CLA = (LA0 + LA1) / 2, K = 10, CO = Math.cos(CLA * Math.PI / 180);
const X = (lon) => (lon - CLO) * K * CO, Z = (lat) => -(lat - CLA) * K, DEPTH = 0.07;
const DAY = (iso) => (Date.parse(iso + 'T00:00:00Z') - Date.parse(D.day0 + 'T00:00:00Z')) / 864e5;
const CUT = DAY('2009-01-01'), LAST = Math.max(...D.quakes.map((q) => q[4]));

const R = new THREE.WebGLRenderer({ antialias: true, alpha: true });
R.setPixelRatio(Math.min(2, devicePixelRatio));
box.prepend(R.domElement);
const S = new THREE.Scene(), cam = new THREE.PerspectiveCamera(34, 16 / 9, 0.1, 400);
cam.position.set(14, 22, 30);
const ctl = new OrbitControls(cam, R.domElement);
ctl.target.set(0, -0.6, 0); ctl.enableDamping = true; ctl.minDistance = 12; ctl.maxDistance = 80; ctl.maxPolarAngle = Math.PI * 0.62;
ctl.autoRotate = !matchMedia('(prefers-reduced-motion: reduce)').matches; ctl.autoRotateSpeed = 0.5;
S.add(new THREE.HemisphereLight(0xffffff, 0x404048, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(-10, 30, 14); S.add(sun);

// the squares
const NX = Math.round((LO1 - LO0) / D.cell), NZ = Math.round((LA1 - LA0) / D.cell), count = new Float32Array(NX * NZ);
for (const [lon, lat, , , d] of D.quakes) { if (d >= CUT) continue; const i = Math.floor((lon - LO0) / D.cell), j = Math.floor((lat - LA0) / D.cell); if (i >= 0 && i < NX && j >= 0 && j < NZ) count[j * NX + i]++; }
const cw = D.cell * K, cols = new THREE.InstancedMesh(new THREE.BoxGeometry(cw * CO * 0.86, 1, cw * 0.86), new THREE.MeshStandardMaterial({ roughness: 0.6 }), NX * NZ);
const o = new THREE.Object3D(), c = new THREE.Color(), maxL = Math.log1p(Math.max(...count));
let k = 0;
function colour() {
  const lo = new THREE.Color(css('--faint')), hi = new THREE.Color(css('--accent'));
  for (let j = 0, n = 0; j < NZ; j++) for (let i = 0; i < NX; i++, n++) cols.setColorAt(n, c.copy(lo).lerp(hi, Math.pow(Math.log1p(count[n]) / maxL, 1.4)));
  cols.instanceColor.needsUpdate = true;
}
for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++, k++) {
  const h = 0.05 + 2.2 * Math.log1p(count[k]) / maxL;
  o.position.set(X(LO0 + (i + 0.5) * D.cell), h / 2, Z(LA0 + (j + 0.5) * D.cell)); o.scale.set(1, h, 1); o.updateMatrix(); cols.setMatrixAt(k, o.matrix);
}
colour(); S.add(cols);

// the coast, clipped to a frame around the box
const coastM = new THREE.LineBasicMaterial({ transparent: true, opacity: 0.6 });
const inF = ([x, y]) => x > LO0 - 1.6 && x < LO1 + 1.6 && y > LA0 - 1.3 && y < LA1 + 1.3;
for (const ring of D.coast) {
  let seg = [];
  const flush = () => { if (seg.length > 1) S.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(seg), coastM)); seg = []; };
  for (const p of ring) { if (inF(p)) seg.push(new THREE.Vector3(X(p[0]), 0, Z(p[1]))); else flush(); }
  flush();
}
// the box outline
{ const p = [[LO0, LA0], [LO1, LA0], [LO1, LA1], [LO0, LA1], [LO0, LA0]].map(([a, b]) => new THREE.Vector3(X(a), 0.01, Z(b)));
  S.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(p), new THREE.LineDashedMaterial({ color: 0x888888, dashSize: 0.4, gapSize: 0.3 })).computeLineDistances()); }

// the quakes, at their depth under the map
const n = D.quakes.length, pos = new Float32Array(n * 3), mag = new Float32Array(n), day = new Float32Array(n);
D.quakes.forEach(([lon, lat, dep, m, d], i) => { pos.set([X(lon), -Math.min(dep, 40) * DEPTH, Z(lat)], i * 3); mag[i] = m; day[i] = d; });
const qg = new THREE.BufferGeometry(); qg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); qg.setAttribute('mag', new THREE.BufferAttribute(mag, 1)); qg.setAttribute('day', new THREE.BufferAttribute(day, 1));
const U = { uDay: { value: LAST + 1 }, uFade: { value: 1e9 }, uCol: { value: new THREE.Color() }, uPx: { value: 1 } };
const qm = new THREE.ShaderMaterial({ uniforms: U, transparent: true, depthWrite: false, depthTest: false, blending: THREE.NormalBlending,
  vertexShader: `attribute float mag; attribute float day; uniform float uDay, uFade, uPx; varying float vA;
    void main(){ float age = uDay - day; vA = age < 0. ? 0. : max(0.22, exp(-age / uFade)); vec4 mv = modelViewMatrix * vec4(position, 1.);
      gl_PointSize = uPx * (1.2 + 0.9 * pow(1.75, mag - 2.5)) * (1. + 2. * exp(-max(age, 0.) * 3. / uFade)) * (age < 0. ? 0. : 1.) * 30. / -mv.z; gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `uniform vec3 uCol; varying float vA; void main(){ vec2 d = gl_PointCoord - .5; float r = length(d); if (r > .5) discard; gl_FragColor = vec4(uCol, vA * smoothstep(.5, .3, r)); }` });
S.add(new THREE.Points(qg, qm));

function theme() { U.uCol.value.set(css('--ink')).lerp(new THREE.Color(css('--accent')), 0.25); coastM.color.set(css('--muted')); colour(); }
theme(); matchMedia('(prefers-color-scheme: light)').addEventListener('change', theme);

// replay L'Aquila 2009: 1 January to 30 June, about twelve seconds
const dayEl = document.getElementById('day'), btn = document.getElementById('replay'), R0 = DAY('2009-01-01'), R1 = DAY('2009-06-30');
let play = null;
btn.addEventListener('click', () => { play = performance.now(); ctl.autoRotate = false; ctl.target.set(X(13.38), -0.6, Z(42.34)); });
const fmt = (d) => new Date(Date.parse(D.day0 + 'T00:00:00Z') + d * 864e5).toISOString().slice(0, 10);

function size() { const w = box.clientWidth, h = box.clientHeight; R.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); U.uPx.value = R.getPixelRatio() * h / 600; }
new ResizeObserver(size).observe(box); size();
let on = true; new IntersectionObserver(([e]) => { on = e.isIntersecting; }).observe(box);
R.setAnimationLoop((now) => {
  if (!on) return;
  if (play !== null) {
    const u = (now - play) / 12000;
    if (u >= 1.25) { play = null; U.uDay.value = LAST + 1; U.uFade.value = 1e9; dayEl.textContent = '1985 to 2026'; ctl.target.set(0, -0.6, 0); }
    else { const d = R0 + Math.min(1, u) * (R1 - R0); U.uDay.value = d; U.uFade.value = 4; dayEl.textContent = fmt(d); }
  }
  ctl.update(); R.render(S, cam);
});
