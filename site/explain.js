// The page's explainer sections: what the Field does to ETAS, what is inside the black box, and the scheme.
// Every number comes from explain.json (written by scripts/site_explain.py from the trained Field).
(function () {
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const fmt1 = d3.format(',.1f'), fmt0 = d3.format(',');
  let E = null;

  // ---------- shared helpers ----------
  function svgIn(el, H, W0) {
    const W = W0 || el.clientWidth;
    const svg = d3.select(el).append('svg').attr('width', '100%').attr('viewBox', `0 0 ${W} ${H}`).attr('height', W0 ? null : H)
      .attr('font-family', css('--sans'));
    return [svg, W];
  }
  function axis(g) {
    g.attr('font-size', null).attr('font-family', null);
    g.selectAll('text').attr('fill', css('--muted')).attr('font-size', 11);
    g.selectAll('line').attr('stroke', css('--faint'));
    g.select('.domain').remove();
  }
  const mult = (u) => u >= 1 ? '×' + (u >= 10 ? u.toFixed(0) : u.toFixed(u >= 2 ? 1 : 2)) : '×' + u.toFixed(2);
  function divColour(u) { // u = log4(multiplier), -1..1
    const lo = d3.color(css('--down')), mid = d3.color(css('--faint')), hi = d3.color(css('--accent'));
    u = Math.max(-1, Math.min(1, u));
    return u < 0 ? d3.interpolateRgb(mid, lo)(Math.pow(-u, 0.7)) : d3.interpolateRgb(mid, hi)(Math.pow(u, 0.7));
  }
  function seqColour(t) { // 0..1, faint to accent through ink-ish
    const a = d3.color(css('--panel')), b = d3.color(css('--accent'));
    return d3.interpolateRgb(a, b)(Math.max(0, Math.min(1, t)));
  }

  // A heat map of the 1,050 squares on a canvas, north up.
  function gridCanvas(el, values, colour, opts = {}) {
    const G = E.grid, W = el.clientWidth, cs = W / G.n_lon, H = Math.round(cs * G.n_lat);
    const cv = document.createElement('canvas'), dpr = Math.min(2, devicePixelRatio);
    cv.width = W * dpr; cv.height = H * dpr; cv.style.width = '100%'; cv.style.height = 'auto'; cv.style.aspectRatio = `${G.n_lon} / ${G.n_lat}`;
    const g = cv.getContext('2d'); g.scale(dpr, dpr);
    g.fillStyle = css('--panel'); g.fillRect(0, 0, W, H);
    for (let i = 0; i < G.n_lat; i++) for (let j = 0; j < G.n_lon; j++) {
      const k = i * G.n_lon + j, v = values[k];
      if (v === null || v === undefined) continue;
      g.fillStyle = colour(v, k); g.fillRect(j * cs, (G.n_lat - 1 - i) * cs, cs + 0.5, cs + 0.5);
    }
    // the coast
    g.strokeStyle = css('--muted'); g.globalAlpha = 0.55; g.lineWidth = 1;
    const px = lo => (lo - G.lon_min) / G.cell_deg * cs, py = la => (G.lat_max - la) / G.cell_deg * cs;
    E.coast.forEach(r => { g.beginPath(); r.forEach(([lo, la], i) => i ? g.lineTo(px(lo), py(la)) : g.moveTo(px(lo), py(la))); g.stroke(); });
    g.globalAlpha = 1;
    if (opts.quakes) {
      opts.quakes.forEach(([la, lo, m]) => {
        g.beginPath(); g.arc(px(lo), py(la), 1.6 + 1.3 * (m - 3), 0, 2 * Math.PI);
        g.strokeStyle = css('--ink'); g.lineWidth = 1.3; g.stroke();
      });
    }
    if (opts.after) opts.after(g, cs, px, py);
    el.replaceChildren(cv);
    return { cs, W, H };
  }

  // ---------- 1. What the Field does to ETAS ----------
  let DAY = '2016-10-31';
  function drawDay() {
    const m = E.maps[DAY];
    document.getElementById('day-label').textContent = m.label;
    const all = Object.values(E.maps).flatMap(x => x.etas.concat(x.field));
    const top = d3.max(all), bot = -4.5;
    const seq = v => seqColour((v - bot) / (top - bot));
    gridCanvas(document.getElementById('m-etas'), m.etas, v => seq(v));
    // fade the multiplier where ETAS expects almost nothing: a ×4 on nothing is still nothing
    const pan = d3.color(css('--panel'));
    gridCanvas(document.getElementById('m-mult'), m.etas.map((e, k) => m.field[k] - e), (v, k) => d3.interpolateRgb(pan, divColour(v / Math.log10(4)))(Math.max(0.12, Math.min(1, (m.etas[k] + 4.6) / 2.6))));
    gridCanvas(document.getElementById('m-field'), m.field, v => seq(v), { quakes: m.quakes });
    document.getElementById('n-etas').textContent = fmt1(m.etas_total);
    document.getElementById('n-field').textContent = fmt1(m.field_total);
    document.getElementById('n-seen').textContent = fmt0(m.seen);
    document.querySelectorAll('#days button').forEach(b => b.setAttribute('aria-pressed', b.dataset.day === DAY));
  }
  function dayButtons() {
    const el = document.getElementById('days');
    const short = { '2016-08-25': '25 Aug 2016', '2016-10-27': '27 Oct', '2016-10-30': '30 Oct', '2016-10-31': '31 Oct', '2016-11-01': '1 Nov', '2017-01-19': '19 Jan 2017' };
    Object.keys(E.maps).forEach(d => {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.dataset.day = d; b.textContent = short[d] || d;
      b.addEventListener('click', () => { DAY = d; drawDay(); window.dispatchEvent(new CustomEvent('nudge-day', { detail: d })); });
      el.appendChild(b);
    });
    document.querySelectorAll('[data-show]').forEach(b => b.addEventListener('click', () => window.dispatchEvent(new CustomEvent('nudge-show', { detail: b.dataset.show === 'field' }))));
    window.addEventListener('nudge-state', e => document.querySelectorAll('[data-show]').forEach(b => b.setAttribute('aria-pressed', (b.dataset.show === 'field') === e.detail.field)));
  }

  function drawDaily(el) {
    const d = E.daily, N = d.seen.length, t0 = E.t0 * 1000;
    const rows = d.seen.map((s, i) => ({ t: new Date(t0 + i * 864e5), s, e: d.etas[i], f: d.field[i] }));
    const H = 260, T = 14, B = 30, L = 40, R = 14;
    const [svg, W] = svgIn(el, H);
    const x = d3.scaleTime([rows[0].t, rows[N - 1].t], [L, W - R]);
    const y = d3.scaleLog([0.3, 300], [H - B, T]).clamp(true);
    axis(svg.append('g').attr('transform', `translate(${L},0)`).call(d3.axisLeft(y).tickValues([1, 3, 10, 30, 100, 300]).tickFormat(d3.format('d')).tickSize(-(W - L - R))));
    axis(svg.append('g').attr('transform', `translate(0,${H - B})`).call(d3.axisBottom(x).ticks(Math.max(3, Math.floor(W / 110))).tickSize(0).tickPadding(8)));
    const bw = Math.max(1, (W - L - R) / N - 0.4);
    svg.append('g').selectAll('rect').data(rows.filter(r => r.s > 0)).join('rect')
      .attr('x', r => x(r.t) - bw / 2).attr('width', bw).attr('y', r => y(r.s)).attr('height', r => y(0.3) - y(r.s)).attr('fill', css('--faint'));
    const line = k => d3.line().x(r => x(r.t)).y(r => y(Math.max(0.3, r[k]))).curve(d3.curveMonotoneX);
    svg.append('path').datum(rows).attr('d', line('e')).attr('fill', 'none').attr('stroke', css('--mid')).attr('stroke-width', 1.4).attr('stroke-dasharray', '4 3');
    svg.append('path').datum(rows).attr('d', line('f')).attr('fill', 'none').attr('stroke', css('--accent')).attr('stroke-width', 1.8);
    const tt = tip(el.closest('section')), bis = d3.bisector(r => r.t).center;
    const cross = svg.append('line').attr('y1', T).attr('y2', H - B).attr('stroke', css('--muted')).attr('opacity', 0);
    svg.append('rect').attr('x', L).attr('y', T).attr('width', W - L - R).attr('height', H - B - T).attr('fill', 'transparent')
      .on('mousemove', e => { const r = rows[bis(rows, x.invert(d3.pointer(e)[0]))]; cross.attr('x1', x(r.t)).attr('x2', x(r.t)).attr('opacity', .6);
        tt.show(e, r.t.toISOString().slice(0, 10), [`Real M3+ quakes: ${r.s}`, `ETAS expected: ${r.e.toFixed(1)}`, `The Field expected: ${r.f.toFixed(1)}`]); })
      .on('mouseleave', () => { cross.attr('opacity', 0); tt.hide(); });
    const sum = a => a.reduce((p, q) => p + q, 0);
    document.getElementById('tot-seen').textContent = fmt0(sum(d.seen));
    document.getElementById('tot-etas').textContent = fmt0(Math.round(sum(d.etas)));
    document.getElementById('tot-field').textContent = fmt0(Math.round(sum(d.field)));
  }

  // ---------- 2. Inside the black box ----------
  function drawToken(el) {
    // left: the map of squares with one picked; right: that square's token, 56 + 32 numbers
    const W = el.clientWidth, H = 210;
    const [svg] = svgIn(el, H);
    const G = E.grid, mapW = Math.min(W * 0.42, 190), cs = mapW / G.n_lon, mapH = cs * G.n_lat, y0 = (H - mapH) / 2;
    const mx = d3.max(E.density.map(v => Math.log1p(v)));
    const g = svg.append('g').attr('transform', `translate(0,${y0})`);
    E.density.forEach((v, k) => {
      const i = Math.floor(k / G.n_lon), j = k % G.n_lon;
      g.append('rect').attr('x', j * cs).attr('y', (G.n_lat - 1 - i) * cs).attr('width', cs - 0.4).attr('height', cs - 0.4)
        .attr('fill', seqColour(0.08 + 0.75 * Math.log1p(v) / mx));
    });
    const pick = E.attention.cell, pi = Math.floor(pick / G.n_lon), pj = pick % G.n_lon;
    const px = pj * cs + cs / 2, py = y0 + (G.n_lat - 1 - pi) * cs + cs / 2;
    svg.append('rect').attr('x', pj * cs - 2).attr('y', y0 + (G.n_lat - 1 - pi) * cs - 2).attr('width', cs + 4).attr('height', cs + 4)
      .attr('fill', 'none').attr('stroke', css('--ink')).attr('stroke-width', 1.6);
    // the token strip
    const sx = mapW + 34, sw = W - sx - 4, groups = [['54 memory counters', 54, css('--accent')], ['2 ETAS', 2, css('--mid')], ['32 place', 32, css('--muted')]];
    const tot = 88, cell = sw / tot, sy = H / 2 - 12;
    svg.append('path').attr('d', `M${px},${py} C${px + 40},${py} ${sx - 30},${sy + 12} ${sx},${sy + 12}`).attr('fill', 'none').attr('stroke', css('--muted')).attr('stroke-dasharray', '3 3');
    let off = 0;
    groups.forEach(([name, k, col], gi) => {
      for (let q = 0; q < k; q++) svg.append('rect').attr('x', sx + (off + q) * cell).attr('y', sy).attr('width', Math.max(1, cell - 0.8)).attr('height', 24)
        .attr('rx', 1.5).attr('fill', col).attr('opacity', gi === 0 ? 0.45 + 0.55 * ((q % 9) / 8) : 0.85);
      svg.append('text').attr('x', sx + (off + k / 2) * cell).attr('y', sy + (gi === 1 ? -10 : 42)).attr('text-anchor', 'middle')
        .attr('font-size', 11.5).attr('fill', css('--ink')).text(name);
      off += k;
    });
    svg.append('text').attr('x', sx).attr('y', sy + 70).attr('font-size', 11).attr('fill', css('--muted')).text('one token = one square, one midnight');
  }

  function drawMemory(el) {
    const M = E.memory, N = M.log10[0].length, H = 230, T = 12, B = 30, L = 34, R = 50;
    const [svg, W] = svgIn(el, H);
    const x = d3.scaleLinear([0, N - 1], [L, W - R]), y = d3.scaleLinear([-1, 3.6], [H - B, T]);
    axis(svg.append('g').attr('transform', `translate(${L},0)`).call(d3.axisLeft(y).tickValues([0, 1, 2, 3]).tickFormat(v => d3.format(',')(Math.pow(10, v))).tickSize(-(W - L - R))));
    axis(svg.append('g').attr('transform', `translate(0,${H - B})`).call(d3.axisBottom(x).tickValues(d3.range(0, N, 24 * 7)).tickFormat(h => {
      const d = new Date(Date.parse(M.t0 + 'T00:00:00Z') + h * 3600e3); return d.toISOString().slice(5, 10).replace('-', '/'); }).tickSize(0).tickPadding(8)));
    const lab = d => d < 1 ? Math.round(d * 24) + ' h' : d < 365 ? Math.round(d) + ' d' : Math.round(d / 365.25) + ' yr';
    const col = i => d3.interpolateRgb(css('--accent'), css('--muted'))(i / 8);
    M.log10.forEach((row, i) => {
      svg.append('path').datum(row).attr('d', d3.line().x((v, h) => x(h)).y(v => y(Math.max(-1, v)))).attr('fill', 'none')
        .attr('stroke', col(i)).attr('stroke-width', 1.6);
    });
    // labels at the right end, pushed apart so they never overlap
    const ends = M.log10.map((row, i) => ({ i, y: y(Math.max(-1, row[N - 1])) })).filter(e => [0, 2, 4, 5, 6, 8].includes(e.i)).sort((a, b) => a.y - b.y);
    ends.forEach((e, k) => { if (k && e.y - ends[k - 1].y < 12) e.y = ends[k - 1].y + 12; });
    ends.forEach(e => svg.append('text').attr('x', W - R + 6).attr('y', e.y).attr('dy', '.35em').attr('font-size', 10.5).attr('fill', col(e.i)).text(lab(M.lifetimes_days[e.i])));
    svg.append('line').attr('x1', x(M.main_hour)).attr('x2', x(M.main_hour)).attr('y1', T).attr('y2', H - B).attr('stroke', css('--ink')).attr('stroke-dasharray', '2 3');
    svg.append('text').attr('x', x(M.main_hour) + 5).attr('y', T + 10).attr('font-size', 11).attr('fill', css('--ink')).text(`M${M.main_mag.toFixed(1)}`);
  }

  function drawPowerLaw(el) {
    // nine exponentials with weights tau^-p add up to a power law (t + c)^-p over the decades they span
    const p = E.etas.p, c = E.etas.c, taus = E.memory.lifetimes_days;
    const H = 230, T = 12, B = 30, L = 40, R = 14;
    const [svg, W] = svgIn(el, H);
    const ts = d3.range(-2, 3.6, 0.02).map(v => Math.pow(10, v));
    const w = taus.map(t => Math.pow(t, -p));
    const sumAt = t => taus.reduce((a, tau, i) => a + w[i] * Math.exp(-t / tau), 0);
    const ref = t => Math.pow(t + c, -p);
    const k = sumAt(1) / ref(1);
    const x = d3.scaleLog([0.01, 3000], [L, W - R]), y = d3.scaleLog([1e-5, 300], [H - B, T]).clamp(true);
    axis(svg.append('g').attr('transform', `translate(${L},0)`).call(d3.axisLeft(y).tickValues([1e-4, 1e-2, 1, 100]).tickFormat(d3.format('~g')).tickSize(-(W - L - R))));
    axis(svg.append('g').attr('transform', `translate(0,${H - B})`).call(d3.axisBottom(x).tickValues([0.042, 1, 30, 365, 3000]).tickFormat(v => v < 0.1 ? '1 h' : v < 2 ? '1 d' : v < 40 ? '1 mo' : v < 400 ? '1 yr' : '8 yr').tickSize(0).tickPadding(8)));
    taus.forEach((tau, i) => svg.append('path').datum(ts).attr('d', d3.line().x(t => x(t)).y(t => y(Math.max(1e-5, w[i] * Math.exp(-t / tau))))).attr('fill', 'none').attr('stroke', css('--faint')).attr('stroke-width', 1.2));
    svg.append('path').datum(ts).attr('d', d3.line().x(t => x(t)).y(t => y(k * ref(t)))).attr('fill', 'none').attr('stroke', css('--ink')).attr('stroke-width', 1.4).attr('stroke-dasharray', '4 3');
    svg.append('path').datum(ts).attr('d', d3.line().x(t => x(t)).y(t => y(sumAt(t)))).attr('fill', 'none').attr('stroke', css('--accent')).attr('stroke-width', 2.2);
  }

  let LAYER = 1;
  function drawAttention() {
    const A = E.attention, row = A.layers[LAYER], vals = new Array(E.grid.n_lon * E.grid.n_lat).fill(0), mx = row[0][1];
    row.forEach(([k, v]) => { vals[k] = v; });
    const G = E.grid, src = A.cell;
    gridCanvas(document.getElementById('attn'), vals, v => v > 0 ? seqColour(0.15 + 0.85 * Math.pow(v / mx, 0.5)) : css('--panel'), {
      after(g, cs) {
        const ctr = k => [(k % G.n_lon + 0.5) * cs, (G.n_lat - 1 - Math.floor(k / G.n_lon) + 0.5) * cs];
        const [sx, sy] = ctr(src);
        g.strokeStyle = css('--accent'); g.lineCap = 'round';
        row.slice(0, 12).forEach(([k, v]) => { if (k === src) return; const [tx, ty] = ctr(k);
          g.globalAlpha = 0.25 + 0.75 * Math.sqrt(v / mx); g.lineWidth = 0.8 + 3 * Math.sqrt(v / mx);
          g.beginPath(); g.moveTo(sx, sy); g.quadraticCurveTo((sx + tx) / 2, Math.min(sy, ty) - 20, tx, ty); g.stroke(); });
        g.globalAlpha = 1; g.strokeStyle = css('--ink'); g.lineWidth = 2; g.strokeRect(sx - cs / 2 - 1, sy - cs / 2 - 1, cs + 2, cs + 2);
      }
    });
    const top = row.slice(0, 10).reduce((a, r) => a + r[1], 0);
    document.getElementById('attn-note').textContent = `Layer ${LAYER + 1}: its 10 most-read squares take ${Math.round(top * 100)}% of its attention; the top one ${Math.round(mx * 100)}%.`;
    document.querySelectorAll('[data-layer]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.layer === LAYER));
  }

  function drawCap(el) {
    const cap = Math.log(E.model.max_nudge), H = 230, T = 14, B = 34, L = 40, R = 14;
    const [svg, W] = svgIn(el, H);
    const x = d3.scaleLinear([-4, 4], [L, W - R]), y = d3.scaleLog([0.2, 5], [H - B, T]);
    axis(svg.append('g').attr('transform', `translate(${L},0)`).call(d3.axisLeft(y).tickValues([0.25, 0.5, 1, 2, 4]).tickFormat(v => '×' + (v < 1 ? (v === 0.25 ? '¼' : '½') : v)).tickSize(-(W - L - R))));
    axis(svg.append('g').attr('transform', `translate(0,${H - B})`).call(d3.axisBottom(x).ticks(5).tickSize(0).tickPadding(8)));
    svg.append('text').attr('x', (L + W - R) / 2).attr('y', H - 2).attr('text-anchor', 'middle').attr('font-size', 11).attr('fill', css('--muted')).text('what the network says (c)');
    [0.25, 4].forEach(v => svg.append('line').attr('x1', L).attr('x2', W - R).attr('y1', y(v)).attr('y2', y(v)).attr('stroke', css('--bad')).attr('stroke-dasharray', '3 3').attr('opacity', .7));
    const xs = d3.range(-4, 4.01, 0.05);
    svg.append('path').datum(xs.filter(v => Math.abs(v) <= 1.6)).attr('d', d3.line().x(v => x(v)).y(v => y(Math.exp(v)))).attr('fill', 'none').attr('stroke', css('--faint')).attr('stroke-width', 1.4);
    svg.append('path').datum(xs).attr('d', d3.line().x(v => x(v)).y(v => y(Math.exp(cap * Math.tanh(v / cap))))).attr('fill', 'none').attr('stroke', css('--accent')).attr('stroke-width', 2.4);
    svg.append('circle').attr('cx', x(0)).attr('cy', y(1)).attr('r', 5).attr('fill', css('--ink'));
    svg.append('text').attr('x', x(0) + 9).attr('y', y(1) + 16).attr('font-size', 11).attr('fill', css('--ink')).text('untrained: ×1, exactly ETAS');
  }

  // ---------- 3. The scheme ----------
  const BLOCKS = () => {
    const M = E.model, b = M.blocks, Ly = M.layer;
    return {
      mem: { t: '54 memory counters', p: 0, shape: '54 numbers per square',
        f: 'counter<sub>τ</sub>(t) = Σ<sub>quakes j before t</sub> w<sub>j</sub> · e<sup>−(t − t<sub>j</sub>)/τ</sup> &nbsp;→ log(ε + counter)',
        d: '9 lifetimes τ (1 h, 4 h, 1 d, 4 d, 16 d, 64 d, 256 d, 3 yr, 12 yr) × 2 weights (every quake counts 1, or 10<sup>m−2</sup>, how many aftershocks a quake of magnitude m makes) × 3 spreads (this square alone, blurred over ~10 km, over ~30 km). Fixed, not learned: every M1.5+ quake since 1990 enters.' },
      etas: { t: 'ETAS, 2 numbers', p: 0, shape: '2 numbers per square',
        f: 'log λ<sub>ETAS</sub>(square), &nbsp; log Σ<sub>squares</sub> λ<sub>ETAS</sub>',
        d: `ETAS's forecast for this square tomorrow, and for the whole region. ETAS itself has 9 fitted numbers: background μ ${E.etas.mu}, productivity K ${E.etas.K} and α ${E.etas.alpha}, Omori c ${E.etas.c} d and p ${E.etas.p}, space d ${E.etas.d}, γ ${E.etas.gamma}, q ${E.etas.q}, Gutenberg-Richter b ${E.etas.b}.` },
      place: { t: 'Place, 32 numbers', p: 0, shape: `1,050 × 32, fixed (${fmt0(M.fixed_place)} numbers, never trained)`,
        f: 'sin(2<sup>k</sup>π·u), cos(2<sup>k</sup>π·u), &nbsp;k = 0…7, &nbsp;u = latitude or longitude scaled to 0…1',
        d: 'Where the square is, written the way transformers write position. Without it, attention could not tell a square near Norcia from one at sea.' },
      inp: { t: 'Input MLP', p: b.inp, shape: '56 → 64 → 64',
        f: 'h = W<sub>2</sub> · GELU(W<sub>1</sub> x + b<sub>1</sub>) + b<sub>2</sub>',
        d: 'Two dense layers turn the 56 numbers into 64 features. The same small MLP runs on every square.' },
      pp: { t: 'Place projection', p: b.place_proj, shape: '32 → 64',
        f: 'h ← h + W<sub>p</sub> · place + b<sub>p</sub>', d: 'Adds where the square is to what it remembers.' },
      l1: { t: 'Attention layer 1', p: b['cells.layers.0'], shape: '1,050 tokens × 64, 4 heads of 16',
        f: 'h ← h + MHA(LN(h)), &nbsp; h ← h + W<sub>b</sub> · ReLU(W<sub>a</sub> · LN(h))<br>MHA: softmax(Q K<sup>T</sup> / √16) V, per head',
        d: `Every square reads every other square. Attention ${fmt0(Ly.attention)} weights, feed-forward 64 → 256 → 64 with ReLU (PyTorch's default in its transformer layer) ${fmt0(Ly.feed_forward)}, two layer norms ${fmt0(Ly.norms)}. Dropout 0.1 while training.` },
      l2: { t: 'Attention layer 2', p: b['cells.layers.1'], shape: '1,050 tokens × 64, 4 heads of 16',
        f: 'the same as layer 1, its own weights', d: 'A second round: squares now read neighbours that have already read theirs.' },
      out: { t: 'Output layer', p: b.out, shape: '64 → 2, starts at zero',
        f: 'c = W<sub>o</sub> h + b<sub>o</sub>, &nbsp; W<sub>o</sub> = 0, b<sub>o</sub> = 0 at the start',
        d: 'Two numbers per square: one for M2–3 quakes (learned from, never scored) and one for M3+ (scored). Starting at zero means the untrained Field is ETAS, exactly.' },
      cap: { t: 'The 4× cap', p: 0, shape: 'no weights',
        f: 'λ<sub>Field</sub> = λ<sub>ETAS</sub> · exp( ln4 · tanh(c / ln4) )',
        d: 'A smooth clamp: the Field can move ETAS at most 4 times up or down in any square, on any day.' },
    };
  };

  function drawScheme(el) {
    const B = BLOCKS(), W = 1080, H = 470;
    el.replaceChildren();
    const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('width', '100%').attr('font-family', css('--sans')).attr('role', 'img')
      .attr('aria-label', 'The Field drawn as a network: 88 inputs per square, an input MLP, two attention layers across the 1,050 squares, two outputs, the 4x cap and the multiplication by ETAS.');
    const ink = css('--ink'), mut = css('--muted'), fa = css('--faint'), ac = css('--accent'), md = css('--mid'), pan = css('--panel');
    const info = document.getElementById('scheme-info');
    const show = id => {
      const k = B[id];
      info.innerHTML = `<div class="k">${k.t}${k.p ? ` · <b>${fmt0(k.p)}</b> weights` : ''}</div><div class="shape">${k.shape}</div><div class="f">${k.f}</div><p>${k.d}</p>`;
      svg.selectAll('[data-b]').attr('opacity', function () { return this.dataset.b === id ? 1 : 0.42; });
    };
    const reset = () => svg.selectAll('[data-b]').attr('opacity', 1);
    const node = (g, x, y, r, fill, stroke) => g.append('circle').attr('cx', x).attr('cy', y).attr('r', r).attr('fill', fill).attr('stroke', stroke || 'none').attr('stroke-width', 1.4);
    const label = (x, y, s, o = {}) => svg.append('text').attr('x', x).attr('y', y).attr('text-anchor', o.a || 'middle').attr('font-size', o.s || 12)
      .attr('font-weight', o.w || 400).attr('fill', o.c || ink).text(s);
    const edges = svg.append('g'), parts = svg.append('g');
    const grp = id => parts.append('g').attr('data-b', id).style('cursor', 'pointer')
      .on('mouseenter', () => show(id)).on('focus', () => show(id)).on('click', () => show(id)).attr('tabindex', 0);

    // inputs
    const xi = 70, memY = d3.range(9).map(i => 60 + i * 21), etY = [272, 293], plY = [340, 361, 382, 403];
    const life = ['1 h', '4 h', '1 d', '4 d', '16 d', '64 d', '256 d', '3 yr', '12 yr'];
    let g = grp('mem'); memY.forEach((y, i) => { node(g, xi, y, 7, ac, null).attr('opacity', 0.45 + 0.55 * (1 - i / 8)); g.append('text').attr('x', xi - 14).attr('y', y + 4).attr('text-anchor', 'end').attr('font-size', 10.5).attr('fill', mut).text(life[i]); });
    label(xi, 36, 'Memory', { w: 600 }); label(xi + 2, 262 - 8, '×2 weights ×3 spreads = 54', { s: 10.5, c: mut });
    g = grp('etas'); etY.forEach(y => node(g, xi, y, 7, md)); g.append('text').attr('x', xi - 14).attr('y', etY[0] + 4).attr('text-anchor', 'end').attr('font-size', 10.5).attr('fill', mut).text('here');
    g.append('text').attr('x', xi - 14).attr('y', etY[1] + 4).attr('text-anchor', 'end').attr('font-size', 10.5).attr('fill', mut).text('region');
    label(xi + 30, etY[1] + 4, 'ETAS', { a: 'start', w: 600, s: 12 });
    g = grp('place'); ['sin lat', 'cos lat', 'sin lon', 'cos lon'].forEach((s, i) => { node(g, xi, plY[i], 7, pan, mut); g.append('text').attr('x', xi - 14).attr('y', plY[i] + 4).attr('text-anchor', 'end').attr('font-size', 10.5).attr('fill', mut).text(s); });
    label(xi + 2, 430, 'Place ×8 frequencies = 32', { s: 10.5, c: mut });

    // input MLP: two columns of 8 neurons (each stands for 8 of the 64)
    const x1 = 230, x2 = 320, nY = d3.range(8).map(i => 92 + i * 24), ppX = 275, ppY = [350, 374, 398];
    const inAll = memY.concat(etY);
    inAll.forEach(a => nY.forEach(b => edges.append('line').attr('x1', xi + 7).attr('y1', a).attr('x2', x1 - 8).attr('y2', b).attr('stroke', a > 260 ? md : ac).attr('stroke-opacity', 0.13)));
    nY.forEach(a => nY.forEach(b => edges.append('line').attr('x1', x1 + 8).attr('y1', a).attr('x2', x2 - 8).attr('y2', b).attr('stroke', mut).attr('stroke-opacity', 0.16)));
    plY.forEach(a => ppY.forEach(b => edges.append('line').attr('x1', xi + 7).attr('y1', a).attr('x2', ppX - 8).attr('y2', b).attr('stroke', mut).attr('stroke-opacity', 0.25)));
    g = grp('inp'); nY.forEach(y => { node(g, x1, y, 8, pan, ink); node(g, x2, y, 8, pan, ink); });
    g.append('text').attr('x', (x1 + x2) / 2).attr('y', 70).attr('text-anchor', 'middle').attr('font-size', 12).attr('font-weight', 600).attr('fill', ink).text('Input MLP');
    g.append('text').attr('x', (x1 + x2) / 2).attr('y', 300).attr('text-anchor', 'middle').attr('font-size', 10.5).attr('fill', mut).text('56 → 64 → 64, GELU');
    g = grp('pp'); ppY.forEach(y => node(g, ppX, y, 7, pan, mut));
    g.append('text').attr('x', ppX).attr('y', 428).attr('text-anchor', 'middle').attr('font-size', 10.5).attr('fill', mut).text('32 → 64');
    // add
    const ax = 390, ay = 176;
    nY.forEach(a => edges.append('line').attr('x1', x2 + 8).attr('y1', a).attr('x2', ax - 12).attr('y2', ay).attr('stroke', mut).attr('stroke-opacity', 0.3));
    edges.append('path').attr('d', `M${ppX + 8},${ppY[1]} C${ax - 20},${ppY[1]} ${ax},${ay + 60} ${ax},${ay + 12}`).attr('fill', 'none').attr('stroke', mut).attr('stroke-opacity', 0.6);
    svg.append('circle').attr('cx', ax).attr('cy', ay).attr('r', 11).attr('fill', pan).attr('stroke', ink); label(ax, ay + 4.5, '+', { s: 15 });

    // attention layers, with the other squares stacked behind
    const layer = (id, x0, name) => {
      const w = 190, y0 = 70, h = 220;
      for (let s = 3; s >= 1; s--) parts.append('rect').attr('x', x0 + s * 7).attr('y', y0 - s * 7).attr('width', w).attr('height', h).attr('rx', 14).attr('fill', pan).attr('stroke', fa).attr('opacity', 0.9);
      const gg = grp(id);
      gg.append('rect').attr('x', x0).attr('y', y0).attr('width', w).attr('height', h).attr('rx', 14).attr('fill', pan).attr('stroke', ink).attr('stroke-width', 1.3);
      gg.append('text').attr('x', x0 + 14).attr('y', y0 + 22).attr('font-size', 12).attr('font-weight', 600).attr('fill', ink).text(name);
      // heads
      gg.append('text').attr('x', x0 + 14).attr('y', y0 + 50).attr('font-size', 10.5).attr('fill', mut).text('norm → 4 attention heads');
      d3.range(4).forEach(i => { gg.append('circle').attr('cx', x0 + 34 + i * 40).attr('cy', y0 + 78).attr('r', 13).attr('fill', 'none').attr('stroke', ac).attr('stroke-width', 1.6);
        gg.append('text').attr('x', x0 + 34 + i * 40).attr('y', y0 + 82).attr('text-anchor', 'middle').attr('font-size', 10).attr('fill', ac).text('h' + (i + 1)); });
      gg.append('text').attr('x', x0 + w - 14).attr('y', y0 + 112).attr('text-anchor', 'end').attr('font-size', 10.5).attr('fill', mut).text('+ skip');
      gg.append('text').attr('x', x0 + 14).attr('y', y0 + 138).attr('font-size', 10.5).attr('fill', mut).text('norm → feed-forward 64→256→64');
      [4, 10, 4].forEach((k, ci) => d3.range(k).forEach(i => gg.append('circle').attr('cx', x0 + 50 + ci * 45).attr('cy', y0 + 162 + (i - (k - 1) / 2) * 5.2 * (ci === 1 ? 1 : 2.2)).attr('r', 2.6).attr('fill', ink).attr('opacity', .7)));
      gg.append('text').attr('x', x0 + w - 14).attr('y', y0 + 206).attr('text-anchor', 'end').attr('font-size', 10.5).attr('fill', mut).text('+ skip');
      return [x0, y0, w, h];
    };
    const [l1x, , lw] = layer('l1', 430, 'Attention layer 1');
    const [l2x] = layer('l2', 660, 'Attention layer 2');
    edges.append('line').attr('x1', ax + 11).attr('y1', ay).attr('x2', l1x).attr('y2', ay).attr('stroke', ink).attr('stroke-opacity', .6);
    edges.append('line').attr('x1', l1x + lw).attr('y1', ay).attr('x2', l2x).attr('y2', ay).attr('stroke', ink).attr('stroke-opacity', .6);
    label((l1x + l2x + lw) / 2 + 30, 330, 'the same for all 1,050 squares at once: attention is where they read each other', { s: 11, c: mut });

    // output, cap, times ETAS
    const ox = 905, oy = [150, 202];
    oy.forEach(b => d3.range(5).forEach(i => edges.append('line').attr('x1', l2x + lw).attr('y1', ay - 40 + i * 20).attr('x2', ox - 9).attr('y2', b).attr('stroke', mut).attr('stroke-opacity', 0.25)));
    g = grp('out'); oy.forEach(y => node(g, ox, y, 9, pan, ac));
    g.append('text').attr('x', ox).attr('y', oy[0] - 18).attr('text-anchor', 'middle').attr('font-size', 10.5).attr('fill', mut).text('M2–3');
    g.append('text').attr('x', ox).attr('y', oy[1] + 26).attr('text-anchor', 'middle').attr('font-size', 10.5).attr('fill', ac).text('M3+ (scored)');
    g.append('text').attr('x', ox).attr('y', 110).attr('text-anchor', 'middle').attr('font-size', 12).attr('font-weight', 600).attr('fill', ink).text('Output');
    const cx = 985, cy = 176;
    oy.forEach(b => edges.append('line').attr('x1', ox + 9).attr('y1', b).attr('x2', cx - 26).attr('y2', cy).attr('stroke', ac).attr('stroke-opacity', 0.6));
    g = grp('cap');
    g.append('rect').attr('x', cx - 26).attr('y', cy - 20).attr('width', 52).attr('height', 40).attr('rx', 8).attr('fill', pan).attr('stroke', ink);
    g.append('path').attr('d', d3.line()(d3.range(-1, 1.01, .1).map(u => [cx + u * 18, cy - 12 * Math.tanh(u * 2.5)]))).attr('fill', 'none').attr('stroke', ac).attr('stroke-width', 2);
    g.append('text').attr('x', cx).attr('y', cy - 28).attr('text-anchor', 'middle').attr('font-size', 10.5).attr('fill', mut).text('cap ¼×…4×');
    label(cx, cy + 82, '× ETAS', { w: 600, s: 13 });
    label(cx, cy + 100, '= tomorrow', { s: 11, c: mut });
    edges.append('line').attr('x1', cx).attr('y1', cy + 20).attr('x2', cx).attr('y2', cy + 66).attr('stroke', ink).attr('stroke-opacity', .6);
    svg.on('mouseleave', reset);
    show('l1'); reset();
  }

  function drawParams(el) {
    const M = E.model, b = M.blocks;
    const parts = [['Input MLP', b.inp], ['Place projection', b.place_proj], ['Attention layer 1', b['cells.layers.0']], ['Attention layer 2', b['cells.layers.1']], ['Output', b.out]];
    const H = 64, [svg, W] = svgIn(el, H), x = d3.scaleLinear([0, M.learned], [0, W]);
    let off = 0;
    parts.forEach(([n, v], i) => {
      svg.append('rect').attr('x', x(off) + (i ? 1 : 0)).attr('y', 6).attr('width', Math.max(1, x(v) - (i ? 1 : 0))).attr('height', 22).attr('rx', 3)
        .attr('fill', i >= 2 && i <= 3 ? css('--accent') : css('--mid')).attr('opacity', i === 3 ? 0.7 : 1);
      if (x(v) > 90) svg.append('text').attr('x', x(off) + 8).attr('y', 48).attr('font-size', 11.5).attr('fill', css('--ink')).text(`${n} ${fmt0(v)}`);
      off += v;
    });
    document.getElementById('p-total').textContent = fmt0(M.learned);
    document.getElementById('p-fixed').textContent = fmt0(M.fixed_place);
    document.getElementById('p-small').textContent = fmt0(b.inp + b.place_proj + b.out);
  }

  function fillTrain() {
    const t = E.train;
    document.getElementById('tr-days').textContent = fmt0(t.training_days);
    document.getElementById('tr-members').textContent = t.members;
    document.getElementById('tr-epochs').textContent = t.epochs.join(', ');
    document.getElementById('tr-seeds').textContent = t.seeds.length;
    document.querySelectorAll('.pv').forEach(el => { el.textContent = E.etas.p.toFixed(2); });
  }

  // ---------- tooltips (same look as the results charts) ----------
  function tip(sec) {
    let t = sec.querySelector(':scope > .tt');
    if (!t) { t = document.createElement('div'); t.className = 'tt'; t.hidden = true; sec.appendChild(t); }
    return {
      show(e, head, lines) {
        t.replaceChildren(); const h = document.createElement('div'); h.className = 'h'; h.textContent = head; t.appendChild(h);
        lines.forEach(l => { const d = document.createElement('div'); d.textContent = l; t.appendChild(d); });
        t.hidden = false; const r = sec.getBoundingClientRect();
        let x = e.clientX - r.left + 14; const y = e.clientY - r.top + 14;
        if (x + t.offsetWidth > r.width) x = e.clientX - r.left - t.offsetWidth - 14;
        t.style.left = Math.max(0, x) + 'px'; t.style.top = y + 'px';
      },
      hide() { t.hidden = true; }
    };
  }

  function draw() {
    if (!E) return;
    drawDay();
    [['ch-daily', drawDaily], ['v-token', drawToken], ['v-memory', drawMemory], ['v-power', drawPowerLaw], ['v-cap', drawCap], ['v-params', drawParams]]
      .forEach(([id, fn]) => { const el = document.getElementById(id); el.replaceChildren(); fn(el); });
    drawAttention();
    drawScheme(document.getElementById('scheme'));
  }

  window.EXPLAIN.then(d => {
    E = d; dayButtons(); fillTrain();
    document.querySelectorAll('[data-layer]').forEach(b => b.addEventListener('click', () => { LAYER = +b.dataset.layer; drawAttention(); }));
    draw();
  }).catch(() => document.querySelectorAll('.explain').forEach(el => { el.innerHTML = '<p class="err">This drawing did not load.</p>'; }));
  let raf, width = 0;
  new ResizeObserver(([e]) => { if (Math.round(e.contentRect.width) === width) return; width = Math.round(e.contentRect.width); cancelAnimationFrame(raf); raf = requestAnimationFrame(draw); })
    .observe(document.querySelector('.wrap'));
  matchMedia('(prefers-color-scheme: light)').addEventListener('change', draw);
})();
