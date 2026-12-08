// The article's chart: compression on PyTorch (A) against TensorFlow (B) for the 52 open base models, with the fitted
// line and its 90% prediction band (top), and each model's leave-one-out error (bottom). Data: window.PILOT, written by
// `python -m ruler.analysis` into docs/data.js.
(function () {
  const { line, loo_rms_pct: looRms, models } = window.PILOT;
  const W = 760, H = 680, L = 74, R = 740, y0 = 86, B1 = 452, P2 = 512, B2 = 632;
  const lx0 = Math.log(5.5), lx1 = Math.log(40), ly0 = Math.log(6.5), ly1 = Math.log(44), e0 = -9, e1 = 10;
  const X = lx => L + (lx - lx0) / (lx1 - lx0) * (R - L);
  const Y = ly => B1 - (ly - ly0) / (ly1 - ly0) * (B1 - y0);
  const E = v => P2 + (e1 - v) / (e1 - e0) * (B2 - P2);
  const px = v => X(Math.log(v)), py = v => Y(Math.log(v));
  const fit = lx => line.a + line.b * lx;
  const half = lx => line.t90 * line.sd * Math.sqrt(1 + 1 / line.n + (lx - line.xbar) ** 2 / line.sxx);
  const signed = v => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(1)}`;
  const nInside = models.filter(r => r.inside).length;

  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    for (const c of children) node.append(c);
    return node;
  };
  const text = (x, y, s, attrs = {}) => el('text', { x, y, ...attrs }, s);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'font-size': 12,
    'aria-label': 'Compression on PyTorch code predicts compression on TensorFlow code' });

  // titles
  svg.append(text(20, 28, 'Compression on PyTorch code predicts compression on TensorFlow code',
    { 'font-size': 16, 'font-weight': 600, class: 'ink' }));
  svg.append(text(20, 52, `${line.n} open base models with no sign of memorization fall on one line: ` +
    `log B = ${line.a < 0 ? '−' : ''}${Math.abs(line.a).toFixed(3)} + ${line.b.toFixed(3)} · log A`, { class: 'ink2' }));
  svg.append(text(20, 70, `Each, predicted by a line fitted on the others, is missed by ${looRms.toFixed(1)}% (RMS); ` +
    `${nInside} of ${line.n} fall inside the 90% band`, { class: 'ink2' }));

  // grid
  const xt = [6, 8, 10, 15, 20, 30, 40], yt = [7, 10, 15, 20, 30, 40], et = [-5, 0, 5];
  const grid = el('g', { class: 'grid' });
  for (const v of xt) grid.append(el('line', { x1: px(v), x2: px(v), y1: y0, y2: B1 }),
    el('line', { x1: px(v), x2: px(v), y1: P2, y2: B2 }));
  for (const v of yt) grid.append(el('line', { x1: L, x2: R, y1: py(v), y2: py(v) }));
  for (const v of et) grid.append(el('line', { x1: L, x2: R, y1: E(v), y2: E(v), class: v === 0 ? 'axis' : '' }));
  svg.append(grid);

  // 90% prediction band in both panels, and the fitted line
  const a = models.map(r => r.a), fmin = Math.min(...a), fmax = Math.max(...a);
  const lxs = Math.log(fmin / 1.07), lxe = Math.log(fmax * 1.07);
  const xs = Array.from({ length: 41 }, (_, k) => lxs + k * (lxe - lxs) / 40);
  const poly = (up, dn) => el('polygon', { class: 'band',
    points: xs.map(lx => `${X(lx).toFixed(1)},${up(lx).toFixed(1)}`)
      .concat(xs.slice().reverse().map(lx => `${X(lx).toFixed(1)},${dn(lx).toFixed(1)}`)).join(' ') });
  svg.append(poly(lx => Y(fit(lx) + half(lx)), lx => Y(fit(lx) - half(lx))));
  svg.append(poly(lx => E(100 * (Math.exp(half(lx)) - 1)), lx => E(100 * (Math.exp(-half(lx)) - 1))));
  svg.append(el('line', { class: 'fit', x1: px(fmin), y1: Y(fit(Math.log(fmin))), x2: px(fmax),
    y2: Y(fit(Math.log(fmax))) }));

  // top-panel labels: lanes parallel to the line, the strongest models first, then the largest residuals,
  // each kept only if every label on its side still fits within TOL px of its point
  const CW = 5.6, LH = 12, D = 24, TOL = 50, NANCH = 4;
  const p0x = px(fmin), p0y = Y(fit(Math.log(fmin))), p1x = px(fmax), p1y = Y(fit(Math.log(fmax)));
  const len = Math.hypot(p1x - p0x, p1y - p0y), ux = (p1x - p0x) / len, uy = (p1y - p0y) / len, nx = uy, ny = -ux;
  const step = LH / -uy;
  const wd = o => CW * o.r.m.length;
  const pts = models.map(r => {
    const x = px(r.a), y = py(r.b);
    return { r, x, y, res: Math.log(r.b) - fit(Math.log(r.a)), t: (x - p0x) * ux + (y - p0y) * uy,
      up: (x - p0x) * nx + (y - p0y) * ny > 0 };
  });
  const loT = (o, up) => up ? (L + 6 + wd(o) - p0x - D * nx) / ux : (p0y + D * ux - (B1 - 6)) / -uy;
  const hiT = (o, up) => up ? (p0y + D * ny - (y0 + 8)) / -uy : (W - 4 - wd(o) - p0x + D * nx) / ux;
  const place = (side, up) => {
    const sgn = up ? 1 : -1;
    const fwd = [];
    for (const o of side.slice().sort((p, q) => p.t - q.t)) {
      fwd.push({ o, tt: Math.max(o.t, loT(o, up), fwd.length ? fwd.at(-1).tt + step : -1e9) });
    }
    const bwd = [];
    for (const e of fwd.reverse()) {
      bwd.unshift({ o: e.o, tt: Math.min(e.tt, hiT(e.o, up), bwd.length ? bwd[0].tt - step : 1e9) });
    }
    return bwd.map(e => ({ o: e.o, up, ok: Math.abs(e.tt - e.o.t) <= TOL && e.tt >= loT(e.o, up) - 0.5,
      qx: p0x + e.tt * ux + sgn * D * nx, qy: p0y + e.tt * uy + sgn * D * ny }));
  };
  const anchors = pts.slice().sort((p, q) => q.r.a - p.r.a).slice(0, NANCH);
  const order = anchors.concat(pts.filter(p => !anchors.includes(p)).sort((p, q) => Math.abs(q.res) - Math.abs(p.res)));
  const chosen = [];
  for (const o of order) {
    const same = chosen.filter(q => q.up === o.up).concat([o]);
    if (place(same, o.up).every(l => l.ok)) chosen.push(o);
  }
  const labels = el('g', { 'font-size': 10 });
  for (const l of place(chosen.filter(o => o.up), true).concat(place(chosen.filter(o => !o.up), false))) {
    labels.append(el('line', { class: 'leader', x1: l.o.x, y1: l.o.y, x2: l.qx, y2: l.qy }),
      text(l.up ? l.qx - 2 : l.qx + 2, l.qy + 3.5, l.o.r.m, { 'text-anchor': l.up ? 'end' : 'start', class: 'ink2' }));
  }
  // bottom-panel labels, placed by hand
  const lab2 = [{ m: 'gpt2-124m', dx: 27, dy: -8, an: 'start' }, { m: 'minicpm5-2b', dx: -25, dy: -13, an: 'end' },
    { m: 'seed-oss-36b-wosyn', dx: 26, dy: -3, an: 'start' }, { m: 'lfm2.5-1.2b', dx: -25, dy: 10, an: 'end' },
    { m: 'olmo3-7b', dx: -23, dy: 5, an: 'end' }, { m: 'olmo3-32b', dx: 23, dy: 4, an: 'start' }];
  for (const p of lab2) {
    const r = models.find(q => q.m === p.m);
    if (!r) continue;
    const x = px(r.a), y = E(r.err);
    labels.append(el('line', { class: 'leader', x1: x, y1: y, x2: x + p.dx, y2: y + p.dy }),
      text(x + p.dx + (p.an === 'start' ? 2 : -2), y + p.dy + 3.5, r.m, { 'text-anchor': p.an, class: 'ink2' }));
  }
  svg.append(labels);

  // points, with a tooltip each
  const tip = r => `${r.m}: ${r.a.toFixed(1)}× on PyTorch, ${r.b.toFixed(1)}× on TensorFlow; ` +
    `${signed(r.err)}% vs a line fitted on the others${r.inside ? '' : ', outside its 90% band'}`;
  for (const r of models) {
    svg.append(el('circle', { class: 'dot', cx: px(r.a), cy: py(r.b), r: 4.5 }, el('title', {}, tip(r))));
    svg.append(el('circle', { class: 'dot', cx: px(r.a), cy: E(r.err), r: 4.5 }, el('title', {}, tip(r))));
  }

  // axes
  const axes = el('g', {});
  axes.append(el('line', { class: 'axis', x1: L, x2: R, y1: B1, y2: B1 }),
    el('line', { class: 'axis', x1: L, x2: L, y1: y0, y2: B1 }),
    el('line', { class: 'axis', x1: L, x2: L, y1: P2, y2: B2 }),
    el('line', { class: 'axis', x1: L, x2: R, y1: B2, y2: B2 }));
  for (const v of xt) axes.append(text(px(v), B1 + 17, `${v}×`, { 'text-anchor': 'middle', class: 'ink2' }),
    text(px(v), B2 + 17, `${v}×`, { 'text-anchor': 'middle', class: 'ink2' }));
  for (const v of yt) axes.append(text(L - 8, py(v) + 4, `${v}×`, { 'text-anchor': 'end', class: 'ink2' }));
  for (const v of et) axes.append(text(L - 8, E(v) + 4, v === 0 ? '0' : `${v > 0 ? '+' : '−'}${Math.abs(v)}%`,
    { 'text-anchor': 'end', class: 'ink2' }));
  axes.append(text(-(y0 + B1) / 2, 22, 'Compression ratio on TensorFlow code (set B)',
    { transform: 'rotate(-90)', 'text-anchor': 'middle', class: 'ink' }));
  axes.append(text(-(P2 + B2) / 2, 22, 'Leave-one-out error',
    { transform: 'rotate(-90)', 'text-anchor': 'middle', class: 'ink' }));
  axes.append(text((L + R) / 2, B2 + 40, 'Compression ratio on PyTorch code (set A)',
    { 'text-anchor': 'middle', class: 'ink' }));
  axes.append(text(L, P2 - 12, 'Leave-one-out error, %: each model predicted by a line fitted on all the others',
    { 'font-weight': 600, class: 'ink' }));
  svg.append(axes);

  // legend
  const LG = 92, LY = 106;
  svg.append(el('g', { 'font-size': 11 },
    el('circle', { class: 'dot', cx: LG, cy: LY, r: 4.5 }),
    text(LG + 12, LY + 4, 'open base model', { class: 'ink2' }),
    el('line', { class: 'fit', x1: LG - 8, x2: LG + 8, y1: LY + 16, y2: LY + 16 }),
    text(LG + 12, LY + 20, 'fitted line', { class: 'ink2' }),
    el('rect', { class: 'band', x: LG - 8, y: LY + 27, width: 16, height: 10 }),
    text(LG + 12, LY + 36, '90% prediction band', { class: 'ink2' })));

  document.getElementById('pilot-chart').append(svg);
})();
