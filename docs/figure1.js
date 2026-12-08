// Figure 1: pretraining loss over time at Anthropic and at OpenAI, redrawn from Anthropic's post as two panels that
// follow the page's light and dark colors. Data: window.FIGURE1, in docs/figure1-data.js.
(function () {
  const { xmin, xmax, panels } = window.FIGURE1;
  const W = 460, H = 300, L = 46, R = 452, T = 10, B = 256;
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    for (const c of children) node.append(c);
    return node;
  };
  const text = (x, y, s, attrs = {}) => el('text', { x, y, ...attrs }, s);
  const div = (cls, ...children) => {
    const node = document.createElement('div');
    node.className = cls;
    node.append(...children);
    return node;
  };

  // one mark per series style; `hatch` is the id of the panel's stripe pattern
  const mark = (style, x, y, hatch) => {
    if (style === 'ring') {
      return el('g', {}, el('circle', { class: 'f1-ring', cx: x, cy: y, r: 5.2 }),
        el('circle', { class: 'f1-ring', cx: x, cy: y, r: 2.9 }));
    }
    if (style === 'clay-hatch') return el('circle', { class: 'f1-dot', cx: x, cy: y, r: 4.2, fill: `url(#${hatch})` });
    return el('circle', { class: `f1-dot ${style === 'gray-line' ? 'f1-gray' : 'f1-clay'}`, cx: x, cy: y, r: 4.2 });
  };
  const stripes = id => el('defs', {},
    el('pattern', { id, width: 3, height: 3, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(-45)' },
      el('rect', { class: 'f1-clay', width: 3, height: 3 }),
      el('line', { class: 'f1-stripe', x1: 0, x2: 3, y1: 0.5, y2: 0.5 })));

  const draw = (panel, k) => {
    const hatch = `f1-hatch-${k}`;
    const X = t => L + (t - xmin) / (xmax - xmin) * (R - L);
    const Y = v => B - Math.log(v / panel.ymin) / Math.log(panel.ymax / panel.ymin) * (B - T);
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'font-size': 11,
      'aria-label': `${panel.title}: ${panel.subtitle.toLowerCase()}` }, stripes(hatch));

    const grid = el('g', { class: 'grid' });
    for (const v of panel.ticks) {
      grid.append(el('line', { x1: L, x2: R, y1: Y(v), y2: Y(v) }));
      svg.append(text(L - 7, Y(v) + 4, v.toFixed(2), { 'text-anchor': 'end', class: 'ink2' }));
    }
    svg.append(grid, el('line', { class: 'axis', x1: L, x2: L, y1: T, y2: B }),
      el('line', { class: 'axis', x1: L, x2: R, y1: B, y2: B }));
    for (let year = Math.ceil(xmin); year <= xmax; year++) {
      svg.append(text(X(year), B + 16, year, { 'text-anchor': 'middle', class: 'ink2' }));
    }
    svg.append(text((L + R) / 2, H - 6, panel.xlabel, { 'text-anchor': 'middle', class: 'ink2' }),
      text(-(T + B) / 2, 10, panel.ylabel, { transform: 'rotate(-90)', 'text-anchor': 'middle', class: 'ink2' }));

    for (const s of panel.series) {
      if (!s.style.endsWith('-line')) continue;
      svg.append(el('polyline', { class: `f1-line ${s.style === 'gray-line' ? 'f1-gray' : 'f1-clay'}`,
        points: s.points.map(p => `${X(p.t).toFixed(1)},${Y(p.loss).toFixed(1)}`).join(' ') }));
    }
    const names = el('g', { 'font-size': 10.5 });
    for (const s of panel.series) {
      for (const p of s.points) {
        const x = X(p.t), y = Y(p.loss);
        const m = mark(s.style, x, y, hatch);
        m.append(el('title', {}, `${p.name}: ${p.loss.toFixed(3)}, ${p.date} (${s.name})`));
        svg.append(m);
        const where = panel.labels[p.name];
        if (!where) continue;
        const side = where.split('-')[1];
        names.append(text(x + (side === 'left' ? 8 : side === 'right' ? -8 : 0), y + (where.startsWith('above') ? -9 : 17),
          p.name, { class: 'ink f1-name', 'text-anchor': side === 'left' ? 'end' : side === 'right' ? 'start' : 'middle' }));
      }
    }
    svg.append(names);

    const title = div('f1-head', div('f1-title', panel.title), div('f1-sub', panel.subtitle));
    const legend = div('f1-legend');
    for (const s of panel.series) {
      const sw = el('svg', { viewBox: '0 0 14 14', width: 14, height: 14, 'aria-hidden': 'true' }, mark(s.style, 7, 7, hatch));
      legend.append(div('f1-key', sw, s.name));
    }
    return div('f1-panel', title, legend, svg);
  };

  document.getElementById('figure1').append(...panels.map(draw));
})();
