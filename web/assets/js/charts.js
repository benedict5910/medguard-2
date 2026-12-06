// SVG chart primitives drawn at the container's real width (re-drawn on resize) so text never scales.
// Conventions: thin marks, recessive grid, one y-axis, legend for >= 2 series, hover tooltips on every mark.
import { esc, fmt, pct, showTip, hideTip, clamp } from "./lib.js";

export const SERIES = ["var(--s-1)", "var(--s-2)", "var(--s-3)"];

export function mount(el, draw) {
  let w = 0, raf = 0;
  const render = () => {
    const nw = Math.floor(el.clientWidth);
    if (!nw || nw === w) return;
    w = nw; el.innerHTML = draw(w); wire(el);
  };
  const ro = new ResizeObserver(() => { cancelAnimationFrame(raf); raf = requestAnimationFrame(render); });
  ro.observe(el); render();
  return { redraw: () => { w = 0; render(); }, disconnect: () => ro.disconnect() };
}

// pointer tooltips for elements carrying data-t (html) or line charts carrying data-line
function wire(el) {
  el.querySelectorAll("svg[data-line]").forEach(svg => {
    const spec = JSON.parse(svg.dataset.line);
    const hair = svg.querySelector(".crosshair");
    const dots = svg.querySelectorAll(".hdot");
    svg.addEventListener("pointermove", e => {
      const r = svg.getBoundingClientRect();
      const px = (e.clientX - r.left) * (spec.W / r.width);
      if (px < spec.L || px > spec.W - spec.R) { hideTip(); hair.style.opacity = 0; dots.forEach(d => d.style.opacity = 0); return; }
      const xv = spec.x0 + (px - spec.L) / (spec.W - spec.L - spec.R) * (spec.x1 - spec.x0);
      let rows = "", hx = null;
      spec.series.forEach((s, i) => {
        if (!s.pts.length) return;
        let best = s.pts[0];
        for (const p of s.pts) if (Math.abs(p[0] - xv) < Math.abs(best[0] - xv)) best = p;
        const cx = spec.L + (best[0] - spec.x0) / (spec.x1 - spec.x0) * (spec.W - spec.L - spec.R);
        const cy = spec.T + (1 - (best[1] - spec.y0) / (spec.y1 - spec.y0)) * (spec.H - spec.T - spec.B);
        if (hx === null) hx = cx;
        const d = dots[i]; if (d) { d.setAttribute("cx", cx); d.setAttribute("cy", cy); d.style.opacity = 1; }
        rows += `<div class="tt-row"><span><i class="sw" style="background:${s.color}"></i>${esc(s.name)}</span><b>${fmt(best[1], spec.yd)}</b></div>`;
      });
      hair.setAttribute("x1", hx); hair.setAttribute("x2", hx); hair.style.opacity = 1;
      showTip(`<div style="margin-bottom:4px;color:var(--text-2)">${esc(spec.xl)} ≈ ${fmt(xv, spec.xd)}</div>${rows}`, e.clientX, e.clientY);
    });
    svg.addEventListener("pointerleave", () => { hideTip(); hair.style.opacity = 0; dots.forEach(d => d.style.opacity = 0); });
  });
  el.querySelectorAll("[data-t]").forEach(m => {
    m.addEventListener("pointermove", e => showTip(m.dataset.t, e.clientX, e.clientY));
    m.addEventListener("pointerleave", hideTip);
  });
}

const ticks = (lo, hi, n = 5) => Array.from({ length: n }, (_, i) => lo + (hi - lo) * i / (n - 1));

// Horizontal bars with optional ±sd whiskers. rows: [{label, v, sd, color, hl, tip}]
export function hbar(rows, { lo = 0, hi = 1, n = 5, digits = 3, labelW = 220, fmtV = v => fmt(v, digits) } = {}) {
  return W => {
    const lw = Math.min(labelW, W * 0.42), R = 52, rowH = 26, H = rows.length * rowH + 26;
    const x = v => lw + (W - lw - R) * (clamp(v, lo, hi) - lo) / (hi - lo);
    let g = `<g class="grid">${ticks(lo, hi, n).map(t => `<line x1="${x(t)}" x2="${x(t)}" y1="0" y2="${H - 22}"/>`).join("")}</g>`;
    g += ticks(lo, hi, n).map(t => `<text x="${x(t)}" y="${H - 6}" text-anchor="middle">${+t.toFixed(3)}</text>`).join("");
    rows.forEach((r, i) => {
      const y = i * rowH + 5, bw = Math.max(1, x(r.v) - lw);
      const label = r.label.length > 34 && lw < 200 ? r.label.slice(0, 32) + "…" : r.label;
      g += `<text x="${lw - 10}" y="${y + 12}" text-anchor="end" class="${r.hl ? "lbl" : ""}">${esc(label)}</text>`;
      g += `<rect class="mark dim-able" x="${lw}" y="${y + 1}" width="${bw}" height="14" rx="3" fill="${r.color || "var(--text-3)"}" data-t="${esc(r.tip || `<b>${esc(r.label)}</b><br>${fmtV(r.v)}${r.sd ? " ± " + fmt(r.sd, digits) : ""}`)}"/>`;
      if (r.sd) g += `<line x1="${x(r.v - r.sd)}" x2="${x(r.v + r.sd)}" y1="${y + 8}" y2="${y + 8}" stroke="var(--text)" stroke-opacity=".55" stroke-width="1.25"/>`;
      g += `<text x="${x(r.v + (r.sd || 0)) + 6}" y="${y + 12}" class="${r.hl ? "lbl" : ""}">${fmtV(r.v)}</text>`;
    });
    return `<svg class="chart" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img">${g}</svg>`;
  };
}

// Multi-series line chart with crosshair tooltip. series: [{name, color, pts:[[x,y]], dash, markers}]
export function line(series, { xl = "", yl = "", x0 = 0, x1 = 1, y0 = 0, y1 = 1, xd = 2, yd = 3, diag = false, H = 300, refs = [] } = {}) {
  return W => {
    const L = 48, R = 14, T = 12, B = 40;
    const x = v => L + (W - L - R) * (v - x0) / (x1 - x0), y = v => T + (H - T - B) * (1 - (v - y0) / (y1 - y0));
    let g = `<g class="grid">${ticks(y0, y1).map(t => `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/>`).join("")}</g>`;
    g += ticks(y0, y1).map(t => `<text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${+t.toFixed(2)}</text>`).join("");
    g += ticks(x0, x1).map(t => `<text x="${x(t)}" y="${H - B + 16}" text-anchor="middle">${+t.toFixed(2)}</text>`).join("");
    g += `<line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/>`;
    if (diag) g += `<line x1="${x(x0)}" y1="${y(y0)}" x2="${x(x1)}" y2="${y(y1)}" stroke="var(--axis)" stroke-dasharray="4 4"/>`;
    // A reference line whose right-hand neighbour is close puts its label on the left side, so the pair reads "a | b".
    const rs = [...refs].sort((a, b) => a.x - b.x);
    rs.forEach((r, i) => {
      const flip = (rs[i + 1] && x(rs[i + 1].x) - x(r.x) < 90) || x(r.x) > W - R - 70;
      g += `<line x1="${x(r.x)}" x2="${x(r.x)}" y1="${T}" y2="${H - B}" stroke="${r.color || "var(--text-3)"}" stroke-dasharray="3 3"/><text x="${x(r.x) + (flip ? -5 : 5)}" y="${T + 10}" text-anchor="${flip ? "end" : "start"}" style="fill:${r.color || "var(--text-3)"}">${esc(r.label)}</text>`;
    });
    for (const s of [...series].reverse()) {
      const pts = s.pts.filter(p => p[1] !== null && Number.isFinite(p[1]));
      g += `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" ${s.dash ? 'stroke-dasharray="5 4"' : ""} points="${pts.map(p => x(p[0]).toFixed(1) + "," + y(clamp(p[1], y0, y1)).toFixed(1)).join(" ")}"/>`;
      if (s.markers) for (const p of pts) g += `<circle cx="${x(p[0])}" cy="${y(p[1])}" r="4" fill="${s.color}" stroke="var(--chart-surface)" stroke-width="2"/>`;
    }
    g += `<line class="crosshair" x1="0" x2="0" y1="${T}" y2="${H - B}" style="opacity:0"/>`;
    g += series.map(s => `<circle class="hdot" r="4.5" fill="${s.color}" stroke="var(--chart-surface)" stroke-width="2" style="opacity:0"/>`).join("");
    g += `<text class="ax-title" x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">${esc(xl)}</text>`;
    g += `<text class="ax-title" transform="translate(12 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${esc(yl)}</text>`;
    const spec = { W, H, L, R, T, B, x0, x1, y0, y1, xl, xd, yd, series: series.map(s => ({ name: s.name, color: s.color, pts: s.pts.filter(p => p[1] !== null) })) };
    return `<svg class="chart" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" data-line='${esc(JSON.stringify(spec))}' role="img" aria-label="${esc(yl)} versus ${esc(xl)}">${g}</svg>`;
  };
}
export const legend = items => `<div class="legend">${items.map(i => `<span><i class="${i.kind || ""}" style="--c:${i.color}"></i>${esc(i.name)}</span>`).join("")}</div>`;

// Grouped vertical bars: groups [{label, values:[{name,color,v,n,count,tip}]}], value as rate in [0,1]
export function grouped(groups, { H = 240, y1 = 1, asPct = true, digits = 0 } = {}) {
  return W => {
    const L = 40, R = 8, T = 18, B = 46;
    const k = groups[0]?.values.length || 1, gw = (W - L - R) / groups.length;
    const bw = Math.min(30, (gw - 18) / k), gap = 3;
    const y = v => T + (H - T - B) * (1 - clamp(v, 0, y1) / y1);
    let g = `<g class="grid">${ticks(0, y1).map(t => `<line x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/>`).join("")}</g>`;
    g += ticks(0, y1).map(t => `<text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${asPct ? Math.round(t * 100) + "%" : +t.toFixed(2)}</text>`).join("");
    g += `<line class="axis" x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}"/>`;
    groups.forEach((gr, gi) => {
      const cx = L + gw * gi + gw / 2, start = cx - (k * bw + (k - 1) * gap) / 2;
      gr.values.forEach((v, i) => {
        const bx = start + i * (bw + gap), vv = v.v ?? 0, top = y(vv), h = Math.max(vv > 0 ? 2 : 0, y(0) - top);
        const label = v.v === null || v.v === undefined ? "n/a" : asPct ? (100 * vv).toFixed(digits) + "%" : fmt(vv, 2);
        g += `<path class="mark dim-able" d="M${bx},${y(0)} v${-Math.max(0, h - 3)} q0,-3 3,-3 h${bw - 6} q3,0 3,3 v${Math.max(0, h - 3)} z" fill="${v.color}" data-t="${esc(v.tip || `<b>${esc(v.name)}</b> · ${esc(gr.label)}<br>${label}${v.count !== undefined ? ` (${v.count}/${v.n})` : ""}`)}"/>`;
        if (label.length * 6.2 <= bw + gap) g += `<text x="${bx + bw / 2}" y="${top - 5}" text-anchor="middle" style="font-size:10px;fill:var(--text)">${label}</text>`;
      });
      const words = gr.label.split(" "), lines = [];
      for (const w of words) { if (lines.length && (lines[lines.length - 1] + " " + w).length <= Math.max(10, gw / 7)) lines[lines.length - 1] += " " + w; else lines.push(w); }
      lines.slice(0, 2).forEach((ln, li) => g += `<text x="${cx}" y="${H - B + 16 + li * 13}" text-anchor="middle">${esc(ln)}</text>`);
    });
    return `<svg class="chart" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img">${g}</svg>`;
  };
}

// 100% stacked horizontal bars for accept / abstain / reject shares. rows [{label, a, b, r, n}]
export function decisionStack(rows, { labelW = 190 } = {}) {
  return W => {
    const lw = Math.min(labelW, W * .38), R = 8, rowH = 26, H = rows.length * rowH + 4;
    const span = W - lw - R;
    let g = "";
    rows.forEach((r, i) => {
      const y = i * rowH + 4;
      g += `<text x="${lw - 10}" y="${y + 13}" text-anchor="end">${esc(r.label)}</text>`;
      let x = lw;
      for (const [k, col, name] of [["a", "var(--ok)", "ACCEPT"], ["b", "var(--warn)", "ABSTAIN"], ["r", "var(--bad)", "REJECT"]]) {
        const w = span * (r[k] || 0);
        if (w > 0) g += `<rect class="mark" x="${x + (x > lw ? 1 : 0)}" y="${y}" width="${Math.max(0, w - (x > lw ? 1 : 0))}" height="17" rx="2" fill="${col}" fill-opacity=".85" data-t="${esc(`<b>${esc(r.label)}</b><br>${name} ${pct(r[k], 0)}${r.n ? ` of ${r.n}` : ""}`)}"/>`;
        if (w > 34) g += `<text x="${x + w / 2}" y="${y + 12.5}" text-anchor="middle" style="fill:#0b0b0b;font-weight:600;font-size:10.5px;pointer-events:none">${Math.round(100 * r[k])}%</text>`;
        x += w;
      }
    });
    return `<svg class="chart" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img">${g}</svg>`;
  };
}

// Confusion-style heat grid (HTML). cells: rows x cols numbers; shade by row share.
export function heatGrid(rowLabels, colLabels, cells, { corner = "" } = {}) {
  const cols = colLabels.length;
  let h = `<div class="heat" style="grid-template-columns: minmax(96px, auto) repeat(${cols}, minmax(0, 1fr))"><div class="h">${esc(corner)}</div>`;
  h += colLabels.map(c => `<div class="h c-center">${esc(c)}</div>`).join("");
  cells.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0) || 1;
    h += `<div class="h">${esc(rowLabels[i])}</div>`;
    h += row.map((v, j) => `<div class="c" style="background:color-mix(in srgb, var(--s-1) ${Math.round(8 + 62 * v / tot)}%, var(--surface-2))" data-tip="${esc(`<b>${esc(rowLabels[i])} → ${esc(colLabels[j])}</b><br>${v} (${pct(v / tot, 1)} of row)`)}">${v}</div>`).join("");
  });
  return h + "</div>";
}
