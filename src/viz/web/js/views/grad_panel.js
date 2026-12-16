/**
 * Renders L3 view: grad_panel (layer gradient L2 bars + first-layer diverging heatmap).
 * Diverging palette per visual-spec §6: negative = --dim-h (blue), zero = --surface, positive = --dim-w (orange).
 */

import {
  addLegendRow,
  createFigureShell,
  cssVar,
  drawHWRulers,
  elText,
  svgEl,
} from "../shape.js";

function parseColor(colorStr) {
  const s = colorStr.trim();
  if (s.startsWith("#")) {
    const hex = s.length === 4
      ? `${s[1]}${s[1]}${s[2]}${s[2]}${s[3]}${s[3]}`
      : s.slice(1, 7);
    const num = parseInt(hex, 16);
    return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
  }
  const m = s.match(/(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : [128, 128, 128];
}

function lerpRgb(a, b, t) {
  const k = Math.max(0, Math.min(1, t));
  return [
    Math.round(a[0] + (b[0] - a[0]) * k),
    Math.round(a[1] + (b[1] - a[1]) * k),
    Math.round(a[2] + (b[2] - a[2]) * k),
  ];
}

export function mountGradPanel(host, { trace }) {
  const bw = trace.steps?.backward;
  if (!bw) return () => {};

  const layerGrads = bw.layer_grads || [];
  const first = bw.first_layer_grad;
  const rows = first?.shape?.[0] || 28;
  const cols = first?.shape?.[1] || 28;
  const vals = first?.values || [];
  const absMax = Math.max(1e-12, first?.abs_max || 0);

  const { main, legend, readout, caption } = createFigureShell(
    host,
    first?.scope_note || "热力图是整批样本平均损失对首层权重的导数，不是单张图的重要性图"
  );

  addLegendRow(legend, `H ${rows}`, `首层权重梯度热力图高（0–${rows - 1}）`, "d-h");
  addLegendRow(legend, `W ${cols}`, `首层权重梯度热力图宽（0–${cols - 1}）`, "d-w");
  addLegendRow(legend, "色标", "蓝负橙正：蓝 = 负梯度，底色 = 0，橙 = 正梯度", "d-n");
  addLegendRow(
    legend,
    "总范数",
    bw.grad_clip_norm != null
      ? `${bw.pre_clip_total_norm.toFixed(4)}（裁剪阈值 ${bw.grad_clip_norm}${bw.clipped ? "，已触发" : ""}）`
      : `${bw.pre_clip_total_norm.toFixed(4)}（未启用梯度裁剪）`,
    "d-n"
  );

  const resetReadout = () => {
    readout.replaceChildren();
    readout.appendChild(document.createTextNode("悬停上方各层条形图看梯度范数，悬停下方热力图看 "));
    readout.appendChild(elText("code", first?.slice_label || "grad[row, col]"));
    readout.appendChild(document.createTextNode(" 精确值。"));
  };
  resetReadout();
  legend.appendChild(readout);
  legend.appendChild(caption);

  const dimH = cssVar("--dim-h");
  const dimW = cssVar("--dim-w");
  const frame = cssVar("--pixel-frame");
  const ink = cssVar("--ink");
  const ink2 = cssVar("--ink-2");
  const line = cssVar("--line");
  const muted = cssVar("--muted");
  const surface = cssVar("--surface");
  const fontCode = cssVar("--font-code");

  // 1) Top SVG: per-layer gradient L2 norm bars (limit display cleanly if many layers)
  const displayRows = layerGrads.slice(0, 10);
  const maxNorm = Math.max(
    1e-6,
    bw.grad_clip_norm || 0,
    ...displayRows.map((r) => r.l2_norm)
  );
  const BAR_ROW = 22;
  const barSvgH = 24 + displayRows.length * BAR_ROW + 8;
  const barSvg = svgEl("svg", { viewBox: `0 0 448 ${barSvgH}`, "aria-label": "各层梯度 L2 范数" }, main);

  const barTitle = svgEl("text", { x: 4, y: 14, "font-size": 12, fill: ink2 }, barSvg);
  barTitle.textContent =
    layerGrads.length > displayRows.length
      ? `各层梯度 L2 范数（前 ${displayRows.length} / ${layerGrads.length} 个参数张量）`
      : "各层梯度 L2 范数";

  const BX = 148;
  const BW = 230;
  displayRows.forEach((row, idx) => {
    const y = 24 + idx * BAR_ROW;
    const shortName = row.name.length > 18 ? "…" + row.name.slice(-17) : row.name;
    const nt = svgEl("text", { x: 4, y: y + 13, "font-size": 11, fill: ink2, "font-family": fontCode }, barSvg);
    nt.textContent = shortName;

    const w = (row.l2_norm / maxNorm) * BW;
    const rect = svgEl("rect", { x: BX, y: y + 3, width: Math.max(1.5, w), height: 12, rx: 2, fill: ink2, opacity: 0.65 }, barSvg);

    const vt = svgEl("text", { x: BX + w + 6, y: y + 13, "font-size": 11, fill: ink2, "font-family": fontCode }, barSvg);
    vt.textContent = row.l2_norm.toFixed(4);

    const hit = svgEl("rect", { x: 0, y, width: 448, height: BAR_ROW, fill: "transparent", style: "cursor:pointer" }, barSvg);
    hit.addEventListener("mouseenter", () => {
      rect.setAttribute("fill", ink);
      rect.setAttribute("opacity", "1");
      readout.replaceChildren();
      readout.appendChild(elText("code", `${row.name}.grad`));
      readout.appendChild(document.createTextNode(" ‖g‖₂ = "));
      readout.appendChild(elText("b", row.l2_norm.toFixed(5)));
      readout.appendChild(document.createElement("br"));
      readout.appendChild(document.createTextNode(`max|g| = ${row.max_abs.toFixed(5)} · 参数量 ${row.param_count}`));
    });
    hit.addEventListener("mouseleave", () => {
      rect.setAttribute("fill", ink2);
      rect.setAttribute("opacity", "0.65");
      resetReadout();
    });
  });

  if (bw.grad_clip_norm != null) {
    const cx = BX + (bw.grad_clip_norm / maxNorm) * BW;
    svgEl("line", { x1: cx, y1: 22, x2: cx, y2: barSvgH - 6, stroke: muted, "stroke-width": 1, "stroke-dasharray": "3 3" }, barSvg);
  }

  // 2) Bottom SVG: first-layer gradient diverging heatmap
  if (!first) return () => {};
  const SIDE = rows === 28 ? 280 : 192;
  const OX = 50;
  const OY = 64;
  const hmSvg = svgEl(
    "svg",
    { viewBox: `0 0 ${OX + SIDE + 44} ${OY + SIDE + 60}`, "aria-label": "首层权重梯度热力图" },
    main
  );

  const hmTitle = svgEl("text", { x: OX, y: 14, "font-size": 11, fill: ink2, "font-family": fontCode }, hmSvg);
  hmTitle.textContent = first.slice_label || `${first.param_name}.grad`;

  const rgbNeg = parseColor(dimH);
  const rgbZero = parseColor(surface);
  const rgbPos = parseColor(dimW);

  const fo = svgEl("foreignObject", { x: OX, y: OY, width: SIDE, height: SIDE }, hmSvg);
  const cv = document.createElement("canvas");
  cv.width = SIDE;
  cv.height = SIDE;
  cv.style.cssText = "display:block;width:100%;height:100%;image-rendering:pixelated;";
  const ctx = cv.getContext("2d");
  const cellW = SIDE / cols;
  const cellH = SIDE / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = vals[r * cols + c] ?? 0;
      const t = Math.min(1, Math.abs(v) / absMax);
      const [R, G, B] = v < 0 ? lerpRgb(rgbZero, rgbNeg, t) : lerpRgb(rgbZero, rgbPos, t);
      ctx.fillStyle = `rgb(${R},${G},${B})`;
      ctx.fillRect(Math.floor(c * cellW), Math.floor(r * cellH), Math.ceil(cellW), Math.ceil(cellH));
    }
  }
  fo.appendChild(cv);
  svgEl("rect", { x: OX - 0.5, y: OY - 0.5, width: SIDE + 1, height: SIDE + 1, fill: "none", stroke: frame, "stroke-width": 1 }, hmSvg);

  drawHWRulers(hmSvg, { ox: OX, oy: OY, wPx: SIDE, hPx: SIDE, width: cols, height: rows });

  // Diverging color bar underneath (blue negative -> surface zero -> orange positive)
  const defs = svgEl("defs", {}, hmSvg);
  const lg = svgEl("linearGradient", { id: "grad-div-scale", x1: "0%", y1: "0%", x2: "100%", y2: "0%" }, defs);
  svgEl("stop", { offset: "0%", "stop-color": dimH }, lg);
  svgEl("stop", { offset: "50%", "stop-color": surface }, lg);
  svgEl("stop", { offset: "100%", "stop-color": dimW }, lg);

  const scaleY = OY + SIDE + 28;
  svgEl("rect", { x: OX, y: scaleY, width: SIDE, height: 10, rx: 3, fill: "url(#grad-div-scale)", stroke: line, "stroke-width": 1 }, hmSvg);
  const sNeg = svgEl("text", { x: OX, y: scaleY + 24, "font-size": 11, fill: dimH, "font-family": fontCode }, hmSvg);
  sNeg.textContent = `-${absMax.toFixed(4)} 蓝负`;
  const sZero = svgEl("text", { x: OX + SIDE / 2, y: scaleY + 24, "text-anchor": "middle", "font-size": 11, fill: muted, "font-family": fontCode }, hmSvg);
  sZero.textContent = "0";
  const sPos = svgEl("text", { x: OX + SIDE, y: scaleY + 24, "text-anchor": "end", "font-size": 11, fill: dimW, "font-family": fontCode }, hmSvg);
  sPos.textContent = `+${absMax.toFixed(4)} 橙正`;

  // Hover crosshair on heatmap
  const rBand = svgEl("rect", { x: OX, y: 0, width: SIDE, height: cellH, fill: dimH, opacity: 0 }, hmSvg);
  const cBand = svgEl("rect", { x: 0, y: OY, width: cellW, height: SIDE, fill: dimW, opacity: 0 }, hmSvg);
  const cellBox = svgEl("rect", { x: 0, y: 0, width: cellW, height: cellH, fill: "none", stroke: frame, "stroke-width": 2, opacity: 0 }, hmSvg);

  const hideHm = () => {
    [rBand, cBand, cellBox].forEach((n) => n.setAttribute("opacity", "0"));
  };

  const onMove = (e) => {
    const ctm = hmSvg.getScreenCTM();
    if (!ctm) return;
    const pt = hmSvg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(ctm.inverse());
    const col = Math.floor((p.x - OX) / cellW);
    const row = Math.floor((p.y - OY) / cellH);
    if (row < 0 || row >= rows || col < 0 || col >= cols) {
      hideHm();
      return;
    }
    rBand.setAttribute("y", String(OY + row * cellH));
    rBand.setAttribute("opacity", "0.18");
    cBand.setAttribute("x", String(OX + col * cellW));
    cBand.setAttribute("opacity", "0.18");
    cellBox.setAttribute("x", String(OX + col * cellW));
    cellBox.setAttribute("y", String(OY + row * cellH));
    cellBox.setAttribute("opacity", "1");

    const v = vals[row * cols + col] ?? 0;
    const sign = v >= 0 ? "+" : "";
    readout.replaceChildren();
    const code = document.createElement("code");
    code.appendChild(document.createTextNode("grad["));
    code.appendChild(elText("span", row, "d-h"));
    code.appendChild(document.createTextNode(", "));
    code.appendChild(elText("span", col, "d-w"));
    code.appendChild(document.createTextNode("]"));
    readout.appendChild(code);
    readout.appendChild(document.createTextNode(" = "));
    readout.appendChild(elText("b", `${sign}${v.toFixed(5)}`));
    readout.appendChild(document.createElement("br"));
    readout.appendChild(
      document.createTextNode(
        v > 0 ? "正梯度：更新时该权重倾向减小" : v < 0 ? "负梯度：更新时该权重倾向增大" : "梯度为 0"
      )
    );
  };

  const onLeave = () => {
    hideHm();
    resetReadout();
  };

  hmSvg.addEventListener("mousemove", onMove);
  hmSvg.addEventListener("mouseleave", onLeave);

  return () => {
    hmSvg.removeEventListener("mousemove", onMove);
    hmSvg.removeEventListener("mouseleave", onLeave);
  };
}
