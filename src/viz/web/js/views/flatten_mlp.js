/**
 * Renders L3 view: flatten_mlp (Lab 02 784-dim segmented strip linked to 28x28 image + 256-dim ReLU bars).
 */

import {
  addLegendRow,
  createFigureShell,
  cssVar,
  elText,
  paintGrayToCanvas,
  svgEl,
} from "../shape.js";

export function mountFlattenMlp(host, { node, trace }) {
  const fwd = trace.steps?.forward;
  const mlp = fwd?.mlp;
  const raw = trace.steps?.raw;
  const pos = trace.sample?.selected_pos ?? 0;
  if (!mlp) return () => {};

  const flat = mlp.flat || [];
  const hidden = mlp.hidden || [];
  const activePct = ((mlp.active_ratio ?? 0) * 100).toFixed(1);

  const { main, legend, readout, caption } = createFigureShell(
    host,
    node.L3_view?.caption || "选中样本的 784 维展平条（28 行分段）与 256 维 ReLU 激活"
  );

  addLegendRow(legend, "H 28", "展平条纵向 28 段，对应原图第 0–27 行", "d-h");
  addLegendRow(legend, "W 28", "每段内 28 格，对应原图第 0–27 列", "d-w");
  addLegendRow(legend, "D 784", "展平向量长度 28 × 28 = 784（中性特征维）", "d-n");
  addLegendRow(legend, "D 256", `隐藏层 ReLU 后非零占比 ${activePct}%`, "d-n");

  const resetReadout = () => {
    readout.replaceChildren(
      document.createTextNode("悬停 784 展平条或左侧原图看像素对应关系；悬停下方 256 柱看隐藏单元激活。")
    );
  };
  resetReadout();
  legend.appendChild(readout);
  legend.appendChild(caption);

  const svg = svgEl("svg", { viewBox: "0 0 468 416", "aria-label": "展平与隐藏层激活" }, main);
  const dimH = cssVar("--dim-h");
  const dimW = cssVar("--dim-w");
  const frame = cssVar("--pixel-frame");
  const ink = cssVar("--ink");
  const ink2 = cssVar("--ink-2");
  const line = cssVar("--line");
  const muted = cssVar("--muted");
  const fontCode = cssVar("--font-code");

  // 1) Mini 28x28 source image on top-left
  const MINI_X = 24;
  const MINI_Y = 34;
  const MINI_S = 84; // 3px per pixel
  const foMini = svgEl("foreignObject", { x: MINI_X, y: MINI_Y, width: MINI_S, height: MINI_S }, svg);
  const cvMini = document.createElement("canvas");
  cvMini.width = MINI_S;
  cvMini.height = MINI_S;
  cvMini.style.cssText = "display:block;width:100%;height:100%;image-rendering:pixelated;";
  if (Array.isArray(raw?.matrix)) {
    paintGrayToCanvas(cvMini, raw.matrix, 28, 28);
  }
  foMini.appendChild(cvMini);
  svgEl("rect", { x: MINI_X - 0.5, y: MINI_Y - 0.5, width: MINI_S + 1, height: MINI_S + 1, fill: "none", stroke: frame, "stroke-width": 1 }, svg);
  const miniTitle = svgEl("text", { x: MINI_X, y: 18, "font-size": 12, fill: ink2 }, svg);
  miniTitle.textContent = "原图 28×28";
  const miniW = svgEl("text", { x: MINI_X + MINI_S / 2, y: MINI_Y + MINI_S + 14, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: dimW, "font-family": fontCode }, svg);
  miniW.textContent = "W";
  const miniH = svgEl("text", { x: MINI_X - 10, y: MINI_Y + MINI_S / 2 + 4, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: dimH, "font-family": fontCode }, svg);
  miniH.textContent = "H";

  // 2) 784 segmented strip (28 segments × 28 cells, 1px gap between segments)
  const STRIP_X = 148;
  const STRIP_Y = 34;
  const CELL_W = 10;
  const SEG_H = 5;
  const SEG_GAP = 1;
  const STRIP_W = 28 * CELL_W; // 280
  const STRIP_H = 28 * (SEG_H + SEG_GAP) - SEG_GAP; // 167

  const stripTitle = svgEl("text", { x: STRIP_X, y: 14, "font-size": 12, fill: ink2 }, svg);
  stripTitle.textContent = "flat (784,) · 28 行首尾拼接";

  // W ruler above strip
  svgEl("line", { x1: STRIP_X, y1: STRIP_Y - 6, x2: STRIP_X + STRIP_W, y2: STRIP_Y - 6, stroke: dimW, "stroke-width": 1.6 }, svg);
  for (const c of [0, 7, 14, 21, 27]) {
    const x = STRIP_X + c * CELL_W + CELL_W / 2;
    const t = svgEl("text", { x, y: STRIP_Y - 10, "text-anchor": "middle", "font-size": 11, fill: dimW, "font-family": fontCode }, svg);
    t.textContent = String(c);
  }
  const swLbl = svgEl("text", { x: STRIP_X + STRIP_W + 6, y: STRIP_Y - 2, "font-size": 12, "font-weight": 600, fill: dimW, "font-family": fontCode }, svg);
  swLbl.textContent = "W";

  // H ruler left of strip
  svgEl("line", { x1: STRIP_X - 8, y1: STRIP_Y, x2: STRIP_X - 8, y2: STRIP_Y + STRIP_H, stroke: dimH, "stroke-width": 1.6 }, svg);
  for (const r of [0, 7, 14, 21, 27]) {
    const y = STRIP_Y + r * (SEG_H + SEG_GAP) + SEG_H / 2 + 3;
    const t = svgEl("text", { x: STRIP_X - 13, y, "text-anchor": "end", "font-size": 11, fill: dimH, "font-family": fontCode }, svg);
    t.textContent = String(r);
  }
  const shLbl = svgEl("text", { x: STRIP_X - 8, y: STRIP_Y + STRIP_H + 14, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: dimH, "font-family": fontCode }, svg);
  shLbl.textContent = "H";

  // Paint 784 strip onto canvas inside foreignObject for crisp performance
  const foStrip = svgEl("foreignObject", { x: STRIP_X, y: STRIP_Y, width: STRIP_W, height: STRIP_H }, svg);
  const cvStrip = document.createElement("canvas");
  cvStrip.width = STRIP_W;
  cvStrip.height = STRIP_H;
  cvStrip.style.cssText = "display:block;width:100%;height:100%;image-rendering:pixelated;";
  const sctx = cvStrip.getContext("2d");
  sctx.fillStyle = cssVar("--surface");
  sctx.fillRect(0, 0, STRIP_W, STRIP_H);
  for (let r = 0; r < 28; r++) {
    const y = r * (SEG_H + SEG_GAP);
    for (let c = 0; c < 28; c++) {
      const val = flat[r * 28 + c] ?? -1;
      const g = Math.max(0, Math.min(255, Math.round(((val + 1) / 2) * 255)));
      sctx.fillStyle = `rgb(${g},${g},${g})`;
      sctx.fillRect(c * CELL_W, y, CELL_W, SEG_H);
    }
  }
  foStrip.appendChild(cvStrip);
  svgEl("rect", { x: STRIP_X - 0.5, y: STRIP_Y - 0.5, width: STRIP_W + 1, height: STRIP_H + 1, fill: "none", stroke: line, "stroke-width": 1 }, svg);

  // Linked highlight markers on mini image & strip
  const miniRowBand = svgEl("rect", { x: MINI_X, y: 0, width: MINI_S, height: 3, fill: dimH, opacity: 0 }, svg);
  const miniColBand = svgEl("rect", { x: 0, y: MINI_Y, width: 3, height: MINI_S, fill: dimW, opacity: 0 }, svg);
  const stripRowBand = svgEl("rect", { x: STRIP_X, y: 0, width: STRIP_W, height: SEG_H, fill: dimH, opacity: 0 }, svg);
  const stripCellBox = svgEl("rect", { x: 0, y: 0, width: CELL_W, height: SEG_H, fill: "none", stroke: frame, "stroke-width": 1.8, opacity: 0 }, svg);

  // 3) 256-dim hidden activation bars at bottom
  const HID_X = 24;
  const HID_Y = 256;
  const HID_W = 416;
  const HID_H = 114;
  const maxAct = Math.max(0.01, ...hidden);

  const hidTitle = svgEl("text", { x: HID_X, y: HID_Y - 12, "font-size": 12, fill: ink2 }, svg);
  hidTitle.textContent = `hidden (256,) · ReLU 后非零 ${activePct}%`;

  // Baseline
  svgEl("line", { x1: HID_X, y1: HID_Y + HID_H, x2: HID_X + HID_W, y2: HID_Y + HID_H, stroke: line, "stroke-width": 1 }, svg);
  const barStep = HID_W / Math.max(1, hidden.length);
  const barRects = [];
  hidden.forEach((v, u) => {
    const bh = (Math.max(0, v) / maxAct) * (HID_H - 6);
    const rect = svgEl(
      "rect",
      {
        x: HID_X + u * barStep,
        y: HID_Y + HID_H - bh,
        width: Math.max(1, barStep - 0.3),
        height: Math.max(bh, 0.5),
        fill: v > 0 ? ink2 : line,
        opacity: v > 0 ? 0.72 : 0.45,
      },
      svg
    );
    barRects.push(rect);
  });

  // Neutral D ticks for 0..255
  for (const u of [0, 64, 128, 192, 255]) {
    const x = HID_X + (u + 0.5) * barStep;
    svgEl("line", { x1: x, y1: HID_Y + HID_H, x2: x, y2: HID_Y + HID_H + 5, stroke: muted, "stroke-width": 1 }, svg);
    const t = svgEl("text", { x, y: HID_Y + HID_H + 17, "text-anchor": "middle", "font-size": 11, fill: muted, "font-family": fontCode }, svg);
    t.textContent = String(u);
  }
  const dLbl = svgEl("text", { x: HID_X + HID_W + 6, y: HID_Y + HID_H + 4, "font-size": 12, "font-weight": 600, fill: ink2, "font-family": fontCode }, svg);
  dLbl.textContent = "D";

  const hidCursor = svgEl("rect", { x: 0, y: HID_Y, width: Math.max(2, barStep), height: HID_H, fill: ink, opacity: 0 }, svg);

  const clearHover = () => {
    [miniRowBand, miniColBand, stripRowBand, stripCellBox, hidCursor].forEach((n) => n.setAttribute("opacity", "0"));
  };

  const showPixel = (r, c) => {
    clearHover();
    const j = r * 28 + c;
    const val = flat[j] ?? 0;

    miniRowBand.setAttribute("y", String(MINI_Y + r * 3));
    miniRowBand.setAttribute("opacity", "0.28");
    miniColBand.setAttribute("x", String(MINI_X + c * 3));
    miniColBand.setAttribute("opacity", "0.28");

    stripRowBand.setAttribute("y", String(STRIP_Y + r * (SEG_H + SEG_GAP)));
    stripRowBand.setAttribute("opacity", "0.22");
    stripCellBox.setAttribute("x", String(STRIP_X + c * CELL_W));
    stripCellBox.setAttribute("y", String(STRIP_Y + r * (SEG_H + SEG_GAP)));
    stripCellBox.setAttribute("opacity", "1");

    readout.replaceChildren();
    const code = document.createElement("code");
    code.appendChild(document.createTextNode("flat["));
    code.appendChild(elText("span", j, "d-n"));
    code.appendChild(document.createTextNode("] = img["));
    code.appendChild(elText("span", r, "d-h"));
    code.appendChild(document.createTextNode(", "));
    code.appendChild(elText("span", c, "d-w"));
    code.appendChild(document.createTextNode("]"));
    readout.appendChild(code);
    readout.appendChild(document.createTextNode(" = "));
    readout.appendChild(elText("b", val.toFixed(3)));
    readout.appendChild(document.createElement("br"));
    readout.appendChild(document.createTextNode(`${j} = ${r} × 28 + ${c}（按行首尾拼接）`));
  };

  const onMove = (e) => {
    const ctm = svg.getScreenCTM();
    if (!ctm) return;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(ctm.inverse());

    // Hovering mini image
    if (p.x >= MINI_X && p.x < MINI_X + MINI_S && p.y >= MINI_Y && p.y < MINI_Y + MINI_S) {
      const c = Math.min(27, Math.floor((p.x - MINI_X) / 3));
      const r = Math.min(27, Math.floor((p.y - MINI_Y) / 3));
      showPixel(r, c);
      return;
    }

    // Hovering 784 strip
    if (p.x >= STRIP_X && p.x < STRIP_X + STRIP_W && p.y >= STRIP_Y && p.y < STRIP_Y + STRIP_H) {
      const c = Math.min(27, Math.floor((p.x - STRIP_X) / CELL_W));
      const r = Math.min(27, Math.floor((p.y - STRIP_Y) / (SEG_H + SEG_GAP)));
      showPixel(r, c);
      return;
    }

    // Hovering 256 hidden bars
    if (p.x >= HID_X && p.x < HID_X + HID_W && p.y >= HID_Y && p.y <= HID_Y + HID_H) {
      clearHover();
      const u = Math.min(hidden.length - 1, Math.max(0, Math.floor((p.x - HID_X) / barStep)));
      const v = hidden[u] ?? 0;
      hidCursor.setAttribute("x", String(HID_X + u * barStep));
      hidCursor.setAttribute("opacity", "0.22");

      readout.replaceChildren();
      const code = document.createElement("code");
      code.appendChild(document.createTextNode("hidden["));
      code.appendChild(elText("span", pos, "d-b"));
      code.appendChild(document.createTextNode(", "));
      code.appendChild(elText("span", u, "d-n"));
      code.appendChild(document.createTextNode("]"));
      readout.appendChild(code);
      readout.appendChild(document.createTextNode(" = "));
      readout.appendChild(elText("b", v.toFixed(3)));
      readout.appendChild(document.createElement("br"));
      readout.appendChild(
        document.createTextNode(v === 0 ? "该隐藏单元被 ReLU 截断为 0" : "经过 Linear + ReLU 后的正激活值")
      );
      return;
    }

    clearHover();
  };

  const onLeave = () => {
    clearHover();
    resetReadout();
  };

  svg.addEventListener("mousemove", onMove);
  svg.addEventListener("mouseleave", onLeave);

  return () => {
    svg.removeEventListener("mousemove", onMove);
    svg.removeEventListener("mouseleave", onLeave);
  };
}
