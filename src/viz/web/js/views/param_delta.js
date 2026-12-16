/**
 * Renders L3 view: param_delta (before/after same-batch loss dots + layer ΔW norm bars + max-delta example param).
 */

import { addLegendRow, createFigureShell, cssVar, elText, svgEl } from "../shape.js";

export function mountParamDelta(host, { trace }) {
  const st = trace.steps?.step;
  if (!st) return () => {};

  const before = Number(st.loss_before ?? 0);
  const after = Number(st.loss_after ?? 0);
  const delta = Number(st.loss_delta ?? after - before);
  const layers = st.layer_deltas || [];
  const ex = st.example_param;

  const { main, legend, readout, caption } = createFigureShell(
    host,
    st.replay_note || "固定同一批次和随机掩码复算更新后损失，仅反映单步局部变化"
  );

  addLegendRow(legend, "优化器", st.optimizer || "AdamW", "d-n");
  addLegendRow(legend, "Δloss", `${delta >= 0 ? "+" : ""}${delta.toFixed(4)}（${before.toFixed(4)} → ${after.toFixed(4)}）`, "d-n");
  addLegendRow(legend, "‖ΔW‖₂", `全体参数更新总范数 ${Number(st.total_delta_norm ?? 0).toFixed(4)}`, "d-n");

  const resetReadout = () => {
    readout.replaceChildren();
    if (ex) {
      const coordStr = Array.isArray(ex.coord) ? ex.coord.join(", ") : String(ex.coord ?? "");
      readout.appendChild(document.createTextNode("变化最大的单个参数："));
      readout.appendChild(elText("code", `${ex.name}[${coordStr}]`));
      readout.appendChild(document.createElement("br"));
      readout.appendChild(
        elText(
          "b",
          `${ex.before.toFixed(5)} → ${ex.after.toFixed(5)}（Δ = ${ex.delta >= 0 ? "+" : ""}${ex.delta.toFixed(5)}）`
        )
      );
    } else {
      readout.appendChild(document.createTextNode("悬停下方各层更新量条形图查看 ΔW 与相对变化。"));
    }
  };
  resetReadout();
  legend.appendChild(readout);
  legend.appendChild(caption);

  const ink = cssVar("--ink");
  const ink2 = cssVar("--ink-2");
  const line = cssVar("--line");
  const muted = cssVar("--muted");
  const surface = cssVar("--surface");
  const fontCode = cssVar("--font-code");

  // 1) Top SVG: Before vs After loss two-point plot with connecting line
  const lossSvg = svgEl("svg", { viewBox: "0 0 448 122", "aria-label": "更新前后同批损失对比" }, main);
  const title = svgEl("text", { x: 4, y: 14, "font-size": 12, fill: ink2 }, lossSvg);
  title.textContent = "同批同掩码损失对比（更新前 → 更新后）";

  const LX = 32;
  const RX = 416;
  const Y = 64;
  const lo = Math.max(0, Math.min(before, after) - 0.3);
  const hi = Math.max(before, after) + 0.3;
  const span = Math.max(0.1, hi - lo);
  const xOf = (v) => LX + ((v - lo) / span) * (RX - LX);

  svgEl("line", { x1: LX, y1: Y, x2: RX, y2: Y, stroke: line, "stroke-width": 2 }, lossSvg);
  const xb = xOf(before);
  const xa = xOf(after);

  // Connecting thick segment
  svgEl("line", { x1: xb, y1: Y, x2: xa, y2: Y, stroke: ink, "stroke-width": 4, "stroke-linecap": "round" }, lossSvg);
  // Direction arrowhead toward after
  const dir = xa < xb ? -1 : 1;
  if (Math.abs(xa - xb) > 16) {
    const mx = (xb + xa) / 2;
    svgEl(
      "path",
      { d: `M${mx - dir * 5} ${Y - 5} L${mx + dir * 3} ${Y} L${mx - dir * 5} ${Y + 5}`, fill: "none", stroke: ink, "stroke-width": 2 },
      lossSvg
    );
  }

  // Before point (hollow)
  svgEl("circle", { cx: xb, cy: Y, r: 7, fill: surface, stroke: ink, "stroke-width": 2 }, lossSvg);
  const bLbl = svgEl("text", { x: xb, y: Y - 14, "text-anchor": "middle", "font-size": 11, fill: ink2, "font-family": fontCode }, lossSvg);
  bLbl.textContent = `更新前 ${before.toFixed(4)}`;

  // After point (filled)
  svgEl("circle", { cx: xa, cy: Y, r: 7.5, fill: ink, stroke: surface, "stroke-width": 2 }, lossSvg);
  const aLbl = svgEl("text", { x: xa, y: Y + 24, "text-anchor": "middle", "font-size": 11, "font-weight": 600, fill: ink, "font-family": fontCode }, lossSvg);
  aLbl.textContent = `更新后 ${after.toFixed(4)}`;

  // Delta callout
  const dLbl = svgEl("text", { x: (xb + xa) / 2, y: 112, "text-anchor": "middle", "font-size": 12, fill: ink2, "font-family": fontCode }, lossSvg);
  dLbl.textContent = `Δ = ${delta >= 0 ? "+" : ""}${delta.toFixed(4)}`;

  // 2) Bottom SVG: Layer ΔW L2 norm bars
  const displayLayers = layers.slice(0, 10);
  const maxD = Math.max(1e-8, ...displayLayers.map((r) => r.delta_l2));
  const ROW = 24;
  const barSvgH = 26 + displayLayers.length * ROW + 10;
  const barSvg = svgEl("svg", { viewBox: `0 0 448 ${barSvgH}`, "aria-label": "各层参数更新量" }, main);

  const bTitle = svgEl("text", { x: 4, y: 15, "font-size": 12, fill: ink2 }, barSvg);
  bTitle.textContent =
    layers.length > displayLayers.length
      ? `各层参数更新 ‖ΔW‖₂（前 ${displayLayers.length} / ${layers.length} 个张量）`
      : "各层参数更新 ‖ΔW‖₂";

  const BX = 148;
  const BW = 220;
  displayLayers.forEach((row, idx) => {
    const y = 26 + idx * ROW;
    const shortName = row.name.length > 18 ? "…" + row.name.slice(-17) : row.name;
    const nt = svgEl("text", { x: 4, y: y + 14, "font-size": 11, fill: ink2, "font-family": fontCode }, barSvg);
    nt.textContent = shortName;

    const w = (row.delta_l2 / maxD) * BW;
    const rect = svgEl("rect", { x: BX, y: y + 3, width: Math.max(1.5, w), height: 13, rx: 2, fill: ink2, opacity: 0.65 }, barSvg);
    const vt = svgEl("text", { x: BX + w + 6, y: y + 14, "font-size": 11, fill: ink2, "font-family": fontCode }, barSvg);
    vt.textContent = row.delta_l2.toFixed(4);

    const hit = svgEl("rect", { x: 0, y, width: 448, height: ROW, fill: "transparent", style: "cursor:pointer" }, barSvg);
    hit.addEventListener("mouseenter", () => {
      rect.setAttribute("fill", ink);
      rect.setAttribute("opacity", "1");
      readout.replaceChildren();
      readout.appendChild(elText("code", row.name));
      readout.appendChild(document.createTextNode(" ‖ΔW‖₂ = "));
      readout.appendChild(elText("b", row.delta_l2.toFixed(5)));
      readout.appendChild(document.createElement("br"));
      readout.appendChild(
        document.createTextNode(
          `原权重范数 ‖W‖₂ = ${row.weight_l2.toFixed(4)} · 相对变化 ${(row.rel_change * 100).toFixed(2)}%`
        )
      );
    });
    hit.addEventListener("mouseleave", () => {
      rect.setAttribute("fill", ink2);
      rect.setAttribute("opacity", "0.65");
      resetReadout();
    });
  });

  // Neutral baseline line
  svgEl("line", { x1: BX, y1: 24, x2: BX, y2: barSvgH - 8, stroke: muted, "stroke-width": 1 }, barSvg);

  return () => {};
}
