/**
 * Renders L3 view: probe_view (capsule nodes via POST /api/probe, explicitly tagged「独立样例」).
 */

import { addLegendRow, createFigureShell, cssVar, elText, svgEl } from "../shape.js";

const BAR_IMAGE_PATTERNS = ["连续反传两次", "按键指令数", "类别概率", "梯度范数和参数更新量"];

function isRedundantBarImage(img, hasBars) {
  if (!hasBars || !img?.label) return false;
  return BAR_IMAGE_PATTERNS.some((kw) => img.label.includes(kw));
}

export function mountProbeView(host, { node, probe }) {
  if (!probe) return () => {};

  const sourceMap = {
    learner: "独立样例 · 学习者代码",
    solution: "独立样例 · 参考实现",
    builtin: "独立样例 · 内建参考",
  };
  const badgeText = sourceMap[probe.source_used] || "独立样例";

  const { main, legend, readout, caption } = createFigureShell(
    host,
    node.L3_view?.caption || probe.message || "独立样例数据（不与主轴追踪样本联动）"
  );

  const tensors = Array.isArray(probe.tensors) ? probe.tensors : [];
  const bars = Array.isArray(probe.bars) ? probe.bars : [];
  const images = (Array.isArray(probe.images) ? probe.images : []).filter(
    (img) => !isRedundantBarImage(img, bars.length > 0)
  );

  // Legend lists returned tensor shapes
  tensors.slice(0, 5).forEach((t) => {
    addLegendRow(legend, t.dtype || "tensor", `${t.name} ${t.shape}`, "d-n");
  });
  if (tensors.length === 0) {
    addLegendRow(legend, "样例", badgeText, "d-n");
  }

  const resetReadout = () => {
    readout.replaceChildren(
      document.createTextNode(probe.message || "悬停下方柱状图或张量摘要查看详细统计数值。")
    );
  };
  resetReadout();
  legend.appendChild(readout);
  legend.appendChild(caption);

  // Monochrome badge
  const badge = document.createElement("div");
  badge.className = "probe-badge";
  badge.textContent = badgeText;
  main.appendChild(badge);

  // Real images from probe (if any)
  if (images.length > 0) {
    const gallery = document.createElement("div");
    gallery.className = "probe-gallery";
    images.forEach((item) => {
      const fig = document.createElement("figure");
      fig.className = "probe-item";
      const img = document.createElement("img");
      img.className = "probe-img";
      img.src = item.data_url;
      img.alt = item.label || "独立样例图";
      fig.appendChild(img);
      if (item.label) {
        const cap = document.createElement("figcaption");
        cap.textContent = item.label;
        fig.appendChild(cap);
      }
      gallery.appendChild(fig);
    });
    main.appendChild(gallery);
  }

  // Monochrome SVG bars (if probe returns bars)
  if (bars.length > 0) {
    const ink = cssVar("--ink");
    const ink2 = cssVar("--ink-2");
    const line = cssVar("--line");
    const fontCode = cssVar("--font-code");

    const maxAbs = Math.max(1e-6, ...bars.map((b) => Math.abs(b.value)));
    const ROW = 26;
    const svg = svgEl(
      "svg",
      { viewBox: `0 0 440 ${16 + bars.length * ROW + 8}`, "aria-label": "独立样例数值对比" },
      main
    );
    const BX = 138;
    const BW = 216;
    svgEl("line", { x1: BX, y1: 12, x2: BX, y2: 12 + bars.length * ROW, stroke: line, "stroke-width": 1 }, svg);

    bars.forEach((bar, idx) => {
      const y = 14 + idx * ROW;
      const lbl = svgEl("text", { x: 4, y: y + 14, "font-size": 12, fill: ink2 }, svg);
      lbl.textContent = bar.label;

      const w = (Math.abs(bar.value) / maxAbs) * BW;
      const rect = svgEl("rect", { x: BX, y: y + 3, width: Math.max(1.5, w), height: 14, rx: 2, fill: ink2, opacity: 0.7 }, svg);

      const vt = svgEl("text", { x: BX + w + 6, y: y + 14, "font-size": 11, fill: ink2, "font-family": fontCode }, svg);
      vt.textContent = bar.display || String(bar.value);

      const hit = svgEl("rect", { x: 0, y, width: 440, height: ROW, fill: "transparent", style: "cursor:pointer" }, svg);
      hit.addEventListener("mouseenter", () => {
        rect.setAttribute("fill", ink);
        rect.setAttribute("opacity", "1");
        readout.replaceChildren();
        readout.appendChild(elText("b", bar.label));
        readout.appendChild(document.createTextNode(" = "));
        readout.appendChild(elText("code", bar.display || String(bar.value)));
      });
      hit.addEventListener("mouseleave", () => {
        rect.setAttribute("fill", ink2);
        rect.setAttribute("opacity", "0.7");
        resetReadout();
      });
    });
  }

  // Tensor summary cards
  if (tensors.length > 0) {
    const list = document.createElement("div");
    list.className = "probe-tensors";
    tensors.forEach((t) => {
      const row = document.createElement("div");
      row.className = "probe-tensor-row";
      row.appendChild(elText("code", `${t.name}: ${t.shape} ${t.dtype}`));
      row.appendChild(
        elText("span", `min ${Number(t.min).toFixed(3)} / mean ${Number(t.mean).toFixed(3)} / max ${Number(t.max).toFixed(3)}`, "caption")
      );
      row.addEventListener("mouseenter", () => {
        readout.replaceChildren();
        readout.appendChild(elText("code", `${t.name} ${t.shape} (${t.dtype})`));
        readout.appendChild(document.createElement("br"));
        readout.appendChild(
          document.createTextNode(
            `最小值 ${Number(t.min).toFixed(4)}，均值 ${Number(t.mean).toFixed(4)}，最大值 ${Number(t.max).toFixed(4)}`
          )
        );
      });
      row.addEventListener("mouseleave", resetReadout);
      list.appendChild(row);
    });
    main.appendChild(list);
  }

  return () => {};
}
