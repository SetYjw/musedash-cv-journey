/**
 * Renders L3 view: fmap_strip (Lab 03 / V1 progressive CNN feature maps + pooled vector).
 */

import { addLegendRow, createFigureShell, cssVar, elText, svgEl } from "../shape.js";

export function mountFmapStrip(host, { node, trace }) {
  const cnn = trace.steps?.forward?.cnn;
  const pos = trace.sample?.selected_pos ?? 0;
  if (!cnn) return () => {};

  const stages = cnn.stages || [];
  const pooled = cnn.pooled_vector || [];
  const firstShape = stages[0]?.shape || [64, 32, 16, 16];
  const lastShape = stages[stages.length - 1]?.shape || firstShape;

  const { main, legend, readout, caption } = createFigureShell(
    host,
    node.L3_view?.caption || "每级取前 4 个通道特征图（尺寸按真实空间比例缩小）"
  );

  addLegendRow(legend, "C", `通道数随深度增加：${firstShape[1]} → ${lastShape[1]}`, "d-c");
  addLegendRow(legend, "H", `特征图高度逐级减半：${firstShape[2]} → ${lastShape[2]}`, "d-h");
  addLegendRow(legend, "W", `特征图宽度逐级减半：${firstShape[3]} → ${lastShape[3]}`, "d-w");
  addLegendRow(legend, "池化", `全局平均池化后每张图得 ${pooled.length} 个通道均值`, "d-n");

  const resetReadout = () => {
    readout.replaceChildren(
      document.createTextNode("悬停任意通道特征图或下方池化条，查看该级形状与激活统计。")
    );
  };
  resetReadout();
  legend.appendChild(readout);
  legend.appendChild(caption);

  const maxH = Math.max(1, ...stages.map((s) => s.shape?.[2] || 1));
  const rowHeight = 68;
  const poolTop = 24 + stages.length * rowHeight + 18;
  const totalH = poolTop + 114;

  const svg = svgEl("svg", { viewBox: `0 0 468 ${totalH}`, "aria-label": "卷积特征图逐级变化" }, main);
  const dimC = cssVar("--dim-c");
  const dimH = cssVar("--dim-h");
  const dimW = cssVar("--dim-w");
  const frame = cssVar("--pixel-frame");
  const ink = cssVar("--ink");
  const ink2 = cssVar("--ink-2");
  const line = cssVar("--line");
  const muted = cssVar("--muted");
  const fontCode = cssVar("--font-code");

  stages.forEach((st, sIdx) => {
    const [, C, H, W] = st.shape;
    const yBase = 16 + sIdx * rowHeight;

    // Stage name & colored C×H×W label
    const nameTxt = svgEl("text", { x: 4, y: yBase + 20, "font-size": 12.5, "font-weight": 600, fill: ink }, svg);
    nameTxt.textContent = st.name;

    const dimTxt = svgEl("text", { x: 4, y: yBase + 38, "font-size": 11, "font-family": fontCode }, svg);
    const tC = svgEl("tspan", { fill: dimC, "font-weight": 600 }, dimTxt);
    tC.textContent = String(C);
    const tX1 = svgEl("tspan", { fill: muted }, dimTxt);
    tX1.textContent = "×";
    const tH = svgEl("tspan", { fill: dimH, "font-weight": 600 }, dimTxt);
    tH.textContent = String(H);
    const tX2 = svgEl("tspan", { fill: muted }, dimTxt);
    tX2.textContent = "×";
    const tW = svgEl("tspan", { fill: dimW, "font-weight": 600 }, dimTxt);
    tW.textContent = String(W);

    // Tile size scales proportionally with spatial H (clamped to readable range 24..52)
    const tilePx = Math.max(24, Math.min(52, Math.round((H / maxH) * 52)));
    const tileY = yBase + Math.round((52 - tilePx) / 2);

    const previews = st.channel_previews || [];
    previews.forEach((ch, cIdx) => {
      const tx = 132 + cIdx * 76;
      const fo = svgEl("foreignObject", { x: tx, y: tileY, width: tilePx, height: tilePx }, svg);
      const img = document.createElement("img");
      img.src = ch.data_url;
      img.alt = `${st.name} 通道 ${ch.channel}`;
      img.style.cssText = "display:block;width:100%;height:100%;image-rendering:pixelated;";
      fo.appendChild(img);

      // Mini H/W colored ticks on first channel of each stage
      if (cIdx === 0) {
        svgEl("line", { x1: tx - 5, y1: tileY, x2: tx - 5, y2: tileY + tilePx, stroke: dimH, "stroke-width": 1.6 }, svg);
        svgEl("line", { x1: tx, y1: tileY - 5, x2: tx + tilePx, y2: tileY - 5, stroke: dimW, "stroke-width": 1.6 }, svg);
      }

      const border = svgEl(
        "rect",
        { x: tx - 0.5, y: tileY - 0.5, width: tilePx + 1, height: tilePx + 1, fill: "transparent", stroke: line, "stroke-width": 1, style: "cursor:pointer" },
        svg
      );
      const chLbl = svgEl("text", { x: tx + tilePx / 2, y: yBase + 62, "text-anchor": "middle", "font-size": 11, fill: dimC, "font-family": fontCode }, svg);
      chLbl.textContent = `c=${ch.channel}`;

      border.addEventListener("mouseenter", () => {
        border.setAttribute("stroke", frame);
        border.setAttribute("stroke-width", "2");
        readout.replaceChildren();
        const code = document.createElement("code");
        code.appendChild(document.createTextNode(`${st.name}[`));
        code.appendChild(elText("span", pos, "d-b"));
        code.appendChild(document.createTextNode(", "));
        code.appendChild(elText("span", ch.channel, "d-c"));
        code.appendChild(document.createTextNode(", :, :]"));
        readout.appendChild(code);
        readout.appendChild(document.createElement("br"));
        const stStats = st.stats;
        readout.appendChild(
          document.createTextNode(
            stStats
              ? `该级范围 [${stStats.min.toFixed(2)}, ${stStats.max.toFixed(2)}]，均值 ${stStats.mean.toFixed(3)}`
              : `形状 (${C}, ${H}, ${W})`
          )
        );
      });
      border.addEventListener("mouseleave", () => {
        border.setAttribute("stroke", line);
        border.setAttribute("stroke-width", "1");
        resetReadout();
      });
    });
  });

  // Pooled vector bar strip at bottom
  const px = 24;
  const pw = 408;
  const ph = 70;
  const maxPool = Math.max(0.01, ...pooled.map((v) => Math.abs(v)));

  const pTitle = svgEl("text", { x: px, y: poolTop - 10, "font-size": 12, fill: ink2 }, svg);
  pTitle.textContent = `AdaptiveAvgPool2d(1×1) → (${pooled.length},) 通道均值向量`;

  svgEl("line", { x1: px, y1: poolTop + ph, x2: px + pw, y2: poolTop + ph, stroke: line, "stroke-width": 1 }, svg);
  const step = pw / Math.max(1, pooled.length);
  pooled.forEach((v, c) => {
    const bh = (Math.max(0, v) / maxPool) * (ph - 4);
    svgEl(
      "rect",
      {
        x: px + c * step,
        y: poolTop + ph - bh,
        width: Math.max(1, step - 0.3),
        height: Math.max(bh, 0.5),
        fill: ink2,
        opacity: 0.72,
      },
      svg
    );
  });

  const cLast = Math.max(0, pooled.length - 1);
  for (const c of [0, Math.round(cLast / 2), cLast]) {
    const x = px + (c + 0.5) * step;
    const t = svgEl("text", { x, y: poolTop + ph + 15, "text-anchor": "middle", "font-size": 11, fill: dimC, "font-family": fontCode }, svg);
    t.textContent = String(c);
  }
  const cEnd = svgEl("text", { x: px + pw + 8, y: poolTop + ph + 4, "font-size": 12, "font-weight": 600, fill: dimC, "font-family": fontCode }, svg);
  cEnd.textContent = "C";

  const cursor = svgEl("rect", { x: 0, y: poolTop, width: Math.max(2, step), height: ph, fill: ink, opacity: 0 }, svg);
  const hitPool = svgEl("rect", { x: px, y: poolTop, width: pw, height: ph, fill: "transparent", style: "cursor:pointer" }, svg);

  const onPoolMove = (e) => {
    const ctm = svg.getScreenCTM();
    if (!ctm) return;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(ctm.inverse());
    const c = Math.min(pooled.length - 1, Math.max(0, Math.floor((p.x - px) / step)));
    const val = pooled[c] ?? 0;
    cursor.setAttribute("x", String(px + c * step));
    cursor.setAttribute("opacity", "0.24");

    readout.replaceChildren();
    const code = document.createElement("code");
    code.appendChild(document.createTextNode("pooled["));
    code.appendChild(elText("span", pos, "d-b"));
    code.appendChild(document.createTextNode(", "));
    code.appendChild(elText("span", c, "d-c"));
    code.appendChild(document.createTextNode(", 0, 0]"));
    readout.appendChild(code);
    readout.appendChild(document.createTextNode(" = "));
    readout.appendChild(elText("b", val.toFixed(4)));
  };

  const onPoolLeave = () => {
    cursor.setAttribute("opacity", "0");
    resetReadout();
  };

  hitPool.addEventListener("mousemove", onPoolMove);
  hitPool.addEventListener("mouseleave", onPoolLeave);

  return () => {
    hitPool.removeEventListener("mousemove", onPoolMove);
    hitPool.removeEventListener("mouseleave", onPoolLeave);
  };
}
