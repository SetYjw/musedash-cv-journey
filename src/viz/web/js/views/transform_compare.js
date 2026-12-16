/**
 * Renders L3 view: transform_compare (side-by-side raw uint8 vs transformed + normalized readout).
 */

import {
  addLegendRow,
  axisTicks,
  createFigureShell,
  cssVar,
  elText,
  loadImageData,
  paintGrayToCanvas,
  svgEl,
} from "../shape.js";

function drawCompactRulers(svg, { ox, oy, side, width, height }) {
  const dimH = cssVar("--dim-h");
  const dimW = cssVar("--dim-w");
  const fontCode = cssVar("--font-code");
  const cw = side / width;
  const ch = side / height;

  // W top
  svgEl("line", { x1: ox, y1: oy - 12, x2: ox + side, y2: oy - 12, stroke: dimW, "stroke-width": 1.8 }, svg);
  for (const i of axisTicks(width)) {
    const x = ox + (i + 0.5) * cw;
    svgEl("line", { x1: x, y1: oy - 16, x2: x, y2: oy - 8, stroke: dimW, "stroke-width": 1.2 }, svg);
    const t = svgEl(
      "text",
      { x, y: oy - 19, "text-anchor": "middle", "font-size": 11, fill: dimW, "font-family": fontCode },
      svg
    );
    t.textContent = String(i);
  }
  const tw = svgEl(
    "text",
    { x: ox + side + 6, y: oy - 8, "font-size": 12, "font-weight": 600, fill: dimW, "font-family": fontCode },
    svg
  );
  tw.textContent = "W";

  // H left
  svgEl("line", { x1: ox - 14, y1: oy, x2: ox - 14, y2: oy + side, stroke: dimH, "stroke-width": 1.8 }, svg);
  for (const i of axisTicks(height)) {
    const y = oy + (i + 0.5) * ch;
    svgEl("line", { x1: ox - 18, y1: y, x2: ox - 10, y2: y, stroke: dimH, "stroke-width": 1.2 }, svg);
    const t = svgEl(
      "text",
      { x: ox - 21, y: y + 4, "text-anchor": "end", "font-size": 11, fill: dimH, "font-family": fontCode },
      svg
    );
    t.textContent = String(i);
  }
  const th = svgEl(
    "text",
    { x: ox - 14, y: oy + side + 16, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: dimH, "font-family": fontCode },
    svg
  );
  th.textContent = "H";
}

export function mountTransformCompare(host, { node, trace }) {
  let alive = true;
  const raw = trace.steps?.raw;
  const tf = trace.steps?.transform;
  if (!raw || !tf) return () => {};

  const normShape = tf.normalized?.shape || [raw.channels, raw.height, raw.width];
  const [cOut, hOut, wOut] = normShape;
  const isGray = cOut === 1;
  const normStats = tf.normalized?.stats;

  const captionText =
    tf.ops?.length > 0 ? `变换流水线：${tf.ops.join(" → ")}` : node.L3_view?.caption || "";
  const { main, legend, readout, caption } = createFigureShell(host, captionText);

  addLegendRow(legend, `C ${cOut}`, isGray ? "新增灰度通道维，变成 (1, H, W)" : "通道提前到第 0 维，变成 (3, H, W)", "d-c");
  addLegendRow(legend, `H ${hOut}`, `输出高度 ${hOut} 行（原图 ${raw.height}）`, "d-h");
  addLegendRow(legend, `W ${wOut}`, `输出宽度 ${wOut} 列（原图 ${raw.width}）`, "d-w");
  if (normStats) {
    addLegendRow(
      legend,
      "范围",
      `[${normStats.min.toFixed(2)}, ${normStats.max.toFixed(2)}]，均值 ${normStats.mean.toFixed(3)}`,
      "d-n"
    );
  }

  const resetReadout = () => {
    readout.replaceChildren(
      document.createTextNode("在左图或右图上移动鼠标，对比同一像素在 uint8 → [0, 1] → 标准化后的数值。")
    );
  };
  resetReadout();
  legend.appendChild(readout);
  legend.appendChild(caption);

  // SVG 2 panels side-by-side
  const SIDE = 160;
  const L_OX = 40;
  const R_OX = 256;
  const OY = 46;
  const svg = svgEl("svg", { viewBox: "0 0 448 292", "aria-label": "预处理前后对比" }, main);

  const dimH = cssVar("--dim-h");
  const dimW = cssVar("--dim-w");
  const dimC = cssVar("--dim-c");
  const frame = cssVar("--pixel-frame");
  const muted = cssVar("--muted");
  const ink2 = cssVar("--ink-2");
  const fontCode = cssVar("--font-code");

  // Titles above panels
  const tLeft = svgEl("text", { x: L_OX, y: 14, "font-size": 12, fill: ink2 }, svg);
  tLeft.textContent = "原图 uint8";
  const tRight = svgEl("text", { x: R_OX, y: 14, "font-size": 12, fill: ink2 }, svg);
  tRight.textContent = "标准化后 float32";

  // Highlight C dimension badge above right panel
  const cBadge = svgEl(
    "text",
    { x: R_OX + SIDE, y: 14, "text-anchor": "end", "font-size": 13, "font-weight": 600, fill: dimC, "font-family": fontCode },
    svg
  );
  cBadge.textContent = `C = ${cOut}`;

  // Left canvas (raw)
  const foL = svgEl("foreignObject", { x: L_OX, y: OY, width: SIDE, height: SIDE }, svg);
  const cvL = document.createElement("canvas");
  cvL.width = SIDE;
  cvL.height = SIDE;
  cvL.style.cssText = "display:block;width:100%;height:100%;image-rendering:pixelated;";
  foL.appendChild(cvL);
  svgEl("rect", { x: L_OX - 0.5, y: OY - 0.5, width: SIDE + 1, height: SIDE + 1, fill: "none", stroke: frame, "stroke-width": 1 }, svg);
  drawCompactRulers(svg, { ox: L_OX, oy: OY, side: SIDE, width: raw.width, height: raw.height });

  // Center arrow
  const arrowY = OY + SIDE / 2;
  svgEl("path", { d: `M${L_OX + SIDE + 12} ${arrowY} H${R_OX - 36} M${R_OX - 42} ${arrowY - 5} L${R_OX - 36} ${arrowY} L${R_OX - 42} ${arrowY + 5}`, fill: "none", stroke: muted, "stroke-width": 1.6 }, svg);

  // Right canvas (after)
  const foR = svgEl("foreignObject", { x: R_OX, y: OY, width: SIDE, height: SIDE }, svg);
  const cvR = document.createElement("canvas");
  cvR.width = SIDE;
  cvR.height = SIDE;
  cvR.style.cssText = "display:block;width:100%;height:100%;image-rendering:pixelated;";
  foR.appendChild(cvR);
  svgEl("rect", { x: R_OX - 0.5, y: OY - 0.5, width: SIDE + 1, height: SIDE + 1, fill: "none", stroke: frame, "stroke-width": 1 }, svg);
  drawCompactRulers(svg, { ox: R_OX, oy: OY, side: SIDE, width: wOut, height: hOut });

  // Grayscale / value scale bar at bottom
  const defs = svgEl("defs", {}, svg);
  const grad = svgEl("linearGradient", { id: "tf-gray-grad", x1: "0%", y1: "0%", x2: "100%", y2: "0%" }, defs);
  svgEl("stop", { offset: "0%", "stop-color": "#000000" }, grad);
  svgEl("stop", { offset: "100%", "stop-color": "#ffffff" }, grad);

  const barY = OY + SIDE + 36;
  svgEl("rect", { x: L_OX, y: barY, width: R_OX + SIDE - L_OX, height: 10, rx: 3, fill: "url(#tf-gray-grad)", stroke: cssVar("--line"), "stroke-width": 1 }, svg);

  const leftScaleLbl = svgEl("text", { x: L_OX, y: barY + 25, "font-size": 11, fill: ink2, "font-family": fontCode }, svg);
  leftScaleLbl.textContent = isGray ? "0 → 0.000 → -1.000" : `0 → 0.000 → min ${normStats ? normStats.min.toFixed(2) : ""}`;
  const rightScaleLbl = svgEl("text", { x: R_OX + SIDE, y: barY + 25, "text-anchor": "end", "font-size": 11, fill: ink2, "font-family": fontCode }, svg);
  rightScaleLbl.textContent = isGray ? "255 → 1.000 → +1.000" : `255 → 1.000 → max ${normStats ? normStats.max.toFixed(2) : ""}`;

  // Load images & pixel buffers
  let rawRgba = null;
  let afterRgba = null;
  if (isGray && Array.isArray(raw.matrix)) {
    paintGrayToCanvas(cvL, raw.matrix, raw.width, raw.height);
  } else if (raw.data_url) {
    loadImageData(raw.data_url, raw.width, raw.height)
      .then(({ img, data }) => {
        if (!alive) return;
        rawRgba = data;
        const ctx = cvL.getContext("2d");
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(img, 0, 0, SIDE, SIDE);
      })
      .catch(() => {});
  }

  if (tf.after_preview_url) {
    loadImageData(tf.after_preview_url, wOut, hOut)
      .then(({ img, data }) => {
        if (!alive) return;
        afterRgba = data;
        const ctx = cvR.getContext("2d");
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(img, 0, 0, SIDE, SIDE);
      })
      .catch(() => {});
  } else if (isGray && Array.isArray(raw.matrix)) {
    paintGrayToCanvas(cvR, raw.matrix, wOut, hOut);
  }

  // Synchronized hover crosshairs on both panels
  const cwL = SIDE / raw.width;
  const chL = SIDE / raw.height;
  const cwR = SIDE / wOut;
  const chR = SIDE / hOut;

  const rBandL = svgEl("rect", { x: L_OX, y: 0, width: SIDE, height: Math.max(chL, 2), fill: dimH, opacity: 0 }, svg);
  const cBandL = svgEl("rect", { x: 0, y: OY, width: Math.max(cwL, 2), height: SIDE, fill: dimW, opacity: 0 }, svg);
  const rBandR = svgEl("rect", { x: R_OX, y: 0, width: SIDE, height: Math.max(chR, 2), fill: dimH, opacity: 0 }, svg);
  const cBandR = svgEl("rect", { x: 0, y: OY, width: Math.max(cwR, 2), height: SIDE, fill: dimW, opacity: 0 }, svg);

  const hideAll = () => {
    [rBandL, cBandL, rBandR, cBandR].forEach((n) => n.setAttribute("opacity", "0"));
  };

  const mean = tf.norm_mean || [0.5];
  const std = tf.norm_std || [0.5];

  const onMove = (e) => {
    const ctm = svg.getScreenCTM();
    if (!ctm) return;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(ctm.inverse());

    let rL = -1;
    let cL = -1;
    let rR = -1;
    let cR = -1;

    if (p.x >= L_OX && p.x < L_OX + SIDE && p.y >= OY && p.y < OY + SIDE) {
      cL = Math.floor((p.x - L_OX) / cwL);
      rL = Math.floor((p.y - OY) / chL);
      cR = Math.min(wOut - 1, Math.floor((cL / raw.width) * wOut));
      rR = Math.min(hOut - 1, Math.floor((rL / raw.height) * hOut));
    } else if (p.x >= R_OX && p.x < R_OX + SIDE && p.y >= OY && p.y < OY + SIDE) {
      cR = Math.floor((p.x - R_OX) / cwR);
      rR = Math.floor((p.y - OY) / chR);
      cL = Math.min(raw.width - 1, Math.floor((cR / wOut) * raw.width));
      rL = Math.min(raw.height - 1, Math.floor((rR / hOut) * raw.height));
    } else {
      hideAll();
      return;
    }

    rBandL.setAttribute("y", String(OY + rL * chL));
    rBandL.setAttribute("opacity", "0.18");
    cBandL.setAttribute("x", String(L_OX + cL * cwL));
    cBandL.setAttribute("opacity", "0.18");
    rBandR.setAttribute("y", String(OY + rR * chR));
    rBandR.setAttribute("opacity", "0.18");
    cBandR.setAttribute("x", String(R_OX + cR * cwR));
    cBandR.setAttribute("opacity", "0.18");

    readout.replaceChildren();
    if (isGray && Array.isArray(raw.matrix)) {
      const u8 = raw.matrix[rL * raw.width + cL];
      const unit = u8 / 255;
      const norm = Array.isArray(tf.normalized?.matrix)
        ? tf.normalized.matrix[rR * wOut + cR]
        : (unit - mean[0]) / std[0];

      const code = document.createElement("code");
      code.appendChild(document.createTextNode("norm["));
      code.appendChild(elText("span", "0", "d-c"));
      code.appendChild(document.createTextNode(", "));
      code.appendChild(elText("span", rR, "d-h"));
      code.appendChild(document.createTextNode(", "));
      code.appendChild(elText("span", cR, "d-w"));
      code.appendChild(document.createTextNode("]"));
      readout.appendChild(code);
      readout.appendChild(document.createElement("br"));
      readout.appendChild(elText("b", `${u8} → ${unit.toFixed(3)} → ${norm.toFixed(3)}`));
    } else if (afterRgba) {
      const oR = (rR * wOut + cR) * 4;
      const rgbAfter = [afterRgba[oR], afterRgba[oR + 1], afterRgba[oR + 2]];
      const unit = rgbAfter.map((v) => v / 255);
      const norm = unit.map((u, ch) => (u - (mean[ch] ?? 0.5)) / (std[ch] ?? 0.5));
      const oL = rawRgba ? (rL * raw.width + cL) * 4 : -1;
      const rgbRaw = oL >= 0 ? [rawRgba[oL], rawRgba[oL + 1], rawRgba[oL + 2]] : rgbAfter;

      const code = document.createElement("code");
      code.appendChild(document.createTextNode("norm["));
      code.appendChild(elText("span", ":", "d-c"));
      code.appendChild(document.createTextNode(", "));
      code.appendChild(elText("span", rR, "d-h"));
      code.appendChild(document.createTextNode(", "));
      code.appendChild(elText("span", cR, "d-w"));
      code.appendChild(document.createTextNode("]"));
      readout.appendChild(code);
      readout.appendChild(document.createElement("br"));
      readout.appendChild(
        elText(
          "b",
          `(${rgbRaw.join(",")}) → (${unit.map((v) => v.toFixed(2)).join(",")}) → (${norm
            .map((v) => v.toFixed(2))
            .join(",")})`
        )
      );
    }
  };

  const onLeave = () => {
    hideAll();
    resetReadout();
  };

  svg.addEventListener("mousemove", onMove);
  svg.addEventListener("mouseleave", onLeave);

  return () => {
    alive = false;
    svg.removeEventListener("mousemove", onMove);
    svg.removeEventListener("mouseleave", onLeave);
  };
}
