/**
 * Lab 01 capsule view: NHWC -> NCHW layout permutation with colored dimension wires.
 */

import { elText, svgEl } from "../shape.js";

function buildDimensionWireSvg(beforeShape, afterShape) {
  const svg = svgEl("svg", {
    class: "cap-plot",
    viewBox: "0 0 360 128",
    "aria-label": "NHWC 到 NCHW 维度换轴对照",
  });

  const beforeCols = [
    { val: beforeShape[0] ?? 2, role: "B", color: "var(--dim-b)", x: 112 },
    { val: beforeShape[1] ?? 96, role: "H", color: "var(--dim-h)", x: 168 },
    { val: beforeShape[2] ?? 96, role: "W", color: "var(--dim-w)", x: 224 },
    { val: beforeShape[3] ?? 3, role: "C", color: "var(--dim-c)", x: 280 },
  ];
  const afterCols = [
    { val: afterShape[0] ?? 2, role: "B", color: "var(--dim-b)", x: 112 },
    { val: afterShape[1] ?? 3, role: "C", color: "var(--dim-c)", x: 168 },
    { val: afterShape[2] ?? 96, role: "H", color: "var(--dim-h)", x: 224 },
    { val: afterShape[3] ?? 96, role: "W", color: "var(--dim-w)", x: 280 },
  ];

  // Row labels
  const lblTop = svgEl("text", { x: 4, y: 30, "font-size": 12, fill: "var(--muted)", "font-family": "var(--code)" }, svg);
  lblTop.textContent = "NHWC";
  const lblBot = svgEl("text", { x: 4, y: 106, "font-size": 12, fill: "var(--muted)", "font-family": "var(--code)" }, svg);
  lblBot.textContent = "NCHW";

  // Parentheses & commas
  for (const [y, openX, closeX] of [
    [30, 86, 306],
    [106, 86, 306],
  ]) {
    const o = svgEl("text", { x: openX, y, "font-size": 16, fill: "var(--muted)", "font-family": "var(--code)" }, svg);
    o.textContent = "(";
    const c = svgEl("text", { x: closeX, y, "font-size": 16, fill: "var(--muted)", "font-family": "var(--code)" }, svg);
    c.textContent = ")";
    for (const cx of [140, 196, 252]) {
      const cm = svgEl("text", { x: cx, y, "font-size": 14, "text-anchor": "middle", fill: "var(--muted)", "font-family": "var(--code)" }, svg);
      cm.textContent = ",";
    }
  }

  // Curved wires matching same role
  const afterByRole = new Map(afterCols.map((d) => [d.role, d]));
  for (const b of beforeCols) {
    const a = afterByRole.get(b.role);
    if (!a) continue;
    const y1 = 38;
    const y2 = 86;
    const cy1 = 56;
    const cy2 = 68;
    svgEl(
      "path",
      {
        d: `M ${b.x} ${y1} C ${b.x} ${cy1}, ${a.x} ${cy2}, ${a.x} ${y2}`,
        fill: "none",
        stroke: b.color,
        "stroke-width": b.role === "C" ? 2.2 : 1.5,
        opacity: b.role === "C" ? 0.95 : 0.65,
      },
      svg
    );
  }

  // Numbers and dimension letters
  for (const d of beforeCols) {
    const r = svgEl("text", { x: d.x, y: 13, "text-anchor": "middle", "font-size": 11, fill: d.color, "font-family": "var(--code)", "font-weight": 600 }, svg);
    r.textContent = d.role;
    const v = svgEl("text", { x: d.x, y: 31, "text-anchor": "middle", "font-size": 16, fill: d.color, "font-family": "var(--code)", "font-weight": 600 }, svg);
    v.textContent = String(d.val);
  }
  for (const d of afterCols) {
    const v = svgEl("text", { x: d.x, y: 106, "text-anchor": "middle", "font-size": 16, fill: d.color, "font-family": "var(--code)", "font-weight": 600 }, svg);
    v.textContent = String(d.val);
    const r = svgEl("text", { x: d.x, y: 123, "text-anchor": "middle", "font-size": 11, fill: d.color, "font-family": "var(--code)", "font-weight": 600 }, svg);
    r.textContent = d.role;
  }

  return svg;
}

export function mountCapsuleLayout(host, { probe, codeData, actions }) {
  const frame = probe?.frames?.find((f) => f.id === "layout") || probe?.frames?.[0];
  const vals = frame?.values || {};
  const images = probe?.images || [];

  // Highlight permute line in left code pane
  if (codeData?.text && actions?.setHighlightLines) {
    const lines = codeData.text.split(/\r?\n/);
    const idx = lines.findIndex((l) => l.split("#")[0].includes("permute"));
    if (idx >= 0) actions.setHighlightLines([idx + 1]);
  }

  const frag = document.createDocumentFragment();
  frag.appendChild(elText("h2", "像素为何要换轴？", "insp-q"));
  frag.appendChild(
    elText(
      "p",
      "图像读入内存默认通道在最后 (B, H, W, C)，而 PyTorch 卷积要求通道在前 (B, C, H, W)。permute 只重排轴顺序，不会打散同一像素的 RGB。",
      "insp-p"
    )
  );

  // Two 96x96 preview thumbnails
  const previewImgs = images.filter((im) => im.id === "hit" || im.id === "hold");
  if (previewImgs.length > 0) {
    const row = document.createElement("div");
    row.className = "layout-thumbs";
    for (const im of previewImgs) {
      const item = document.createElement("div");
      item.className = "layout-thumb-item";
      const img = document.createElement("img");
      img.src = im.data_url;
      img.alt = im.label;
      item.appendChild(img);
      item.appendChild(elText("span", `${im.label} 96×96`));
      row.appendChild(item);
    }
    frag.appendChild(row);
  }

  // Colored dimension wire diagram
  frag.appendChild(
    buildDimensionWireSvg(
      vals.before_shape || [2, 96, 96, 3],
      vals.after_shape || [2, 3, 96, 96]
    )
  );

  // Micro-sample verification readout
  const rgbIn = vals.rgb_in || [51, 102, 255];
  const rgbOut = vals.rgb_out || [0.2, 0.4, 1.0];
  const idxIn = vals.index_in || [0, 1, 2];
  const calc = document.createElement("div");
  calc.className = "calc-box";
  calc.textContent =
    `微样本 (${(vals.spot_shape_in || [1, 2, 3, 3]).join(", ")}) → (${(vals.spot_shape_out || [1, 3, 2, 3]).join(", ")})\n` +
    `像素 [${idxIn.join(", ")}]：RGB [${rgbIn.join(", ")}] → [${rgbOut.map((n) => Number(n).toFixed(1)).join(", ")}]`;
  frag.appendChild(calc);

  frag.appendChild(
    elText(
      "p",
      "若错用 reshape(2, 3, 96, 96)，会把相邻像素的红绿蓝硬拆到不同通道里，画面彻底错位；permute(0, 3, 1, 2) 才保持每个像素完整。",
      "insp-cap"
    )
  );

  host.replaceChildren(frag);
  return () => {};
}
