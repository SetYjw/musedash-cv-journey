/**
 * Renders L3 view: batch_stack (8x8 real mosaic grid + optional stacked-cards toggle).
 */

import { addLegendRow, createFigureShell, cssVar, elText, svgEl } from "../shape.js";

function setBatchReadout(readout, idx, labelId, labelName, isTarget) {
  readout.replaceChildren();
  if (isTarget) {
    readout.appendChild(document.createTextNode(`你的「${labelName}」在第 `));
    readout.appendChild(elText("b", idx));
    readout.appendChild(document.createTextNode(" 位："));
    readout.appendChild(document.createElement("br"));
  }
  const c1 = document.createElement("code");
  c1.appendChild(document.createTextNode("images["));
  c1.appendChild(elText("span", idx, "d-b"));
  c1.appendChild(document.createTextNode("]"));
  readout.appendChild(c1);
  readout.appendChild(document.createTextNode(`：${labelName}`));
  readout.appendChild(document.createElement("br"));

  const c2 = document.createElement("code");
  c2.appendChild(document.createTextNode("labels["));
  c2.appendChild(elText("span", idx, "d-b"));
  c2.appendChild(document.createTextNode("]"));
  readout.appendChild(c2);
  readout.appendChild(document.createTextNode(" = "));
  readout.appendChild(elText("span", labelId, "d-k"));
}

export function mountBatchStack(host, { stage, trace }) {
  let alive = true;
  const batch = trace.steps?.batch;
  const sample = trace.sample;
  if (!batch) return () => {};

  const classes = stage?.classes || trace.steps?.dataset?.class_names || [];
  const xShape = batch.x_stats?.shape || [batch.batch_size, 1, 28, 28];
  const [B, C, H, W] = xShape;
  const selPos = batch.selected_pos;

  const { main, legend, readout, caption } = createFigureShell(
    host,
    batch.sampler_note || "shuffle=True，每轮打乱后该样本在批内的位置不同"
  );

  // Legend
  addLegendRow(legend, `B ${B}`, `批次：${B} 张图，下标 0–${B - 1}`, "d-b");
  addLegendRow(legend, `C ${C}`, C === 1 ? "通道：灰度图只有 1 层" : `通道：RGB ${C} 层`, "d-c");
  const hwSym = document.createDocumentFragment();
  hwSym.appendChild(elText("span", "H", "d-h"));
  hwSym.appendChild(elText("span", "W", "d-w"));
  addLegendRow(legend, hwSym, `每张尺寸 ${H} × ${W}`, "");

  const resetDefault = () => {
    const lblId = batch.labels?.[selPos] ?? sample?.label ?? 0;
    const lblName = classes[lblId] ?? sample?.label_name ?? String(lblId);
    setBatchReadout(readout, selPos, lblId, lblName, true);
  };
  resetDefault();
  legend.appendChild(readout);
  legend.appendChild(caption);

  // Toggle between 8x8 grid (default, matches mockup) and layered card stack
  const toggle = document.createElement("div");
  toggle.className = "toggle";
  toggle.setAttribute("role", "group");
  toggle.setAttribute("aria-label", "批次展示方式");
  const btnGrid = document.createElement("button");
  btnGrid.type = "button";
  btnGrid.textContent = "8×8 网格";
  btnGrid.setAttribute("aria-pressed", "true");
  const btnStack = document.createElement("button");
  btnStack.type = "button";
  btnStack.textContent = "叠放卡片";
  btnStack.setAttribute("aria-pressed", "false");
  toggle.appendChild(btnGrid);
  toggle.appendChild(btnStack);
  main.appendChild(toggle);

  const svg = svgEl("svg", { viewBox: "0 0 440 440", "aria-label": `${B} 张图组成的批次` }, main);

  let sheetImg = null;
  let mode = "grid";

  const drawTileToCanvas = (cv, tileIdx) => {
    if (!sheetImg) return;
    const cols = batch.sheet?.cols || 8;
    const tile = batch.sheet?.tile_size || 28;
    const sx = (tileIdx % cols) * tile;
    const sy = Math.floor(tileIdx / cols) * tile;
    const ctx = cv.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(sheetImg, sx, sy, tile, tile, 0, 0, cv.width, cv.height);
  };

  const renderGrid = () => {
    svg.setAttribute("viewBox", "0 0 440 440");
    svg.replaceChildren();
    const dimB = cssVar("--dim-b");
    const frame = cssVar("--pixel-frame");
    const ink2 = cssVar("--ink-2");
    const fontCode = cssVar("--font-code");
    const T = 44;
    const G = 4;
    const OX = 28;
    const OY = 26;
    const count = Math.min(B, 64);

    for (let i = 0; i < count; i++) {
      const r = Math.floor(i / 8);
      const c = i % 8;
      const x = OX + c * (T + G);
      const y = OY + r * (T + G);
      const isSel = i === selPos;

      const fo = svgEl("foreignObject", { x, y, width: T, height: T }, svg);
      const cv = document.createElement("canvas");
      cv.width = batch.sheet?.tile_size || 28;
      cv.height = batch.sheet?.tile_size || 28;
      cv.style.cssText = `display:block;width:100%;height:100%;image-rendering:pixelated;opacity:${isSel ? 1 : 0.38};`;
      drawTileToCanvas(cv, i);
      fo.appendChild(cv);

      const hit = svgEl(
        "rect",
        {
          x,
          y,
          width: T,
          height: T,
          fill: "transparent",
          stroke: isSel ? frame : "none",
          "stroke-width": 2.5,
          style: "cursor:pointer",
        },
        svg
      );
      hit.addEventListener("mouseenter", () => {
        cv.style.opacity = "1";
        const lblId = batch.labels?.[i] ?? 0;
        setBatchReadout(readout, i, lblId, classes[lblId] ?? String(lblId), isSel);
      });
      hit.addEventListener("mouseleave", () => {
        cv.style.opacity = isSel ? "1" : "0.38";
        resetDefault();
      });
    }

    // B dimension arrow & ticks
    const grid = 8 * (T + G) - G;
    svgEl("line", { x1: OX, y1: 12, x2: OX + grid, y2: 12, stroke: dimB, "stroke-width": 2 }, svg);
    svgEl("path", { d: `M${OX + grid - 6} 8 L${OX + grid} 12 L${OX + grid - 6} 16`, fill: "none", stroke: dimB, "stroke-width": 2 }, svg);
    const t0 = svgEl("text", { x: OX - 6, y: OY + 26, "text-anchor": "end", "font-size": 11, fill: dimB, "font-family": fontCode }, svg);
    t0.textContent = "0";
    const tLast = svgEl("text", { x: OX + grid + 6, y: OY + grid - 18, "font-size": 11, fill: dimB, "font-family": fontCode }, svg);
    tLast.textContent = String(count - 1);
    const tb = svgEl("text", { x: OX + grid + 6, y: 16, "font-size": 13, "font-weight": 600, fill: dimB, "font-family": fontCode }, svg);
    tb.textContent = "B";
    const tl = svgEl("text", { x: OX, y: OY + grid + 22, "font-size": 12, fill: ink2 }, svg);
    tl.textContent = `按行读：第 0 张在左上，第 ${count - 1} 张在右下`;
  };

  const renderStack = () => {
    svg.setAttribute("viewBox", "0 0 440 310");
    svg.replaceChildren();
    const dimB = cssVar("--dim-b");
    const dimH = cssVar("--dim-h");
    const dimW = cssVar("--dim-w");
    const frame = cssVar("--pixel-frame");
    const line = cssVar("--line");
    const ink2 = cssVar("--ink-2");
    const fontCode = cssVar("--font-code");

    // Pick 9 representative slices along B including 0, selPos, and B-1
    const indices = [];
    for (let k = 0; k < 8; k++) {
      indices.push(Math.round((k * (B - 1)) / 7));
    }
    if (!indices.includes(selPos)) indices.push(selPos);
    const unique = Array.from(new Set(indices)).sort((a, b) => a - b);

    const cardSize = 132;
    const startX = 48;
    const startY = 120;
    const stepX = 28;
    const stepY = -10;

    // B diagonal ruler
    const endIdx = unique.length - 1;
    svgEl(
      "line",
      {
        x1: startX,
        y1: startY + cardSize + 20,
        x2: startX + endIdx * stepX + 18,
        y2: startY + endIdx * stepY + cardSize + 20,
        stroke: dimB,
        "stroke-width": 2,
      },
      svg
    );
    const bTxt = svgEl(
      "text",
      {
        x: startX + endIdx * stepX + 26,
        y: startY + endIdx * stepY + cardSize + 24,
        "font-size": 13,
        "font-weight": 600,
        fill: dimB,
        "font-family": fontCode,
      },
      svg
    );
    bTxt.textContent = `B = ${B}`;

    // Draw back-to-front so selected card pops upward and stands out
    unique.forEach((bIdx, k) => {
      const isSel = bIdx === selPos;
      const x = startX + k * stepX;
      const y = startY + k * stepY - (isSel ? 22 : 0);

      const fo = svgEl("foreignObject", { x, y, width: cardSize, height: cardSize }, svg);
      const cv = document.createElement("canvas");
      cv.width = batch.sheet?.tile_size || 28;
      cv.height = batch.sheet?.tile_size || 28;
      cv.style.cssText = `display:block;width:100%;height:100%;image-rendering:pixelated;opacity:${isSel ? 1 : 0.38};`;
      drawTileToCanvas(cv, bIdx);
      fo.appendChild(cv);

      const hit = svgEl(
        "rect",
        {
          x,
          y,
          width: cardSize,
          height: cardSize,
          fill: "transparent",
          stroke: isSel ? frame : line,
          "stroke-width": isSel ? 2.5 : 1,
          style: "cursor:pointer",
        },
        svg
      );
      const idxLbl = svgEl(
        "text",
        { x: x + 4, y: y - 5, "font-size": 11, fill: dimB, "font-weight": isSel ? 600 : 400, "font-family": fontCode },
        svg
      );
      idxLbl.textContent = `[${bIdx}]`;

      hit.addEventListener("mouseenter", () => {
        cv.style.opacity = "1";
        const lblId = batch.labels?.[bIdx] ?? 0;
        setBatchReadout(readout, bIdx, lblId, classes[lblId] ?? String(lblId), isSel);
      });
      hit.addEventListener("mouseleave", () => {
        cv.style.opacity = isSel ? "1" : "0.38";
        resetDefault();
      });
    });

    // H & W mini labels on front card
    const hLbl = svgEl("text", { x: startX - 18, y: startY + cardSize / 2, "font-size": 12, "font-weight": 600, fill: dimH, "font-family": fontCode }, svg);
    hLbl.textContent = "H";
    const wLbl = svgEl("text", { x: startX + cardSize / 2, y: startY + cardSize + 15, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: dimW, "font-family": fontCode }, svg);
    wLbl.textContent = "W";

    const foot = svgEl("text", { x: startX, y: 298, "font-size": 12, fill: ink2 }, svg);
    foot.textContent = `抽样示意叠放方向，你的样本 [${selPos}] 已向上抽出高亮`;
  };

  const renderCurrent = () => {
    if (mode === "grid") renderGrid();
    else renderStack();
  };

  btnGrid.addEventListener("click", () => {
    mode = "grid";
    btnGrid.setAttribute("aria-pressed", "true");
    btnStack.setAttribute("aria-pressed", "false");
    renderCurrent();
  });

  btnStack.addEventListener("click", () => {
    mode = "stack";
    btnGrid.setAttribute("aria-pressed", "false");
    btnStack.setAttribute("aria-pressed", "true");
    renderCurrent();
  });

  if (batch.sheet?.data_url) {
    const img = new Image();
    img.onload = () => {
      if (!alive) return;
      sheetImg = img;
      renderCurrent();
    };
    img.src = batch.sheet.data_url;
  } else {
    renderCurrent();
  }

  return () => {
    alive = false;
  };
}
