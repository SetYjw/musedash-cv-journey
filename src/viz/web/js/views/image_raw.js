/**
 * Renders L3 views: image_raw & dataset_sample (grayscale 28x28 and RGB 32x32 / 96x96).
 */

import {
  addLegendRow,
  createFigureShell,
  cssVar,
  drawHWRulers,
  elText,
  loadImageData,
  paintGrayToCanvas,
  svgEl,
} from "../shape.js";

function renderReadoutDefault(readout, channels) {
  readout.replaceChildren(
    document.createTextNode(
      channels === 1
        ? "把鼠标移到图上，查看每个像素的坐标和亮度值（0–255）。"
        : "把鼠标移到图上，查看每个像素的坐标和 RGB 三通道原始值（0–255）。"
    )
  );
}

function renderPixelReadout(readout, row, col, channels, value) {
  readout.replaceChildren();
  const code = document.createElement("code");
  code.appendChild(document.createTextNode("img["));
  code.appendChild(elText("span", row, "d-h"));
  code.appendChild(document.createTextNode(", "));
  code.appendChild(elText("span", col, "d-w"));
  if (channels === 3) {
    code.appendChild(document.createTextNode(", "));
    code.appendChild(elText("span", ":", "d-c"));
  }
  code.appendChild(document.createTextNode("]"));
  readout.appendChild(code);

  readout.appendChild(document.createTextNode(" = "));
  const valStr = channels === 1 ? String(value) : `(${value[0]}, ${value[1]}, ${value[2]})`;
  readout.appendChild(elText("b", valStr));
  readout.appendChild(document.createElement("br"));

  readout.appendChild(document.createTextNode("第 "));
  readout.appendChild(elText("span", row, "d-h"));
  readout.appendChild(document.createTextNode(" 行、第 "));
  readout.appendChild(elText("span", col, "d-w"));
  readout.appendChild(
    document.createTextNode(channels === 1 ? " 列的灰度亮度" : " 列的红 / 绿 / 蓝原始整数")
  );
}

export function mountImageRaw(host, { node, trace }) {
  let alive = true;
  const raw = trace.steps?.raw;
  const ds = trace.steps?.dataset;
  const sample = trace.sample;
  if (!raw) return () => {};

  const isDataset = node.L3_view?.kind === "dataset_sample";
  const width = raw.width;
  const height = raw.height;
  const channels = raw.channels || 1;

  const captionText =
    sample != null
      ? `训练集第 ${sample.index} 张 · 标签 ${sample.label}（${sample.label_name}）`
      : node.L3_view?.caption || "";

  const { main, legend, readout, caption } = createFigureShell(host, captionText);

  // Legend
  addLegendRow(legend, `H ${height}`, `高：${height} 行像素，从上往下编号 0–${height - 1}`, "d-h");
  addLegendRow(legend, `W ${width}`, `宽：${width} 列像素，从左往右编号 0–${width - 1}`, "d-w");
  if (channels === 3) {
    addLegendRow(legend, "C 3", "通道：每个像素含 R / G / B 三个 0–255 整数", "d-c");
  } else {
    addLegendRow(legend, "值", `0 是黑，255 是白，共 ${height * width} 个整数`, "d-n");
  }
  if (isDataset && ds) {
    addLegendRow(
      legend,
      `K ${ds.class_names?.length || ""}`.trim(),
      `标签 ${ds.label}（${ds.label_name}），该类共 ${ds.class_count} 张`,
      "d-k"
    );
  }
  renderReadoutDefault(readout, channels);
  legend.appendChild(readout);
  legend.appendChild(caption);

  // SVG canvas layout
  const side = channels === 1 && width === 28 ? 392 : 384;
  const OX = 50;
  const OY = 40;
  const svg = svgEl(
    "svg",
    { viewBox: `0 0 ${OX + side + 28} ${OY + side + 30}`, "aria-label": "原图像素网格" },
    main
  );

  const dimH = cssVar("--dim-h");
  const dimW = cssVar("--dim-w");
  const frame = cssVar("--pixel-frame");

  const fo = svgEl("foreignObject", { x: OX, y: OY, width: side, height: side }, svg);
  const canvas = document.createElement("canvas");
  canvas.width = side;
  canvas.height = side;
  canvas.style.cssText = "display:block;width:100%;height:100%;image-rendering:pixelated;";
  fo.appendChild(canvas);

  let rgbaPixels = null;
  if (channels === 1 && Array.isArray(raw.matrix)) {
    paintGrayToCanvas(canvas, raw.matrix, width, height);
  } else if (raw.data_url) {
    loadImageData(raw.data_url, width, height)
      .then(({ img, data }) => {
        if (!alive) return;
        rgbaPixels = data;
        const ctx = canvas.getContext("2d");
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(img, 0, 0, side, side);
      })
      .catch(() => {});
  }

  svgEl(
    "rect",
    { x: OX - 0.5, y: OY - 0.5, width: side + 1, height: side + 1, fill: "none", stroke: frame, "stroke-width": 1 },
    svg
  );

  drawHWRulers(svg, { ox: OX, oy: OY, wPx: side, hPx: side, width, height });

  // Hover crosshair
  const cellW = side / width;
  const cellH = side / height;
  const rowBand = svgEl("rect", { x: OX, y: 0, width: side, height: Math.max(cellH, 2), fill: dimH, opacity: 0 }, svg);
  const colBand = svgEl("rect", { x: 0, y: OY, width: Math.max(cellW, 2), height: side, fill: dimW, opacity: 0 }, svg);
  const cellBox = svgEl(
    "rect",
    { x: 0, y: 0, width: Math.max(cellW, 2), height: Math.max(cellH, 2), fill: "none", stroke: frame, "stroke-width": 2, opacity: 0 },
    svg
  );

  const hideHover = () => {
    rowBand.setAttribute("opacity", "0");
    colBand.setAttribute("opacity", "0");
    cellBox.setAttribute("opacity", "0");
  };

  const onMove = (e) => {
    const ctm = svg.getScreenCTM();
    if (!ctm) return;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(ctm.inverse());
    const col = Math.floor((p.x - OX) / cellW);
    const row = Math.floor((p.y - OY) / cellH);
    if (row < 0 || row >= height || col < 0 || col >= width) {
      hideHover();
      return;
    }
    rowBand.setAttribute("y", String(OY + row * cellH));
    rowBand.setAttribute("opacity", "0.18");
    colBand.setAttribute("x", String(OX + col * cellW));
    colBand.setAttribute("opacity", "0.18");
    cellBox.setAttribute("x", String(OX + col * cellW));
    cellBox.setAttribute("y", String(OY + row * cellH));
    cellBox.setAttribute("opacity", "1");

    const idx = row * width + col;
    if (channels === 1 && Array.isArray(raw.matrix)) {
      renderPixelReadout(readout, row, col, 1, raw.matrix[idx]);
    } else if (rgbaPixels) {
      const o = idx * 4;
      renderPixelReadout(
        readout,
        row,
        col,
        channels,
        channels === 1 ? rgbaPixels[o] : [rgbaPixels[o], rgbaPixels[o + 1], rgbaPixels[o + 2]]
      );
    }
  };

  const onLeave = () => {
    hideHover();
    renderReadoutDefault(readout, channels);
  };

  svg.addEventListener("mousemove", onMove);
  svg.addEventListener("mouseleave", onLeave);

  // Extra dataset_sample line & class strip
  if (isDataset && ds) {
    const meta = document.createElement("div");
    meta.className = "ds-meta";
    meta.appendChild(document.createTextNode(`train_ds[${ds.index}] → (图, `));
    meta.appendChild(elText("span", String(ds.label), "d-k"));
    meta.appendChild(document.createTextNode(` · ${ds.label_name})`));
    main.appendChild(meta);

    if (Array.isArray(ds.class_names) && ds.class_names.length > 0) {
      const strip = document.createElement("div");
      strip.className = "class-strip";
      ds.class_names.forEach((cls, i) => {
        const item = document.createElement("span");
        item.className = i === ds.label ? "class-item active" : "class-item";
        item.appendChild(elText("span", `${i} `, "code d-k"));
        item.appendChild(document.createTextNode(cls));
        strip.appendChild(item);
      });
      main.appendChild(strip);
    }
  }

  return () => {
    alive = false;
    svg.removeEventListener("mousemove", onMove);
    svg.removeEventListener("mouseleave", onLeave);
  };
}
