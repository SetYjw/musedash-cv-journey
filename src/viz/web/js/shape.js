/**
 * Layer 2 shape transformation renderer & dimension semantic color helpers.
 */

export const SVGNS = "http://www.w3.org/2000/svg";

export function svgEl(tag, attrs = {}, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    n.setAttribute(k, String(v));
  }
  if (parent) parent.appendChild(n);
  return n;
}

/**
 * Generates tick indices including 0, maxIdx, and ~3 evenly spaced intermediate points.
 */
export function axisTicks(size) {
  const maxIdx = Math.max(0, size - 1);
  if (maxIdx <= 4) {
    return Array.from({ length: maxIdx + 1 }, (_, i) => i);
  }
  const set = new Set([0, maxIdx]);
  for (let i = 1; i <= 3; i++) {
    // 按尺寸等分（28 → 7/14/21，64 → 16/32/48），刻度间距才会均匀。
    set.add(Math.min(maxIdx, Math.round((size * i) / 4)));
  }
  return Array.from(set).sort((a, b) => a - b);
}

/**
 * Draws a standard top W ruler (orange) and left H ruler (blue) outside an image rect.
 */
export function drawHWRulers(svg, { ox, oy, wPx, hPx, width, height }) {
  const dimH = cssVar("--dim-h");
  const dimW = cssVar("--dim-w");
  const fontCode = cssVar("--font-code");
  const cellW = wPx / width;
  const cellH = hPx / height;

  // W ruler (top)
  svgEl("line", { x1: ox, y1: oy - 18, x2: ox + wPx, y2: oy - 18, stroke: dimW, "stroke-width": 2 }, svg);
  for (const i of axisTicks(width)) {
    const x = ox + (i + 0.5) * cellW;
    svgEl("line", { x1: x, y1: oy - 23, x2: x, y2: oy - 13, stroke: dimW, "stroke-width": 1.5 }, svg);
    const t = svgEl(
      "text",
      { x, y: oy - 28, "text-anchor": "middle", "font-size": 11, fill: dimW, "font-family": fontCode },
      svg
    );
    t.textContent = String(i);
  }
  const tw = svgEl(
    "text",
    { x: ox + wPx + 8, y: oy - 13, "font-size": 13, "font-weight": 600, fill: dimW, "font-family": fontCode },
    svg
  );
  tw.textContent = "W";

  // H ruler (left)
  svgEl("line", { x1: ox - 20, y1: oy, x2: ox - 20, y2: oy + hPx, stroke: dimH, "stroke-width": 2 }, svg);
  for (const i of axisTicks(height)) {
    const y = oy + (i + 0.5) * cellH;
    svgEl("line", { x1: ox - 25, y1: y, x2: ox - 15, y2: y, stroke: dimH, "stroke-width": 1.5 }, svg);
    const t = svgEl(
      "text",
      { x: ox - 30, y: y + 4, "text-anchor": "end", "font-size": 11, fill: dimH, "font-family": fontCode },
      svg
    );
    t.textContent = String(i);
  }
  const th = svgEl(
    "text",
    { x: ox - 20, y: oy + hPx + 20, "text-anchor": "middle", "font-size": 13, "font-weight": 600, fill: dimH, "font-family": fontCode },
    svg
  );
  th.textContent = "H";
}

export function createFigureShell(host, captionText) {
  const root = document.createElement("div");
  root.className = "figure";

  const main = document.createElement("div");
  main.className = "figure-main";
  root.appendChild(main);

  const legend = document.createElement("div");
  legend.className = "legend";
  root.appendChild(legend);

  const readout = document.createElement("div");
  readout.className = "readout";

  const caption = document.createElement("p");
  caption.className = "caption";
  if (captionText) caption.textContent = captionText;

  host.replaceChildren(root);
  return { root, main, legend, readout, caption };
}

export function addLegendRow(legend, symContent, descText, symClass = "d-n") {
  const row = document.createElement("div");
  row.className = "legend-row";
  const sym = document.createElement("span");
  sym.className = `legend-sym ${symClass}`.trim();
  if (typeof symContent === "string") {
    sym.textContent = symContent;
  } else if (symContent instanceof Node) {
    sym.appendChild(symContent);
  }
  const desc = document.createElement("span");
  desc.textContent = descText;
  row.appendChild(sym);
  row.appendChild(desc);
  legend.appendChild(row);
}

export function elText(tag, text, className = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = String(text);
  return node;
}

export function loadImageData(dataUrl, width, height) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const w = width || img.naturalWidth;
      const h = height || img.naturalHeight;
      const cv = document.createElement("canvas");
      cv.width = w;
      cv.height = h;
      const ctx = cv.getContext("2d");
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img, 0, 0, w, h);
      resolve({ img, data: ctx.getImageData(0, 0, w, h).data, width: w, height: h });
    };
    img.onerror = () => reject(new Error("图像解码失败"));
    img.src = dataUrl;
  });
}

export function paintGrayToCanvas(canvas, matrix, width, height) {
  const ctx = canvas.getContext("2d");
  const off = document.createElement("canvas");
  off.width = width;
  off.height = height;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(width, height);
  const n = width * height;
  for (let i = 0; i < n; i++) {
    const v = Math.max(0, Math.min(255, Math.round(matrix[i] ?? 0)));
    const p = i * 4;
    imgData.data[p] = v;
    imgData.data[p + 1] = v;
    imgData.data[p + 2] = v;
    imgData.data[p + 3] = 255;
  }
  octx.putImageData(imgData, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
}

export const ROLE_TO_CLASS = {
  batch: "d-b",
  channel: "d-c",
  height: "d-h",
  width: "d-w",
  class: "d-k",
  feature: "d-n",
  scalar: "d-n",
};

const SYMBOL_TO_CLASS = {
  B: "d-b",
  C: "d-c",
  H: "d-h",
  W: "d-w",
  K: "d-k",
};

const SLOT_ARROW_LABELS = {
  dataset: "按下标取样",
  transform: "ToTensor + Normalize",
  batch: "堆叠 64 张",
  forward: "特征提取",
  logits: "分类头 Linear",
  loss: "CrossEntropyLoss",
  backward: "loss.backward()",
  step: "AdamW.step()",
  evaluate: "eval + inference_mode",
};

const CAPSULE_ARROW_LABELS = {
  "pre.preprocess": "permute + /255",
  "pre.linear_forward": "x @ w + b",
  "pre.mse_loss": "mean((ŷ - y)²)",
  "pre.autograd_backward": "loss.backward()",
  "pre.sgd_step": "w -= lr · grad",
  "live.roi": "双轨裁剪 + 缩放",
  "live.predict": "CNN + Softmax",
  "live.control": "规则状态机",
};

export function roleClass(role, dimRoles) {
  if (dimRoles && dimRoles[role] && dimRoles[role].semantic_color === false) {
    return "d-n";
  }
  return ROLE_TO_CLASS[role] || "d-n";
}

export function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function dimColor(role, dimRoles) {
  if (dimRoles && dimRoles[role] && dimRoles[role].semantic_color === false) {
    return cssVar("--ink-2");
  }
  const map = {
    batch: "--dim-b",
    channel: "--dim-c",
    height: "--dim-h",
    width: "--dim-w",
    class: "--dim-k",
  };
  return cssVar(map[role] || "--ink-2");
}

/**
 * Safely renders text, highlighting standalone semantic dimension letters (B/C/H/W/K).
 * Never uses innerHTML.
 */
export function renderColoredText(text, dimRoles) {
  const frag = document.createDocumentFragment();
  if (!text) return frag;

  const allowed = new Set();
  for (const [sym, cls] of Object.entries(SYMBOL_TO_CLASS)) {
    const roleEntry = dimRoles
      ? Object.values(dimRoles).find((r) => r.symbol === sym)
      : { semantic_color: true };
    if (!roleEntry || roleEntry.semantic_color !== false) {
      allowed.add(sym);
    }
  }

  // Match standalone uppercase dimension letters (not part of longer English identifiers)
  const re = /(?<![A-Za-z0-9_])([BCHWK])(?![A-Za-z0-9_])/g;
  let last = 0;
  let match;
  while ((match = re.exec(text)) !== null) {
    if (match.index > last) {
      frag.appendChild(document.createTextNode(text.slice(last, match.index)));
    }
    const sym = match[1];
    if (allowed.has(sym)) {
      const span = document.createElement("span");
      span.className = SYMBOL_TO_CLASS[sym];
      span.textContent = sym;
      frag.appendChild(span);
    } else {
      frag.appendChild(document.createTextNode(sym));
    }
    last = match.index + sym.length;
  }
  if (last < text.length) {
    frag.appendChild(document.createTextNode(text.slice(last)));
  }
  return frag;
}

function renderPort(port, dimRoles, changedSet, highlightChanges) {
  const wrap = document.createElement("div");
  wrap.className = "shape";

  const lbl = document.createElement("span");
  lbl.className = "shape-label";
  lbl.textContent = port.name || "";
  wrap.appendChild(lbl);

  const dims = Array.isArray(port.dims) ? port.dims : [];
  if (dims.length === 0) {
    const scalarSpan = document.createElement("span");
    scalarSpan.className = highlightChanges && changedSet.has("scalar") ? "d-n changed" : "d-n";
    scalarSpan.textContent = "()";
    wrap.appendChild(scalarSpan);
  } else {
    wrap.appendChild(document.createTextNode("("));
    dims.forEach(([size, role], idx) => {
      if (idx > 0) wrap.appendChild(document.createTextNode(", "));
      const span = document.createElement("span");
      const cls = roleClass(role, dimRoles);
      const isChanged = highlightChanges && changedSet.has(role);
      span.className = isChanged ? `${cls} changed` : cls;
      span.textContent = String(size);
      wrap.appendChild(span);
    });
    if (dims.length === 1) {
      wrap.appendChild(document.createTextNode(","));
    }
    wrap.appendChild(document.createTextNode(")"));
  }

  if (port.dtype) {
    const dt = document.createElement("span");
    dt.className = "dtype";
    dt.textContent = port.dtype;
    wrap.appendChild(dt);
  }

  return wrap;
}

function renderArrow(label) {
  const wrap = document.createElement("span");
  wrap.className = "arrow";
  const text = document.createElement("span");
  text.textContent = label || "";
  wrap.appendChild(text);

  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("viewBox", "0 0 56 10");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVGNS, "path");
  path.setAttribute("d", "M0 5 H50 M45 1 L51 5 L45 9");
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.5");
  svg.appendChild(path);
  wrap.appendChild(svg);
  return wrap;
}

function resolveArrowLabel(node, slotId, stageId) {
  if (CAPSULE_ARROW_LABELS[node.node_id]) return CAPSULE_ARROW_LABELS[node.node_id];
  if (slotId === "forward") {
    return stageId === "lab02" ? "Flatten + Linear" : "卷积 + 池化";
  }
  if (slotId === "logits") {
    return stageId === "lab02"
      ? "Linear(256, 10)"
      : stageId === "lab03"
        ? "Linear(128, 10)"
        : "Linear(256, 4)";
  }
  if (slotId === "transform") {
    return stageId === "lab02" ? "ToTensor + Normalize" : "增强 + Normalize";
  }
  return SLOT_ARROW_LABELS[slotId] || "变换";
}

export function renderShapeSection(node, dimRoles, { slotId = null, stageId = null } = {}) {
  const frag = document.createDocumentFragment();
  const shapeInfo = node.L2_shape;
  if (!shapeInfo) return frag;

  const inputs = Array.isArray(shapeInfo.inputs) ? shapeInfo.inputs : [];
  const outputs = Array.isArray(shapeInfo.outputs) ? shapeInfo.outputs : [];
  const changedSet = new Set(Array.isArray(shapeInfo.changed_roles) ? shapeInfo.changed_roles : []);

  const row = document.createElement("div");
  row.className = "shape-row";

  if (inputs.length > 0) {
    const inGroup = document.createElement("div");
    inGroup.className = "shape-group";
    inputs.forEach((p) => inGroup.appendChild(renderPort(p, dimRoles, changedSet, false)));
    row.appendChild(inGroup);
  }

  if (inputs.length > 0 && outputs.length > 0) {
    row.appendChild(renderArrow(resolveArrowLabel(node, slotId, stageId)));
  }

  if (outputs.length > 0) {
    const outGroup = document.createElement("div");
    outGroup.className = "shape-group";
    outputs.forEach((p) =>
      outGroup.appendChild(renderPort(p, dimRoles, changedSet, inputs.length > 0))
    );
    row.appendChild(outGroup);
  }

  if (inputs.length > 0 && outputs.length === 0) {
    row.appendChild(renderArrow(resolveArrowLabel(node, slotId, stageId)));
    const out = document.createElement("div");
    out.className = "shape";
    const lbl = document.createElement("span");
    lbl.className = "shape-label";
    lbl.textContent = "动作列表";
    out.appendChild(lbl);
    const val = document.createElement("span");
    val.className = "d-n";
    val.textContent = "list[Action]";
    out.appendChild(val);
    row.appendChild(out);
  }

  frag.appendChild(row);

  if (shapeInfo.note) {
    const p = document.createElement("p");
    p.className = "shape-note";
    p.appendChild(renderColoredText(shapeInfo.note, dimRoles));
    frag.appendChild(p);
  }

  return frag;
}
