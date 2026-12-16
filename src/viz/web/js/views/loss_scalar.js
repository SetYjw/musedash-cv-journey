/**
 * Renders L3 view: loss_scalar (32/600 scalar big number + 0..5 ruler with ln K baseline + optional V1 class weights).
 */

import { addLegendRow, createFigureShell, cssVar, elText, svgEl } from "../shape.js";

export function mountLossScalar(host, { node, stage, trace }) {
  const ls = trace.steps?.loss;
  const sample = trace.sample;
  if (!ls) return () => {};

  const classes = stage?.classes || [];
  const K = classes.length || 10;
  const batchLoss = Number(ls.batch_loss ?? 0);
  const sampleLoss = Number(ls.sample_loss ?? 0);
  const lnK = Number(ls.ln_k ?? Math.log(K));
  const trueProb = Number(ls.true_prob ?? 0);
  const weights = Array.isArray(ls.class_weights) ? ls.class_weights : null;

  const { main, legend, readout, caption } = createFigureShell(
    host,
    node.L3_view?.caption || "整批损失是对批内所有样本归约得到的单个标量"
  );

  addLegendRow(legend, "()", "标量（0 维张量），没有行、列或批次轴", "d-n");
  addLegendRow(
    legend,
    "基线",
    `均匀瞎猜（每类 1/${K}）时交叉熵恰为 ln(${K}) ≈ ${lnK.toFixed(2)}`,
    "d-n"
  );
  addLegendRow(
    legend,
    "本样本",
    `真实类概率 ${(trueProb * 100).toFixed(1)}%，-ln(p) = ${sampleLoss.toFixed(4)}`,
    "d-n"
  );

  const resetReadout = () => {
    readout.replaceChildren();
    readout.appendChild(document.createTextNode("整批平均损失 "));
    readout.appendChild(elText("b", batchLoss.toFixed(4)));
    readout.appendChild(document.createTextNode("，本样本（"));
    readout.appendChild(elText("b", sample?.label_name ?? ""));
    readout.appendChild(document.createTextNode("）损失 "));
    readout.appendChild(elText("b", sampleLoss.toFixed(4)));
    readout.appendChild(document.createElement("br"));
    readout.appendChild(document.createTextNode("悬停下方标尺标记或类别权重条查看详细读数。"));
  };
  resetReadout();
  legend.appendChild(readout);
  legend.appendChild(caption);

  // Big scalar hero (32px / 600 mono — only large number on site)
  const hero = document.createElement("div");
  hero.className = "loss-hero";
  hero.appendChild(elText("span", batchLoss.toFixed(4), "loss-big"));
  hero.appendChild(elText("span", `${ls.criterion || "CrossEntropyLoss"} · 整批平均`, "loss-sub"));
  main.appendChild(hero);

  // Horizontal ruler 0..maxScale
  const maxVal = Math.max(5, Math.ceil(Math.max(batchLoss, sampleLoss, lnK) + 0.5));
  const svg = svgEl("svg", { viewBox: "0 0 440 124", "aria-label": "损失值标尺" }, main);
  const ink = cssVar("--ink");
  const ink2 = cssVar("--ink-2");
  const line = cssVar("--line");
  const muted = cssVar("--muted");
  const surface = cssVar("--surface");
  const fontCode = cssVar("--font-code");

  const LX = 24;
  const RX = 416;
  const Y = 64;
  const xOf = (v) => LX + (Math.max(0, Math.min(maxVal, v)) / maxVal) * (RX - LX);

  // Axis track
  svgEl("line", { x1: LX, y1: Y, x2: RX, y2: Y, stroke: line, "stroke-width": 3, "stroke-linecap": "round" }, svg);

  // Integer ticks
  for (let v = 0; v <= maxVal; v++) {
    const x = xOf(v);
    svgEl("line", { x1: x, y1: Y - 5, x2: x, y2: Y + 5, stroke: muted, "stroke-width": 1.2 }, svg);
    const t = svgEl("text", { x, y: Y + 22, "text-anchor": "middle", "font-size": 11, fill: muted, "font-family": fontCode }, svg);
    t.textContent = String(v);
  }

  // ln(K) dashed baseline
  const xLn = xOf(lnK);
  svgEl("line", { x1: xLn, y1: 18, x2: xLn, y2: Y + 10, stroke: muted, "stroke-width": 1.4, "stroke-dasharray": "4 3" }, svg);
  const lnLbl = svgEl("text", { x: xLn, y: 12, "text-anchor": "middle", "font-size": 11, fill: muted, "font-family": fontCode }, svg);
  lnLbl.textContent = `ln(${K}) = ${lnK.toFixed(2)}`;

  // Sample loss hollow dot
  const xSam = xOf(sampleLoss);
  const samGroup = svgEl("g", { style: "cursor:pointer" }, svg);
  svgEl("circle", { cx: xSam, cy: Y, r: 7, fill: surface, stroke: ink, "stroke-width": 2 }, samGroup);
  const samLbl = svgEl(
    "text",
    {
      x: xSam,
      y: Math.abs(xSam - xOf(batchLoss)) < 54 ? Y + 42 : Y - 14,
      "text-anchor": "middle",
      "font-size": 11,
      fill: ink2,
      "font-family": fontCode,
    },
    samGroup
  );
  samLbl.textContent = `本样本 ${sampleLoss.toFixed(2)}`;

  samGroup.addEventListener("mouseenter", () => {
    readout.replaceChildren();
    readout.appendChild(elText("code", "sample_loss = -ln(p_true)"));
    readout.appendChild(document.createTextNode(" = "));
    readout.appendChild(elText("b", sampleLoss.toFixed(4)));
    readout.appendChild(document.createElement("br"));
    readout.appendChild(document.createTextNode(`真值类别预测概率 p = ${(trueProb * 100).toFixed(2)}%`));
  });
  samGroup.addEventListener("mouseleave", resetReadout);

  // Batch loss filled dot
  const xBat = xOf(batchLoss);
  const batGroup = svgEl("g", { style: "cursor:pointer" }, svg);
  svgEl("circle", { cx: xBat, cy: Y, r: 7.5, fill: ink, stroke: surface, "stroke-width": 2 }, batGroup);
  const batNearLn = Math.abs(xBat - xLn) < 46;
  const batLblX = batNearLn ? (xBat >= xLn ? xBat + 10 : xBat - 10) : xBat;
  const batAnchor = batNearLn ? (xBat >= xLn ? "start" : "end") : "middle";
  const batLbl = svgEl(
    "text",
    { x: batLblX, y: Y - 16, "text-anchor": batAnchor, "font-size": 11, "font-weight": 600, fill: ink, "font-family": fontCode },
    batGroup
  );
  batLbl.textContent = `整批 ${batchLoss.toFixed(2)}`;

  batGroup.addEventListener("mouseenter", () => {
    readout.replaceChildren();
    readout.appendChild(elText("code", "loss.item()"));
    readout.appendChild(document.createTextNode(" = "));
    readout.appendChild(elText("b", batchLoss.toFixed(4)));
    readout.appendChild(document.createElement("br"));
    readout.appendChild(document.createTextNode(`与均匀瞎猜基线 ln(${K}) 差 ${(batchLoss - lnK).toFixed(4)}`));
  });
  batGroup.addEventListener("mouseleave", resetReadout);

  // Optional V1 class weights bar chart
  if (weights && weights.length > 0) {
    const dimK = cssVar("--dim-k");
    const maxW = Math.max(1, ...weights);
    const wSvg = svgEl("svg", { viewBox: `0 0 440 ${24 + weights.length * 26 + 8}`, "aria-label": "类别权重" }, main);
    const title = svgEl("text", { x: 8, y: 14, "font-size": 12, fill: ink2 }, wSvg);
    title.textContent = "V1 类别权重（样本越少的类别权重越大）";

    weights.forEach((w, k) => {
      const y = 26 + k * 26;
      const kt = svgEl("text", { x: 8, y: y + 13, "font-size": 11, fill: dimK, "font-family": fontCode }, wSvg);
      kt.textContent = String(k);
      const cn = svgEl("text", { x: 24, y: y + 13, "font-size": 12.5, fill: k === sample?.label ? ink : ink2 }, wSvg);
      cn.textContent = classes[k] ?? String(k);
      const bw = (w / maxW) * 260;
      svgEl("rect", { x: 96, y: y + 2, width: Math.max(2, bw), height: 14, rx: 2, fill: k === sample?.label ? dimK : ink2, opacity: k === sample?.label ? 1 : 0.45 }, wSvg);
      const vt = svgEl("text", { x: 96 + bw + 6, y: y + 13, "font-size": 11, fill: ink2, "font-family": fontCode }, wSvg);
      vt.textContent = w.toFixed(3);

      const hit = svgEl("rect", { x: 0, y: y - 2, width: 440, height: 24, fill: "transparent", style: "cursor:pointer" }, wSvg);
      hit.addEventListener("mouseenter", () => {
        readout.replaceChildren();
        const code = document.createElement("code");
        code.appendChild(document.createTextNode("class_weights["));
        code.appendChild(elText("span", k, "d-k"));
        code.appendChild(document.createTextNode("]"));
        readout.appendChild(code);
        readout.appendChild(document.createTextNode(" = "));
        readout.appendChild(elText("b", w.toFixed(4)));
        readout.appendChild(document.createElement("br"));
        readout.appendChild(document.createTextNode(`类别 ${classes[k] ?? k} 在加权交叉熵中的权重`));
      });
      hit.addEventListener("mouseleave", resetReadout);
    });
  }

  return () => {};
}
