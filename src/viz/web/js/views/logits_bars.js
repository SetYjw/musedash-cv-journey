/**
 * Renders L3 view: logits_bars (K horizontal bars with raw logits / softmax toggle + hover readout).
 */

import { addLegendRow, createFigureShell, cssVar, elText, svgEl } from "../shape.js";

export function mountLogitsBars(host, { trace }) {
  const lg = trace.steps?.logits;
  const pos = trace.sample?.selected_pos ?? 0;
  const B = lg?.batch_shape?.[0] ?? trace.steps?.batch?.batch_size ?? 64;
  if (!lg) return () => {};

  const values = lg.values || [];
  const probs = lg.probs || [];
  const classes = lg.class_names || [];
  const K = values.length;
  const trueLabel = lg.true_label;
  const predLabel = lg.pred_label;

  const { main, legend, readout, caption } = createFigureShell(
    host,
    `只画了 images[${pos}] 这一行；整批 logits 共 ${B} 行`
  );

  addLegendRow(legend, `K ${K}`, `类别：每张图 ${K} 个分数，一类一个`, "d-k");
  addLegendRow(legend, `B ${B}`, `本批共 ${B} 张图，当前展示第 ${pos} 行`, "d-b");

  const resetReadout = () => {
    readout.replaceChildren();
    readout.appendChild(document.createTextNode("真实类别 "));
    readout.appendChild(elText("b", classes[trueLabel] ?? String(trueLabel)));
    readout.appendChild(document.createTextNode("，模型当前最高分给到 "));
    readout.appendChild(elText("b", classes[predLabel] ?? String(predLabel)));
    readout.appendChild(document.createTextNode("。"));
    readout.appendChild(document.createElement("br"));
    readout.appendChild(
      document.createTextNode(lg.note || `随机初始化模型尚未训练，各类概率接近均匀分布 1/${K}。`)
    );
  };
  resetReadout();
  legend.appendChild(readout);
  legend.appendChild(caption);

  // Mode toggle
  const toggle = document.createElement("div");
  toggle.className = "toggle";
  toggle.setAttribute("role", "group");
  toggle.setAttribute("aria-label", "显示方式");

  const btnRaw = document.createElement("button");
  btnRaw.type = "button";
  btnRaw.textContent = "原始得分";
  btnRaw.setAttribute("aria-pressed", "true");

  const btnProb = document.createElement("button");
  btnProb.type = "button";
  btnProb.textContent = "softmax 概率";
  btnProb.setAttribute("aria-pressed", "false");

  toggle.appendChild(btnRaw);
  toggle.appendChild(btnProb);
  main.appendChild(toggle);

  const ROW = 30;
  const TOP = 26;
  const svgH = TOP + ROW * K + 14;
  const svg = svgEl("svg", { viewBox: `0 0 470 ${svgH}`, "aria-label": `${K} 个类别的得分` }, main);

  const draw = (mode) => {
    svg.replaceChildren();
    const vals = mode === "prob" ? probs : values;
    const dimK = cssVar("--dim-k");
    const ink = cssVar("--ink");
    const ink2 = cssVar("--ink-2");
    const line = cssVar("--line");
    const muted = cssVar("--muted");
    const fontCode = cssVar("--font-code");

    const LX = 82;
    const RX = 420;
    const absMax = Math.max(0.25, ...vals.map((v) => Math.abs(v)));
    const minVal = mode === "prob" ? 0 : -absMax * 1.2;
    const maxVal = mode === "prob" ? Math.max(2 / K, ...vals) * 1.15 : absMax * 1.2;
    const xOf = (v) => LX + ((v - minVal) / (maxVal - minVal)) * (RX - LX);
    const zero = xOf(0);

    // K axis title on top-left
    const kHead = svgEl("text", { x: 8, y: 14, "font-size": 13, "font-weight": 600, fill: dimK, "font-family": fontCode }, svg);
    kHead.textContent = "K";

    // Zero line
    svgEl("line", { x1: zero, y1: TOP - 8, x2: zero, y2: TOP + ROW * K - 6, stroke: line, "stroke-width": 1 }, svg);
    const zLbl = svgEl("text", { x: zero, y: TOP - 12, "text-anchor": "middle", "font-size": 11, fill: muted, "font-family": fontCode }, svg);
    zLbl.textContent = "0";

    // Uniform baseline in probability mode
    if (mode === "prob" && K > 0) {
      const uniform = 1 / K;
      const ux = xOf(uniform);
      svgEl("line", { x1: ux, y1: TOP - 8, x2: ux, y2: TOP + ROW * K - 6, stroke: muted, "stroke-width": 1, "stroke-dasharray": "3 3" }, svg);
      const ut = svgEl("text", { x: ux, y: TOP - 12, "text-anchor": "middle", "font-size": 11, fill: muted, "font-family": fontCode }, svg);
      ut.textContent = `1/${K} = ${uniform.toFixed(2)}`;
    }

    const best = vals.indexOf(Math.max(...vals));
    vals.forEach((v, k) => {
      const y = TOP + k * ROW;
      const isTrue = k === trueLabel;
      const isBest = k === best;

      const rowBg = svgEl("rect", { x: 0, y: y - 3, width: 470, height: ROW - 2, rx: 4, fill: cssVar("--surface"), opacity: 0 }, svg);

      const kt = svgEl("text", { x: 8, y: y + 14, "font-size": 11, fill: dimK, "font-family": fontCode }, svg);
      kt.textContent = String(k);

      const ct = svgEl("text", { x: 24, y: y + 14, "font-size": 12.5, fill: isTrue ? ink : ink2, "font-weight": isTrue ? 600 : 400 }, svg);
      ct.textContent = classes[k] ?? String(k);

      const x0 = Math.min(zero, xOf(v));
      const w = Math.abs(xOf(v) - zero);
      svgEl("rect", { x: x0, y: y + 3, width: Math.max(w, 1.5), height: 16, rx: 2, fill: isTrue ? dimK : ink2, opacity: isTrue ? 1 : 0.45 }, svg);

      const valText = mode === "prob" ? v.toFixed(3) : v.toFixed(2);
      const tag = isTrue && isBest ? " 真实·最高" : isTrue ? " 真实" : isBest ? " 最高" : "";
      const vt = svgEl(
        "text",
        {
          x: v >= 0 ? xOf(v) + 6 : x0 - 6,
          y: y + 14,
          "text-anchor": v >= 0 ? "start" : "end",
          "font-size": 11,
          fill: isTrue ? ink : ink2,
          "font-family": fontCode,
        },
        svg
      );
      vt.textContent = valText + tag;

      const hit = svgEl("rect", { x: 0, y: y - 3, width: 470, height: ROW - 2, fill: "transparent", style: "cursor:pointer" }, svg);
      hit.addEventListener("mouseenter", () => {
        rowBg.setAttribute("opacity", "0.9");
        readout.replaceChildren();
        const code = document.createElement("code");
        code.appendChild(document.createTextNode(mode === "prob" ? "probs[" : "logits["));
        code.appendChild(elText("span", pos, "d-b"));
        code.appendChild(document.createTextNode(", "));
        code.appendChild(elText("span", k, "d-k"));
        code.appendChild(document.createTextNode("]"));
        readout.appendChild(code);
        readout.appendChild(document.createTextNode(" = "));
        readout.appendChild(elText("b", mode === "prob" ? `${(v * 100).toFixed(1)}%` : v.toFixed(4)));
        readout.appendChild(document.createElement("br"));
        readout.appendChild(
          document.createTextNode(
            `类别 ${k}（${classes[k] ?? k}）${isTrue ? " · 这是真实标签" : isBest ? " · 当前最高分" : ""}`
          )
        );
      });
      hit.addEventListener("mouseleave", () => {
        rowBg.setAttribute("opacity", "0");
        resetReadout();
      });
    });
  };

  draw("raw");

  btnRaw.addEventListener("click", () => {
    btnRaw.setAttribute("aria-pressed", "true");
    btnProb.setAttribute("aria-pressed", "false");
    draw("raw");
  });
  btnProb.addEventListener("click", () => {
    btnRaw.setAttribute("aria-pressed", "false");
    btnProb.setAttribute("aria-pressed", "true");
    draw("prob");
  });

  return () => {};
}
