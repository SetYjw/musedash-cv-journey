/**
 * Renders L3 view: eval_branch (validation first sample thumbnail + metrics + unchanged confirmation + logits bars).
 */

import { addLegendRow, createFigureShell, cssVar, elText, svgEl } from "../shape.js";

export function mountEvalBranch(host, { stage, trace }) {
  const ev = trace.steps?.evaluate;
  if (!ev) return () => {};

  const sam = ev.sample || {};
  const values = sam.logits || [];
  const probs = sam.probs || [];
  const classes = stage?.classes || [];
  const K = values.length;
  const trueLabel = sam.label;
  const predLabel = sam.pred_label;

  const { main, legend, readout, caption } = createFigureShell(
    host,
    ev.note || `仅演示独立验证集前 ${ev.batch_size} 张，参数与 BN 统计量未改动`
  );

  addLegendRow(legend, `B ${ev.batch_size}`, `独立验证批（来自 val_loader，不参与训练）`, "d-b");
  addLegendRow(legend, `K ${K}`, `验证首图的 ${K} 个类别得分`, "d-k");
  addLegendRow(
    legend,
    "准确率",
    `${(Number(ev.val_acc ?? 0) * 100).toFixed(1)}%${
      ev.val_loss != null ? ` · val_loss = ${ev.val_loss.toFixed(4)}` : ""
    }${ev.val_macro_f1 != null ? ` · macro_f1 = ${ev.val_macro_f1.toFixed(3)}` : ""}`,
    "d-n"
  );

  const resetReadout = () => {
    readout.replaceChildren();
    readout.appendChild(document.createTextNode("验证集第 0 张：真实 "));
    readout.appendChild(elText("b", sam.label_name ?? String(trueLabel)));
    readout.appendChild(document.createTextNode("，预测 "));
    readout.appendChild(elText("b", sam.pred_name ?? String(predLabel)));
    readout.appendChild(document.createElement("br"));
    readout.appendChild(document.createTextNode("悬停下方得分柱查看该验证样本在各类上的得分或概率。"));
  };
  resetReadout();
  legend.appendChild(readout);
  legend.appendChild(caption);

  // Confirmation row: monochrome ✓ + text (no green color!)
  const check = document.createElement("div");
  check.className = "eval-check";
  const unchanged = ev.params_unchanged && ev.buffers_unchanged;
  check.textContent = unchanged
    ? "✓ 参数与 BN 统计量未改动（model.eval() + inference_mode）"
    : "⚠ 检测到验证期间参数或统计量发生变化";
  main.appendChild(check);

  // First validation sample thumbnail + batch metrics
  const header = document.createElement("div");
  header.className = "eval-header";
  if (sam.data_url) {
    const img = document.createElement("img");
    img.className = "eval-thumb";
    img.src = sam.data_url;
    img.alt = `验证集样本 ${sam.index ?? 0}`;
    header.appendChild(img);
  }
  const metrics = document.createElement("div");
  metrics.className = "eval-metrics";

  const m1 = document.createElement("div");
  m1.appendChild(document.createTextNode("val_acc = "));
  m1.appendChild(elText("strong", `${(Number(ev.val_acc ?? 0) * 100).toFixed(1)}%`));
  metrics.appendChild(m1);

  if (ev.val_loss != null) {
    const m2 = document.createElement("div");
    m2.appendChild(document.createTextNode("val_loss = "));
    m2.appendChild(elText("strong", ev.val_loss.toFixed(4)));
    metrics.appendChild(m2);
  }
  if (ev.val_macro_f1 != null) {
    const m3 = document.createElement("div");
    m3.appendChild(document.createTextNode("val_macro_f1 = "));
    m3.appendChild(elText("strong", ev.val_macro_f1.toFixed(4)));
    metrics.appendChild(m3);
  }
  header.appendChild(metrics);
  main.appendChild(header);

  // Raw/softmax toggle + logits bars for validation sample
  const toggle = document.createElement("div");
  toggle.className = "toggle";
  toggle.setAttribute("role", "group");
  toggle.setAttribute("aria-label", "验证得分显示方式");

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

  const ROW = 28;
  const TOP = 24;
  const svg = svgEl("svg", { viewBox: `0 0 470 ${TOP + ROW * K + 12}`, "aria-label": "验证样本类别得分" }, main);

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
    const maxVal = mode === "prob" ? Math.max(2 / Math.max(1, K), ...vals) * 1.15 : absMax * 1.2;
    const xOf = (v) => LX + ((v - minVal) / (maxVal - minVal)) * (RX - LX);
    const zero = xOf(0);

    const kHead = svgEl("text", { x: 8, y: 14, "font-size": 13, "font-weight": 600, fill: dimK, "font-family": fontCode }, svg);
    kHead.textContent = "K";

    svgEl("line", { x1: zero, y1: TOP - 8, x2: zero, y2: TOP + ROW * K - 6, stroke: line, "stroke-width": 1 }, svg);
    if (mode === "prob" && K > 0) {
      const uniform = 1 / K;
      const ux = xOf(uniform);
      svgEl("line", { x1: ux, y1: TOP - 8, x2: ux, y2: TOP + ROW * K - 6, stroke: muted, "stroke-width": 1, "stroke-dasharray": "3 3" }, svg);
      const ut = svgEl("text", { x: ux, y: TOP - 11, "text-anchor": "middle", "font-size": 11, fill: muted, "font-family": fontCode }, svg);
      ut.textContent = `1/${K} = ${uniform.toFixed(2)}`;
    }

    const best = vals.indexOf(Math.max(...vals));
    vals.forEach((v, k) => {
      const y = TOP + k * ROW;
      const isTrue = k === trueLabel;
      const isBest = k === best;

      const rowBg = svgEl("rect", { x: 0, y: y - 3, width: 470, height: ROW - 2, rx: 4, fill: cssVar("--surface"), opacity: 0 }, svg);
      const kt = svgEl("text", { x: 8, y: y + 13, "font-size": 11, fill: dimK, "font-family": fontCode }, svg);
      kt.textContent = String(k);
      const ct = svgEl("text", { x: 24, y: y + 13, "font-size": 12.5, fill: isTrue ? ink : ink2, "font-weight": isTrue ? 600 : 400 }, svg);
      ct.textContent = classes[k] ?? String(k);

      const x0 = Math.min(zero, xOf(v));
      const w = Math.abs(xOf(v) - zero);
      svgEl("rect", { x: x0, y: y + 2, width: Math.max(w, 1.5), height: 15, rx: 2, fill: isTrue ? dimK : ink2, opacity: isTrue ? 1 : 0.45 }, svg);

      const tag = isTrue && isBest ? " 真实·预测" : isTrue ? " 真实" : isBest ? " 预测" : "";
      const vt = svgEl(
        "text",
        {
          x: v >= 0 ? xOf(v) + 6 : x0 - 6,
          y: y + 13,
          "text-anchor": v >= 0 ? "start" : "end",
          "font-size": 11,
          fill: isTrue ? ink : ink2,
          "font-family": fontCode,
        },
        svg
      );
      vt.textContent = (mode === "prob" ? v.toFixed(3) : v.toFixed(2)) + tag;

      const hit = svgEl("rect", { x: 0, y: y - 3, width: 470, height: ROW - 2, fill: "transparent", style: "cursor:pointer" }, svg);
      hit.addEventListener("mouseenter", () => {
        rowBg.setAttribute("opacity", "0.9");
        readout.replaceChildren();
        const code = document.createElement("code");
        code.appendChild(document.createTextNode(mode === "prob" ? "val_probs[" : "val_logits["));
        code.appendChild(elText("span", "0", "d-b"));
        code.appendChild(document.createTextNode(", "));
        code.appendChild(elText("span", k, "d-k"));
        code.appendChild(document.createTextNode("]"));
        readout.appendChild(code);
        readout.appendChild(document.createTextNode(" = "));
        readout.appendChild(elText("b", mode === "prob" ? `${(v * 100).toFixed(1)}%` : v.toFixed(4)));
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
