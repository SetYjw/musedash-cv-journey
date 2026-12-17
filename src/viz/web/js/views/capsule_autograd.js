/**
 * Lab 01 capsule view:
 * - frame "fit": 4-stage SGD stepper + interactive fit SVG (+ loss(w) parabola toggle) + 42-step slider
 * - frame "accumulate": independent scalar demo (3 + 3 = 6 vs 0 + 3 = 3) + link back to zero_grad()
 */

import { elText, svgEl } from "../shape.js";

function findLines(codeText, patterns) {
  if (!codeText) return [];
  const lines = codeText.split(/\r?\n/);
  const out = [];
  lines.forEach((line, idx) => {
    const code = line.split("#")[0]; // 只匹配代码，不被注释里的同名文字带偏
    if (patterns.some((p) => code.includes(p))) {
      out.push(idx + 1);
    }
  });
  return out;
}

function computeNextStep(cur, nextSample, lr, xArr, yArr) {
  if (nextSample && nextSample.step === cur.step + 1) {
    return {
      w: nextSample.w,
      b: nextSample.b,
      loss: nextSample.loss,
    };
  }
  const w1 = cur.w - lr * cur.w_grad;
  const b1 = cur.b - lr * cur.b_grad;
  let sum = 0;
  for (let i = 0; i < xArr.length; i++) {
    const err = w1 * xArr[i] + b1 - yArr[i];
    sum += err * err;
  }
  return {
    w: w1,
    b: b1,
    loss: xArr.length ? sum / xArr.length : cur.loss,
  };
}

function renderFitSvg(values, cur, next, stageIdx) {
  const xArr = values.x || [];
  const yArr = values.y || [];
  const hiIdx = values.highlight_index ?? Math.max(0, xArr.length - 1);
  const W = 380;
  const H = 216;
  const px = (x) => 28 + ((x + 2.2) / 4.4) * (W - 38);
  const py = (y) => H - 22 - ((y + 9) / 16) * (H - 32);

  const svg = svgEl("svg", {
    class: "cap-plot",
    viewBox: `0 0 ${W} ${H}`,
    "aria-label": "线性回归拟合与残差图",
  });

  // Axes
  svgEl("line", { x1: px(0), y1: 10, x2: px(0), y2: H - 22, stroke: "var(--rule)", "stroke-width": 1 }, svg);
  svgEl("line", { x1: 28, y1: py(0), x2: W - 10, y2: py(0), stroke: "var(--rule)", "stroke-width": 1 }, svg);

  const zeroLbl = svgEl("text", { x: 24, y: py(0) + 4, "font-size": 11, fill: "var(--muted)", "text-anchor": "end" }, svg);
  zeroLbl.textContent = "0";
  const yLbl = svgEl("text", { x: px(0) + 6, y: 18, "font-size": 11, fill: "var(--muted)" }, svg);
  yLbl.textContent = "y";

  // Residual vertical segments from stage 1 ("算误差") onward
  if (stageIdx >= 1) {
    for (let i = 0; i < xArr.length; i += 4) {
      const xi = xArr[i];
      const yi = yArr[i];
      svgEl(
        "line",
        {
          x1: px(xi),
          y1: py(yi),
          x2: px(xi),
          y2: py(cur.w * xi + cur.b),
          stroke: "var(--muted)",
          "stroke-width": 1,
          opacity: 0.55,
        },
        svg
      );
    }
    // Highlight residual at highlight_index (x = 2.0)
    if (hiIdx < xArr.length) {
      const xh = xArr[hiIdx];
      const yh = yArr[hiIdx];
      svgEl(
        "line",
        {
          x1: px(xh),
          y1: py(yh),
          x2: px(xh),
          y2: py(cur.w * xh + cur.b),
          stroke: "var(--ink)",
          "stroke-width": 1.6,
        },
        svg
      );
    }
  }

  // Target scatter points
  for (let i = 0; i < xArr.length; i += 2) {
    svgEl("circle", { cx: px(xArr[i]), cy: py(yArr[i]), r: 2, fill: "var(--ink-2)" }, svg);
  }

  // Current prediction line
  svgEl(
    "line",
    {
      x1: px(-2.2),
      y1: py(cur.w * -2.2 + cur.b),
      x2: px(2.2),
      y2: py(cur.w * 2.2 + cur.b),
      stroke: "var(--ink)",
      "stroke-width": 2.5,
    },
    svg
  );

  // Dashed next-step line in stage 3 ("更新")
  if (stageIdx === 3 && cur.step < 200) {
    svgEl(
      "line",
      {
        x1: px(-2.2),
        y1: py(next.w * -2.2 + next.b),
        x2: px(2.2),
        y2: py(next.w * 2.2 + next.b),
        stroke: "var(--ink)",
        "stroke-width": 1.5,
        "stroke-dasharray": "5 4",
      },
      svg
    );
  }

  // Highlight sample point (2, 5.8)
  if (hiIdx < xArr.length) {
    const hx = px(xArr[hiIdx]);
    const hy = py(yArr[hiIdx]);
    svgEl("circle", { cx: hx, cy: hy, r: 4, fill: "none", stroke: "var(--ink)", "stroke-width": 1.5 }, svg);
    const hl = svgEl("text", { x: hx - 6, y: hy - 8, "font-size": 11, fill: "var(--ink)", "text-anchor": "end" }, svg);
    hl.textContent = `(${xArr[hiIdx].toFixed(0)}, ${yArr[hiIdx].toFixed(1)})`;
  }

  // Equation footnote inside SVG
  const sign = cur.b < 0 ? "−" : "+";
  const cap = svgEl("text", { x: W - 10, y: H - 5, "font-size": 11, fill: "var(--muted)", "text-anchor": "end" }, svg);
  cap.textContent =
    `实线 y = ${cur.w.toFixed(2)}·x ${sign} ${Math.abs(cur.b).toFixed(2)}` +
    (stageIdx === 3 && cur.step < 200 ? "  虚线：走一步之后" : "");

  return svg;
}

function renderParabolaSvg(parabola, step0) {
  const wg = parabola?.w_grid || [];
  const lg = parabola?.loss_grid || [];
  const W = 380;
  const H = 216;
  const wMin = wg[0] ?? -1;
  const wMax = wg[wg.length - 1] ?? 6;
  const lMax = Math.max(20, ...lg) * 1.08;

  const px = (w) => 36 + ((w - wMin) / (wMax - wMin)) * (W - 50);
  const py = (l) => H - 26 - (l / lMax) * (H - 42);

  const svg = svgEl("svg", {
    class: "cap-plot",
    viewBox: `0 0 ${W} ${H}`,
    "aria-label": "固定 b=0 时损失随 w 变化的抛物线与切线",
  });

  // Axes
  svgEl("line", { x1: 36, y1: H - 26, x2: W - 14, y2: H - 26, stroke: "var(--rule)", "stroke-width": 1 }, svg);
  svgEl("line", { x1: px(0), y1: 14, x2: px(0), y2: H - 26, stroke: "var(--rule)", "stroke-width": 1, "stroke-dasharray": "3 3" }, svg);

  for (const wTick of [0, 2, 3.5, 5]) {
    const tx = px(wTick);
    const t = svgEl("text", { x: tx, y: H - 10, "text-anchor": "middle", "font-size": 11, fill: "var(--muted)", "font-family": "var(--code)" }, svg);
    t.textContent = String(wTick);
  }
  const wAxisLbl = svgEl("text", { x: W - 10, y: H - 10, "text-anchor": "end", "font-size": 11, fill: "var(--muted)", "font-family": "var(--code)" }, svg);
  wAxisLbl.textContent = "w";

  // Parabola polyline
  const dParts = wg.map((w, i) => `${i === 0 ? "M" : "L"} ${px(w).toFixed(1)} ${py(lg[i]).toFixed(1)}`);
  svgEl("path", { d: dParts.join(" "), fill: "none", stroke: "var(--ink)", "stroke-width": 2 }, svg);

  // Tangent line at w = 0 with slope step0.w_grad (-9.48)
  const w0 = step0.w;
  const l0 = step0.loss;
  const slope = step0.w_grad;
  const tw1 = -0.8;
  const tw2 = 1.6;
  svgEl(
    "line",
    {
      x1: px(tw1),
      y1: py(l0 + slope * (tw1 - w0)),
      x2: px(tw2),
      y2: py(l0 + slope * (tw2 - w0)),
      stroke: "var(--ink)",
      "stroke-width": 1.6,
      "stroke-dasharray": "5 3",
    },
    svg
  );
  svgEl("circle", { cx: px(w0), cy: py(l0), r: 4.5, fill: "var(--ink)" }, svg);

  const note = svgEl("text", { x: px(w0) + 10, y: py(l0) - 6, "font-size": 11.5, fill: "var(--ink)", "font-family": "var(--code)" }, svg);
  note.textContent = `w = 0 处切线斜率 ${slope.toFixed(2)}`;

  const cap = svgEl("text", { x: W - 12, y: 18, "font-size": 11, fill: "var(--muted)", "text-anchor": "end" }, svg);
  cap.textContent = "固定 b = 0 时 loss 随 w 变化";

  return svg;
}

function mountFitFrame(host, values, codeData, actions) {
  const steps = values.steps || [];
  if (steps.length === 0) {
    host.replaceChildren(elText("div", "暂无步进数据。", "state-box"));
    return () => {};
  }
  const lr = values.lr ?? 0.05;
  const xArr = values.x || [];
  const yArr = values.y || [];
  const hiIdx = values.highlight_index ?? xArr.length - 1;
  const xHi = xArr[hiIdx] ?? 2.0;
  const yHi = yArr[hiIdx] ?? 5.8;

  const stageNames = ["前向", "算误差", "求导", "更新"];
  const stagePatterns = [
    ["pred ="],
    ["loss ="],
    ["loss.backward()"],
    ["w -=", "b -="],
  ];

  let stageIdx = 0;
  let stepPos = 0;
  let plotMode = "fit"; // "fit" | "parabola"

  // Build persistent shell so slider stays focused while dragging
  const stepper = document.createElement("div");
  stepper.className = "stepper";
  stepper.setAttribute("role", "tablist");
  const stageBtns = stageNames.map((name, idx) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = name;
    b.addEventListener("click", () => {
      stageIdx = idx;
      if (stageIdx !== 2) plotMode = "fit";
      sync();
    });
    stepper.appendChild(b);
    return b;
  });

  const heading = document.createElement("h2");
  heading.className = "insp-q";

  const desc = document.createElement("p");
  desc.className = "insp-p";

  const plotSwitchRow = document.createElement("div");
  plotSwitchRow.className = "toggle";
  const btnFitPlot = document.createElement("button");
  btnFitPlot.type = "button";
  btnFitPlot.textContent = "拟合直线";
  const btnParaPlot = document.createElement("button");
  btnParaPlot.type = "button";
  btnParaPlot.textContent = "loss(w) 切线";
  plotSwitchRow.appendChild(btnFitPlot);
  plotSwitchRow.appendChild(btnParaPlot);
  btnFitPlot.addEventListener("click", () => {
    plotMode = "fit";
    sync();
  });
  btnParaPlot.addEventListener("click", () => {
    plotMode = "parabola";
    sync();
  });

  const plotHost = document.createElement("div");
  const calcBox = document.createElement("div");
  calcBox.className = "calc-box";

  const sliderRow = document.createElement("div");
  sliderRow.className = "slider-row";
  const stepLbl = document.createElement("span");
  const range = document.createElement("input");
  range.type = "range";
  range.min = "0";
  range.max = String(steps.length - 1);
  range.value = "0";
  range.setAttribute("aria-label", "训练步数");
  const lossLbl = document.createElement("span");
  sliderRow.appendChild(stepLbl);
  sliderRow.appendChild(range);
  sliderRow.appendChild(lossLbl);

  range.addEventListener("input", () => {
    stepPos = Number(range.value);
    sync();
  });

  const foot = elText(
    "p",
    "这里是固定学习率 0.05 的手写 SGD；实际训练的 AdamW 还会结合动量与自适应步长。",
    "insp-cap"
  );

  host.replaceChildren(stepper, heading, desc, plotSwitchRow, plotHost, calcBox, sliderRow, foot);

  function sync() {
    const cur = steps[stepPos] || steps[0];
    const nextSample = steps[stepPos + 1] || null;
    const next = computeNextStep(cur, nextSample, lr, xArr, yArr);

    stageBtns.forEach((b, i) => {
      b.className = i === stageIdx ? "on" : "";
      b.setAttribute("aria-selected", i === stageIdx ? "true" : "false");
    });

    // Highlight matching lines in left code pane
    if (actions?.setHighlightLines && codeData?.text) {
      actions.setHighlightLines(findLines(codeData.text, stagePatterns[stageIdx]));
    }

    const predHi = cur.w * xHi + cur.b;
    const errHi = predHi - yHi;

    if (stageIdx === 0) {
      heading.textContent =
        cur.step === 0 ? "为什么预测全是 0？" : `第 ${cur.step} 步的预测线在哪？`;
      desc.textContent =
        cur.step === 0
          ? "刚开始故意设 w = 0、b = 0。不管 x 是多少，x × 0 + 0 都是 0，所以预测线水平贴在 0 上。"
          : "经过前面几步更新，w 和 b 已经离开 0，预测线正在贴近目标点。拖回第 0 步可看初始状态。";
      calcBox.textContent = `x = ${xHi.toFixed(2)} 时  目标 ${yHi.toFixed(2)}  预测 ${predHi.toFixed(2)}`;
    } else if (stageIdx === 1) {
      heading.textContent = `loss ${cur.loss.toFixed(2)} 是什么？`;
      desc.textContent =
        "从 128 个目标点向预测线画竖线，竖线长度就是误差。把 128 条竖线长度平方后取平均，就是均方误差。";
      calcBox.textContent =
        `x = ${xHi.toFixed(2)} 处误差 = ${Math.abs(errHi).toFixed(2)}（平方 ${(errHi * errHi).toFixed(2)}）\n` +
        `loss = 128 个误差平方的平均 = ${cur.loss.toFixed(4)}`;
    } else if (stageIdx === 2) {
      heading.textContent = `w.grad = ${cur.w_grad.toFixed(2)} 是什么意思？`;
      desc.textContent =
        "它是损失对 w 的斜率。斜率为负，说明把 w 调大一点损失会下降；绝对值越大，这个方向越陡。";
      calcBox.textContent = `w.grad = ${cur.w_grad.toFixed(4)}   b.grad = ${cur.b_grad.toFixed(4)}`;
    } else {
      heading.textContent = `更新后 w 为什么是 ${next.w.toFixed(3)}？`;
      desc.textContent = `沿斜率的反方向走一小步（学习率 ${lr}）。走完这一步，损失从 ${cur.loss.toFixed(2)} 降到 ${next.loss.toFixed(2)}。`;
      calcBox.textContent =
        `w ← ${cur.w.toFixed(3)} − ${lr} × (${cur.w_grad.toFixed(2)}) = ${next.w.toFixed(3)}\n` +
        `b ← ${cur.b.toFixed(3)} − ${lr} × (${cur.b_grad.toFixed(2)}) = ${next.b.toFixed(3)}`;
    }

    // Show parabola toggle only in stage 2 ("求导")
    plotSwitchRow.hidden = stageIdx !== 2;
    btnFitPlot.setAttribute("aria-pressed", plotMode === "fit" ? "true" : "false");
    btnParaPlot.setAttribute("aria-pressed", plotMode === "parabola" ? "true" : "false");

    if (stageIdx === 2 && plotMode === "parabola" && values.parabola_b0) {
      plotHost.replaceChildren(renderParabolaSvg(values.parabola_b0, steps[0]));
    } else {
      plotHost.replaceChildren(renderFitSvg(values, cur, next, stageIdx));
    }

    stepLbl.replaceChildren(
      document.createTextNode("第 "),
      elText("b", String(cur.step)),
      document.createTextNode(" 步")
    );
    lossLbl.replaceChildren(
      document.createTextNode("loss "),
      elText("b", cur.loss.toFixed(2))
    );
  }

  sync();
  return () => {};
}

function mountAccumulateFrame(host, values, codeData, actions) {
  const first = values.first_grad ?? 3;
  const added = values.added_grad ?? 3;
  const noClear = values.without_clear ?? 6;
  const withClear = values.with_clear ?? 3;
  const demoVal = values.demo_value ?? 1;

  let cleared = false;

  const heading = elText("h2", "为什么第二次反传变成 6？", "insp-q");
  const desc = elText(
    "p",
    "这是一个独立的标量实验（不是上面的 w.grad）：对 demo = 1.0 反复计算 3 × demo 的导数，每次本身贡献都是 3，但 PyTorch 默认把新梯度加到旧 .grad 上。",
    "insp-p"
  );

  const btnRow = document.createElement("div");
  btnRow.className = "accum-btns";
  const btnDirect = document.createElement("button");
  btnDirect.type = "button";
  btnDirect.className = "text-btn";
  btnDirect.textContent = "直接再算一次";
  const btnZero = document.createElement("button");
  btnZero.type = "button";
  btnZero.className = "text-btn";
  btnZero.textContent = "清零后再算";
  btnRow.appendChild(btnDirect);
  btnRow.appendChild(btnZero);

  const bigEq = document.createElement("div");
  bigEq.className = "accum-big";

  const calc = document.createElement("div");
  calc.className = "calc-box";

  const jumpRow = document.createElement("div");
  const jumpBtn = document.createElement("button");
  jumpBtn.type = "button";
  jumpBtn.className = "text-btn";
  jumpBtn.textContent = "回到训练脚本看 optimizer.zero_grad()";
  jumpBtn.addEventListener("click", () => {
    if (actions?.jumpToZeroGrad) actions.jumpToZeroGrad();
  });
  jumpRow.appendChild(jumpBtn);

  const cap = elText(
    "p",
    "注意：累加的是梯度 demo.grad，变量 demo 本身的值始终还是 1.0。因此每个训练批次开头都必须先调用 optimizer.zero_grad()。",
    "insp-cap"
  );

  host.replaceChildren(heading, desc, btnRow, bigEq, calc, cap, jumpRow);

  function sync() {
    btnDirect.className = cleared ? "text-btn" : "text-btn active";
    btnZero.className = cleared ? "text-btn active" : "text-btn";

    if (cleared) {
      bigEq.textContent = `0 + ${added} = ${withClear}`;
      calc.textContent =
        `先执行 demo.grad.zero_() 清零\n` +
        `再反传一次：demo.grad = ${withClear.toFixed(1)}（demo 本身仍为 ${demoVal.toFixed(1)}）`;
      if (actions?.setHighlightLines && codeData?.text) {
        const zero = findLines(codeData.text, ["demo.grad.zero_()"]);
        const back = findLines(codeData.text, ["(3 * demo).backward()"]);
        if (zero.length && back.length > 2) actions.setHighlightLines([zero[0], back[2]]);
      }
    } else {
      bigEq.textContent = `${first} + ${added} = ${noClear}`;
      calc.textContent =
        `第 1 次反传后 demo.grad = ${first.toFixed(1)}\n` +
        `没清零直接再反传：demo.grad = ${noClear.toFixed(1)}（demo 本身仍为 ${demoVal.toFixed(1)}）`;
      if (actions?.setHighlightLines && codeData?.text) {
        const back = findLines(codeData.text, ["(3 * demo).backward()"]);
        const show = findLines(codeData.text, ["print(demo.grad)"]);
        if (back.length > 1 && show.length > 1) actions.setHighlightLines([back[1], show[1]]);
      }
    }
  }

  btnDirect.addEventListener("click", () => {
    cleared = false;
    sync();
  });
  btnZero.addEventListener("click", () => {
    cleared = true;
    sync();
  });

  sync();
  return () => {};
}

export function mountCapsuleAutograd(host, { question, probe, codeData, actions }) {
  const targetId = question?.frame || "fit";
  const frame = probe?.frames?.find((f) => f.id === targetId) || probe?.frames?.[0];
  const values = frame?.values || {};

  if (targetId === "accumulate") {
    return mountAccumulateFrame(host, values, codeData, actions);
  }
  return mountFitFrame(host, values, codeData, actions);
}
