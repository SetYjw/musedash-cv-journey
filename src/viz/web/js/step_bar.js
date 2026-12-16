/**
 * Top 5-station metro step bar + left/right capsule links + capsule question bar.
 * Visual layout follows docs/viz-v4/visual-spec.md §3.1 and §3.5.
 */

import { svgEl } from "./shape.js";

const STATION_XS = [160, 300, 470, 640, 780];

function buildCycleText(stage, dataStatus) {
  if (!stage) return "";
  const epochs = stage.epochs;
  const ds = dataStatus?.[stage.id];
  const batches = ds?.batches ?? stage.expected_batches;
  if (batches && epochs) {
    return `每轮 ${batches} 批，共 ${epochs} 轮`;
  }
  if (epochs) {
    return `共 ${epochs} 轮`;
  }
  return "";
}

function makeClickableText(svg, attrs, label, onActivate) {
  const g = svgEl("g", { role: "button", tabindex: "0", "aria-label": label }, svg);
  const t = svgEl("text", attrs, g);
  t.textContent = label;
  g.addEventListener("click", onActivate);
  g.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onActivate();
    }
  });
  return g;
}

export function renderStepBar(host, store, actions) {
  const { state } = store;
  const stage = store.getStage();
  const capsule = store.getCapsule();

  if (capsule) {
    renderCapsuleBar(host, store, capsule, stage, actions);
    return;
  }

  if (!stage) {
    host.replaceChildren();
    return;
  }

  const steps = stage.steps || [];
  const stepStatus = state.progress?.step_status?.[stage.id] || {};
  const activeIdx = Math.max(
    0,
    steps.findIndex((s) => s.id === state.stepId)
  );

  const leftCapsule = state.course?.capsules?.find((c) => c.side === "left");
  const rightCapsule = state.course?.capsules?.find((c) => c.side === "right");

  const svg = svgEl("svg", {
    class: "step-svg",
    viewBox: "0 0 920 60",
    "aria-label": "训练流程导航",
  });

  // Left & right capsule text triggers (no badges, hover underline via CSS)
  if (leftCapsule) {
    makeClickableText(
      svg,
      { x: 16, y: 35, class: "capsule-trigger" },
      leftCapsule.short_label,
      () => actions.openCapsule(leftCapsule.id)
    );
  }
  if (rightCapsule) {
    makeClickableText(
      svg,
      { x: 904, y: 35, "text-anchor": "end", class: "capsule-trigger" },
      rightCapsule.short_label,
      () => actions.openCapsule(rightCapsule.id)
    );
  }

  // Track segments:
  // 1) prep (100 -> 300): 2px --rule
  svgEl(
    "line",
    { x1: 100, y1: 31, x2: 300, y2: 31, stroke: "var(--rule)", "stroke-width": 2 },
    svg
  );
  // 2) train loop (300 -> 640): 4px --ink
  svgEl(
    "line",
    {
      x1: 300,
      y1: 31,
      x2: 640,
      y2: 31,
      stroke: "var(--ink)",
      "stroke-width": 4,
      "stroke-linecap": "round",
    },
    svg
  );
  // 3) eval & record (640 -> 820): 2px dashed --rule
  svgEl(
    "line",
    {
      x1: 640,
      y1: 31,
      x2: 820,
      y2: 31,
      stroke: "var(--rule)",
      "stroke-width": 2,
      "stroke-dasharray": "4 4",
    },
    svg
  );

  // Small return loop arc under "训练一批" (x=470)
  svgEl(
    "path",
    {
      d: "M 430 38 Q 470 58 510 38",
      fill: "none",
      stroke: "var(--ink)",
      "stroke-width": 1.5,
    },
    svg
  );
  svgEl(
    "path",
    {
      d: "M 432 34 l -3 6 l 6 0 z",
      fill: "var(--ink)",
      transform: "rotate(-30 430 38)",
    },
    svg
  );

  // Cycle count label on right of loop arc
  const cycleLabel = buildCycleText(stage, state.progress?.data_status);
  if (cycleLabel) {
    const ct = svgEl(
      "text",
      { x: 522, y: 54, "font-size": 11.5, fill: "var(--muted)" },
      svg
    );
    ct.textContent = cycleLabel;
  }

  // 5 Stations
  steps.forEach((step, idx) => {
    const cx = STATION_XS[idx] ?? 160 + idx * 155;
    const isOn = idx === activeIdx;
    const done = stepStatus[step.id] === "completed";
    const strokeColor = isOn || done ? "var(--ink)" : "var(--muted)";

    const g = svgEl(
      "g",
      {
        class: "step-node",
        role: "button",
        tabindex: "0",
        "aria-label": step.short,
        "aria-current": isOn ? "step" : "false",
      },
      svg
    );

    // Larger invisible hit area for comfortable clicking
    svgEl(
      "rect",
      { x: cx - 54, y: 0, width: 108, height: 48, fill: "transparent" },
      g
    );

    svgEl(
      "circle",
      {
        cx,
        cy: 31,
        r: isOn ? 7 : 5,
        fill: isOn ? "var(--ink)" : "var(--page)",
        stroke: strokeColor,
        "stroke-width": 2,
      },
      g
    );

    const lbl = svgEl(
      "text",
      {
        x: cx,
        y: 16,
        class: "step-label",
        "font-size": 13,
        "text-anchor": "middle",
        fill: isOn ? "var(--ink)" : "var(--ink-2)",
        "font-weight": isOn ? 600 : 400,
      },
      g
    );
    lbl.textContent = step.short;

    const activate = () => actions.selectStep(step.id);
    g.addEventListener("click", activate);
    g.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate();
      }
    });
  });

  host.replaceChildren(svg);
}

function renderCapsuleBar(host, store, capsule, stage, actions) {
  const bar = document.createElement("div");
  bar.className = "capsule-bar";

  const backBtn = document.createElement("button");
  backBtn.type = "button";
  backBtn.className = "capsule-ret";
  const stageShort = stage?.short_label || "Lab 02";
  backBtn.textContent = `返回 ${stageShort}`;
  backBtn.addEventListener("click", () => actions.closeCapsule());
  bar.appendChild(backBtn);

  const title = document.createElement("span");
  title.className = "capsule-title";
  // Strip any leading prefix with "·" to keep bar clean and concise
  const cleanTitle = capsule.title?.includes("·")
    ? capsule.title.split("·").pop().trim()
    : capsule.title || capsule.short_label;
  title.textContent = cleanTitle;
  bar.appendChild(title);

  const qs = document.createElement("div");
  qs.className = "capsule-qs";
  qs.setAttribute("role", "tablist");
  qs.setAttribute("aria-label", cleanTitle);

  const activeQ = store.getCapsuleQuestion(capsule);
  for (const q of capsule.questions || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = q.id === activeQ?.id ? "capsule-q-btn on" : "capsule-q-btn";
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", q.id === activeQ?.id ? "true" : "false");
    btn.textContent = q.short;
    btn.addEventListener("click", () => actions.selectCapsuleQuestion(q.id));
    qs.appendChild(btn);
  }
  bar.appendChild(qs);

  host.replaceChildren(bar);
}
