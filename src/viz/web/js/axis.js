/**
 * Sticky metro-line main axis + capsule sub-axis replacement (spec §00 R-3, visual-spec §4).
 */

import { cssVar } from "./shape.js";

const SVGNS = "http://www.w3.org/2000/svg";
const LINE_Y = 74;

const STATION_COORDS = {
  raw: { x: 118, y: LINE_Y },
  dataset: { x: 190, y: LINE_Y },
  transform: { x: 262, y: LINE_Y },
  batch: { x: 352, y: LINE_Y },
  forward: { x: 424, y: LINE_Y },
  logits: { x: 496, y: LINE_Y },
  loss: { x: 568, y: LINE_Y },
  backward: { x: 640, y: LINE_Y },
  step: { x: 712, y: LINE_Y },
  evaluate: { x: 784, y: 112 },
};

function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    n.setAttribute(k, String(v));
  }
  if (parent) parent.appendChild(n);
  return n;
}

function drawStatusDot(g, cx, cy, status, isEval, colors) {
  const r = 6.5;
  if (status === "completed") {
    el(
      "circle",
      { cx, cy, r, fill: isEval ? colors.ink2 : colors.ink, stroke: colors.surface, "stroke-width": 2 },
      g
    );
  } else if (status === "in_progress") {
    // Base surface circle with outer surface separator, then crisp left half ink + ink stroke
    el("circle", { cx, cy, r: r + 1, fill: colors.surface }, g);
    el("circle", { cx, cy, r, fill: colors.surface, stroke: colors.ink, "stroke-width": 2 }, g);
    const halfD = `M ${cx} ${cy - r} A ${r} ${r} 0 0 0 ${cx} ${cy + r} Z`;
    el("path", { d: halfD, fill: colors.ink }, g);
  } else if (status === "upcoming") {
    el("circle", { cx, cy, r: r + 1, fill: colors.surface }, g);
    el("circle", { cx, cy, r, fill: colors.surface, stroke: colors.ink, "stroke-width": 2 }, g);
  } else {
    // ready / provided / reused
    el("circle", { cx, cy, r, fill: colors.provided, stroke: colors.surface, "stroke-width": 2 }, g);
  }
}

function formatLoopLabel(stageObj, progress) {
  const dataBatches = progress?.data_status?.[stageObj.id]?.batches;
  const batches = dataBatches ?? stageObj.expected_batches;
  const epochs = stageObj.epochs;
  const bText = batches != null ? String(batches) : "N";
  return `每轮 ${bText} 个批次，共 ${epochs} 轮`;
}

function drawMainAxis(host, state, actions) {
  const svg = el("svg", { id: "axis", viewBox: "0 0 912 150", role: "group", "aria-label": "训练主轴" });
  const colors = {
    ink: cssVar("--ink"),
    ink2: cssVar("--ink-2"),
    muted: cssVar("--muted"),
    line: cssVar("--line"),
    provided: cssVar("--provided"),
    surface: cssVar("--surface"),
  };

  // Left & Right capsules
  const drawCapsule = (x, capId, line1, line2) => {
    const g = el(
      "g",
      { class: "capsule", tabindex: 0, role: "button", "aria-label": `${line1} ${line2}` },
      svg
    );
    el("rect", { x, y: LINE_Y - 20, width: 72, height: 40, rx: 20 }, g);
    const t1 = el("text", { x: x + 36, y: LINE_Y - 3 }, g);
    t1.textContent = line1;
    const t2 = el("text", { x: x + 36, y: LINE_Y + 13 }, g);
    t2.textContent = line2;
    const activate = () => actions.openCapsule(capId);
    g.addEventListener("click", activate);
    g.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate();
      }
    });
  };
  drawCapsule(0, "pre", "前置原理", "Lab 01");
  drawCapsule(840, "live", "训练之后", "实机推理");

  // Prep segment: thin line
  el("line", { x1: 72, y1: LINE_Y, x2: 306, y2: LINE_Y, stroke: colors.muted, "stroke-width": 2 }, svg);
  // Loop segment: thick ink line
  el(
    "line",
    { x1: 306, y1: LINE_Y, x2: 712, y2: LINE_Y, stroke: colors.ink, "stroke-width": 4, "stroke-linecap": "round" },
    svg
  );
  // Connector into right capsule
  el(
    "line",
    { x1: 712, y1: LINE_Y, x2: 840, y2: LINE_Y, stroke: colors.muted, "stroke-width": 2, "stroke-dasharray": "2 5" },
    svg
  );
  // Dashed boundary between prep & loop
  el(
    "line",
    { x1: 306, y1: LINE_Y - 30, x2: 306, y2: LINE_Y + 46, stroke: colors.line, "stroke-width": 1, "stroke-dasharray": "3 3" },
    svg
  );

  // Segment label 1
  const prepLbl = el(
    "text",
    { x: 190, y: 146, "text-anchor": "middle", "font-size": 12, fill: colors.muted },
    svg
  );
  prepLbl.textContent = "只准备一次";

  // Loop return arc: step -> batch
  el(
    "path",
    {
      d: `M712 ${LINE_Y} C712 132, 352 132, 352 ${LINE_Y}`,
      fill: "none",
      stroke: colors.ink,
      "stroke-width": 2,
      opacity: 0.55,
    },
    svg
  );
  el(
    "path",
    {
      d: `M358 ${LINE_Y + 14} l-6 -9 l-6 9`,
      fill: "none",
      stroke: colors.ink,
      "stroke-width": 2,
      opacity: 0.55,
    },
    svg
  );

  // Segment label 2
  const stageObj = state.course.stages.find((s) => s.id === state.activeStage);
  const loopLbl = el(
    "text",
    { x: 532, y: 146, "text-anchor": "middle", "font-size": 12, fill: colors.ink2 },
    svg
  );
  loopLbl.textContent = stageObj ? formatLoopLabel(stageObj, state.progress) : "";

  // Eval branch: grey dashed spur
  el(
    "path",
    {
      d: `M712 ${LINE_Y} C748 ${LINE_Y}, 752 112, 784 112`,
      fill: "none",
      stroke: colors.provided,
      "stroke-width": 2.5,
      "stroke-dasharray": "5 4",
    },
    svg
  );

  const slotStatuses = state.progress?.slot_status?.[state.activeStage] || {};
  const nextTask = state.progress?.next_task;

  for (const s of state.course.slots) {
    const pos = STATION_COORDS[s.id];
    if (!pos) continue;
    const isSel = s.id === state.activeSlot;
    const isNext = nextTask && nextTask.stage === state.activeStage && nextTask.slot === s.id;
    const status = slotStatuses[s.id] || "ready";

    const classes = ["st"];
    if (isSel) classes.push("sel");
    if (isNext) classes.push("next");

    const g = el(
      "g",
      {
        class: classes.join(" "),
        tabindex: 0,
        role: "button",
        "aria-label": s.short,
        "aria-current": isSel ? "step" : "false",
        "data-id": s.id,
      },
      svg
    );
    el("rect", { class: "hit", x: pos.x - 32, y: pos.y - 40, width: 64, height: 60 }, g);
    el("circle", { class: "halo", cx: pos.x, cy: pos.y, r: 12, fill: "none", stroke: "transparent", "stroke-width": 2 }, g);

    drawStatusDot(g, pos.x, pos.y, status, s.zone === "eval", colors);

    const ly = s.zone === "eval" ? pos.y + 26 : pos.y - 22;
    const t = el("text", { class: "lbl", x: pos.x, y: ly }, g);
    t.textContent = s.short;

    g.addEventListener("click", () => actions.selectSlot(s.id));
    g.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        actions.selectSlot(s.id);
      }
    });
  }

  // Traced sample thumbnail riding above the selected station (hidden on evaluate)
  const selSlot = state.course.slots.find((s) => s.id === state.activeSlot);
  const rawUrl = state.trace?.steps?.raw?.data_url;
  if (selSlot && selSlot.zone !== "eval" && rawUrl) {
    const pos = STATION_COORDS[selSlot.id];
    if (pos) {
      const fo = el("foreignObject", { x: pos.x - 11, y: 2, width: 22, height: 22 }, svg);
      const img = document.createElement("img");
      img.src = rawUrl;
      img.alt = "正在追踪的样本";
      img.style.cssText = `width:22px;height:22px;border-radius:4px;outline:1.5px solid ${colors.ink};image-rendering:pixelated;display:block;object-fit:cover;`;
      fo.appendChild(img);
    }
  }

  host.replaceChildren(svg);
}

function drawCapsuleAxis(host, state, actions) {
  const cap = state.course.capsules.find((c) => c.id === state.activeCapsule);
  if (!cap) return;

  const colors = {
    ink: cssVar("--ink"),
    ink2: cssVar("--ink-2"),
    muted: cssVar("--muted"),
    line: cssVar("--line"),
    provided: cssVar("--provided"),
    surface: cssVar("--surface"),
  };

  const frag = document.createDocumentFragment();

  const bar = document.createElement("div");
  bar.className = "capsule-bar";
  const backBtn = document.createElement("button");
  backBtn.className = "back-btn";
  backBtn.type = "button";
  backBtn.textContent = "← 回到训练主轴";
  backBtn.addEventListener("click", () => actions.closeCapsule());
  bar.appendChild(backBtn);

  const title = document.createElement("span");
  title.className = "capsule-title";
  title.textContent = cap.label;
  bar.appendChild(title);
  frag.appendChild(bar);

  const svg = el("svg", { id: "axis", viewBox: "0 0 912 126", role: "group", "aria-label": cap.label });
  const Y = 54;
  const nodeStatuses = state.progress?.capsule_status?.[cap.id]?.nodes || {};

  // Compute clean horizontal layout for 1 or 2 tracks
  const tracks = cap.tracks;
  const layoutTracks = [];
  if (tracks.length === 2) {
    // Lab 01: track 0 (2 nodes) on left, dashed separator, track 1 (4 nodes) on right
    layoutTracks.push({ track: tracks[0], xs: [140, 260], sepAfter: 340 });
    layoutTracks.push({ track: tracks[1], xs: [440, 560, 680, 800], sepAfter: null });
  } else {
    // Live: 1 track (4 nodes) centered
    const n = tracks[0].nodes.length;
    const xs = [];
    const span = 540;
    const startX = (912 - span) / 2;
    for (let i = 0; i < n; i++) {
      xs.push(n > 1 ? startX + (span * i) / (n - 1) : 456);
    }
    layoutTracks.push({ track: tracks[0], xs, sepAfter: null });
  }

  for (const item of layoutTracks) {
    const { track, xs, sepAfter } = item;
    const isLoop = Boolean(track.loop);
    const xFirst = xs[0];
    const xLast = xs[xs.length - 1];

    el(
      "line",
      {
        x1: xFirst,
        y1: Y,
        x2: xLast,
        y2: Y,
        stroke: isLoop ? colors.ink : colors.muted,
        "stroke-width": isLoop ? 4 : 2,
        "stroke-linecap": "round",
      },
      svg
    );

    if (isLoop) {
      el(
        "path",
        {
          d: `M${xLast} ${Y} C${xLast} 106, ${xFirst} 106, ${xFirst} ${Y}`,
          fill: "none",
          stroke: colors.ink,
          "stroke-width": 2,
          opacity: 0.55,
        },
        svg
      );
      el(
        "path",
        {
          d: `M${xFirst + 6} ${Y + 14} l-6 -9 l-6 9`,
          fill: "none",
          stroke: colors.ink,
          "stroke-width": 2,
          opacity: 0.55,
        },
        svg
      );
      const lbl = el(
        "text",
        { x: (xFirst + xLast) / 2, y: 120, "text-anchor": "middle", "font-size": 12, fill: colors.ink2 },
        svg
      );
      lbl.textContent = `${track.title} · ${track.loop.label}`;
    } else {
      const lbl = el(
        "text",
        { x: (xFirst + xLast) / 2, y: 120, "text-anchor": "middle", "font-size": 12, fill: colors.muted },
        svg
      );
      lbl.textContent = track.title;
    }

    if (sepAfter != null) {
      el(
        "line",
        { x1: sepAfter, y1: 20, x2: sepAfter, y2: 102, stroke: colors.line, "stroke-width": 1, "stroke-dasharray": "3 3" },
        svg
      );
    }

    track.nodes.forEach((node, idx) => {
      const cx = xs[idx];
      const isSel = node.node_id === state.activeCapsuleNode;
      const status = nodeStatuses[node.node_id] || "ready";

      const g = el(
        "g",
        {
          class: isSel ? "st sel" : "st",
          tabindex: 0,
          role: "button",
          "aria-label": node.short,
          "aria-current": isSel ? "step" : "false",
          "data-id": node.node_id,
        },
        svg
      );
      el("rect", { class: "hit", x: cx - 36, y: Y - 34, width: 72, height: 56 }, g);
      el("circle", { class: "halo", cx, cy: Y, r: 12, fill: "none", stroke: "transparent", "stroke-width": 2 }, g);
      drawStatusDot(g, cx, Y, status, false, colors);

      const t = el("text", { class: "lbl", x: cx, y: Y - 22 }, g);
      t.textContent = node.short;

      g.addEventListener("click", () => actions.selectCapsuleNode(node.node_id));
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          actions.selectCapsuleNode(node.node_id);
        }
      });
    });
  }

  frag.appendChild(svg);
  host.replaceChildren(frag);
}

export function renderAxis(host, state, actions) {
  if (!state.course) return;
  if (state.activeCapsule) {
    drawCapsuleAxis(host, state, actions);
  } else {
    drawMainAxis(host, state, actions);
  }
}
