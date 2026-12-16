const stageNav = document.querySelector("#stage-nav");
const refreshBtn = document.querySelector("#refresh-btn");
const statusText = document.querySelector("#status-text");
const overallFill = document.querySelector("#overall-fill");
const stageFilesHint = document.querySelector("#stage-files-hint");
const shell = document.querySelector("#shell");

const stageTitleEl = document.querySelector("#stage-title");
const stageSubtitleEl = document.querySelector("#stage-subtitle");
const stageProgressPill = document.querySelector("#stage-progress-pill");
const structuresCountEl = document.querySelector("#tab-structures-count");

const viewTabs = Array.from(document.querySelectorAll(".view-tab"));
const panels = {
  overview: document.querySelector("#panel-overview"),
  pipeline: document.querySelector("#panel-pipeline"),
  structures: document.querySelector("#panel-structures"),
};

const searchRoot = document.querySelector("#search");
const searchInput = document.querySelector("#search-input");
const searchPopup = document.querySelector("#search-popup");
const searchResults = document.querySelector("#search-results");
const searchEmpty = document.querySelector("#search-empty");

const STATUS_LABELS = {
  completed: "已完成",
  in_progress: "进行中",
  upcoming: "待完成",
  ready: "已就绪",
};

const CATEGORY_LABELS = {
  dataset: "数据集",
  tensor: "张量",
  scalar: "标量",
  object: "对象",
};

const PROBE_SOURCES = {
  learner: "你的代码",
  solution: "参考实现",
  builtin: "内建样例",
};

const SOURCE_DIRS = new Set(["src", "solutions", "scripts", "configs", "docs"]);
const NUMBER_FMT = new Intl.NumberFormat("zh-CN", { maximumSignificantDigits: 5 });

let appState = null;
let indexMap = null;
let activeStageId = null;
let activeView = "overview";
let activePipelineByStage = new Map();
let activeNodeByPipeline = new Map();
let activeStructureByStage = new Map();
let activeDrawerTab = null; // null | "pitfall" | "source" | "probe"
let activeProbeAbort = null;

let searchMatches = [];
let searchCursor = -1;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = String(text);
  return node;
}

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `请求失败（HTTP ${response.status}）`);
  }
  return data;
}

function buildIndexes(data) {
  const stagesById = new Map((data.stages || []).map((s) => [s.id, s]));
  const pipelinesById = new Map((data.pipelines || []).map((p) => [p.id, p]));
  const nodesById = new Map((data.nodes || []).map((n) => [n.id, n]));
  const structuresById = new Map((data.structures || []).map((st) => [st.id, st]));
  return { stagesById, pipelinesById, nodesById, structuresById };
}

function abortProbe() {
  activeProbeAbort?.abort();
  activeProbeAbort = null;
}

function statusPill(status) {
  return el("span", `pill ${status}`, STATUS_LABELS[status] || status);
}

function normalize(text) {
  return String(text || "").normalize("NFKC").toLowerCase();
}

function validateV2State(data) {
  if (!data || typeof data !== "object") {
    throw new Error("本地服务返回的状态格式无效。");
  }
  if (
    data.schema_version !== 2
    || !Array.isArray(data.stages)
    || !Array.isArray(data.pipelines)
    || !Array.isArray(data.nodes)
    || !Array.isArray(data.structures)
    || !data.progress
  ) {
    throw new Error(
      "检测到旧版 V1 本地服务仍在运行（缺少 V2 管线与数据结构字段）。请在终端按 Ctrl+C 停止旧的 start_viz.bat / viz_pipeline.py，再重新启动后刷新页面。",
    );
  }
}

/* --------------------------------------------------------------------------
   State Loading & Top-Level Navigation
   -------------------------------------------------------------------------- */
async function loadState() {
  refreshBtn.disabled = true;
  statusText.textContent = "正在扫描仓库学习进度…";
  statusText.classList.remove("error-text");

  try {
    const incoming = await fetchJSON("/api/state");
    validateV2State(incoming);
    appState = incoming;
    indexMap = buildIndexes(appState);

    if (!indexMap.stagesById.has(activeStageId)) {
      activeStageId = indexMap.stagesById.has(appState.recommended_stage_id)
        ? appState.recommended_stage_id
        : appState.stages[0]?.id;
    }

    const { completed, total, percent } = appState.progress.overall;
    overallFill.style.width = `${percent}%`;
    const timeStr = new Date(appState.generated_at).toLocaleTimeString("zh-CN");
    statusText.textContent = `总进度 ${completed}/${total}（${percent}%）· 同步于 ${timeStr}`;

    renderStageNav();
    renderActiveStage();
    if (!searchPopup.hidden) updateSearch();
    shell.hidden = false;
  } catch (error) {
    if (!appState) shell.hidden = true;
    statusText.textContent = `状态读取失败：${error.message}`;
    statusText.classList.add("error-text");
  } finally {
    refreshBtn.disabled = false;
  }
}

function renderStageNav() {
  stageNav.replaceChildren();
  const ordered = appState.stages.slice().sort((a, b) => a.order - b.order);
  for (const stage of ordered) {
    const summary = appState.progress.stage_summary[stage.id];
    const btn = el("button", "stage-pill");
    btn.type = "button";
    btn.dataset.stageId = stage.id;
    btn.title = stage.title;
    if (stage.id === activeStageId) btn.setAttribute("aria-current", "step");

    btn.append(
      el("span", `stage-dot ${summary?.status || "upcoming"}`),
      el("span", "", stage.short_title),
    );
    if (stage.id === appState.recommended_stage_id) {
      btn.append(el("span", "stage-rec-tag", "当前"));
    }

    btn.addEventListener("click", () => {
      if (activeStageId === stage.id) return;
      abortProbe();
      activeStageId = stage.id;
      activeDrawerTab = null;
      renderStageNav();
      renderActiveStage();
    });
    stageNav.append(btn);
  }
}

function syncViewTabsUI(view) {
  for (const tab of viewTabs) {
    const selected = tab.dataset.view === view;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  for (const [key, panel] of Object.entries(panels)) {
    panel.hidden = key !== view;
  }
}

function setActiveView(view, { focusTab = false } = {}) {
  if (!panels[view]) return;
  abortProbe();
  activeView = view;
  syncViewTabsUI(view);
  renderActiveViewContent();
  if (focusTab) {
    viewTabs.find((t) => t.dataset.view === view)?.focus();
  }
}

function renderActiveStage() {
  const stage = indexMap.stagesById.get(activeStageId);
  if (!stage) return;

  const summary = appState.progress.stage_summary[stage.id];
  stageTitleEl.textContent = stage.title;
  stageSubtitleEl.textContent = stage.subtitle;
  stageProgressPill.className = `pill ${summary?.status || "upcoming"}`;
  stageProgressPill.textContent = summary?.note || STATUS_LABELS[summary?.status] || "";
  stageFilesHint.textContent = (stage.files || []).join("  ");
  structuresCountEl.textContent = String((stage.structure_ids || []).length);

  // Ensure sensible defaults for this stage
  const stagePipelines = (stage.pipeline_ids || [])
    .map((id) => indexMap.pipelinesById.get(id))
    .filter(Boolean);
  if (stagePipelines.length && !stagePipelines.some((p) => p.id === activePipelineByStage.get(stage.id))) {
    activePipelineByStage.set(stage.id, stagePipelines[0].id);
  }

  const stageStructures = (stage.structure_ids || [])
    .map((id) => indexMap.structuresById.get(id))
    .filter(Boolean);
  if (stageStructures.length && !stageStructures.some((s) => s.id === activeStructureByStage.get(stage.id))) {
    activeStructureByStage.set(stage.id, stageStructures[0].id);
  }

  renderActiveViewContent();
}

function renderActiveViewContent() {
  const stage = indexMap.stagesById.get(activeStageId);
  if (!stage) return;

  if (activeView === "overview") renderOverview(stage);
  else if (activeView === "pipeline") renderPipelineView(stage);
  else if (activeView === "structures") renderStructuresView(stage);
}

function focusElement(target, { scroll = true, block = "nearest" } = {}) {
  if (!target) return;
  if (!target.hasAttribute("tabindex") && !["BUTTON", "INPUT", "A", "SUMMARY"].includes(target.tagName)) {
    target.tabIndex = -1;
  }
  target.focus({ preventScroll: true });
  if (scroll) {
    target.scrollIntoView({ behavior: "smooth", block });
  }
}

/* --------------------------------------------------------------------------
   Navigation Helpers (Bidirectional Pipeline <-> Structure Jumping)
   -------------------------------------------------------------------------- */
function jumpToNode(nodeId) {
  const node = indexMap.nodesById.get(nodeId);
  if (!node) return;
  abortProbe();
  activeStageId = node.stage_id;
  if (node.pipeline_id) activePipelineByStage.set(node.stage_id, node.pipeline_id);
  if (node.pipeline_id) activeNodeByPipeline.set(node.pipeline_id, node.id);
  activeDrawerTab = null;
  activeView = "pipeline";

  renderStageNav();
  syncViewTabsUI("pipeline");
  renderActiveStage();
  const focusHeading = panels.pipeline.querySelector(".step-focus-title");
  focusElement(focusHeading, { scroll: true, block: "center" });
}

function jumpToStructure(structureId) {
  const structure = indexMap.structuresById.get(structureId);
  if (!structure) return;
  abortProbe();
  activeStageId = structure.stage_id;
  activeStructureByStage.set(structure.stage_id, structure.id);
  activeView = "structures";

  renderStageNav();
  syncViewTabsUI("structures");
  renderActiveStage();
  const manualHeading = panels.structures.querySelector(".manual-title");
  focusElement(manualHeading, { scroll: true, block: "start" });
}

/* --------------------------------------------------------------------------
   VIEW 1: Stage Overview
   -------------------------------------------------------------------------- */
function renderOverview(stage) {
  const container = panels.overview;
  container.replaceChildren();

  const layout = el("div", "overview-layout");
  const overview = stage.overview || {};

  // Hero summary block
  const hero = el("section", "overview-hero");
  hero.append(el("p", "overview-summary", overview.summary || stage.goal));

  if (overview.next_action) {
    hero.append(el("div", "next-action-bar", `下一步建议：${overview.next_action}`));
  }

  const ctaRow = el("div", "overview-cta-row");
  const goPipeline = el("button", "btn-primary", "进入训练 / 数据管线");
  goPipeline.type = "button";
  goPipeline.addEventListener("click", () => setActiveView("pipeline"));

  const goStructures = el(
    "button",
    "btn-secondary",
    `查阅重点数据结构图鉴（${(stage.structure_ids || []).length} 个）`,
  );
  goStructures.type = "button";
  goStructures.addEventListener("click", () => setActiveView("structures"));

  ctaRow.append(goPipeline, goStructures);
  hero.append(ctaRow);
  layout.append(hero);

  // Storyline + Key Takeaways side-by-side
  const midGrid = el("div", "overview-grid");

  const storyCard = el("section", "editorial-block");
  storyCard.append(el("h2", "section-heading", "本阶段学习主线"));
  const storyList = el("ol", "storyline-list");
  (overview.storyline || []).forEach((line, idx) => {
    const li = el("li");
    li.append(el("span", "story-index", idx + 1), el("span", "", line));
    storyList.append(li);
  });
  storyCard.append(storyList);

  const takeawayCard = el("section", "editorial-block");
  takeawayCard.append(el("h2", "section-heading", "学完要建立的核心直觉"));
  const takeawayList = el("ul", "takeaway-list");
  for (const item of overview.key_takeaways || []) {
    takeawayList.append(el("li", "", item));
  }
  takeawayCard.append(takeawayList);

  midGrid.append(storyCard, takeawayCard);
  layout.append(midGrid);

  // Live synced task checklist for this stage
  const stageNodes = appState.nodes.filter((n) => n.stage_id === stage.id);
  const taskCard = el("section", "editorial-block");
  taskCard.append(el("h2", "section-heading", "本阶段任务与代码同步状态（点击任意项直达管线）"));
  const list = el("ul", "task-checklist");
  for (const node of stageNodes) {
    const prog = appState.progress.node_status[node.id] || { status: "upcoming", note: "" };
    const li = el("li");
    const row = el("button", "task-row");
    row.type = "button";

    const main = el("span", "task-row-main");
    main.append(
      statusPill(prog.status),
      el("span", "task-row-title", node.title),
    );
    row.append(main, el("span", "task-row-file", `${node.source_ref.file} · ${node.source_ref.symbol}`));

    if (prog.status === "in_progress" && prog.note) {
      row.append(el("span", "task-row-note", prog.note));
    }

    row.addEventListener("click", () => jumpToNode(node.id));
    li.append(row);
    list.append(li);
  }
  taskCard.append(list);
  layout.append(taskCard);

  container.append(layout);
}

/* --------------------------------------------------------------------------
   VIEW 2: Training / Data Pipeline View
   -------------------------------------------------------------------------- */
function getOrderedPipelineStepIds(pipeline) {
  const ids = [];
  for (const lane of pipeline.lanes || []) {
    for (const stepId of lane.step_ids || []) {
      if (!ids.includes(stepId)) ids.push(stepId);
    }
  }
  return ids;
}

function renderPipelineView(stage) {
  const container = panels.pipeline;
  container.replaceChildren();

  const stagePipelines = (stage.pipeline_ids || [])
    .map((id) => indexMap.pipelinesById.get(id))
    .filter(Boolean);
  if (!stagePipelines.length) {
    container.append(el("p", "pipeline-intro", "此阶段暂无可展示的数据管线。"));
    return;
  }

  let activePipeId = activePipelineByStage.get(stage.id);
  if (!stagePipelines.some((p) => p.id === activePipeId)) {
    activePipeId = stagePipelines[0].id;
    activePipelineByStage.set(stage.id, activePipeId);
  }
  const pipeline = indexMap.pipelinesById.get(activePipeId);
  const stepOrder = getOrderedPipelineStepIds(pipeline);

  let selectedNodeId = activeNodeByPipeline.get(pipeline.id);
  if (!stepOrder.includes(selectedNodeId)) {
    const firstWip = stepOrder.find((id) => appState.progress.node_status[id]?.status === "in_progress");
    selectedNodeId = firstWip || stepOrder[0];
    activeNodeByPipeline.set(pipeline.id, selectedNodeId);
  }

  const layout = el("div", "pipeline-layout");

  // Sub-pipeline switcher (e.g., Lab 01 Task A vs Task B)
  if (stagePipelines.length > 1) {
    const bar = el("div", "subpipe-bar");
    const switcher = el("div", "subpipe-switcher");
    for (const pipe of stagePipelines) {
      const btn = el("button", "subpipe-btn", pipe.title);
      btn.type = "button";
      btn.setAttribute("aria-pressed", String(pipe.id === pipeline.id));
      btn.addEventListener("click", () => {
        if (pipe.id === pipeline.id) return;
        abortProbe();
        activePipelineByStage.set(stage.id, pipe.id);
        activeDrawerTab = null;
        renderPipelineView(stage);
      });
      switcher.append(btn);
    }
    bar.append(switcher, el("span", "pipeline-intro", pipeline.subtitle));
    layout.append(bar);
  } else {
    layout.append(el("p", "pipeline-intro", `${pipeline.title}：${pipeline.subtitle}`));
  }

  // Pipeline Panorama Canvas
  layout.append(buildPanorama(pipeline, selectedNodeId, stage));

  // Single Focus Step Reader
  const selectedNode = indexMap.nodesById.get(selectedNodeId);
  if (selectedNode) {
    layout.append(buildStepFocusCard(selectedNode, pipeline, stepOrder, stage));
  }

  container.append(layout);
}

function buildPanorama(pipeline, selectedNodeId, stage) {
  const panorama = el("section", "panorama");

  const topLegend = el("div", "panorama-legend");
  topLegend.append(
    el("h2", "section-heading", "数据流与循环全景"),
    el("span", "panorama-hint", "点击步骤节点查看本步解读；点击连线上的数据胶囊直接看逐轴维度"),
  );
  panorama.append(topLegend);

  const edges = pipeline.edges || [];
  const lanes = pipeline.lanes || [];
  const outsideLanes = lanes.filter((l) => !l.is_loop_body);
  const loopLanes = lanes.filter((l) => l.is_loop_body);

  // Track edges already rendered inline inside a lane
  const renderedEdgeIds = new Set();

  if (outsideLanes.length) {
    const hasAux = outsideLanes.some((l) => l.role === "auxiliary");
    const topGroup = el("div", hasAux ? "lane-group-top has-aux" : "lane-group-top");
    for (const lane of outsideLanes) {
      topGroup.append(buildLaneCard(lane, edges, renderedEdgeIds, selectedNodeId, pipeline, stage));
    }
    panorama.append(topGroup);
  }

  if (loopLanes.length) {
    const loopBox = el("div", "loop-frame");
    if (pipeline.loop_context) {
      const hdr = el("div", "loop-frame-header");
      const badges = el("div", "loop-badges");
      badges.append(
        el("span", "pill primary", pipeline.loop_context.outer_label),
        el("span", "pill", pipeline.loop_context.inner_label),
      );
      hdr.append(badges, el("span", "loop-cycle-note", pipeline.loop_context.cycle_note));
      loopBox.append(hdr);
    }

    const mainLoopLanes = loopLanes.filter((l) => l.role !== "train" && l.role !== "eval");
    const branchLanes = loopLanes.filter((l) => l.role === "train" || l.role === "eval");

    for (const lane of mainLoopLanes) {
      loopBox.append(buildLaneCard(lane, edges, renderedEdgeIds, selectedNodeId, pipeline, stage));
    }

    if (branchLanes.length >= 2) {
      const split = el("div", "branch-split");
      for (const lane of branchLanes) {
        split.append(buildLaneCard(lane, edges, renderedEdgeIds, selectedNodeId, pipeline, stage));
      }
      loopBox.append(split);
    } else {
      for (const lane of branchLanes) {
        loopBox.append(buildLaneCard(lane, edges, renderedEdgeIds, selectedNodeId, pipeline, stage));
      }
    }

    panorama.append(loopBox);
  }

  // Cross-lane & loop-back edges summary strip
  const remainingEdges = edges.filter((e) => !renderedEdgeIds.has(e.id));
  if (remainingEdges.length) {
    const strip = el("div", "cross-edges-strip");
    strip.append(el("span", "meta-label", "跨轨流转与循环回边"));
    const list = el("div", "cross-edges-list");
    for (const edge of remainingEdges) {
      const src = indexMap.nodesById.get(edge.source);
      const tgt = indexMap.nodesById.get(edge.target);
      const item = el("div", edge.kind === "loop_back" ? "cross-edge-item loop-back" : "cross-edge-item");
      const glyph = edge.kind === "loop_back" ? "↺" : "→";

      const srcBtn = el("button", "inline-node-link", src?.title || edge.source);
      srcBtn.type = "button";
      srcBtn.addEventListener("click", () => {
        abortProbe();
        activeNodeByPipeline.set(pipeline.id, edge.source);
        activeDrawerTab = null;
        renderPipelineView(stage);
        focusElement(panels.pipeline.querySelector(".step-focus-title"), { scroll: true, block: "center" });
      });

      const tgtBtn = el("button", "inline-node-link", tgt?.title || edge.target);
      tgtBtn.type = "button";
      tgtBtn.addEventListener("click", () => {
        abortProbe();
        activeNodeByPipeline.set(pipeline.id, edge.target);
        activeDrawerTab = null;
        renderPipelineView(stage);
        focusElement(panels.pipeline.querySelector(".step-focus-title"), { scroll: true, block: "center" });
      });

      item.append(srcBtn, el("span", "cross-glyph", glyph), tgtBtn);

      if (edge.structure_id && indexMap.structuresById.has(edge.structure_id)) {
        const pillBtn = el("button", "data-pill-btn");
        pillBtn.type = "button";
        pillBtn.append(el("span", "", edge.label), el("code", "", edge.shape_hint));
        pillBtn.title = "点击查看该数据结构的逐轴维度含义";
        pillBtn.addEventListener("click", () => jumpToStructure(edge.structure_id));
        item.append(pillBtn);
      } else if (edge.label || edge.shape_hint) {
        item.append(el("span", "data-pill-static", [edge.label, edge.shape_hint].filter(Boolean).join(" · ")));
      }
      list.append(item);
    }
    strip.append(list);
    panorama.append(strip);
  }

  return panorama;
}

function buildLaneCard(lane, edges, renderedEdgeIds, selectedNodeId, pipeline, stage) {
  const card = el("div", "lane-card");
  card.dataset.role = lane.role;

  const header = el("div", "lane-header");
  const titleWrap = el("div", "lane-title-wrap");
  const rolePillClass =
    lane.role === "train" ? "pill train"
      : lane.role === "eval" ? "pill eval"
        : lane.role === "auxiliary" ? "pill aux"
          : lane.role === "main" ? "pill primary"
            : "pill";
  titleWrap.append(
    el("span", rolePillClass, lane.badge),
    el("span", "lane-title", lane.title),
  );
  header.append(titleWrap, el("span", "lane-desc", lane.description));
  card.append(header);

  const stepsRow = el("div", "lane-steps");
  const stepIds = lane.step_ids || [];

  stepIds.forEach((stepId, idx) => {
    const node = indexMap.nodesById.get(stepId);
    if (!node) return;
    const prog = appState.progress.node_status[node.id] || { status: "upcoming", note: "" };

    const chip = el("button", "step-chip");
    chip.type = "button";
    chip.dataset.nodeId = node.id;
    chip.setAttribute("aria-pressed", String(node.id === selectedNodeId));
    chip.title = prog.note || node.title;

    const top = el("div", "step-chip-top");
    top.append(
      el("span", "step-chip-title", node.title),
      el("span", `stage-dot ${prog.status}`),
    );
    chip.append(
      top,
      el("span", "step-chip-sub", node.subtitle),
      el("span", "step-chip-shape", node.badge_shape),
    );

    chip.addEventListener("click", () => {
      if (activeNodeByPipeline.get(pipeline.id) === node.id) {
        panels.pipeline.querySelector(".step-focus")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        return;
      }
      abortProbe();
      activeNodeByPipeline.set(pipeline.id, node.id);
      activeDrawerTab = null;
      renderPipelineView(stage);
      const updatedChip = panels.pipeline.querySelector(`.step-chip[data-node-id="${CSS.escape(node.id)}"]`);
      updatedChip?.focus({ preventScroll: true });
      panels.pipeline.querySelector(".step-focus")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
    stepsRow.append(chip);

    // Inline connector to the next step in the same lane
    const nextStepId = stepIds[idx + 1];
    if (nextStepId) {
      const edge = edges.find((e) => e.source === stepId && e.target === nextStepId && e.kind !== "loop_back");
      const conn = el("div", "edge-connector");
      if (edge) {
        renderedEdgeIds.add(edge.id);
        if (edge.structure_id && indexMap.structuresById.has(edge.structure_id)) {
          const pillBtn = el("button", "data-pill-btn");
          pillBtn.type = "button";
          pillBtn.append(el("span", "", edge.label), el("code", "", edge.shape_hint));
          pillBtn.title = "点击查看该数据结构的逐轴维度含义";
          pillBtn.addEventListener("click", () => jumpToStructure(edge.structure_id));
          conn.append(el("span", "edge-arrow-glyph", "—"), pillBtn, el("span", "edge-arrow-glyph", "→"));
        } else {
          const staticPill = el("span", "data-pill-static", [edge.label, edge.shape_hint].filter(Boolean).join(" · "));
          conn.append(el("span", "edge-arrow-glyph", "—"), staticPill, el("span", "edge-arrow-glyph", "→"));
        }
      } else {
        conn.append(el("span", "edge-arrow-glyph", "→"));
      }
      stepsRow.append(conn);
    }
  });

  card.append(stepsRow);
  return card;
}

function buildStepFocusCard(node, pipeline, stepOrder, stage) {
  const card = el("article", "step-focus");
  const prog = appState.progress.node_status[node.id] || { status: "upcoming", note: "" };
  const idx = stepOrder.indexOf(node.id);

  // Header
  const header = el("div", "step-focus-header");
  const titleGroup = el("div", "step-focus-title-group");
  const badges = el("div", "step-focus-badges");
  badges.append(
    el("span", "pill primary", `步骤 ${idx + 1} / ${stepOrder.length}`),
    statusPill(prog.status),
  );
  titleGroup.append(
    badges,
    el("h2", "step-focus-title", node.title),
    el("code", "step-focus-symbol", `${node.source_ref.file} :: ${node.source_ref.symbol}`),
  );

  const navBtns = el("div", "step-nav-btns");
  const prevBtn = el("button", "btn-step-nav", "← 上一步");
  prevBtn.type = "button";
  prevBtn.dataset.stepDir = "prev";
  prevBtn.disabled = idx <= 0;
  prevBtn.addEventListener("click", () => {
    if (idx <= 0) return;
    abortProbe();
    activeNodeByPipeline.set(pipeline.id, stepOrder[idx - 1]);
    activeDrawerTab = null;
    renderPipelineView(stage);
    const btn = panels.pipeline.querySelector('.btn-step-nav[data-step-dir="prev"]');
    focusElement(btn && !btn.disabled ? btn : panels.pipeline.querySelector(".step-focus-title"), { scroll: false });
  });

  const nextBtn = el("button", "btn-step-nav", "下一步 →");
  nextBtn.type = "button";
  nextBtn.dataset.stepDir = "next";
  nextBtn.disabled = idx < 0 || idx >= stepOrder.length - 1;
  nextBtn.addEventListener("click", () => {
    if (idx >= stepOrder.length - 1) return;
    abortProbe();
    activeNodeByPipeline.set(pipeline.id, stepOrder[idx + 1]);
    activeDrawerTab = null;
    renderPipelineView(stage);
    const btn = panels.pipeline.querySelector('.btn-step-nav[data-step-dir="next"]');
    focusElement(btn && !btn.disabled ? btn : panels.pipeline.querySelector(".step-focus-title"), { scroll: false });
  });

  navBtns.append(prevBtn, nextBtn);
  header.append(titleGroup, navBtns);
  card.append(header);

  if (prog.status === "in_progress" && prog.note) {
    card.append(el("div", "step-progress-note in_progress", prog.note));
  }

  // Plain summary
  card.append(el("p", "step-plain-summary", node.plain_summary || node.cards?.anatomy?.what_is_it || ""));

  // Before -> After Shape Transform
  const st = node.shape_transform;
  if (st) {
    const tfBox = el("div", "transform-box");
    const grid = el("div", "transform-grid");

    const before = el("div", "transform-side");
    before.append(
      el("span", "transform-label", `进入前 · ${st.before_label}`),
      el("code", "transform-shape", st.before_shape),
    );

    const after = el("div", "transform-side after");
    after.append(
      el("span", "transform-label", `输出后 · ${st.after_label}`),
      el("code", "transform-shape", st.after_shape),
    );

    grid.append(before, el("span", "transform-arrow", "→"), after);
    tfBox.append(grid, el("p", "transform-note", st.changed_note));
    card.append(tfBox);
  }

  // Linked Data Structures + Key Calls
  const metaRow = el("div", "step-meta-row");
  const linkedStructures = (node.structure_ids || [])
    .map((id) => indexMap.structuresById.get(id))
    .filter(Boolean);

  if (linkedStructures.length) {
    const block = el("div", "meta-block");
    block.append(el("span", "meta-label", "本步涉及的重点数据结构（点击查看逐轴维度与切片直觉）"));
    const list = el("div", "structure-link-list");
    for (const s of linkedStructures) {
      const btn = el("button", "structure-jump-btn");
      btn.type = "button";
      btn.append(el("span", "", s.name), el("code", "", s.shape_display), el("span", "", "↗"));
      btn.addEventListener("click", () => jumpToStructure(s.id));
      list.append(btn);
    }
    block.append(list);
    metaRow.append(block);
  }

  if (node.key_calls?.length) {
    const block = el("div", "meta-block");
    block.append(el("span", "meta-label", "核心 PyTorch 操作"));
    const calls = el("div", "call-chip-list");
    for (const c of node.key_calls) {
      calls.append(el("code", "call-chip", c));
    }
    block.append(calls);
    metaRow.append(block);
  }

  if (metaRow.childElementCount) card.append(metaRow);

  // On-demand collapsible drawer strip (default collapsed!)
  const drawerArea = el("div", "drawer-area");
  const triggers = el("div", "drawer-triggers");
  const drawerContent = el("div", "drawer-content");
  drawerContent.hidden = !activeDrawerTab;

  const tabs = [
    { key: "pitfall", label: "避坑与为什么这样写" },
    { key: "source", label: "查看源码" },
  ];
  if (node.probe_id) {
    tabs.push({ key: "probe", label: "CPU 真实张量试跑" });
  }

  function renderDrawer() {
    abortProbe();
    for (const btn of triggers.children) {
      btn.setAttribute("aria-expanded", String(btn.dataset.drawerKey === activeDrawerTab));
    }
    drawerContent.replaceChildren();
    if (!activeDrawerTab) {
      drawerContent.hidden = true;
      return;
    }
    drawerContent.hidden = false;

    if (activeDrawerTab === "pitfall") {
      drawerContent.append(buildPitfallDrawer(node));
    } else if (activeDrawerTab === "source") {
      drawerContent.append(buildSourceDrawer(node.source_ref));
    } else if (activeDrawerTab === "probe" && node.probe_id) {
      drawerContent.append(buildProbePanel(node.probe_id));
    }
  }

  for (const t of tabs) {
    const btn = el("button", "drawer-btn", t.label);
    btn.type = "button";
    btn.dataset.drawerKey = t.key;
    btn.setAttribute("aria-expanded", String(activeDrawerTab === t.key));
    btn.addEventListener("click", () => {
      activeDrawerTab = activeDrawerTab === t.key ? null : t.key;
      renderDrawer();
    });
    triggers.append(btn);
  }

  drawerArea.append(triggers, drawerContent);
  if (activeDrawerTab) renderDrawer();
  card.append(drawerArea);

  return card;
}

function buildPitfallDrawer(node) {
  const wrap = el("div", "step-meta-row");
  const why = node.cards?.why || {};
  const anatomy = node.cards?.anatomy || {};

  const grid = el("div", "pitfall-grid");
  const purpose = el("div", "pitfall-card");
  purpose.append(
    el("span", "pitfall-title", "为什么必须有这一步"),
    el("p", "pitfall-body", why.purpose || ""),
  );

  const omitted = el("div", "pitfall-card warn");
  omitted.append(
    el("span", "pitfall-title", "省略或写错会怎样"),
    el("p", "pitfall-body", why.if_omitted || ""),
  );
  grid.append(purpose, omitted);
  wrap.append(grid);

  if (anatomy.cpp_analogy || anatomy.holds?.length) {
    const details = el("details", "quiet-details");
    details.append(el("summary", "", "查看底层持有关系与 C++ 类比"));
    const body = el("div", "quiet-details-body");
    if (anatomy.cpp_analogy) body.append(el("p", "", `C++ / 内存类比：${anatomy.cpp_analogy}`));
    if (anatomy.holds?.length) body.append(el("p", "", `内部持有：${anatomy.holds.join("、")}`));
    if (anatomy.called_by) body.append(el("p", "", `调用方：${anatomy.called_by}`));
    details.append(body);
    wrap.append(details);
  }

  return wrap;
}

/* --------------------------------------------------------------------------
   VIEW 3: Key Data Structures Atlas (Color-coded Axis Breakdown)
   -------------------------------------------------------------------------- */
function renderStructuresView(stage) {
  const container = panels.structures;
  container.replaceChildren();

  const stageStructures = (stage.structure_ids || [])
    .map((id) => indexMap.structuresById.get(id))
    .filter(Boolean);

  if (!stageStructures.length) {
    container.append(el("p", "pipeline-intro", "此阶段暂无数据结构条目。"));
    return;
  }

  let selectedId = activeStructureByStage.get(stage.id);
  if (!stageStructures.some((s) => s.id === selectedId)) {
    selectedId = stageStructures[0].id;
    activeStructureByStage.set(stage.id, selectedId);
  }
  const activeStruct = indexMap.structuresById.get(selectedId);

  const layout = el("div", "structures-layout");

  // Left concise list
  const sidebar = el("aside", "structure-sidebar");
  sidebar.setAttribute("aria-label", "本阶段重点数据结构");
  for (const item of stageStructures) {
    const btn = el("button", "structure-nav-btn");
    btn.type = "button";
    if (item.id === activeStruct.id) btn.setAttribute("aria-current", "true");

    const top = el("div", "structure-nav-top");
    top.append(
      el("span", "structure-nav-name", item.name),
      el("span", "structure-nav-cat", CATEGORY_LABELS[item.category] || item.category),
    );
    btn.append(top, el("code", "structure-nav-shape", item.shape_display));
    btn.addEventListener("click", () => {
      if (item.id === activeStruct.id) return;
      abortProbe();
      activeStructureByStage.set(stage.id, item.id);
      renderStructuresView(stage);
    });
    sidebar.append(btn);
  }

  layout.append(sidebar, buildStructureManual(activeStruct));
  container.append(layout);
}

function buildStructureManual(s) {
  const manual = el("article", "structure-manual");

  // Header
  const header = el("header", "manual-header");
  const titleRow = el("div", "manual-title-row");
  titleRow.append(
    el("h2", "manual-title", s.name),
    el("code", "manual-code-name", s.code_name),
    el("span", "pill primary", CATEGORY_LABELS[s.category] || s.category),
  );
  header.append(titleRow, el("p", "manual-summary", s.summary));

  const specs = el("div", "manual-specs");
  const dtypeChip = el("span", "spec-chip");
  dtypeChip.append(el("strong", "", "数据类型"), el("code", "", s.dtype));
  const rangeChip = el("span", "spec-chip");
  rangeChip.append(el("strong", "", "数值范围"), el("code", "", s.value_range));
  specs.append(dtypeChip, rangeChip);
  header.append(specs);
  manual.append(header);

  // Bidirectional Flow Bridge
  const producedBy = (s.flow_links?.produced_by || [])
    .map((id) => indexMap.nodesById.get(id))
    .filter(Boolean);
  const consumedBy = (s.flow_links?.consumed_by || [])
    .map((id) => indexMap.nodesById.get(id))
    .filter(Boolean);

  if (producedBy.length || consumedBy.length) {
    const bridge = el("div", "flow-bridge");
    if (producedBy.length) {
      const grp = el("span", "bridge-group");
      grp.append(el("span", "bridge-label", "产出步骤："));
      for (const n of producedBy) {
        const b = el("button", "bridge-jump-btn", `${n.title} ↗`);
        b.type = "button";
        b.addEventListener("click", () => jumpToNode(n.id));
        grp.append(b);
      }
      bridge.append(grp);
    }
    if (producedBy.length && consumedBy.length) {
      bridge.append(el("span", "edge-arrow-glyph", "→"));
    }
    if (consumedBy.length) {
      const grp = el("span", "bridge-group");
      grp.append(el("span", "bridge-label", "送往下游："));
      for (const n of consumedBy) {
        const b = el("button", "bridge-jump-btn", `${n.title} ↗`);
        b.type = "button";
        b.addEventListener("click", () => jumpToNode(n.id));
        grp.append(b);
      }
      bridge.append(grp);
    }
    manual.append(bridge);
  }

  // Axis Breakdown Section (The Visual Hero)
  const axesSection = el("section", "manual-section");
  axesSection.append(el("h3", "section-heading", "逐轴维度 / 结构含义拆解"));

  if (s.axes?.length) {
    const ribbon = el("div", "shape-ribbon");
    ribbon.append(
      el("span", "meta-label", "整体形态"),
      el("code", "shape-ribbon-display", s.shape_display),
    );
    const isSingleTensor =
      s.category === "tensor"
      && !String(s.shape_display || "").includes("+")
      && s.axes.every((ax) => /^轴\s*\d+/.test(String(ax.axis || "")));

    const tokenRow = el("div", "ribbon-tokens");
    s.axes.forEach((ax, i) => {
      const sizeText = String(ax.size || "");
      const sym = String(ax.symbol || "");
      const tokenLabel = sizeText.startsWith(sym) ? sizeText : `${sym} = ${sizeText}`;
      const tok = el("span", "ribbon-token", tokenLabel);
      tok.dataset.axisRole = ax.color_role || "field";
      tokenRow.append(tok);
      if (i < s.axes.length - 1) {
        tokenRow.append(el("span", "ribbon-sep", isSingleTensor ? "×" : "·"));
      }
    });
    ribbon.append(tokenRow);
    axesSection.append(ribbon);

    const grid = el("div", "axis-grid");
    for (const ax of s.axes) {
      const card = el("div", "axis-card");
      card.dataset.axisRole = ax.color_role || "field";

      const top = el("div", "axis-card-top");
      const pair = el("span", "axis-badge-pair");
      pair.append(
        el("span", "axis-index", ax.axis),
        el("span", "axis-symbol", ax.symbol),
      );
      top.append(pair, el("span", "axis-size", ax.size));
      card.append(
        top,
        el("p", "axis-meaning", ax.meaning),
        el("p", "axis-example", ax.example),
      );
      grid.append(card);
    }
    axesSection.append(grid);
  }
  manual.append(axesSection);

  // Shape Evolution Section
  if (s.evolution) {
    const evo = s.evolution;
    const evoSec = el("section", "manual-section");
    evoSec.append(el("h3", "section-heading", "前后维度变换对比"));

    const evoGrid = el("div", "evolution-grid");
    const fromBox = el("div", "evo-node");
    fromBox.append(el("span", "evo-label", `上游 · ${evo.from_label}`), el("code", "evo-shape", evo.from_shape));

    const curBox = el("div", "evo-node current");
    curBox.append(el("span", "evo-label", "当前结构"), el("code", "evo-shape", evo.current_shape));

    const toBox = el("div", "evo-node");
    toBox.append(el("span", "evo-label", `下游 · ${evo.to_label}`), el("code", "evo-shape", evo.to_shape));

    evoGrid.append(
      fromBox,
      el("span", "evo-arrow", "→"),
      curBox,
      el("span", "evo-arrow", "→"),
      toBox,
    );
    evoSec.append(evoGrid, el("p", "transform-note", evo.why_changed));
    manual.append(evoSec);
  }

  // Indexing / Slicing Intuition Table
  if (s.slices?.length) {
    const sliceSec = el("section", "manual-section");
    sliceSec.append(el("h3", "section-heading", "索引与切片直觉（取出来到底是什么）"));

    const wrap = el("div", "slice-table-wrap");
    const table = el("table", "slice-table");
    const thead = table.createTHead().insertRow();
    for (const heading of ["Python 表达式", "结果形状 / 类型", "白话含义"]) {
      const th = el("th", "", heading);
      th.scope = "col";
      thead.append(th);
    }
    const tbody = table.createTBody();
    for (const row of s.slices) {
      const tr = tbody.insertRow();
      const exprTd = tr.insertCell();
      exprTd.append(el("code", "slice-expr", row.expr));
      const shapeTd = tr.insertCell();
      shapeTd.append(el("span", "slice-shape", row.result_shape));
      tr.insertCell().textContent = row.meaning;
    }
    wrap.append(table);
    sliceSec.append(wrap);
    manual.append(sliceSec);
  }

  // Optional collapsed note & live CPU probe
  if (s.extra_note) {
    const det = el("details", "quiet-details");
    det.append(el("summary", "", "补充直觉与常见避坑"));
    const body = el("div", "quiet-details-body");
    body.append(el("p", "", s.extra_note));
    det.append(body);
    manual.append(det);
  }

  if (s.probe_id) {
    const det = el("details", "quiet-details");
    det.append(el("summary", "", "用真实 CPU 张量试跑验证此结构"));
    const body = el("div", "quiet-details-body");
    body.append(buildProbePanel(s.probe_id));
    det.append(body);
    manual.append(det);
  }

  return manual;
}

/* --------------------------------------------------------------------------
   Shared On-Demand Drawers: Source Viewer & CPU Live Probe
   -------------------------------------------------------------------------- */
function buildSourceDrawer(ref) {
  const wrap = el("div", "source-view");
  wrap.append(el("code", "step-focus-symbol", `${ref.file} · ${ref.symbol}`));

  const note = el("p", "probe-note");
  note.setAttribute("role", "status");
  const code = el("pre", "source-code");
  code.tabIndex = 0;
  code.hidden = true;
  wrap.append(note, code);

  if (SOURCE_DIRS.has(ref.file.split("/")[0])) {
    note.textContent = "正在读取本地源码…";
    fetchJSON(`/api/source?${new URLSearchParams({ file: ref.file })}`)
      .then((source) => {
        if (!wrap.isConnected) return;
        const matched = renderHighlightedCode(code, source.content, ref.symbol);
        note.textContent = matched
          ? `共 ${source.lines} 行（已高亮定位关键符号）`
          : `共 ${source.lines} 行（已展示全文）`;
      })
      .catch((error) => {
        if (!wrap.isConnected) return;
        note.textContent = `读取失败：${error.message}`;
        note.classList.add("error-text");
      });
  } else if (ref.file.startsWith("labs/") && ref.file.endsWith(".ipynb")) {
    const picker = el("input");
    picker.type = "file";
    picker.accept = ".ipynb";
    picker.setAttribute("aria-label", `选择本地 ${ref.file.split("/").at(-1)}`);
    wrap.insertBefore(picker, code);
    note.textContent = `Notebook 建议直接在 VS Code 打开 ${ref.file} 编辑，也可在此选中该 .ipynb 文件预览代码单元。`;
    let readSeq = 0;
    picker.addEventListener("change", async () => {
      const file = picker.files?.[0];
      picker.value = "";
      if (!file) return;
      const seq = ++readSeq;
      code.hidden = true;
      note.classList.remove("error-text");
      try {
        if (file.name !== ref.file.split("/").at(-1)) {
          throw new Error(`请选择对应的 ${ref.file}。`);
        }
        note.textContent = "正在解析 Notebook…";
        const rawText = await file.text();
        if (seq !== readSeq || !wrap.isConnected) return;
        const nb = JSON.parse(rawText);
        const cells = (nb.cells || []).flatMap((cell, idx) => {
          if (cell.cell_type !== "code") return [];
          const src = Array.isArray(cell.source) ? cell.source.join("") : cell.source;
          return [`# 单元 ${idx + 1}\n${src}`];
        });
        if (!cells.length) throw new Error("此 Notebook 中没有代码单元。");
        const matched = renderHighlightedCode(code, cells.join("\n\n"), ref.symbol);
        note.textContent = matched
          ? `已解析 ${cells.length} 个代码单元（已高亮定位关键符号）`
          : `已解析 ${cells.length} 个代码单元`;
      } catch (error) {
        if (seq !== readSeq || !wrap.isConnected) return;
        note.textContent = error.message;
        note.classList.add("error-text");
      }
    });
  } else {
    note.textContent = "此文件未开放在线预览。";
  }

  return wrap;
}

function renderHighlightedCode(pre, text, symbol) {
  pre.replaceChildren();
  pre.hidden = false;
  const tokens = (symbol || "").split(/\s+\/\s+/).filter(Boolean);
  const lines = text.split("\n");
  const hitIndex = lines.findIndex((line) => tokens.some((tok) => line.includes(tok)));
  if (hitIndex < 0) {
    pre.textContent = text;
    pre.scrollTop = 0;
    return false;
  }
  const mark = el("mark", "", lines[hitIndex]);
  const before = hitIndex ? `${lines.slice(0, hitIndex).join("\n")}\n` : "";
  const after = hitIndex < lines.length - 1 ? `\n${lines.slice(hitIndex + 1).join("\n")}` : "";
  pre.append(before, mark, after);
  pre.scrollTop += mark.getBoundingClientRect().top - pre.getBoundingClientRect().top - 48;
  return true;
}

function buildProbePanel(probeId) {
  const panel = el("div", "probe-panel");
  const controls = el("div", "probe-controls");
  const runBtn = el("button", "btn-primary", "用真实张量试跑这一步");
  const solBtn = el("button", "btn-secondary", "改用 solutions/ 参考版试跑");
  runBtn.type = solBtn.type = "button";
  solBtn.hidden = true;
  controls.append(runBtn, solBtn);

  const note = el("p", "probe-note", "点击按钮后，会在本机 CPU 上运行极小真实样本，展示实际 Shape、数值范围与可视化预览。");
  note.setAttribute("role", "status");
  const output = el("div", "probe-result");
  panel.append(controls, note, output);

  async function execute(mode) {
    abortProbe();
    const controller = new AbortController();
    activeProbeAbort = controller;
    runBtn.disabled = solBtn.disabled = true;
    output.replaceChildren();
    note.classList.remove("error-text", "pending");
    note.textContent = "正在本机 CPU 上运行真实 PyTorch 微样本…";

    try {
      const result = await fetchJSON("/api/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ probe_id: probeId, mode }),
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;

      const srcLabel = PROBE_SOURCES[result.source_used] || result.source_used;
      const msg = Array.from(new Set([result.message, result.error].filter(Boolean))).join(" ");
      if (result.learner_not_implemented) {
        solBtn.hidden = false;
        note.classList.add("pending");
        note.textContent = msg || "你的对应 TODO 尚未填完，可先点右侧按钮用参考实现观察真实张量效果。";
      } else {
        note.classList.toggle("error-text", !result.ok);
        note.textContent = `[${srcLabel}] ${msg || (result.ok ? "试跑完成" : "试跑未完成")}`;
      }
      renderProbeOutput(output, result);
    } catch (error) {
      if (controller.signal.aborted) return;
      note.classList.add("error-text");
      note.textContent = `试跑请求失败：${error.message}`;
    } finally {
      if (activeProbeAbort === controller) {
        activeProbeAbort = null;
        runBtn.disabled = solBtn.disabled = false;
        runBtn.textContent = "重新试跑";
      }
    }
  }

  runBtn.addEventListener("click", () => execute("auto"));
  solBtn.addEventListener("click", () => execute("solution"));
  return panel;
}

function renderProbeOutput(container, result) {
  if (result.tensors?.length) {
    const wrap = el("div", "probe-table-wrap");
    const table = el("table", "probe-table");
    table.append(el("caption", "", "实时张量快照（Shape · Dtype · 数值范围）"));
    const head = table.createTHead().insertRow();
    for (const h of ["名称", "形状", "类型", "最小值", "最大值", "均值"]) {
      const th = el("th", "", h);
      th.scope = "col";
      head.append(th);
    }
    const body = table.createTBody();
    for (const t of result.tensors) {
      const tr = body.insertRow();
      for (const val of [
        t.name,
        t.shape,
        t.dtype,
        NUMBER_FMT.format(t.min),
        NUMBER_FMT.format(t.max),
        NUMBER_FMT.format(t.mean),
      ]) {
        tr.insertCell().textContent = val;
      }
    }
    wrap.append(table);
    container.append(wrap);
  }

  if (result.images?.length) {
    const grid = el("div", "probe-images");
    for (const item of result.images) {
      if (
        !item
        || typeof item.data_url !== "string"
        || !/^data:image\/png;base64,[A-Za-z0-9+/]+={0,2}$/.test(item.data_url)
      ) {
        continue;
      }
      const fig = el("figure");
      const img = el("img");
      img.src = item.data_url;
      img.alt = typeof item.label === "string" ? item.label : "试跑预览图";
      img.loading = "lazy";
      img.addEventListener("error", () => {
        img.replaceWith(el("div", "probe-img-fallback", "图像数据无法解码"));
      }, { once: true });
      fig.append(img, el("figcaption", "", item.label || ""));
      grid.append(fig);
    }
    if (grid.childElementCount) container.append(grid);
  }

  if (result.bars?.length) {
    const bars = el("div", "bar-list");
    const scale = result.bars.reduce((max, b) => Math.max(max, Math.abs(b.value)), 1);
    for (const b of result.bars) {
      const row = el("div", "bar-row");
      const meta = el("div", "bar-meta");
      meta.append(el("span", "", b.label), el("span", "", b.display || NUMBER_FMT.format(b.value)));
      const track = el("div", "bar-track");
      const fill = el("span", b.value < 0 ? "bar-fill negative" : "bar-fill");
      fill.style.width = `${Math.max(2, (100 * Math.abs(b.value)) / scale)}%`;
      track.append(fill);
      row.append(meta, track);
      bars.append(row);
    }
    container.append(bars);
  }

  const detailEntries = Object.entries(result.details || {});
  if (detailEntries.length) {
    const det = el("details", "quiet-details");
    det.append(el("summary", "", "查看结构化探测详情（JSON）"));
    det.append(el("pre", "detail-json", JSON.stringify(result.details, null, 2)));
    container.append(det);
  }
}

/* --------------------------------------------------------------------------
   Global Cross-Stage Search (Steps + Data Structures)
   -------------------------------------------------------------------------- */
function closeSearch() {
  searchPopup.hidden = true;
  searchInput.setAttribute("aria-expanded", "false");
  searchInput.removeAttribute("aria-activedescendant");
  searchCursor = -1;
}

function setSearchCursor(idx, scroll = true) {
  searchCursor = idx;
  Array.from(searchResults.children).forEach((li, pos) => {
    li.setAttribute("aria-selected", String(pos === idx));
  });
  if (idx < 0) {
    searchInput.removeAttribute("aria-activedescendant");
    return;
  }
  const activeOption = searchResults.children[idx];
  searchInput.setAttribute("aria-activedescendant", activeOption.id);
  if (scroll) activeOption.scrollIntoView({ block: "nearest" });
}

function selectSearchMatch(idx) {
  const match = searchMatches[idx];
  if (!match) return;
  searchInput.value = "";
  closeSearch();
  searchInput.blur();
  if (match.kind === "structure") jumpToStructure(match.id);
  else jumpToNode(match.id);
}

function updateSearch() {
  const q = normalize(searchInput.value.trim());
  if (!appState || !q) {
    closeSearch();
    return;
  }
  const tokens = q.split(/\s+/);
  const scored = [];

  for (const s of appState.structures || []) {
    const stageName = indexMap.stagesById.get(s.stage_id)?.short_title || "";
    const titleStr = normalize([s.id, s.name, s.code_name, s.shape_display].join(" "));
    const axisStr = (s.axes || []).map((a) => `${a.symbol} ${a.meaning}`).join(" ");
    const hay = normalize([titleStr, stageName, s.summary, s.dtype, axisStr].join(" "));
    if (tokens.every((t) => hay.includes(t))) {
      scored.push({
        kind: "structure",
        id: s.id,
        title: s.name,
        meta: `${stageName} · ${s.code_name} · ${s.shape_display}`,
        rank: titleStr.includes(q) ? 0 : 2,
      });
    }
  }

  for (const n of appState.nodes || []) {
    const stageName = indexMap.stagesById.get(n.stage_id)?.short_title || "";
    const titleStr = normalize([n.id, n.title, n.subtitle, n.source_ref?.symbol].join(" "));
    const hay = normalize([
      titleStr,
      stageName,
      n.source_ref?.file,
      n.plain_summary,
      ...(n.key_calls || []),
    ].join(" "));
    if (tokens.every((t) => hay.includes(t))) {
      scored.push({
        kind: "node",
        id: n.id,
        title: n.title,
        meta: `${stageName} · ${n.subtitle}`,
        rank: titleStr.includes(q) ? 1 : 3,
      });
    }
  }

  scored.sort((a, b) => a.rank - b.rank);
  searchMatches = scored.slice(0, 14);
  searchResults.replaceChildren();

  searchMatches.forEach((m, idx) => {
    const li = el("li");
    li.id = `search-opt-${idx}`;
    li.setAttribute("role", "option");

    const top = el("div", "search-option-top");
    top.append(
      el("strong", "", m.title),
      el("span", m.kind === "structure" ? "pill primary" : "pill", m.kind === "structure" ? "数据结构" : "管线步骤"),
    );
    li.append(top, el("span", "search-option-meta", m.meta));
    li.addEventListener("mousedown", (e) => e.preventDefault());
    li.addEventListener("click", () => selectSearchMatch(idx));
    searchResults.append(li);
  });

  searchPopup.hidden = false;
  searchEmpty.hidden = searchMatches.length > 0;
  searchInput.setAttribute("aria-expanded", "true");
  setSearchCursor(searchMatches.length ? 0 : -1, false);
}

/* --------------------------------------------------------------------------
   Event Wiring
   -------------------------------------------------------------------------- */
viewTabs.forEach((tab, idx) => {
  tab.addEventListener("click", () => setActiveView(tab.dataset.view));
  tab.addEventListener("keydown", (event) => {
    let nextIdx = -1;
    if (event.key === "ArrowRight") nextIdx = (idx + 1) % viewTabs.length;
    else if (event.key === "ArrowLeft") nextIdx = (idx - 1 + viewTabs.length) % viewTabs.length;
    else if (event.key === "Home") nextIdx = 0;
    else if (event.key === "End") nextIdx = viewTabs.length - 1;
    if (nextIdx >= 0) {
      event.preventDefault();
      setActiveView(viewTabs[nextIdx].dataset.view, { focusTab: true });
    }
  });
});

refreshBtn.addEventListener("click", loadState);
searchInput.addEventListener("input", updateSearch);
searchInput.addEventListener("focus", updateSearch);
searchInput.addEventListener("keydown", (event) => {
  if (event.isComposing) return;
  if (event.key === "Escape" && !searchPopup.hidden) {
    event.preventDefault();
    closeSearch();
  } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    if (searchPopup.hidden) {
      updateSearch();
      if (!searchPopup.hidden) event.preventDefault();
    } else if (searchMatches.length) {
      event.preventDefault();
      const delta = event.key === "ArrowDown" ? 1 : -1;
      setSearchCursor((searchCursor + delta + searchMatches.length) % searchMatches.length);
    }
  } else if (event.key === "Enter" && !searchPopup.hidden && searchCursor >= 0) {
    event.preventDefault();
    selectSearchMatch(searchCursor);
  }
});

document.addEventListener("pointerdown", (event) => {
  if (!searchRoot.contains(event.target)) closeSearch();
});

document.addEventListener("focusin", (event) => {
  if (!searchRoot.contains(event.target)) closeSearch();
});

document.addEventListener("keydown", (event) => {
  if (
    event.key === "/"
    && !event.isComposing
    && !event.ctrlKey
    && !event.metaKey
    && !event.altKey
    && !event.target.closest("input, textarea, select, [contenteditable]")
  ) {
    event.preventDefault();
    searchInput.focus();
  }
});

loadState();
