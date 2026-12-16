/**
 * Fixed 6-layer node detail container (L1-L3 open, L4-L6 folded by default).
 * All dynamic text is written via textContent; never uses innerHTML for dynamic strings.
 */

import { renderShapeSection } from "./shape.js";
import { renderTraceBar } from "./trace_bar.js";
import { getActiveNode, getNodeResidualPlaceholders, getNodeStatus } from "./store.js";
import { mountView } from "./views/index.js";

let currentUnmount = null;

export function unmountDetailView() {
  if (typeof currentUnmount === "function") {
    try {
      currentUnmount();
    } catch {
      // Ignore cleanup errors from detached views
    }
    currentUnmount = null;
  }
}

const STATUS_LABELS = {
  completed: "已完成",
  in_progress: "进行中",
  upcoming: "待完成",
  ready: "仓库提供",
};

function computeOrigin(node, state) {
  if (state.activeCapsule) {
    const probe = state.probes[node.L3_view?.probe_id];
    const isLive = state.activeCapsule === "live";
    if (probe && probe.source_used && probe.source_used !== "learner") {
      return {
        text: isLive ? "仓库提供 · 独立样例" : "独立样例 · 参考实现",
        provided: isLive,
        strong: !isLive,
        reason: null,
      };
    }
    return {
      text: isLive ? "仓库提供 · 独立样例" : "你的实现 · 独立样例",
      provided: isLive,
      strong: false,
      reason: null,
    };
  }

  const slotId = state.activeSlot;
  const origin = state.trace?.origins?.[slotId] || null;
  const impl = origin?.impl || origin?.source || null;
  const dataMode = state.trace?.data_mode || state.progress?.data_status?.[state.activeStage]?.mode;

  if (node.reuse_note) {
    const isSyn = dataMode === "synthetic";
    return {
      text: isSyn ? "与 Lab 02 相同 · 示意数据" : "与 Lab 02 相同",
      provided: true,
      strong: isSyn,
      reason: null,
    };
  }

  let implLabel = "仓库提供";
  let provided = true;
  let strong = false;

  if (impl === "learner") {
    implLabel = "你的实现";
    provided = false;
  } else if (impl === "reference") {
    implLabel = "参考实现运行中";
    provided = false;
    strong = true;
  } else if (impl === "repo" || impl === "builtin") {
    implLabel = "仓库提供";
    provided = true;
  } else {
    const st = getNodeStatus(node);
    if (st === "completed") {
      implLabel = "你的实现";
      provided = false;
    } else if (st === "in_progress" || st === "upcoming") {
      implLabel = "参考实现运行中";
      provided = false;
      strong = true;
    }
  }

  const dataText =
    dataMode === "synthetic" ? "示意数据" : dataMode === "real" ? "真实数据" : null;
  if (dataMode === "synthetic") strong = true;

  const parts = [implLabel];
  if (dataText) parts.push(dataText);
  if (node.L5_code?.symbol && !state.activeCapsule) {
    parts.push(node.L5_code.symbol);
  }

  return {
    text: parts.join(" · "),
    provided,
    strong,
    reason: impl === "reference" && origin?.reason ? origin.reason : null,
  };
}

function appendClampedParagraph(parent, text, className = "") {
  const p = document.createElement("p");
  if (className) p.className = className;
  p.textContent = text;
  parent.appendChild(p);

  // Measure on next frame; clamp only if exceeds 2 lines
  requestAnimationFrame(() => {
    if (!p.isConnected) return;
    const lh = parseFloat(getComputedStyle(p).lineHeight) || 23;
    if (p.scrollHeight > lh * 2.4) {
      p.classList.add("clamp-2");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "more-btn";
      btn.textContent = "展开更多";
      btn.addEventListener("click", () => {
        const clamped = p.classList.toggle("clamp-2");
        btn.textContent = clamped ? "展开更多" : "收起";
      });
      p.insertAdjacentElement("afterend", btn);
    }
  });
}

function renderCodeBody(bodyEl, node, state, actions) {
  bodyEl.replaceChildren();
  const codeMeta = node.L5_code;
  if (!codeMeta) return;

  const activeRef = state.codeShowSolution && codeMeta.solution_ref ? codeMeta.solution_ref : codeMeta.ref;
  const snippet = state.snippets[activeRef];
  const residuals = getNodeResidualPlaceholders(node);

  if (codeMeta.todo_hint && getNodeStatus(node) !== "ready") {
    const hint = document.createElement("p");
    hint.textContent = codeMeta.todo_hint;
    bodyEl.appendChild(hint);
  }

  const metaRow = document.createElement("div");
  metaRow.className = "code-meta";

  const loc = document.createElement("span");
  loc.className = "code";
  const fileDisplay = snippet?.file || codeMeta.file;
  const cellText = snippet?.cell != null ? ` · 第 ${snippet.cell} 格` : "";
  const symText = snippet?.symbol || codeMeta.symbol ? ` · ${snippet?.symbol || codeMeta.symbol}` : "";
  loc.textContent = `${fileDisplay}${cellText}${symText}`;
  metaRow.appendChild(loc);

  if (codeMeta.solution_ref) {
    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "code-toggle";
    toggleBtn.textContent = state.codeShowSolution ? "返回你的代码" : "查看参考实现";
    toggleBtn.addEventListener("click", () => actions.toggleCodeSolution(node));
    metaRow.appendChild(toggleBtn);
  }
  bodyEl.appendChild(metaRow);

  if (!snippet) {
    const loading = document.createElement("p");
    loading.className = "caption";
    loading.textContent = "正在读取代码片段…";
    bodyEl.appendChild(loading);
    return;
  }

  if (snippet._error) {
    const err = document.createElement("p");
    err.className = "caption";
    err.textContent = snippet._error;
    bodyEl.appendChild(err);
    return;
  }

  const startLine = snippet.start_line || 1;
  // 代码已写完（只剩 return 后的残留占位行）时，只标出可删除的那几行，不再标 TODO 注释。
  const finished = residuals.length > 0;
  const todoLines = new Set(!finished && Array.isArray(snippet.todo_lines) ? snippet.todo_lines : []);
  const residualLines = new Set();
  if (!state.codeShowSolution) {
    for (const r of residuals) {
      if (typeof r.line === "number") {
        // r.line may be relative to cell (1-based) or file
        residualLines.add(r.line);
      }
    }
  }

  const pre = document.createElement("div");
  pre.className = "code-block";
  const lines = (snippet.content || "").split("\n");
  lines.forEach((lineText, idx) => {
    const relNo = idx + 1;
    const absNo = startLine + idx;
    const isHit = todoLines.has(relNo) || residualLines.has(relNo) || residualLines.has(absNo);
    const row = document.createElement("div");
    row.className = isHit ? "code-line highlight" : "code-line";

    const ln = document.createElement("span");
    ln.className = "code-ln";
    ln.textContent = String(absNo);
    row.appendChild(ln);

    const codeSpan = document.createElement("span");
    codeSpan.textContent = lineText || " ";
    row.appendChild(codeSpan);

    pre.appendChild(row);
  });
  bodyEl.appendChild(pre);
  // 代码块限高滚动：把第一处标记行滚到可见区域顶部附近。
  const firstHit = pre.querySelector(".code-line.highlight");
  if (firstHit) pre.scrollTop = Math.max(0, firstHit.offsetTop - pre.offsetTop - 48);

  if (!state.codeShowSolution && residuals.length > 0) {
    const note = document.createElement("div");
    note.className = "residual-hint";
    note.textContent = "return 之后残留占位行，可删除";
    bodyEl.appendChild(note);
  }
}

export function renderDetailVisual(figHost, state, actions) {
  unmountDetailView();
  figHost.replaceChildren();

  const node = getActiveNode();
  if (!node) return;

  const viewSpec = node.L3_view || {};

  // Capsule probe view
  if (viewSpec.kind === "probe_view") {
    const probeId = viewSpec.probe_id;
    const probe = probeId ? state.probes[probeId] : null;
    if (!probe || probe._loading) {
      const box = document.createElement("div");
      box.className = "state-box";
      box.textContent = "正在计算独立样例数据…";
      figHost.appendChild(box);
      if (probeId && !probe) {
        actions.loadProbe(probeId);
      }
      return;
    }
    if (probe._error) {
      const box = document.createElement("div");
      box.className = "state-box";
      const strong = document.createElement("strong");
      strong.textContent = "独立样例暂时无法运行";
      const p = document.createElement("div");
      p.textContent = probe._error;
      box.appendChild(strong);
      box.appendChild(p);
      figHost.appendChild(box);
      return;
    }
    currentUnmount = mountView("probe_view", figHost, {
      node,
      probe,
      dimRoles: state.course?.dim_roles,
    });
    return;
  }

  // Main axis trace states
  if (state.traceStatus === "loading" || state.traceStatus === "idle") {
    const box = document.createElement("div");
    box.className = "state-box";
    box.textContent = "正在计算这张图在各站的数据…";
    figHost.appendChild(box);
    return;
  }

  if (state.traceStatus === "error") {
    const box = document.createElement("div");
    box.className = "state-box";
    const strong = document.createElement("strong");
    strong.textContent = state.traceError?.message || "无法获取该阶段的追踪数据。";
    box.appendChild(strong);

    const fix = document.createElement("div");
    if (state.traceError?.code === "data_missing" || state.traceError?.code === "data_invalid") {
      fix.textContent =
        state.activeStage === "lab02"
          ? "修复方法：在 labs/02_mlp_mnist_pipeline.ipynb 中运行数据准备单元下载 Fashion-MNIST，完成后点击右上角「同步进度」。"
          : "修复方法：检查本地数据文件是否完整，然后点击右上角「同步进度」。";
    } else {
      fix.textContent = "请点击右上角「同步进度」重试，或切换其他阶段。";
    }
    box.appendChild(fix);
    figHost.appendChild(box);
    return;
  }

  if (!state.trace) return;

  currentUnmount = mountView(viewSpec.kind, figHost, {
    node,
    stage: state.course.stages.find((s) => s.id === state.activeStage),
    slotId: state.activeSlot,
    trace: state.trace,
    dimRoles: state.course.dim_roles,
  });
}

export function renderDetail(host, state, actions) {
  const node = getActiveNode();
  if (!node) {
    host.replaceChildren();
    return;
  }

  unmountDetailView();
  const frag = document.createDocumentFragment();

  // Header: H1 + origin + trace_bar
  const head = document.createElement("div");
  head.className = "detail-head";

  const h1 = document.createElement("h1");
  h1.textContent = node.title;
  head.appendChild(h1);

  const originInfo = computeOrigin(node, state);
  const originWrap = document.createElement("span");
  originWrap.className = "origin-wrap";

  const originEl = document.createElement("span");
  originEl.className = [
    "origin",
    originInfo.provided ? "origin-provided" : "",
    originInfo.strong ? "origin-strong" : "",
  ]
    .filter(Boolean)
    .join(" ");
  originEl.textContent = originInfo.text;
  originWrap.appendChild(originEl);

  if (originInfo.reason) {
    const reasonEl = document.createElement("span");
    reasonEl.className = "origin-reason";
    reasonEl.textContent = originInfo.reason;
    originWrap.appendChild(reasonEl);
  }
  head.appendChild(originWrap);

  head.appendChild(renderTraceBar(state, actions));
  frag.appendChild(head);

  // Layer 1: 这一步做什么
  const l1 = document.createElement("section");
  l1.className = "layer";
  const l1h = document.createElement("h2");
  l1h.textContent = "这一步做什么";
  l1.appendChild(l1h);
  appendClampedParagraph(l1, node.L1_what || "");

  if (node.reuse_note) {
    const rn = document.createElement("p");
    rn.className = "reuse-note";
    rn.textContent = node.reuse_note;
    l1.appendChild(rn);
  }

  const warning = state.progress?.warnings?.[node.node_id];
  if (warning) {
    const wn = document.createElement("p");
    wn.className = "warning-note";
    wn.textContent = warning;
    l1.appendChild(wn);
  }
  frag.appendChild(l1);

  // Layer 2: 形状怎么变
  const l2 = document.createElement("section");
  l2.className = "layer";
  const l2h = document.createElement("h2");
  l2h.textContent = "形状怎么变";
  l2.appendChild(l2h);
  l2.appendChild(
    renderShapeSection(node, state.course?.dim_roles, {
      slotId: state.activeCapsule ? null : state.activeSlot,
      stageId: state.activeStage,
    })
  );
  frag.appendChild(l2);

  // Layer 3: 数据长什么样
  const l3 = document.createElement("section");
  l3.className = "layer";
  const l3h = document.createElement("h2");
  l3h.textContent = "数据长什么样";
  l3.appendChild(l3h);
  const figHost = document.createElement("div");
  figHost.id = "detail-figure";
  l3.appendChild(figHost);
  frag.appendChild(l3);

  // Folds ④⑤⑥
  const folds = document.createElement("div");
  folds.className = "folds";

  // ④ 关键函数
  const d4 = document.createElement("details");
  d4.open = Boolean(state.openLayers.L4);
  const s4 = document.createElement("summary");
  s4.textContent = "关键函数";
  const h4 = document.createElement("span");
  h4.className = "hint";
  const apis = Array.isArray(node.L4_api) ? node.L4_api : [];
  h4.textContent = `${apis.length} 个`;
  s4.appendChild(h4);
  d4.appendChild(s4);
  const b4 = document.createElement("div");
  b4.className = "fold-body";
  apis.forEach((api) => {
    const item = document.createElement("div");
    item.className = "api-item";

    const sig = document.createElement("div");
    sig.className = "api-sig";
    sig.textContent = api.sig || "";
    item.appendChild(sig);

    if (Array.isArray(api.params) && api.params.length > 0) {
      const paramsGrid = document.createElement("div");
      paramsGrid.className = "params";
      api.params.forEach(([pName, pDesc]) => {
        const c = document.createElement("code");
        c.textContent = pName;
        const d = document.createElement("span");
        d.textContent = pDesc;
        paramsGrid.appendChild(c);
        paramsGrid.appendChild(d);
      });
      item.appendChild(paramsGrid);
    }

    if (api.line) {
      const line = document.createElement("pre");
      line.className = "api-line";
      line.textContent = api.line;
      item.appendChild(line);
    }

    b4.appendChild(item);
  });
  d4.appendChild(b4);
  d4.addEventListener("toggle", () => {
    state.openLayers.L4 = d4.open;
  });
  folds.appendChild(d4);

  // ⑤ 你的代码
  const d5 = document.createElement("details");
  d5.open = Boolean(state.openLayers.L5);
  const s5 = document.createElement("summary");
  s5.textContent = "你的代码";
  const h5 = document.createElement("span");
  h5.className = "hint";
  const status = getNodeStatus(node);
  const residuals = getNodeResidualPlaceholders(node);
  h5.textContent = residuals.length > 0 ? "残留占位行" : STATUS_LABELS[status] || status;
  s5.appendChild(h5);
  d5.appendChild(s5);

  const b5 = document.createElement("div");
  b5.className = "fold-body";
  b5.id = "detail-code-body";
  d5.appendChild(b5);

  d5.addEventListener("toggle", () => {
    state.openLayers.L5 = d5.open;
    if (d5.open) {
      renderCodeBody(b5, node, state, actions);
      actions.ensureSnippet(node);
    }
  });
  if (d5.open) {
    renderCodeBody(b5, node, state, actions);
  }
  folds.appendChild(d5);

  // ⑥ 避坑与 C++ 类比
  const d6 = document.createElement("details");
  d6.open = Boolean(state.openLayers.L6);
  const s6 = document.createElement("summary");
  s6.textContent = "避坑与 C++ 类比";
  d6.appendChild(s6);
  const b6 = document.createElement("div");
  b6.className = "fold-body";
  const tipsGrid = document.createElement("div");
  tipsGrid.className = "tips-grid";

  if (node.L6_tips?.pitfall) {
    const row = document.createElement("div");
    row.className = "tip-row";
    const lbl = document.createElement("div");
    lbl.className = "tip-label";
    lbl.textContent = "避坑提示";
    const p = document.createElement("p");
    p.textContent = node.L6_tips.pitfall;
    row.appendChild(lbl);
    row.appendChild(p);
    tipsGrid.appendChild(row);
  }

  if (node.L6_tips?.cpp) {
    const row = document.createElement("div");
    row.className = "tip-row";
    const lbl = document.createElement("div");
    lbl.className = "tip-label";
    lbl.textContent = "C++ 类比";
    const p = document.createElement("p");
    p.textContent = node.L6_tips.cpp;
    row.appendChild(lbl);
    row.appendChild(p);
    tipsGrid.appendChild(row);
  }

  b6.appendChild(tipsGrid);
  d6.appendChild(b6);
  d6.addEventListener("toggle", () => {
    state.openLayers.L6 = d6.open;
  });
  folds.appendChild(d6);

  frag.appendChild(folds);
  host.replaceChildren(frag);

  renderDetailVisual(figHost, state, actions);
}

export function updateDetailCode(state, actions) {
  const bodyEl = document.getElementById("detail-code-body");
  const node = getActiveNode();
  if (!bodyEl || !node || !state.openLayers.L5) return;
  renderCodeBody(bodyEl, node, state, actions);
}
