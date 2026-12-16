/**
 * V3 frontend entrypoint: loads /api/course + /api/progress, manages trace/snippet/probe
 * lifecycles, 409 silent refresh, keyboard shortcuts, and theme reactivity.
 */

import {
  ApiClientError,
  abortInFlightTrace,
  fetchCourse,
  fetchProbe,
  fetchProgress,
  fetchSnippet,
  fetchTrace,
} from "./js/api.js";
import {
  clearRevisionCaches,
  defaultPickForStage,
  getOrderedCapsuleNodes,
  notify,
  resetFolds,
  state,
  subscribe,
} from "./js/store.js";
import { renderAxis } from "./js/axis.js";
import { renderDetail, renderDetailVisual, updateDetailCode } from "./js/detail.js";

const stageNavEl = document.getElementById("stage-nav");
const topProgressEl = document.getElementById("top-progress");
const syncBtnEl = document.getElementById("sync-btn");
const axisInnerEl = document.getElementById("axis-inner");
const detailPaneEl = document.getElementById("detail-pane");

function renderTopbar() {
  if (!state.course) return;
  const nextTask = state.progress?.next_task;

  const navFrag = document.createDocumentFragment();
  for (const st of state.course.stages) {
    const btn = document.createElement("button");
    btn.className = "stage-btn";
    btn.type = "button";
    const isActive = !state.activeCapsule && st.id === state.activeStage;
    btn.setAttribute("aria-pressed", String(isActive));
    btn.textContent = st.label;

    if (nextTask && nextTask.stage === st.id && (state.activeCapsule || st.id !== state.activeStage)) {
      const dot = document.createElement("i");
      dot.className = "next-dot";
      dot.title = "建议下一步在这里";
      btn.appendChild(dot);
    }

    btn.addEventListener("click", () => actions.selectStage(st.id));
    navFrag.appendChild(btn);
  }
  stageNavEl.replaceChildren(navFrag);

  const summary = state.progress?.stage_summary?.[state.activeStage];
  const stageObj = state.course.stages.find((s) => s.id === state.activeStage);
  topProgressEl.replaceChildren();
  const capsule = state.activeCapsule && state.course.capsules.find((c) => c.id === state.activeCapsule);
  if (capsule) {
    // 胶囊打开时，顶栏进度跟随胶囊，而不是背后的训练阶段。
    const states = Object.values(state.progress?.capsule_status?.[capsule.id]?.nodes || {});
    const learn = states.filter((s) => s !== "ready");
    if (learn.length) {
      topProgressEl.appendChild(document.createTextNode(`${capsule.label} 已完成 `));
      const strong = document.createElement("strong");
      strong.textContent = `${learn.filter((s) => s === "completed").length} / ${learn.length}`;
      topProgressEl.appendChild(strong);
    } else {
      topProgressEl.textContent = `${capsule.label} · 仓库已提供`;
    }
  } else if (summary && stageObj) {
    topProgressEl.appendChild(document.createTextNode(`${stageObj.short_label} 已完成 `));
    const strong = document.createElement("strong");
    strong.textContent = `${summary.done} / ${summary.total}`;
    topProgressEl.appendChild(strong);
  }

  syncBtnEl.disabled = state.syncing;
  syncBtnEl.textContent = state.syncing ? "同步中…" : "同步进度";
}

async function refreshProgress(silent = true) {
  if (!silent) {
    state.syncing = true;
    notify("topbar");
  }
  try {
    const prevRev = state.revision;
    const prog = await fetchProgress();
    state.progress = prog;
    state.revision = prog.revision || null;
    if (prevRev && state.revision && prevRev !== state.revision) {
      clearRevisionCaches();
    }
    return prog;
  } finally {
    if (!silent) {
      state.syncing = false;
    }
    notify("topbar", "axis");
  }
}

async function runTrace(allowRetry = true) {
  const seq = ++state.traceSeq;
  state.traceStatus = "loading";
  state.traceError = null;
  notify("detail-visual", "axis");

  const stage = state.activeStage;
  const pick = { ...state.pick };
  const seed = state.seed;

  try {
    const payload = await fetchTrace({
      stage,
      pick,
      seed,
      revision: state.revision,
    });
    if (seq !== state.traceSeq) return;
    if (payload.revision && state.revision && payload.revision !== state.revision) {
      state.revision = payload.revision;
    }
    state.trace = payload;
    state.traceStatus = "ready";
    state.traceError = null;
    notify("axis", "detail-chrome");
  } catch (err) {
    if (err?.name === "AbortError" || seq !== state.traceSeq) return;
    if (err instanceof ApiClientError && err.status === 409 && allowRetry) {
      try {
        await refreshProgress(true);
      } catch {
        // Fall through to retry or error display
      }
      if (seq === state.traceSeq) {
        return runTrace(false);
      }
      return;
    }
    state.trace = null;
    state.traceStatus = "error";
    state.traceError = {
      code: err instanceof ApiClientError ? err.code : "network_error",
      message: err?.message || "无法连接本地教学服务。",
    };
    notify("axis", "detail-chrome");
  }
}

async function loadSnippet(ref, allowRetry = true) {
  if (!ref) return;
  if (state.snippets[ref] && !state.snippets[ref]._error) {
    notify("detail-code");
    return;
  }

  try {
    const data = await fetchSnippet({ ref, revision: state.revision });
    state.snippets[ref] = data;
    notify("detail-code");
  } catch (err) {
    if (err?.name === "AbortError") return;
    if (err instanceof ApiClientError && err.status === 409 && allowRetry) {
      try {
        await refreshProgress(true);
      } catch {
        // ignore
      }
      return loadSnippet(ref, false);
    }
    state.snippets[ref] = { _error: err?.message || "暂时无法读取该代码片段。" };
    notify("detail-code");
  }
}

async function loadProbe(probeId) {
  if (!probeId) return;
  const existing = state.probes[probeId];
  if (existing && (existing._loading || existing.ok)) return;

  state.probes[probeId] = { _loading: true };
  notify("detail-visual");

  try {
    let res = await fetchProbe({ probe_id: probeId, mode: "auto" });
    if (!res.ok && res.learner_not_implemented) {
      res = await fetchProbe({ probe_id: probeId, mode: "solution" });
    }
    if (!res.ok) {
      state.probes[probeId] = { _error: res.error || "探测未能完成。" };
    } else {
      state.probes[probeId] = res;
    }
    notify("detail-chrome");
  } catch (err) {
    state.probes[probeId] = { _error: err?.message || "无法运行探针。" };
    notify("detail-visual");
  }
}

const actions = {
  selectStage(stageId) {
    const changingStage = state.activeStage !== stageId;
    const leavingCapsule = state.activeCapsule !== null;
    if (!changingStage && !leavingCapsule) return;

    state.activeCapsule = null;
    state.activeCapsuleNode = null;

    if (changingStage) {
      // Save current stage's pick/seed
      state.stagePicks[state.activeStage] = { pick: { ...state.pick }, seed: state.seed };
      state.activeStage = stageId;
      const saved = state.stagePicks[stageId] || { pick: defaultPickForStage(stageId), seed: 42 };
      state.pick = { ...saved.pick };
      state.seed = saved.seed;
      state.trace = null;
      resetFolds();
      notify("topbar", "axis", "detail-chrome");
      runTrace();
    } else {
      resetFolds();
      notify("topbar", "axis", "detail-chrome");
      if (!state.trace && state.traceStatus !== "loading") {
        runTrace();
      }
    }
  },

  selectSlot(slotId) {
    if (!state.activeCapsule && state.activeSlot === slotId) return;
    state.activeCapsule = null;
    state.activeCapsuleNode = null;
    state.activeSlot = slotId;
    resetFolds();
    notify("topbar", "axis", "detail-chrome");
  },

  openCapsule(capsuleId) {
    const nodes = getOrderedCapsuleNodes(capsuleId);
    if (!nodes.length) return;
    state.activeCapsule = capsuleId;
    state.activeCapsuleNode = nodes[0].node_id;
    resetFolds();
    notify("topbar", "axis", "detail-chrome");
  },

  closeCapsule() {
    if (!state.activeCapsule) return;
    state.activeCapsule = null;
    state.activeCapsuleNode = null;
    resetFolds();
    notify("topbar", "axis", "detail-chrome");
  },

  selectCapsuleNode(nodeId) {
    if (state.activeCapsuleNode === nodeId) return;
    state.activeCapsuleNode = nodeId;
    resetFolds();
    notify("axis", "detail-chrome");
  },

  changePick(pick) {
    state.pick = pick;
    state.stagePicks[state.activeStage] = { pick: { ...pick }, seed: state.seed };
    runTrace();
  },

  rerollSample() {
    state.seed = (state.seed + 1) % 2147483647;
    state.stagePicks[state.activeStage] = { pick: { ...state.pick }, seed: state.seed };
    runTrace();
  },

  stepStation(delta) {
    if (state.activeCapsule) {
      const nodes = getOrderedCapsuleNodes(state.activeCapsule);
      const idx = nodes.findIndex((n) => n.node_id === state.activeCapsuleNode);
      const next = nodes[Math.min(Math.max(idx + delta, 0), nodes.length - 1)];
      if (next) actions.selectCapsuleNode(next.node_id);
      return;
    }
    const slots = state.course?.slots || [];
    const idx = slots.findIndex((s) => s.id === state.activeSlot);
    const next = slots[Math.min(Math.max(idx + delta, 0), slots.length - 1)];
    if (next) actions.selectSlot(next.id);
  },

  async syncProgress() {
    const prevRev = state.revision;
    try {
      await refreshProgress(false);
      // Do NOT jump away from user's current stage/slot!
      if (prevRev && state.revision && prevRev !== state.revision) {
        if (state.activeCapsule) {
          notify("detail-chrome");
        } else {
          runTrace();
        }
      } else {
        notify("detail-chrome");
      }
    } catch {
      // Keep existing UI intact on transient sync error
    }
  },

  ensureSnippet(node) {
    const code = node?.L5_code;
    if (!code) return;
    const ref = state.codeShowSolution && code.solution_ref ? code.solution_ref : code.ref;
    loadSnippet(ref);
  },

  toggleCodeSolution(node) {
    state.codeShowSolution = !state.codeShowSolution;
    notify("detail-code");
    actions.ensureSnippet(node);
  },

  loadProbe(probeId) {
    loadProbe(probeId);
  },
};

// Wire partitioned subscriptions
subscribe("topbar", renderTopbar);
subscribe("axis", () => renderAxis(axisInnerEl, state, actions));
subscribe("detail-chrome", () => renderDetail(detailPaneEl, state, actions));
subscribe("detail-visual", () => {
  const host = document.getElementById("detail-figure");
  if (host) renderDetailVisual(host, state, actions);
});
subscribe("detail-code", () => updateDetailCode(state, actions));

// Sync button
syncBtnEl.addEventListener("click", () => actions.syncProgress());

// Silent refresh on window refocus (debounced)
let lastFocusSync = 0;
window.addEventListener("focus", () => {
  const now = Date.now();
  if (now - lastFocusSync < 2000 || !state.course) return;
  lastFocusSync = now;
  const prevRev = state.revision;
  refreshProgress(true)
    .then(() => {
      if (prevRev && state.revision && prevRev !== state.revision && !state.activeCapsule) {
        runTrace();
      } else {
        notify("detail-chrome");
      }
    })
    .catch(() => {});
});

// Keyboard navigation
document.addEventListener("keydown", (e) => {
  if (!state.course) return;
  const tag = e.target?.tagName;
  if (tag === "SELECT" || tag === "INPUT" || tag === "TEXTAREA") return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;

  if (e.key === "ArrowRight") {
    e.preventDefault();
    actions.stepStation(1);
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    actions.stepStation(-1);
  } else if (e.key === "Escape" && state.activeCapsule) {
    e.preventDefault();
    actions.closeCapsule();
  } else if (e.key === "r" || e.key === "R") {
    e.preventDefault();
    actions.syncProgress();
  }
});

// Redraw SVG/Canvas when system dark/light theme changes
const colorSchemeMq = window.matchMedia("(prefers-color-scheme: dark)");
colorSchemeMq.addEventListener?.("change", () => {
  if (state.course) notify("axis", "detail-visual");
});

// Also observe programmatic data-theme changes on <html> for instant theme redraw
const themeObserver = new MutationObserver(() => {
  if (state.course) notify("axis", "detail-visual");
});
themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

// Bootstrap
async function init() {
  try {
    const [course, progress] = await Promise.all([fetchCourse(), fetchProgress()]);
    state.course = course;
    state.progress = progress;
    state.revision = progress.revision || null;

    // Locate initial focus per spec §00 R-2 (focus first, fallback to recommended or lab02.raw)
    const focus = progress.focus || progress.recommended || { stage: "lab02", slot: "raw" };
    state.activeStage = course.stages.some((s) => s.id === focus.stage) ? focus.stage : "lab02";
    state.activeSlot = course.slots.some((s) => s.id === focus.slot) ? focus.slot : "raw";

    const saved = state.stagePicks[state.activeStage] || {
      pick: defaultPickForStage(state.activeStage),
      seed: 42,
    };
    state.pick = { ...saved.pick };
    state.seed = saved.seed;

    notify("topbar", "axis", "detail-chrome");
    runTrace();
  } catch (err) {
    abortInFlightTrace();
    const box = document.createElement("div");
    box.className = "state-box";
    const strong = document.createElement("strong");
    strong.textContent = "教学台暂时无法加载课程数据";
    const p = document.createElement("div");
    p.textContent = err?.message || "请确认本地服务正在运行后刷新页面。";
    box.appendChild(strong);
    box.appendChild(p);
    detailPaneEl.replaceChildren(box);
  }
}

init();
