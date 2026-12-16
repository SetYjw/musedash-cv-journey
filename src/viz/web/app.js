/**
 * V4 Teaching Workbench entry point & controller.
 */

import {
  abortInFlightCode,
  abortInFlightProbe,
  abortInFlightTrace,
  ApiClientError,
  fetchCode,
  fetchCourse,
  fetchProbe,
  fetchProgress,
  fetchTrace,
} from "./js/api.js";
import { createCodePane } from "./js/code_pane.js";
import { createInspector } from "./js/inspector.js";
import { renderStepBar } from "./js/step_bar.js";
import { createStore } from "./js/store.js";

const store = createStore();
const topBarEl = document.getElementById("top-bar");
const stepBarEl = document.getElementById("step-bar");
const codePaneEl = document.getElementById("code-pane");
const inspectorEl = document.getElementById("inspector");

let codeSeq = 0;
let traceSeq = 0;
let probeSeq = 0;

// Track passive scrollspy step independently so scrolling doesn't disrupt inspector
let visualStepId = null;

function isDarkEffective() {
  const explicit = document.documentElement.dataset.theme;
  if (explicit === "dark") return true;
  if (explicit === "light") return false;
  return Boolean(
    window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
  );
}

function applyTheme(mode) {
  store.state.theme = mode;
  if (mode === "dark" || mode === "light") {
    document.documentElement.dataset.theme = mode;
  } else {
    delete document.documentElement.dataset.theme;
  }
  try {
    localStorage.setItem("viz-v4-theme", mode);
  } catch {
    // ignore storage errors
  }
}

function initTheme() {
  const params = new URLSearchParams(window.location.search);
  const queryTheme = params.get("theme");
  if (queryTheme === "dark" || queryTheme === "light") {
    applyTheme(queryTheme);
    return;
  }
  try {
    const saved = localStorage.getItem("viz-v4-theme");
    if (saved === "dark" || saved === "light") {
      applyTheme(saved);
      return;
    }
  } catch {
    // ignore
  }
  applyTheme("auto");
}

function stageTabLabel(stage) {
  if (stage.id === "v1") return "V1 实机训练";
  return stage.title;
}

function formatProgressText(stage, progress) {
  const summary = progress?.stage_summary?.[stage?.id];
  if (!summary) return "";
  return `${stage.short_label} 已完成 ${summary.done} / ${summary.total}`;
}

function renderTopBar() {
  const { state } = store;
  const stage = store.getStage();
  const capsule = store.getCapsule();
  const frag = document.createDocumentFragment();

  const brand = document.createElement("span");
  brand.className = "brand";
  brand.textContent = "Muse Dash 教学台";
  frag.appendChild(brand);

  if (!capsule && state.course?.stages) {
    const seg = document.createElement("div");
    seg.className = "stage-seg";
    seg.setAttribute("role", "tablist");
    seg.setAttribute("aria-label", "学习阶段");
    for (const st of state.course.stages) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = st.id === state.stageId ? "stage-btn on" : "stage-btn";
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", st.id === state.stageId ? "true" : "false");
      btn.textContent = stageTabLabel(st);
      btn.addEventListener("click", () => actions.selectStage(st.id));
      seg.appendChild(btn);
    }
    frag.appendChild(seg);
  }

  const spacer = document.createElement("span");
  spacer.className = "top-spacer";
  frag.appendChild(spacer);

  if (capsule) {
    const capLbl = document.createElement("span");
    capLbl.className = "top-progress";
    capLbl.textContent = capsule.short_label;
    frag.appendChild(capLbl);
  } else {
    const progText = formatProgressText(stage, state.progress);
    if (progText) {
      const progSpan = document.createElement("span");
      progSpan.className = "top-progress";
      progSpan.textContent = progText;
      frag.appendChild(progSpan);
    }

    const nextTask = state.progress?.next_task;
    if (nextTask && nextTask.label) {
      const nextBtn = document.createElement("button");
      nextBtn.type = "button";
      nextBtn.className = "top-next";
      nextBtn.textContent = nextTask.label.replace(/\s*·\s*/, "：");
      nextBtn.addEventListener("click", () =>
        actions.jumpToStageStep(nextTask.stage, nextTask.step, nextTask.substep)
      );
      frag.appendChild(nextBtn);
    }
  }

  const themeBtn = document.createElement("button");
  themeBtn.type = "button";
  themeBtn.className = "theme-btn";
  const dark = isDarkEffective();
  themeBtn.textContent = dark ? "浅色" : "深色";
  themeBtn.setAttribute("aria-label", dark ? "切换到浅色主题" : "切换到深色主题");
  themeBtn.addEventListener("click", () => {
    applyTheme(isDarkEffective() ? "light" : "dark");
    renderAll();
  });
  frag.appendChild(themeBtn);

  topBarEl.replaceChildren(frag);
}

function renderStepBarOnly() {
  if (visualStepId && !store.state.capsuleId && visualStepId !== store.state.stepId) {
    const proxyStore = {
      ...store,
      state: { ...store.state, stepId: visualStepId },
    };
    renderStepBar(stepBarEl, proxyStore, actions);
    return;
  }
  renderStepBar(stepBarEl, store, actions);
}

const codePane = createCodePane(codePaneEl, store, actionsProxy());
const inspector = createInspector(inspectorEl, store, actionsProxy());

function actionsProxy() {
  return new Proxy(
    {},
    {
      get(_target, prop) {
        return (...args) => actions[prop](...args);
      },
    }
  );
}

function renderAll() {
  renderTopBar();
  renderStepBarOnly();
  codePane.render();
  inspector.render();
}

async function handleRevisionStale(err) {
  if (err instanceof ApiClientError && err.status === 409) {
    if (err.payload?.current_revision) {
      store.state.revision = err.payload.current_revision;
    }
    try {
      const prog = await fetchProgress();
      store.state.progress = prog;
      store.state.revision = prog.revision;
    } catch {
      // keep current_revision fallback
    }
    return true;
  }
  return false;
}

async function loadCode({
  stage,
  doc,
  mode = "reference",
  step = null,
  scrollAnchor = null,
  scrollLine = null,
  flash = false,
  smooth = false,
  retried = false,
} = {}) {
  const seq = ++codeSeq;
  store.state.codeLoading = true;
  store.state.codeError = null;
  codePane.render();

  try {
    const data = await fetchCode({
      stage,
      doc,
      mode,
      step,
      revision: store.state.revision,
    });
    if (seq !== codeSeq) return null;
    store.state.codeData = data;
    store.state.codeLoading = false;
    store.state.codeError = null;
    if (data.revision) store.state.revision = data.revision;

    // Resolve anchor to highlight
    const targetAnchor = scrollAnchor || store.state.activeAnchor || data.focus_anchor;
    if (!store.state.capsuleId && targetAnchor && data.anchors?.[targetAnchor]) {
      store.state.activeAnchor = targetAnchor;
    }

    codePane.render();
    inspector.render();

    const targetLine =
      scrollLine ||
      (targetAnchor && data.anchors?.[targetAnchor]?.line) ||
      (data.focus_anchor && data.anchors?.[data.focus_anchor]?.line) ||
      null;
    if (targetLine) {
      codePane.scrollToLine(targetLine, { flash, smooth });
    }
    return data;
  } catch (err) {
    if (err?.name === "AbortError" || seq !== codeSeq) return null;
    if (!retried && (await handleRevisionStale(err))) {
      return loadCode({
        stage,
        doc,
        mode,
        step,
        scrollAnchor,
        scrollLine,
        flash,
        smooth,
        retried: true,
      });
    }
    store.state.codeLoading = false;
    store.state.codeError = err?.message || "无法读取代码。";
    codePane.render();
    return null;
  }
}

async function loadTrace({ stage, pick, seed, retried = false } = {}) {
  const seq = ++traceSeq;
  store.state.traceLoading = true;
  store.state.traceError = null;
  inspector.render();

  try {
    const data = await fetchTrace({
      stage,
      pick,
      seed,
      revision: store.state.revision,
    });
    if (seq !== traceSeq) return null;
    store.state.traceData = data;
    store.state.traceLoading = false;
    store.state.traceError = null;
    if (data.revision) store.state.revision = data.revision;
    inspector.render();
    return data;
  } catch (err) {
    if (err?.name === "AbortError" || seq !== traceSeq) return null;
    if (!retried && (await handleRevisionStale(err))) {
      return loadTrace({ stage, pick, seed, retried: true });
    }
    store.state.traceLoading = false;
    store.state.traceError = err?.message || "无法计算当前批次数值。";
    inspector.render();
    return null;
  }
}

async function loadProbe({ probe_id, retried = false } = {}) {
  const seq = ++probeSeq;
  store.state.probeLoading = true;
  store.state.probeError = null;
  inspector.render();

  try {
    const data = await fetchProbe({
      probe_id,
      revision: store.state.revision,
    });
    if (seq !== probeSeq) return null;
    store.state.probeData = data;
    store.state.probeLoading = false;
    store.state.probeError = null;
    if (data.revision) store.state.revision = data.revision;
    inspector.render();
    return data;
  } catch (err) {
    if (err?.name === "AbortError" || seq !== probeSeq) return null;
    if (!retried && (await handleRevisionStale(err))) {
      return loadProbe({ probe_id, retried: true });
    }
    store.state.probeLoading = false;
    store.state.probeError = err?.message || "无法加载演示数据。";
    inspector.render();
    return null;
  }
}

function getCurrentLine() {
  const { state } = store;
  if (state.activeAnchor && state.codeData?.anchors?.[state.activeAnchor]) {
    return state.codeData.anchors[state.activeAnchor].line;
  }
  return 1;
}

function flattenStageSubsteps(stage) {
  const list = [];
  for (const step of stage?.steps || []) {
    for (const sub of step.substeps || []) {
      list.push({ stepId: step.id, substepId: sub.id });
    }
  }
  return list;
}

const actions = {
  async selectStage(stageId, targetStepId = null, targetSubstepId = null) {
    const stage = store.getStage(stageId);
    if (!stage) return;

    abortInFlightProbe();
    const step = store.getStep(stage, targetStepId || stage.steps[0]?.id);
    const substep = store.getSubstep(step, targetSubstepId || step?.default_substep);
    const pick = store.defaultPickForStage(stageId);
    const seed = stage.default_seed ?? 42;

    visualStepId = null;
    store.update({
      capsuleId: null,
      capsuleQuestionId: null,
      probeData: null,
      probeError: null,
      savedSnapshot: null,
      highlightLines: null,
      stageId: stage.id,
      stepId: step.id,
      substepId: substep.id,
      docId: substep.doc || stage.documents[0].id,
      selectedSymbol: null,
      activeAnchor: substep.anchor,
      jumpStack: [],
      showDiff: false,
      codeData: null,
      traceData: null,
      tracePick: pick,
      traceSeed: seed,
    });

    renderAll();

    await Promise.all([
      loadCode({
        stage: stage.id,
        doc: store.state.docId,
        mode: store.state.codeMode,
        step: store.state.codeMode === "learner" ? substep.id : null,
        scrollAnchor: substep.anchor,
        smooth: false,
      }),
      loadTrace({
        stage: stage.id,
        pick,
        seed,
      }),
    ]);
  },

  async jumpToStageStep(stageId, stepId, substepId) {
    if (stageId !== store.state.stageId || store.state.capsuleId) {
      await actions.selectStage(stageId, stepId, substepId);
      return;
    }
    await actions.jumpToStep(stepId, substepId);
  },

  async selectStep(stepId) {
    const stage = store.getStage();
    const step = store.getStep(stage, stepId);
    if (!step) return;
    const sub = store.getSubstep(step, step.default_substep);
    await actions.jumpToStep(step.id, sub.id);
  },

  async selectSubstep(substepId) {
    await actions.jumpToStep(store.state.stepId, substepId);
  },

  async jumpToStep(stepId, substepId) {
    const stage = store.getStage();
    const step = store.getStep(stage, stepId);
    const substep = store.getSubstep(step, substepId);
    if (!stage || !step || !substep) return;

    const targetDoc = substep.doc || store.state.docId;
    const docChanged = targetDoc !== store.state.docId;
    const needFetch = docChanged || store.state.codeMode === "learner" || !store.state.codeData;

    visualStepId = null;
    store.update({
      stepId: step.id,
      substepId: substep.id,
      docId: targetDoc,
      selectedSymbol: null,
      activeAnchor: substep.anchor,
      jumpStack: docChanged ? [] : store.state.jumpStack,
    });

    renderAll();

    if (needFetch) {
      await loadCode({
        stage: stage.id,
        doc: targetDoc,
        mode: store.state.codeMode,
        step: store.state.codeMode === "learner" ? substep.id : null,
        scrollAnchor: substep.anchor,
        smooth: !docChanged,
      });
    } else if (substep.anchor && store.state.codeData?.anchors?.[substep.anchor]) {
      codePane.scrollToLine(store.state.codeData.anchors[substep.anchor].line, {
        smooth: true,
      });
    }
  },

  onScrollSection(sectionId) {
    if (store.state.capsuleId || store.state.selectedSymbol) return;
    visualStepId = sectionId;
    renderStepBarOnly();
  },

  async selectDoc(docId) {
    const stage = store.getStage();
    if (!stage || docId === store.state.docId) return;
    store.update({
      docId,
      selectedSymbol: null,
      jumpStack: [],
    });
    renderAll();
    await loadCode({
      stage: stage.id,
      doc: docId,
      mode: store.state.codeMode,
      step: store.state.codeMode === "learner" ? store.state.substepId : null,
      smooth: false,
    });
  },

  async selectSymbol(symbolId, clickedLine) {
    const stage = store.getStage();
    const card = stage?.symbols?.[symbolId];
    if (!card) return;

    const targetDoc = card.doc || store.state.docId;
    if (targetDoc !== store.state.docId) {
      store.state.jumpStack.push({
        docId: store.state.docId,
        line: clickedLine || getCurrentLine(),
        symbol: store.state.selectedSymbol,
      });
      store.update({
        docId: targetDoc,
        selectedSymbol: symbolId,
        activeAnchor: card.defined_anchor || store.state.activeAnchor,
      });
      renderAll();
      await loadCode({
        stage: stage.id,
        doc: targetDoc,
        mode: store.state.codeMode,
        step: store.state.codeMode === "learner" ? store.state.substepId : null,
        scrollAnchor: card.defined_anchor,
        flash: true,
        smooth: false,
      });
      return;
    }

    store.update({ selectedSymbol: symbolId });
    codePane.render();
    inspector.render();
    inspectorEl.scrollTop = 0;

    // If selected from inspector ("本步用到" / call_args), scroll to definition line
    if (clickedLine == null && card.defined_anchor && store.state.codeData?.anchors?.[card.defined_anchor]) {
      codePane.scrollToLine(store.state.codeData.anchors[card.defined_anchor].line, {
        flash: true,
        smooth: true,
      });
    }
  },

  clearSymbol() {
    if (!store.state.selectedSymbol) return;
    store.update({ selectedSymbol: null });
    codePane.render();
    inspector.render();
  },

  async jumpToLink({ docId, anchor, symbol }) {
    const stage = store.getStage();
    if (!stage) return;

    if (docId && docId !== store.state.docId) {
      store.state.jumpStack.push({
        docId: store.state.docId,
        line: getCurrentLine(),
        symbol: store.state.selectedSymbol,
      });
      store.update({
        docId,
        activeAnchor: anchor || store.state.activeAnchor,
      });
      renderAll();
      await loadCode({
        stage: stage.id,
        doc: docId,
        mode: store.state.codeMode,
        step: store.state.codeMode === "learner" ? store.state.substepId : null,
        scrollAnchor: anchor,
        flash: true,
        smooth: false,
      });
      return;
    }

    const a = anchor && store.state.codeData?.anchors?.[anchor];
    if (a) {
      codePane.scrollToLine(a.line, { flash: true, smooth: true });
    } else if (symbol && stage.symbols?.[symbol]) {
      await actions.selectSymbol(symbol, null);
    }
  },

  async followCrossLink(cl, fromLine) {
    const stage = store.getStage();
    if (!stage || !cl?.target_doc) return;
    store.state.jumpStack.push({
      docId: store.state.docId,
      line: fromLine || getCurrentLine(),
      symbol: store.state.selectedSymbol,
    });
    store.update({
      docId: cl.target_doc,
      selectedSymbol: null,
      activeAnchor: cl.target_anchor || null,
    });
    renderAll();
    await loadCode({
      stage: stage.id,
      doc: cl.target_doc,
      mode: store.state.codeMode,
      step: store.state.codeMode === "learner" ? store.state.substepId : null,
      scrollAnchor: cl.target_anchor,
      flash: true,
      smooth: false,
    });
  },

  async popJumpStack() {
    if (store.state.jumpStack.length === 0) return;
    const prev = store.state.jumpStack.pop();
    const stage = store.getStage();
    store.update({
      docId: prev.docId,
      selectedSymbol: prev.symbol || null,
    });
    renderAll();
    await loadCode({
      stage: stage.id,
      doc: prev.docId,
      mode: store.state.codeMode,
      step: store.state.codeMode === "learner" ? store.state.substepId : null,
      scrollLine: prev.line,
      flash: true,
      smooth: false,
    });
  },

  async setCodeMode(mode) {
    if (mode === store.state.codeMode) return;
    store.update({
      codeMode: mode,
      showDiff: mode === "reference" ? store.state.showDiff : false,
    });
    renderAll();
    await loadCode({
      stage: store.state.stageId,
      doc: store.state.docId,
      mode,
      step: mode === "learner" ? store.state.substepId : null,
      scrollAnchor: store.state.activeAnchor,
      smooth: false,
    });
  },

  setReadMode(mode) {
    if (mode === store.state.readMode) return;
    store.update({
      readMode: mode,
      selectedSymbol: mode === "recite" ? null : store.state.selectedSymbol,
    });
    codePane.render();
    inspector.render();
  },

  setReciteLevel(level) {
    if (level === store.state.reciteLevel) return;
    store.state.revealedMasks.clear();
    store.update({ reciteLevel: level });
    codePane.render();
  },

  revealMask(key) {
    store.state.revealedMasks.add(key);
    codePane.render();
  },

  resetMasks() {
    store.state.revealedMasks.clear();
    codePane.render();
  },

  toggleCheck(key) {
    if (store.state.checkedItems.has(key)) {
      store.state.checkedItems.delete(key);
    } else {
      store.state.checkedItems.add(key);
    }
    inspector.render();
  },

  toggleShowDiff() {
    store.update({ showDiff: !store.state.showDiff });
    codePane.render();
  },

  async pickSampleByClass(classIdx) {
    const pick = { by: "class", value: classIdx };
    const nextSeed = store.state.traceSeed;
    store.update({ tracePick: pick });
    await loadTrace({ stage: store.state.stageId, pick, seed: nextSeed });
  },

  async pickRandomSample() {
    const nextSeed = (store.state.traceSeed + 1) % 100000;
    const pick = { by: "random", value: null };
    store.update({ tracePick: pick, traceSeed: nextSeed });
    await loadTrace({ stage: store.state.stageId, pick, seed: nextSeed });
  },

  async reloadCode() {
    const cap = store.getCapsule();
    if (cap) {
      const q = store.getCapsuleQuestion(cap);
      await loadCode({ stage: cap.id, doc: q.doc, smooth: false });
    } else {
      await loadCode({
        stage: store.state.stageId,
        doc: store.state.docId,
        mode: store.state.codeMode,
        step: store.state.codeMode === "learner" ? store.state.substepId : null,
        scrollAnchor: store.state.activeAnchor,
      });
    }
  },

  async reloadTrace() {
    await loadTrace({
      stage: store.state.stageId,
      pick: store.state.tracePick,
      seed: store.state.traceSeed,
    });
  },

  async reloadProbe() {
    const q = store.getCapsuleQuestion();
    if (q) await loadProbe({ probe_id: q.probe_id });
  },

  async openCapsule(capsuleId, questionId = null) {
    const capsule = store.getCapsule(capsuleId);
    if (!capsule) return;

    if (!store.state.capsuleId) {
      store.state.savedSnapshot = {
        stageId: store.state.stageId,
        stepId: store.state.stepId,
        substepId: store.state.substepId,
        docId: store.state.docId,
        codeMode: store.state.codeMode,
        readMode: store.state.readMode,
        selectedSymbol: store.state.selectedSymbol,
        activeAnchor: store.state.activeAnchor,
        jumpStack: [...store.state.jumpStack],
        tracePick: { ...store.state.tracePick },
        traceSeed: store.state.traceSeed,
        showDiff: store.state.showDiff,
      };
    }

    const q = store.getCapsuleQuestion(capsule, questionId || capsule.questions[0]?.id);
    abortInFlightTrace();
    store.update({
      capsuleId: capsule.id,
      capsuleQuestionId: q.id,
      codeData: null,
      probeData: null,
      probeError: null,
      highlightLines: null,
    });
    renderAll();

    await Promise.all([
      loadCode({ stage: capsule.id, doc: q.doc, smooth: false }),
      loadProbe({ probe_id: q.probe_id }),
    ]);
  },

  async selectCapsuleQuestion(questionId) {
    const capsule = store.getCapsule();
    if (!capsule || questionId === store.state.capsuleQuestionId) return;
    const prevQ = store.getCapsuleQuestion(capsule);
    const nextQ = store.getCapsuleQuestion(capsule, questionId);
    if (!nextQ) return;

    const sameProbe = prevQ?.probe_id === nextQ.probe_id && Boolean(store.state.probeData);
    store.update({
      capsuleQuestionId: nextQ.id,
      codeData: null,
      highlightLines: null,
      probeData: sameProbe ? store.state.probeData : null,
      probeError: null,
    });
    renderAll();

    const tasks = [loadCode({ stage: capsule.id, doc: nextQ.doc, smooth: false })];
    if (!sameProbe) {
      tasks.push(loadProbe({ probe_id: nextQ.probe_id }));
    }
    await Promise.all(tasks);
  },

  setHighlightLines(lines) {
    store.state.highlightLines = Array.isArray(lines) ? lines : null;
    codePane.render();
  },

  async closeCapsule() {
    if (!store.state.capsuleId) return;
    abortInFlightProbe();
    abortInFlightCode();
    const snap = store.state.savedSnapshot;
    store.update({
      capsuleId: null,
      capsuleQuestionId: null,
      probeData: null,
      probeError: null,
      highlightLines: null,
      savedSnapshot: null,
      ...(snap || {}),
      codeData: null,
    });
    renderAll();

    await loadCode({
      stage: store.state.stageId,
      doc: store.state.docId,
      mode: store.state.codeMode,
      step: store.state.codeMode === "learner" ? store.state.substepId : null,
      scrollAnchor: store.state.activeAnchor,
      smooth: false,
    });
    if (!store.state.traceData) {
      await loadTrace({
        stage: store.state.stageId,
        pick: store.state.tracePick,
        seed: store.state.traceSeed,
      });
    }
  },

  async jumpToZeroGrad() {
    await actions.closeCapsule();
    const stage = store.getStage();
    const zeroSym =
      Object.keys(stage?.symbols || {}).find((k) => k.endsWith(".zero_grad")) || null;
    const trainStep = store.getStep(stage, "train");
    const fwdSub = trainStep?.substeps?.[0];
    if (fwdSub) {
      await actions.jumpToStep("train", fwdSub.id);
    }
    if (zeroSym) {
      await actions.selectSymbol(zeroSym, null);
    }
  },

  async syncProgress({ forceReload = false } = {}) {
    try {
      const prevRev = store.state.revision;
      const prog = await fetchProgress();
      store.state.progress = prog;
      store.state.revision = prog.revision;
      renderTopBar();
      renderStepBarOnly();
      if (forceReload || (prevRev && prog.revision !== prevRev)) {
        if (store.state.capsuleId) {
          await Promise.all([actions.reloadCode(), actions.reloadProbe()]);
        } else {
          await Promise.all([actions.reloadCode(), actions.reloadTrace()]);
        }
      }
    } catch {
      // silent background refresh failure
    }
  },
};

function setupKeyboard() {
  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

    if (e.key === "Escape") {
      if (store.state.capsuleId) {
        e.preventDefault();
        actions.closeCapsule();
      } else if (store.state.selectedSymbol) {
        e.preventDefault();
        actions.clearSymbol();
      } else if (store.state.jumpStack.length > 0) {
        e.preventDefault();
        actions.popJumpStack();
      }
      return;
    }

    if ((e.key === "r" || e.key === "R") && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      actions.syncProgress({ forceReload: true });
      return;
    }

    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      const delta = e.key === "ArrowRight" ? 1 : -1;
      const cap = store.getCapsule();
      if (cap) {
        const qs = cap.questions || [];
        const idx = qs.findIndex((q) => q.id === store.state.capsuleQuestionId);
        const next = qs[idx + delta];
        if (next) {
          e.preventDefault();
          actions.selectCapsuleQuestion(next.id);
        }
        return;
      }

      const stage = store.getStage();
      const flat = flattenStageSubsteps(stage);
      const curIdx = flat.findIndex(
        (x) => x.stepId === store.state.stepId && x.substepId === store.state.substepId
      );
      const target = flat[curIdx + delta];
      if (target) {
        e.preventDefault();
        actions.jumpToStep(target.stepId, target.substepId);
      }
    }
  });
}

async function bootstrap() {
  initTheme();
  setupKeyboard();
  window.addEventListener("focus", () => actions.syncProgress({ forceReload: false }));

  try {
    const [course, progress] = await Promise.all([fetchCourse(), fetchProgress()]);
    store.state.course = course;
    store.state.progress = progress;
    store.state.revision = progress.revision;

    const params = new URLSearchParams(window.location.search);
    const focus = progress.focus || { stage: "lab02", step: "prep", substep: "raw" };
    const initStage = params.get("stage") || focus.stage || "lab02";
    const initStep = params.get("step") || focus.step || "prep";
    const initSub = params.get("substep") || focus.substep || null;
    const initCapsule = params.get("capsule");
    const initQ = params.get("q");
    const initSym = params.get("sym");

    await actions.selectStage(initStage, initStep, initSub);

    if (initCapsule) {
      await actions.openCapsule(initCapsule, initQ);
    } else if (initSym) {
      await actions.selectSymbol(initSym, null);
    }
  } catch (err) {
    inspectorEl.replaceChildren();
    const box = document.createElement("div");
    box.className = "state-box";
    box.textContent = err?.message || "初始化失败，请确认本地教学服务正在运行。";
    inspectorEl.appendChild(box);
  }
}

bootstrap();
