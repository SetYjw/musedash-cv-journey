/**
 * V4 reactive state store.
 */

export function createStore() {
  const state = {
    course: null,
    progress: null,
    revision: null,

    stageId: "lab02",
    stepId: "prep",
    substepId: "raw",
    docId: "main",

    codeMode: "reference", // "reference" | "learner"
    readMode: "read", // "read" | "recite"
    reciteLevel: "key", // "key" | "outline"
    revealedMasks: new Set(),
    checkedItems: new Set(),
    showDiff: false,

    selectedSymbol: null,
    activeAnchor: null,
    highlightLines: null, // number[] (1-based relative to codeData.text) for capsule step sync
    jumpStack: [], // { docId, line, symbol }

    codeData: null,
    codeLoading: false,
    codeError: null,

    traceData: null,
    traceLoading: false,
    traceError: null,
    tracePick: { by: "class", value: 9 },
    traceSeed: 42,

    capsuleId: null, // null | "lab01" | "live"
    capsuleQuestionId: null,
    probeData: null,
    probeLoading: false,
    probeError: null,
    savedSnapshot: null,

    theme: "auto", // "auto" | "light" | "dark"
  };

  const listeners = new Set();

  function getStage(id = state.stageId) {
    return state.course?.stages?.find((s) => s.id === id) || null;
  }

  function getStep(stage = getStage(), id = state.stepId) {
    return stage?.steps?.find((s) => s.id === id) || stage?.steps?.[0] || null;
  }

  function getSubstep(step = getStep(), id = state.substepId) {
    return (
      step?.substeps?.find((s) => s.id === id) ||
      step?.substeps?.find((s) => s.id === step?.default_substep) ||
      step?.substeps?.[0] ||
      null
    );
  }

  function getCapsule(id = state.capsuleId) {
    if (!id) return null;
    return state.course?.capsules?.find((c) => c.id === id) || null;
  }

  function getCapsuleQuestion(capsule = getCapsule(), id = state.capsuleQuestionId) {
    if (!capsule) return null;
    return capsule.questions?.find((q) => q.id === id) || capsule.questions?.[0] || null;
  }

  function defaultPickForStage(stageId) {
    if (stageId === "lab02") return { by: "class", value: 9 };
    return { by: "index", value: 0 };
  }

  function notify(reason = "update") {
    for (const fn of listeners) {
      fn(state, reason);
    }
  }

  function update(patch, reason = "update") {
    Object.assign(state, patch);
    notify(reason);
  }

  function subscribe(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  return {
    state,
    getStage,
    getStep,
    getSubstep,
    getCapsule,
    getCapsuleQuestion,
    defaultPickForStage,
    update,
    notify,
    subscribe,
  };
}
