/**
 * Single frontend state store with partitioned subscriptions.
 */

const DEFAULT_LAYERS = () => ({
  L1: true,
  L2: true,
  L3: true,
  L4: false,
  L5: false,
  L6: false,
});

export function defaultPickForStage(stageId) {
  return { by: "class", value: stageId === "lab02" ? 9 : 0 };
}

export const state = {
  course: null,
  progress: null,
  revision: null,

  activeStage: "lab02",
  activeSlot: "raw",
  activeCapsule: null,
  activeCapsuleNode: null,

  pick: defaultPickForStage("lab02"),
  seed: 42,
  stagePicks: {
    lab02: { pick: defaultPickForStage("lab02"), seed: 42 },
    lab03: { pick: defaultPickForStage("lab03"), seed: 42 },
    v1: { pick: defaultPickForStage("v1"), seed: 42 },
  },

  traceStatus: "idle",
  trace: null,
  traceError: null,
  traceSeq: 0,

  openLayers: DEFAULT_LAYERS(),
  codeShowSolution: false,

  snippets: Object.create(null),
  probes: Object.create(null),
  syncing: false,
};

const listeners = new Map();

export function subscribe(channel, fn) {
  if (!listeners.has(channel)) listeners.set(channel, new Set());
  listeners.get(channel).add(fn);
  return () => listeners.get(channel)?.delete(fn);
}

export function notify(...channels) {
  const seen = new Set();
  for (const ch of channels) {
    const set = listeners.get(ch);
    if (!set) continue;
    for (const fn of set) {
      if (!seen.has(fn)) {
        seen.add(fn);
        fn(state);
      }
    }
  }
}

export function resetFolds() {
  state.openLayers = DEFAULT_LAYERS();
  state.codeShowSolution = false;
}

export function clearRevisionCaches() {
  state.snippets = Object.create(null);
  state.probes = Object.create(null);
}

export function getActiveStageObj() {
  return state.course?.stages?.find((s) => s.id === state.activeStage) ?? null;
}

export function getActiveBinding() {
  const stage = getActiveStageObj();
  return stage?.bindings?.[state.activeSlot] ?? null;
}

export function getActiveCapsuleObj() {
  if (!state.activeCapsule) return null;
  return state.course?.capsules?.find((c) => c.id === state.activeCapsule) ?? null;
}

export function getOrderedCapsuleNodes(capsuleId = state.activeCapsule) {
  const cap = state.course?.capsules?.find((c) => c.id === capsuleId);
  if (!cap) return [];
  return cap.tracks.flatMap((t) => t.nodes);
}

export function getActiveCapsuleNodeObj() {
  if (!state.activeCapsule) return null;
  const nodes = getOrderedCapsuleNodes(state.activeCapsule);
  return nodes.find((n) => n.node_id === state.activeCapsuleNode) ?? nodes[0] ?? null;
}

export function getActiveNode() {
  return state.activeCapsule ? getActiveCapsuleNodeObj() : getActiveBinding();
}

export function getNodeStatus(node) {
  if (!state.progress || !node) return "ready";
  if (state.activeCapsule) {
    return state.progress.capsule_status?.[state.activeCapsule]?.nodes?.[node.node_id] ?? "ready";
  }
  return state.progress.slot_status?.[state.activeStage]?.[state.activeSlot] ?? "ready";
}

export function getNodeResidualPlaceholders(node) {
  const list = state.progress?.residual_placeholders;
  if (!Array.isArray(list) || !list.length || !node) return [];
  // 只按任务匹配：没有学习任务的节点（如原图）即使指向同一个 notebook，也不该继承别处的残留行。
  const taskSet = new Set(node.progress_ids || []);
  return list.filter((item) => item.task_id && taskSet.has(item.task_id));
}
