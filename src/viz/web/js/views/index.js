/**
 * Registry mapping all 10 trace visualization kinds + 3 capsule renderers.
 */

import { mountImageRaw } from "./image_raw.js";
import { mountTransformCompare } from "./transform_compare.js";
import { mountBatchStack } from "./batch_stack.js";
import { mountFlattenMlp } from "./flatten_mlp.js";
import { mountFmapStrip } from "./fmap_strip.js";
import { mountLogitsBars } from "./logits_bars.js";
import { mountLossScalar } from "./loss_scalar.js";
import { mountGradPanel } from "./grad_panel.js";
import { mountParamDelta } from "./param_delta.js";
import { mountEvalBranch } from "./eval_branch.js";
import { mountCapsuleLayout } from "./capsule_layout.js";
import { mountCapsuleAutograd } from "./capsule_autograd.js";
import { mountCapsuleLive } from "./capsule_live.js";

export const VIEW_REGISTRY = {
  image_raw: mountImageRaw,
  dataset_sample: mountImageRaw,
  transform_compare: mountTransformCompare,
  batch_stack: mountBatchStack,
  flatten_mlp: mountFlattenMlp,
  fmap_strip: mountFmapStrip,
  logits_bars: mountLogitsBars,
  loss_scalar: mountLossScalar,
  grad_panel: mountGradPanel,
  param_delta: mountParamDelta,
  eval_branch: mountEvalBranch,
  capsule_layout: mountCapsuleLayout,
  capsule_autograd: mountCapsuleAutograd,
  capsule_live: mountCapsuleLive,
};

export function mountView(kind, host, context) {
  const mounter = VIEW_REGISTRY[kind];
  if (typeof mounter !== "function") {
    const box = document.createElement("div");
    box.className = "state-box";
    box.textContent = `未找到对应的可视化视图：${String(kind || "unknown")}`;
    host.replaceChildren(box);
    return () => {};
  }
  return mounter(host, context) || (() => {});
}
