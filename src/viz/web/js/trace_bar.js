/**
 * Sample trace controls in the detail header (class picker, reroll, prev/next step).
 */

export function renderTraceBar(state, actions) {
  const wrap = document.createElement("div");
  wrap.className = "trace";
  wrap.setAttribute("aria-label", state.activeCapsule ? "子轴导航" : "追踪一个样本");

  if (!state.activeCapsule) {
    const stageObj = state.course?.stages?.find((s) => s.id === state.activeStage);
    const classes = stageObj?.classes || [];

    const select = document.createElement("select");
    select.setAttribute("aria-label", "选样本类别");
    classes.forEach((clsName, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = clsName;
      select.appendChild(opt);
    });
    const randOpt = document.createElement("option");
    randOpt.value = "random";
    randOpt.textContent = "随机类别";
    select.appendChild(randOpt);

    if (state.pick.by === "class" && state.pick.value !== null) {
      select.value = String(state.pick.value);
    } else if (state.pick.by === "random") {
      select.value = "random";
    } else if (state.trace?.sample?.label != null) {
      select.value = String(state.trace.sample.label);
    }

    select.addEventListener("change", () => {
      if (select.value === "random") {
        actions.changePick({ by: "random", value: null });
      } else {
        actions.changePick({ by: "class", value: Number(select.value) });
      }
    });
    wrap.appendChild(select);

    const rerollBtn = document.createElement("button");
    rerollBtn.type = "button";
    rerollBtn.textContent = "换一张";
    rerollBtn.disabled = state.traceStatus === "loading";
    rerollBtn.addEventListener("click", () => actions.rerollSample());
    wrap.appendChild(rerollBtn);

    const slots = state.course?.slots || [];
    const idx = slots.findIndex((s) => s.id === state.activeSlot);

    const prevBtn = document.createElement("button");
    prevBtn.className = "step-btn";
    prevBtn.type = "button";
    prevBtn.setAttribute("aria-label", "上一站");
    prevBtn.textContent = "‹";
    prevBtn.disabled = idx <= 0;
    prevBtn.addEventListener("click", () => actions.stepStation(-1));
    wrap.appendChild(prevBtn);

    const nextBtn = document.createElement("button");
    nextBtn.className = "step-btn";
    nextBtn.type = "button";
    nextBtn.setAttribute("aria-label", "下一站");
    nextBtn.textContent = "›";
    nextBtn.disabled = idx < 0 || idx >= slots.length - 1;
    nextBtn.addEventListener("click", () => actions.stepStation(1));
    wrap.appendChild(nextBtn);
  } else {
    const cap = state.course?.capsules?.find((c) => c.id === state.activeCapsule);
    const nodes = cap ? cap.tracks.flatMap((t) => t.nodes) : [];
    const idx = nodes.findIndex((n) => n.node_id === state.activeCapsuleNode);

    const prevBtn = document.createElement("button");
    prevBtn.className = "step-btn";
    prevBtn.type = "button";
    prevBtn.setAttribute("aria-label", "上一节点");
    prevBtn.textContent = "‹";
    prevBtn.disabled = idx <= 0;
    prevBtn.addEventListener("click", () => actions.stepStation(-1));
    wrap.appendChild(prevBtn);

    const nextBtn = document.createElement("button");
    nextBtn.className = "step-btn";
    nextBtn.type = "button";
    nextBtn.setAttribute("aria-label", "下一节点");
    nextBtn.textContent = "›";
    nextBtn.disabled = idx < 0 || idx >= nodes.length - 1;
    nextBtn.addEventListener("click", () => actions.stepStation(1));
    wrap.appendChild(nextBtn);
  }

  return wrap;
}
