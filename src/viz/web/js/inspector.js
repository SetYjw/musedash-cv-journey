/**
 * Right inspector: Step View + Symbol Card + Recitation Checklist + Capsule Host.
 * Sits directly on --page (no cards or shadows, per visual-spec.md §1 & §4).
 */

import { elText, renderColoredText, roleClass } from "./shape.js";
import { mountView } from "./views/index.js";

const KIND_LABELS = {
  value: "张量或数值",
  function: "函数",
  module: "模块",
  class: "类",
  param: "参数",
};

function renderDimsCode(dims, dimRoles) {
  const code = document.createElement("code");
  code.className = "sym-shape-code";
  if (!Array.isArray(dims)) return code;
  if (dims.length === 0) {
    code.textContent = "()";
    return code;
  }
  code.appendChild(document.createTextNode("("));
  dims.forEach(([size, role], idx) => {
    if (idx > 0) code.appendChild(document.createTextNode(", "));
    const span = document.createElement("span");
    span.className = roleClass(role, dimRoles);
    span.textContent = String(size);
    code.appendChild(span);
  });
  if (dims.length === 1) {
    code.appendChild(document.createTextNode(","));
  }
  code.appendChild(document.createTextNode(")"));
  return code;
}

function buildMeasuredNode(sv) {
  if (!sv) return null;
  const span = document.createElement("span");
  span.className = "sym-measured";
  if (typeof sv.value === "number") {
    span.appendChild(document.createTextNode("这一批实测 "));
    span.appendChild(elText("b", sv.value.toFixed(2)));
    return span;
  }
  if (typeof sv.min === "number" && typeof sv.max === "number") {
    span.appendChild(document.createTextNode("这一批实测 "));
    span.appendChild(elText("b", `${sv.min.toFixed(2)}..${sv.max.toFixed(2)}`));
    return span;
  }
  if (Array.isArray(sv.shape)) {
    span.appendChild(document.createTextNode("实测形状 "));
    span.appendChild(elText("b", sv.shape.length ? `(${sv.shape.join(", ")})` : "()"));
    return span;
  }
  return null;
}

function resolveAnchorSnippet(codeData, anchorKey, fallbackLabel) {
  const anchor = codeData?.anchors?.[anchorKey];
  if (!anchor) return { line: null, displayLine: null, code: fallbackLabel || anchorKey };
  const startLine = codeData.start_line || 1;
  const lines = (codeData.text || "").split(/\r?\n/);
  const raw = (lines[anchor.line - 1] || "").trim();
  return {
    line: anchor.line,
    displayLine: startLine + anchor.line - 1,
    code: raw || fallbackLabel || anchorKey,
  };
}

function createCollapsibleRow(titleNodes, hintText, buildBody) {
  const box = document.createElement("div");
  box.className = "fold-box";

  let open = false;
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "fold-trigger";
  btn.setAttribute("aria-expanded", "false");

  const left = document.createElement("span");
  for (const n of titleNodes) left.appendChild(n);
  const right = document.createElement("span");
  right.className = "fold-hint";
  right.textContent = hintText;

  btn.appendChild(left);
  btn.appendChild(right);
  box.appendChild(btn);

  const body = document.createElement("div");
  body.className = "fold-body";
  body.hidden = true;
  buildBody(body);
  box.appendChild(body);

  btn.addEventListener("click", () => {
    open = !open;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    body.hidden = !open;
    right.textContent = open ? "收起" : hintText;
  });

  return box;
}

function renderKeyNamesRow(keySymbols, stage, actions) {
  if (!Array.isArray(keySymbols) || keySymbols.length === 0) return null;
  const row = document.createElement("div");
  row.className = "insp-names";
  row.appendChild(document.createTextNode("本步用到"));

  for (const symId of keySymbols) {
    const card = stage?.symbols?.[symId];
    if (!card) continue;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "name-link";
    btn.textContent = card.name;
    btn.addEventListener("click", () => actions.selectSymbol(symId, null));
    row.appendChild(btn);
  }
  return row;
}

function renderSubstepTabs(step, activeSubstep, actions) {
  if (!step || !step.substeps || step.substeps.length <= 1) return null;
  const tabs = document.createElement("div");
  tabs.className = "sub-tabs";
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", `${step.short}子步骤`);

  for (const sub of step.substeps) {
    const isOn = sub.id === activeSubstep?.id;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = isOn ? "sub-tab on" : "sub-tab";
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", isOn ? "true" : "false");
    btn.textContent = sub.short;
    btn.addEventListener("click", () => actions.selectSubstep(sub.id));
    tabs.appendChild(btn);
  }
  return tabs;
}

function renderSampleControls(stage, state, actions) {
  if (!stage || !Array.isArray(stage.classes) || stage.classes.length === 0) return null;

  const row = document.createElement("div");
  row.className = "sample-row";

  const lbl = document.createElement("label");
  lbl.textContent = "样本类别";
  lbl.htmlFor = "sample-class-select";
  row.appendChild(lbl);

  const select = document.createElement("select");
  select.id = "sample-class-select";
  select.className = "sample-select";

  const curLabel =
    state.tracePick?.by === "class"
      ? state.tracePick.value
      : state.traceData?.sample?.label ?? 0;

  stage.classes.forEach((clsName, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${idx} ${clsName}`;
    if (idx === curLabel) opt.selected = true;
    select.appendChild(opt);
  });

  select.addEventListener("change", () => {
    actions.pickSampleByClass(Number(select.value));
  });
  row.appendChild(select);

  const nextBtn = document.createElement("button");
  nextBtn.type = "button";
  nextBtn.className = "text-btn";
  nextBtn.textContent = "换一张";
  nextBtn.addEventListener("click", () => actions.pickRandomSample());
  row.appendChild(nextBtn);

  if (state.traceData?.data_mode === "synthetic") {
    const note = document.createElement("span");
    note.textContent = "用模拟图片看形状";
    row.appendChild(note);
  }

  return row;
}

function renderRecordSummary(stage, state) {
  const ds = state.progress?.data_status?.[stage.id];
  const grid = document.createElement("div");
  grid.className = "eq-grid";

  const rows = [
    ["总训练轮数", `${stage.epochs} 轮`],
    ["每批图片数", `${stage.batch_size} 张`],
  ];
  const batches = ds?.batches ?? stage.expected_batches;
  if (batches) {
    const tail = ds?.last_batch_size ?? stage.last_batch_size;
    rows.push(["每轮批次数", tail && tail !== stage.batch_size ? `${batches} 批（末批 ${tail} 张）` : `${batches} 批`]);
  }
  if (stage.id === "lab02") {
    rows.push(["记录指标", "tr_loss, val_loss, val_acc"]);
  } else if (stage.id === "lab03") {
    rows.push(["记录指标", "tr_loss, tr_acc, val_acc"]);
  } else {
    rows.push(["保存策略", "按验证指标保留最佳与最近断点"]);
  }

  for (const [k, v] of rows) {
    grid.appendChild(elText("span", k, "k"));
    grid.appendChild(elText("span", v, "m"));
  }
  return grid;
}

export function createInspector(host, store, actions) {
  let cleanupView = () => {};

  function unmountCurrentView() {
    try {
      cleanupView();
    } catch {
      // ignore cleanup errors
    }
    cleanupView = () => {};
  }

  function renderSymbolCard(stage, substep, card) {
    const { state } = store;
    const dimRoles = state.course?.dim_roles;
    const frag = document.createDocumentFragment();

    // Back button
    const back = document.createElement("button");
    back.type = "button";
    back.className = "sym-back";
    back.textContent = substep ? `回到「${substep.short}」` : "回到步骤视图";
    back.addEventListener("click", () => actions.clearSymbol());
    frag.appendChild(back);

    // Symbol name (24px mono) + kind/scope
    const head = document.createElement("div");
    head.className = "sym-head";
    head.appendChild(elText("code", card.name));
    const typeText = card.type_label || KIND_LABELS[card.kind] || card.kind;
    const metaText = card.scope ? `${typeText}，属于 ${card.scope}` : typeText;
    head.appendChild(elText("span", metaText, "sym-meta"));
    frag.appendChild(head);

    // What it is
    const whatP = document.createElement("p");
    whatP.className = "insp-p";
    whatP.appendChild(renderColoredText(card.what, dimRoles));
    frag.appendChild(whatP);

    // Shape + dtype + live measured summary
    const sv = state.codeMode === "reference" ? state.traceData?.symbol_values?.[card.id] : null;
    if (Array.isArray(card.dims) || card.dtype || sv) {
      const shapeRow = document.createElement("div");
      shapeRow.className = "sym-shape-row";
      if (Array.isArray(card.dims)) {
        shapeRow.appendChild(renderDimsCode(card.dims, dimRoles));
      }
      if (card.dtype) {
        const dtLabel =
          Array.isArray(card.dims) && card.dims.length === 0
            ? `${card.dtype} 标量`
            : card.dtype;
        shapeRow.appendChild(elText("span", dtLabel));
      }
      const measured = buildMeasuredNode(sv);
      if (measured) shapeRow.appendChild(measured);
      frag.appendChild(shapeRow);
    }

    if (sv?.summary && state.codeMode === "reference") {
      frag.appendChild(elText("p", sv.summary, "sym-constraint"));
    } else if (card.constraint) {
      frag.appendChild(elText("p", card.constraint, "sym-constraint"));
    }

    // From / To flow rows (solid dot = from/def, hollow dot = to/use)
    const fromLinks = card.from_links || [];
    const toLinks = card.to_links || [];
    if (fromLinks.length > 0 || toLinks.length > 0) {
      const flow = document.createElement("div");
      flow.className = "sym-flow";

      if (fromLinks.length > 0) {
        flow.appendChild(elText("h4", "从哪来"));
        for (const link of fromLinks) {
          flow.appendChild(buildFlowRow(link, true, stage, state, actions));
        }
      }
      if (toLinks.length > 0) {
        flow.appendChild(elText("h4", "到哪去"));
        for (const link of toLinks) {
          flow.appendChild(buildFlowRow(link, false, stage, state, actions));
        }
      }
      frag.appendChild(flow);
    }

    // Side effects (for functions like optimizer.step())
    if (Array.isArray(card.effects) && card.effects.length > 0) {
      const ul = document.createElement("ul");
      ul.className = "sym-effects";
      for (const eff of card.effects) {
        ul.appendChild(elText("li", eff));
      }
      frag.appendChild(ul);
    }

    // Bottom collapsible rows (collapsed by default)
    const folds = document.createElement("div");
    folds.className = "sym-folds";

    const apiEntry = card.api_ref ? state.course?.apis?.[card.api_ref] : null;
    const callArgs = card.call_args || [];
    if (apiEntry || callArgs.length > 0) {
      const targetName = apiEntry
        ? card.api_ref.split(".").pop()
        : card.name;
      folds.appendChild(
        createCollapsibleRow(
          [document.createTextNode("怎么调用 "), elText("code", targetName)],
          "展开",
          (body) => {
            if (apiEntry?.sig) {
              body.appendChild(elText("div", apiEntry.sig, "api-sig"));
            }
            if (callArgs.length > 0) {
              const list = document.createElement("div");
              list.className = "param-list";
              for (const arg of callArgs) {
                const item = document.createElement("div");
                item.className = "param-item";
                item.appendChild(elText("code", arg.param));
                item.appendChild(document.createTextNode(" = "));
                if (arg.symbol && stage.symbols?.[arg.symbol]) {
                  const linkBtn = document.createElement("button");
                  linkBtn.type = "button";
                  linkBtn.className = "name-link";
                  linkBtn.textContent = arg.value_expr;
                  linkBtn.addEventListener("click", () => actions.selectSymbol(arg.symbol, null));
                  item.appendChild(linkBtn);
                } else {
                  item.appendChild(elText("code", arg.value_expr));
                }
                list.appendChild(item);
              }
              body.appendChild(list);
            }
            if (apiEntry?.params?.length) {
              const pList = document.createElement("div");
              pList.className = "param-list";
              for (const p of apiEntry.params) {
                const item = document.createElement("div");
                item.className = "param-item";
                item.appendChild(elText("code", p.name));
                item.appendChild(document.createTextNode("："));
                item.appendChild(renderColoredText(p.desc, dimRoles));
                pList.appendChild(item);
              }
              body.appendChild(pList);
            }
          }
        )
      );
    }

    // Merge symbol pitfalls + api pitfalls
    const pitfalls = [];
    const seenWrong = new Set();
    for (const p of [...(card.pitfalls || []), ...(apiEntry?.pitfalls || [])]) {
      if (!seenWrong.has(p.wrong)) {
        seenWrong.add(p.wrong);
        pitfalls.push(p);
      }
    }
    if (pitfalls.length > 0) {
      folds.appendChild(
        createCollapsibleRow(
          [document.createTextNode("常见写错")],
          `${pitfalls.length} 条`,
          (body) => {
            const list = document.createElement("div");
            list.className = "pitfall-list";
            for (const p of pitfalls) {
              const item = document.createElement("div");
              item.className = "pitfall-item";
              item.appendChild(elText("div", p.wrong, "pitfall-wrong"));
              const why = document.createElement("div");
              why.className = "pitfall-why";
              why.appendChild(renderColoredText(p.why, dimRoles));
              item.appendChild(why);
              list.appendChild(item);
            }
            body.appendChild(list);
          }
        )
      );
    }

    // Jump to this symbol's data figure view if available
    if (card.view_step && card.view_substep && state.codeMode === "reference") {
      const targetStep = stage.steps?.find((s) => s.id === card.view_step);
      const targetSub = targetStep?.substeps?.find((ss) => ss.id === card.view_substep);
      if (targetSub?.view_kind) {
        const viewBox = document.createElement("div");
        viewBox.className = "fold-box";
        const vBtn = document.createElement("button");
        vBtn.type = "button";
        vBtn.className = "fold-trigger";
        vBtn.appendChild(elText("span", `查看「${targetSub.short}」数值图`));
        vBtn.appendChild(elText("span", "打开", "fold-hint"));
        vBtn.addEventListener("click", () =>
          actions.jumpToStep(card.view_step, card.view_substep)
        );
        viewBox.appendChild(vBtn);
        folds.appendChild(viewBox);
      }
    }

    if (folds.childElementCount > 0) {
      frag.appendChild(folds);
    }

    host.replaceChildren(frag);
  }

  function buildFlowRow(link, isFrom, stage, state, actions) {
    const targetCard = stage.symbols?.[link.symbol];
    const targetDoc = targetCard?.doc || state.docId;
    const sameDoc = targetDoc === state.docId;
    const resolved = sameDoc
      ? resolveAnchorSnippet(state.codeData, link.anchor, link.label || targetCard?.name)
      : {
          line: null,
          displayLine: null,
          code: link.label || targetCard?.name || link.anchor,
        };

    const row = document.createElement("button");
    row.type = "button";
    row.className = "flow-row";

    const dot = document.createElement("span");
    dot.className = isFrom ? "flow-dot def" : "flow-dot";
    row.appendChild(dot);

    const ln = document.createElement("span");
    ln.className = "flow-ln";
    if (resolved.displayLine != null) {
      ln.textContent = String(resolved.displayLine);
    } else {
      const docMeta = stage.documents?.find((d) => d.id === targetDoc);
      ln.textContent = docMeta ? docMeta.title.replace(".py", "") : "";
    }
    row.appendChild(ln);

    const code = document.createElement("code");
    code.className = "flow-code";
    code.textContent = isFrom && link.label ? link.label : resolved.code;
    row.appendChild(code);

    if (link.why) {
      row.appendChild(elText("span", link.why, "flow-why"));
    }

    row.addEventListener("click", () => {
      actions.jumpToLink({ docId: targetDoc, anchor: link.anchor, symbol: link.symbol });
    });
    return row;
  }

  function renderRecitationView(stage, step, substep) {
    const { state } = store;
    const frag = document.createDocumentFragment();

    const tabs = renderSubstepTabs(step, substep, actions);
    if (tabs) frag.appendChild(tabs);

    frag.appendChild(elText("h2", substep.question, "insp-q"));

    const ex = substep.exercise || {};
    if (ex.prompt) {
      frag.appendChild(elText("p", ex.prompt, "insp-p"));
    }

    if (Array.isArray(ex.checks) && ex.checks.length > 0) {
      const list = document.createElement("div");
      list.className = "check-list";
      ex.checks.forEach((text, idx) => {
        const key = `${stage.id}:${step.id}:${substep.id}:${idx}`;
        const checked = state.checkedItems.has(key);
        const lbl = document.createElement("label");
        lbl.className = checked ? "check-item checked" : "check-item";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = checked;
        cb.addEventListener("change", () => actions.toggleCheck(key));
        lbl.appendChild(cb);
        lbl.appendChild(document.createTextNode(text));
        list.appendChild(lbl);
      });
      frag.appendChild(list);
    }

    frag.appendChild(
      elText("p", "写完后对照左侧遮挡条，点灰条可逐行揭开核对。", "insp-cap")
    );

    const namesRow = renderKeyNamesRow(substep.key_symbols, stage, actions);
    if (namesRow) frag.appendChild(namesRow);

    host.replaceChildren(frag);
  }

  function renderStepView(stage, step, substep) {
    const { state } = store;
    const dimRoles = state.course?.dim_roles;
    const frag = document.createDocumentFragment();

    const tabs = renderSubstepTabs(step, substep, actions);
    if (tabs) frag.appendChild(tabs);

    frag.appendChild(elText("h2", substep.question, "insp-q"));

    const p = document.createElement("p");
    p.className = "insp-p";
    p.appendChild(renderColoredText(substep.summary, dimRoles));
    frag.appendChild(p);

    // Figure / Learner hide / Static Record Summary
    if (!substep.view_kind) {
      frag.appendChild(renderRecordSummary(stage, state));
    } else if (state.codeMode === "learner") {
      const box = document.createElement("div");
      box.className = "learner-hide-note";
      box.appendChild(
        elText("span", "正在对照你写的代码，实时数值图只对参考答案展示。")
      );
      const swBtn = document.createElement("button");
      swBtn.type = "button";
      swBtn.className = "text-btn";
      swBtn.textContent = "切回参考答案看数值";
      swBtn.addEventListener("click", () => actions.setCodeMode("reference"));
      box.appendChild(swBtn);
      frag.appendChild(box);
    } else {
      const figHost = document.createElement("div");
      figHost.className = "figure-host";
      frag.appendChild(figHost);

      if (state.traceLoading && !state.traceData) {
        figHost.appendChild(elText("div", "正在计算这一批的真实数值…", "state-box"));
      } else if (state.traceError) {
        const errBox = document.createElement("div");
        errBox.className = "state-box";
        errBox.appendChild(elText("div", state.traceError));
        const retry = document.createElement("button");
        retry.type = "button";
        retry.className = "text-btn";
        retry.textContent = "重试";
        retry.addEventListener("click", () => actions.reloadTrace());
        errBox.appendChild(retry);
        figHost.appendChild(errBox);
      } else if (state.traceData) {
        const compatNode = {
          L3_view: {
            kind: substep.view_kind,
            caption: "",
          },
        };
        cleanupView = mountView(substep.view_kind, figHost, {
          node: compatNode,
          stage,
          step,
          substep,
          trace: state.traceData,
          dimRoles,
        });
      }

      const sampleRow = renderSampleControls(stage, state, actions);
      if (sampleRow) frag.appendChild(sampleRow);
    }

    const namesRow = renderKeyNamesRow(substep.key_symbols, stage, actions);
    if (namesRow) frag.appendChild(namesRow);

    host.replaceChildren(frag);
  }

  function renderCapsuleView(capsule) {
    const { state } = store;
    const capQ = store.getCapsuleQuestion(capsule);
    if (!capQ) {
      host.replaceChildren();
      return;
    }

    if (state.probeLoading && !state.probeData) {
      host.replaceChildren(elText("div", "正在计算演示数据…", "state-box"));
      return;
    }
    if (state.probeError) {
      const box = document.createElement("div");
      box.className = "state-box";
      box.appendChild(elText("div", state.probeError));
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "text-btn";
      retry.textContent = "重试";
      retry.addEventListener("click", () => actions.reloadProbe());
      box.appendChild(retry);
      host.replaceChildren(box);
      return;
    }
    if (!state.probeData) {
      host.replaceChildren();
      return;
    }

    let viewKind = "capsule_layout";
    if (capQ.probe_id === "lab01_autograd") viewKind = "capsule_autograd";
    else if (capsule.id === "live") viewKind = "capsule_live";

    cleanupView = mountView(viewKind, host, {
      capsule,
      question: capQ,
      probe: state.probeData,
      dimRoles: state.course?.dim_roles,
      codeData: state.codeData,
      actions,
    });
  }

  function render() {
    unmountCurrentView();
    const { state } = store;
    const capsule = store.getCapsule();
    if (capsule) {
      renderCapsuleView(capsule);
      return;
    }

    const stage = store.getStage();
    const step = store.getStep(stage);
    const substep = store.getSubstep(step);
    if (!stage || !step || !substep) {
      host.replaceChildren();
      return;
    }

    if (state.selectedSymbol && stage.symbols?.[state.selectedSymbol]) {
      renderSymbolCard(stage, substep, stage.symbols[state.selectedSymbol]);
      return;
    }

    if (state.readMode === "recite") {
      renderRecitationView(stage, step, substep);
      return;
    }

    renderStepView(stage, step, substep);
  }

  return { render };
}
