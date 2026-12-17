/**
 * Left code sheet renderer (pure DOM text nodes, zero innerHTML).
 * Supports soft-wrapping with original line numbers, monochrome syntax styling,
 * UTF-16 occurrence highlighting, def->use gutter wires, Lab 03 diff markers,
 * V1 file tabs & cross-file jumps, and recitation masking.
 */

const PY_KEYWORDS = new Set([
  "def", "class", "for", "in", "return", "with", "as", "if", "elif", "else",
  "import", "from", "try", "except", "finally", "while", "pass", "break",
  "continue", "and", "or", "not", "is", "None", "True", "False", "yield",
  "raise", "lambda", "assert", "del", "global", "nonlocal",
]);

// 胶囊里的代码没有讲解卡：按代码结构推断类别，配色与主页面一致。
const PY_BUILTINS = new Set([
  "print", "range", "len", "float", "int", "str", "list", "dict", "tuple",
  "super", "self", "zip", "enumerate", "min", "max", "sum", "abs",
]);

export function buildHeuristics(text) {
  const names = new Set();
  const params = new Set();
  const modules = new Set();
  for (const raw of (text || "").split(/\r?\n/)) {
    const line = raw.split("#")[0];
    let m = /^\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*[-+*/]?=(?!=)/.exec(line);
    if (m) m[1].split(",").forEach((n) => names.add(n.trim()));
    m = /^\s*for\s+(.+?)\s+in\s/.exec(line);
    if (m) m[1].split(",").forEach((n) => names.add(n.trim()));
    m = /^\s*def\s+\w+\s*\((.*)\)/.exec(line);
    if (m) {
      m[1].split(",").forEach((p) => {
        const n = p.split(/[:=]/)[0].replace("*", "").trim();
        if (n && n !== "self") params.add(n);
      });
    }
    m = /^\s*import\s+([\w.]+)(?:\s+as\s+(\w+))?/.exec(line);
    if (m) modules.add(m[2] || m[1].split(".")[0]);
    m = /^\s*from\s+[\w.]+\s+import\s+(.+)/.exec(line);
    if (m) m[1].split(",").forEach((n) => modules.add(n.trim().split(/\s+as\s+/).pop()));
  }
  return { names, params, modules };
}

function classifyWord(word, text, start, end, hl) {
  if (PY_BUILTINS.has(word)) return null;
  const before = text.slice(0, start);
  const rest = text.slice(end);
  const isAttr = /\.\s*$/.test(before);
  if (/^\s*\(/.test(rest)) return "k-function";
  if (/^\s*=(?!=)/.test(rest) && /[(,]\s*$/.test(before)) return "k-param";
  if (!isAttr && (hl.modules.has(word) || /^[A-Z]/.test(word))) return "k-class";
  if (!isAttr && hl.params.has(word)) return "k-param";
  if (isAttr || hl.names.has(word)) return "k-value";
  return null;
}

function appendPlainTokens(parent, text, state, hl = null) {
  let i = 0;
  const n = text.length;
  while (i < n) {
    if (state.inComment) {
      const span = document.createElement("span");
      span.className = "cm";
      span.textContent = text.slice(i);
      parent.appendChild(span);
      return;
    }

    const ch = text[i];

    // Comment start
    if (ch === "#") {
      state.inComment = true;
      const span = document.createElement("span");
      span.className = "cm";
      span.textContent = text.slice(i);
      parent.appendChild(span);
      return;
    }

    // String literal (single-line)
    if (
      ch === '"' ||
      ch === "'" ||
      ((ch === "f" || ch === "r" || ch === "b" || ch === "F" || ch === "R" || ch === "B") &&
        (text[i + 1] === '"' || text[i + 1] === "'"))
    ) {
      const start = i;
      if (ch !== '"' && ch !== "'") i += 1;
      const quote = text[i];
      const triple = text.slice(i, i + 3) === quote.repeat(3);
      i += triple ? 3 : 1;
      while (i < n) {
        if (text[i] === "\\" && i + 1 < n) {
          i += 2;
          continue;
        }
        if (triple) {
          if (text.slice(i, i + 3) === quote.repeat(3)) {
            i += 3;
            break;
          }
          i += 1;
        } else {
          if (text[i] === quote) {
            i += 1;
            break;
          }
          i += 1;
        }
      }
      const span = document.createElement("span");
      span.className = "st";
      span.textContent = text.slice(start, i);
      parent.appendChild(span);
      continue;
    }

    // Identifier / keyword
    if (/[A-Za-z_]/.test(ch)) {
      const start = i;
      i += 1;
      while (i < n && /[A-Za-z0-9_]/.test(text[i])) i += 1;
      const word = text.slice(start, i);
      if (PY_KEYWORDS.has(word)) {
        const span = document.createElement("span");
        span.className = "kw";
        span.textContent = word;
        parent.appendChild(span);
      } else {
        const cls = hl ? classifyWord(word, text, start, i, hl) : null;
        if (cls) {
          const span = document.createElement("span");
          span.className = cls;
          span.textContent = word;
          parent.appendChild(span);
        } else {
          parent.appendChild(document.createTextNode(word));
        }
      }
      continue;
    }

    // Number literal (64, 1e-3, 0.5)
    if (/[0-9]/.test(ch)) {
      const m = /^[0-9][0-9_]*(\.[0-9_]*)?([eE][-+]?[0-9]+)?/.exec(text.slice(i));
      const span = document.createElement("span");
      span.className = "nu";
      span.textContent = m[0];
      parent.appendChild(span);
      i += m[0].length;
      continue;
    }

    // Other punctuation / whitespace / non-ASCII
    const start = i;
    i += 1;
    while (
      i < n &&
      text[i] !== "#" &&
      text[i] !== '"' &&
      text[i] !== "'" &&
      !/[A-Za-z_0-9]/.test(text[i])
    ) {
      i += 1;
    }
    parent.appendChild(document.createTextNode(text.slice(start, i)));
  }
}

function renderCodeLineContent(srcSpan, lineText, spans, selectedSymbol, actions, lineNo, kindOf, hl) {
  if (!spans || spans.length === 0) {
    appendPlainTokens(srcSpan, lineText, { inComment: false }, hl);
    return;
  }

  const state = { inComment: false };
  let cursor = 0;

  for (const sp of spans) {
    const start = Math.max(cursor, Math.min(lineText.length, sp.col));
    const end = Math.max(start, Math.min(lineText.length, sp.end_col));
    if (start > cursor) {
      appendPlainTokens(srcSpan, lineText.slice(cursor, start), state);
    }
    if (end > start) {
      const tokText = lineText.slice(start, end);
      const node = document.createElement("span");
      node.setAttribute("role", "button");
      node.setAttribute("tabindex", "0");
      node.textContent = tokText;

      if (sp.kind === "xlink") {
        node.className = "xlink-tok";
        const trigger = () => actions.followCrossLink(sp.data, lineNo);
        node.addEventListener("click", trigger);
        node.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            trigger();
          }
        });
      } else {
        const isHit = sp.data.symbol === selectedSymbol;
        const kind = kindOf?.(sp.data.symbol);
        node.className = `sym-tok${kind ? ` k-${kind}` : ""}${isHit ? " hit" : ""}`;
        const trigger = () => actions.selectSymbol(sp.data.symbol, lineNo);
        node.addEventListener("click", trigger);
        node.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            trigger();
          }
        });
      }
      srcSpan.appendChild(node);
    }
    cursor = end;
  }

  if (cursor < lineText.length) {
    appendPlainTokens(srcSpan, lineText.slice(cursor), state);
  }
}

function buildLineSpansMap(codeData) {
  const byLine = new Map();
  const add = (line, item) => {
    if (!byLine.has(line)) byLine.set(line, []);
    byLine.get(line).push(item);
  };

  for (const cl of codeData.cross_links || []) {
    add(cl.line, { kind: "xlink", col: cl.col, end_col: cl.end_col, data: cl });
  }
  for (const occ of codeData.occurrences || []) {
    if (occ.line !== occ.end_line) continue;
    add(occ.line, { kind: "occ", col: occ.col, end_col: occ.end_col, data: occ });
  }

  // Sort and resolve overlaps (cross_links win over overlapping occurrences like `mods`)
  for (const [line, list] of byLine.entries()) {
    list.sort((a, b) => {
      if (a.col !== b.col) return a.col - b.col;
      if (a.kind !== b.kind) return a.kind === "xlink" ? -1 : 1;
      return b.end_col - a.end_col;
    });
    const clean = [];
    let endMax = -1;
    for (const item of list) {
      if (item.col < endMax) continue;
      clean.push(item);
      endMax = item.end_col;
    }
    byLine.set(line, clean);
  }
  return byLine;
}

function computeMaskedLines(state, substep, codeData, lines) {
  const masked = new Set();
  if (state.readMode !== "recite" || state.capsuleId || !codeData) return masked;

  const isMaskable = (lineNo) => {
    const txt = (lines[lineNo - 1] || "").trim();
    if (!txt || txt.startsWith("#")) return false;
    return true;
  };

  if (state.reciteLevel === "outline") {
    const sections = codeData.sections || [];
    const matched = sections.filter((s) => s.id === state.stepId);
    const targetSections = matched.length > 0 ? matched : sections;
    for (const sec of targetSections) {
      const outlineSet = new Set(sec.outline_lines || []);
      for (let ln = sec.start_line; ln <= sec.end_line; ln++) {
        if (!outlineSet.has(ln) && isMaskable(ln)) {
          masked.add(ln);
        }
      }
    }
    return masked;
  }

  // Default: "key" (挖关键行)
  const maskAnchors = substep?.exercise?.mask_anchors || [];
  const ranges = codeData.mask_ranges || {};
  for (const key of maskAnchors) {
    for (const rng of ranges[key] || []) {
      for (let ln = rng.start_line; ln <= rng.end_line; ln++) {
        if (isMaskable(ln)) masked.add(ln);
      }
    }
  }
  if (masked.size === 0 && state.activeAnchor && codeData.anchors?.[state.activeAnchor]) {
    const a = codeData.anchors[state.activeAnchor];
    for (let ln = a.line; ln <= (a.end_line || a.line); ln++) {
      if (isMaskable(ln)) masked.add(ln);
    }
  }
  return masked;
}

export function createCodePane(host, store, actions) {
  let scrollEl = null;
  let lineElMap = new Map();
  let programmaticScrollTimer = null;
  let isProgrammaticScroll = false;
  let flashTimer = null;

  function prefersReducedMotion() {
    return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  function scrollToLine(lineNo, { flash = false, smooth = true } = {}) {
    if (!scrollEl || !lineNo) return;
    const row = lineElMap.get(lineNo);
    if (!row) return;

    const targetTop = Math.max(0, row.offsetTop - Math.round(scrollEl.clientHeight / 3));
    isProgrammaticScroll = true;
    clearTimeout(programmaticScrollTimer);
    scrollEl.scrollTo({
      top: targetTop,
      behavior: smooth && !prefersReducedMotion() ? "smooth" : "auto",
    });
    programmaticScrollTimer = setTimeout(() => {
      isProgrammaticScroll = false;
    }, 350);

    if (flash && !prefersReducedMotion()) {
      row.classList.remove("flash");
      // Force reflow so rapid re-clicks still flash cleanly
      void row.offsetWidth;
      row.classList.add("flash");
      clearTimeout(flashTimer);
      flashTimer = setTimeout(() => {
        row.classList.remove("flash");
      }, 220);
    }
  }

  function render() {
    const { state } = store;
    const stage = store.getStage();
    const substep = store.getSubstep();
    const capsule = store.getCapsule();
    const codeData = state.codeData;
    const prevScrollTop = scrollEl ? scrollEl.scrollTop : 0;

    const frag = document.createDocumentFragment();

    // 1. Top Bar (40px)
    const bar = document.createElement("div");
    bar.className = "code-bar";

    if (capsule) {
      const capQ = store.getCapsuleQuestion(capsule);
      const docMeta = capsule.documents?.find((d) => d.id === capQ?.doc);
      const fileSpan = document.createElement("span");
      fileSpan.className = "code-file";
      fileSpan.textContent = docMeta?.title || codeData?.file || "";
      bar.appendChild(fileSpan);
    } else {
      const fileSpan = document.createElement("span");
      fileSpan.className = "code-file";
      const docMeta = stage?.documents?.find((d) => d.id === state.docId);
      if (state.codeMode === "learner" && codeData?.file) {
        const base = codeData.file.split("/").pop();
        fileSpan.textContent = codeData.cell ? `${base}（单元 ${codeData.cell}）` : base;
      } else {
        fileSpan.textContent = docMeta?.title || `${state.stageId}.py`;
      }
      bar.appendChild(fileSpan);
    }

    const spacer = document.createElement("span");
    spacer.className = "bar-spacer";
    bar.appendChild(spacer);

    if (!capsule) {
      // 参考答案 | 我的代码
      const srcSeg = document.createElement("div");
      srcSeg.className = "seg";
      srcSeg.setAttribute("role", "group");
      srcSeg.setAttribute("aria-label", "代码版本");
      for (const [val, label] of [
        ["reference", "参考答案"],
        ["learner", "我的代码"],
      ]) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = state.codeMode === val ? "seg-btn on" : "seg-btn";
        btn.setAttribute("aria-pressed", state.codeMode === val ? "true" : "false");
        btn.textContent = label;
        btn.addEventListener("click", () => actions.setCodeMode(val));
        srcSeg.appendChild(btn);
      }
      bar.appendChild(srcSeg);

      // 阅读 | 默写
      const readSeg = document.createElement("div");
      readSeg.className = "seg";
      readSeg.setAttribute("role", "group");
      readSeg.setAttribute("aria-label", "阅读方式");
      for (const [val, label] of [
        ["read", "阅读"],
        ["recite", "默写"],
      ]) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = state.readMode === val ? "seg-btn on" : "seg-btn";
        btn.setAttribute("aria-pressed", state.readMode === val ? "true" : "false");
        btn.textContent = label;
        btn.addEventListener("click", () => actions.setReadMode(val));
        readSeg.appendChild(btn);
      }
      bar.appendChild(readSeg);
    }

    frag.appendChild(bar);

    // 2. Optional contextual sub-bar (only when needed, keeps default Lab 02 spotless)
    const subItems = [];
    if (!capsule && stage && stage.documents?.length > 1) {
      const tabs = document.createElement("div");
      tabs.className = "doc-tabs";
      tabs.setAttribute("role", "tablist");
      tabs.setAttribute("aria-label", "代码文件");
      for (const doc of stage.documents) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = doc.id === state.docId ? "doc-tab on" : "doc-tab";
        btn.setAttribute("role", "tab");
        btn.setAttribute("aria-selected", doc.id === state.docId ? "true" : "false");
        btn.textContent = doc.title;
        btn.addEventListener("click", () => actions.selectDoc(doc.id));
        tabs.appendChild(btn);
      }
      subItems.push(tabs);
    }
    if (!capsule && state.jumpStack.length > 0) {
      const top = state.jumpStack[state.jumpStack.length - 1];
      const topDoc = stage?.documents?.find((d) => d.id === top.docId);
      const backBtn = document.createElement("button");
      backBtn.type = "button";
      backBtn.className = "text-btn";
      backBtn.textContent = `回到 ${topDoc?.title || top.docId} 第 ${top.line} 行`;
      backBtn.addEventListener("click", () => actions.popJumpStack());
      subItems.push(backBtn);
    }
    if (!capsule && state.stageId === "lab03" && state.codeMode === "reference") {
      const diffBtn = document.createElement("button");
      diffBtn.type = "button";
      diffBtn.className = state.showDiff ? "text-btn active" : "text-btn";
      diffBtn.setAttribute("aria-pressed", state.showDiff ? "true" : "false");
      diffBtn.textContent = state.showDiff ? "取消标出较 Lab 02 改动" : "标出较 Lab 02 改动";
      diffBtn.addEventListener("click", () => actions.toggleShowDiff());
      subItems.push(diffBtn);
    }
    if (!capsule && state.codeMode === "learner") {
      const note = document.createElement("span");
      note.textContent = "数值图只对参考答案显示";
      subItems.push(note);
    }
    if (!capsule && state.readMode === "recite") {
      const levelSeg = document.createElement("div");
      levelSeg.className = "seg";
      for (const [lv, lbl] of [
        ["key", "挖关键行"],
        ["outline", "只留提纲"],
      ]) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = state.reciteLevel === lv ? "seg-btn on" : "seg-btn";
        b.textContent = lbl;
        b.addEventListener("click", () => actions.setReciteLevel(lv));
        levelSeg.appendChild(b);
      }
      subItems.push(levelSeg);

      const resetBtn = document.createElement("button");
      resetBtn.type = "button";
      resetBtn.className = "text-btn";
      resetBtn.textContent = state.revealedMasks.size > 0 ? "重新遮挡" : "点击灰条可逐行揭开";
      if (state.revealedMasks.size > 0) {
        resetBtn.addEventListener("click", () => actions.resetMasks());
      } else {
        resetBtn.disabled = true;
        resetBtn.style.textDecoration = "none";
        resetBtn.style.cursor = "default";
      }
      subItems.push(resetBtn);
    }

    if (subItems.length > 0) {
      const subBar = document.createElement("div");
      subBar.className = "code-subbar";
      for (const el of subItems) subBar.appendChild(el);
      frag.appendChild(subBar);
    }

    // 3. Scrollable Code Area
    const scroller = document.createElement("div");
    scroller.className = "code-scroll";
    scrollEl = scroller;
    lineElMap = new Map();

    if (state.codeLoading && !codeData) {
      const box = document.createElement("div");
      box.className = "code-empty";
      box.textContent = "正在读取代码…";
      scroller.appendChild(box);
    } else if (state.codeError) {
      const box = document.createElement("div");
      box.className = "code-empty";
      const p = document.createElement("span");
      p.textContent = state.codeError;
      box.appendChild(p);
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "text-btn";
      retry.textContent = "重试";
      retry.addEventListener("click", () => actions.reloadCode());
      box.appendChild(retry);
      scroller.appendChild(box);
    } else if (!codeData || codeData.status === "unmapped" || !codeData.text) {
      const box = document.createElement("div");
      box.className = "code-empty";
      const p = document.createElement("span");
      p.textContent = "还没找到这一段，切回参考看看。";
      box.appendChild(p);
      if (state.codeMode === "learner") {
        const backRef = document.createElement("button");
        backRef.type = "button";
        backRef.className = "text-btn";
        backRef.textContent = "切回参考答案";
        backRef.addEventListener("click", () => actions.setCodeMode("reference"));
        box.appendChild(backRef);
      }
      scroller.appendChild(box);
    } else {
      const lines = codeData.text.replace(/\r?\n$/, "").split(/\r?\n/);
      const startLine = codeData.start_line || 1;
      const spansByLine = buildLineSpansMap(codeData);
      const changedSet = new Set(codeData.changed_lines || []);
      const todoSet = new Set(codeData.todo_lines || []);
      const showDiff = Boolean(!capsule && state.showDiff && changedSet.size > 0);

      // Anchor highlight line set
      const anchorLines = new Set();
      if (capsule && Array.isArray(state.highlightLines) && state.highlightLines.length > 0) {
        for (const ln of state.highlightLines) anchorLines.add(ln);
      } else if (state.activeAnchor && codeData.anchors?.[state.activeAnchor]) {
        const a = codeData.anchors[state.activeAnchor];
        const end = a.end_line || a.line;
        for (let ln = a.line; ln <= end; ln++) anchorLines.add(ln);
      }

      // Gutter def -> use dots & wire for selected symbol
      const occRoleByLine = new Map();
      if (state.selectedSymbol && !capsule) {
        for (const occ of codeData.occurrences || []) {
          if (occ.symbol !== state.selectedSymbol) continue;
          const prev = occRoleByLine.get(occ.line);
          if (occ.role === "write" || !prev) {
            occRoleByLine.set(occ.line, occ.role);
          }
        }
      }
      const occLines = Array.from(occRoleByLine.keys());
      const wireMin = occLines.length > 1 ? Math.min(...occLines) : -1;
      const wireMax = occLines.length > 1 ? Math.max(...occLines) : -1;

      // Section headers map: start_line -> section
      const sectionByStart = new Map();
      for (const sec of codeData.sections || []) {
        if (!sectionByStart.has(sec.start_line)) {
          sectionByStart.set(sec.start_line, sec);
        }
      }

      // Recitation masks
      const maskedLines = computeMaskedLines(state, substep, codeData, lines);

      const container = document.createElement("div");
      container.className = "code-lines";

      if (capsule && codeData.sections?.length === 0) {
        const capQ = store.getCapsuleQuestion(capsule);
        if (capQ) {
          const div = document.createElement("div");
          div.className = "sec-div";
          div.textContent = capQ.short;
          container.appendChild(div);
        }
      }

      const heur = capsule ? buildHeuristics(codeData.text) : null;
      lines.forEach((rawLine, idx) => {
        const lineNo = idx + 1;
        const displayNo = startLine + idx;

        if (sectionByStart.has(lineNo)) {
          const sec = sectionByStart.get(lineNo);
          const secDiv = document.createElement("div");
          secDiv.className = "sec-div";
          secDiv.dataset.sectionId = sec.id;
          secDiv.textContent = sec.title;
          container.appendChild(secDiv);
        }

        const row = document.createElement("div");
        const cls = ["code-ln"];
        if (anchorLines.has(lineNo)) cls.push("anchor");
        if (todoSet.has(lineNo)) cls.push("todo-line");
        if (showDiff) {
          cls.push(changedSet.has(lineNo) ? "diff-changed" : "diff-faded");
        }
        row.className = cls.join(" ");
        row.dataset.line = String(lineNo);
        lineElMap.set(lineNo, row);

        // Line number
        const noEl = document.createElement("span");
        noEl.className = "ln-no";
        noEl.textContent = String(displayNo);
        row.appendChild(noEl);

        // Gutter (dots + wire)
        const gutEl = document.createElement("span");
        gutEl.className = "ln-gut";
        if (wireMin > 0 && lineNo >= wireMin && lineNo <= wireMax) {
          const wire = document.createElement("span");
          wire.className =
            lineNo === wireMin
              ? "gut-wire top"
              : lineNo === wireMax
                ? "gut-wire bot"
                : "gut-wire mid";
          gutEl.appendChild(wire);
        }
        if (occRoleByLine.has(lineNo)) {
          const dot = document.createElement("span");
          dot.className = occRoleByLine.get(lineNo) === "write" ? "gut-dot def" : "gut-dot";
          gutEl.appendChild(dot);
        }
        row.appendChild(gutEl);

        // Source text (or recitation mask bar)
        const srcEl = document.createElement("span");
        srcEl.className = "ln-src";
        // 软换行时续行比本行缩进多 4 格，不贴回左边。
        const hang = (rawLine.match(/^ */)?.[0].length ?? 0) + 4;
        srcEl.style.paddingLeft = `${hang}ch`;
        srcEl.style.textIndent = `-${hang}ch`;

        const maskKey = `${state.stageId}:${state.docId}:${lineNo}`;
        if (maskedLines.has(lineNo) && !state.revealedMasks.has(maskKey)) {
          const indentMatch = rawLine.match(/^(\s*)/);
          const indent = indentMatch ? indentMatch[1] : "";
          const trimmedLen = rawLine.trim().length;
          if (indent) {
            srcEl.appendChild(document.createTextNode(indent));
          }
          const barBtn = document.createElement("button");
          barBtn.type = "button";
          barBtn.className = "mask-bar";
          barBtn.style.width = `${Math.min(44, Math.max(8, trimmedLen)) * 7.5}px`;
          barBtn.setAttribute("aria-label", `点击揭开第 ${displayNo} 行`);
          barBtn.addEventListener("click", () => actions.revealMask(maskKey));
          srcEl.appendChild(barBtn);
        } else {
          renderCodeLineContent(
            srcEl,
            rawLine,
            spansByLine.get(lineNo),
            state.selectedSymbol,
            actions,
            lineNo,
            (id) => stage?.symbols?.[id]?.kind,
            heur
          );
        }

        row.appendChild(srcEl);
        container.appendChild(row);
      });

      scroller.appendChild(container);

      // Gentle passive scrollspy: updates step indicator when user manually scrolls across sections
      if (!capsule && codeData.sections?.length > 1) {
        let spyRaf = 0;
        scroller.addEventListener("scroll", () => {
          if (isProgrammaticScroll || spyRaf) return;
          spyRaf = requestAnimationFrame(() => {
            spyRaf = 0;
            if (isProgrammaticScroll) return;
            const probeY = scroller.scrollTop + scroller.clientHeight * 0.34;
            let activeSec = null;
            for (const sec of codeData.sections) {
              const firstRow = lineElMap.get(sec.start_line);
              if (firstRow && firstRow.offsetTop <= probeY) {
                activeSec = sec;
              }
            }
            if (activeSec && activeSec.id !== store.state.stepId) {
              actions.onScrollSection(activeSec.id);
            }
          });
        });
      }
    }

    frag.appendChild(scroller);

    // 颜色图例：按类别区分名字
    if (codeData?.text) {
      const legend = document.createElement("div");
      legend.className = "code-legend";
      for (const [cls, label] of [
        ["k-function", "函数"], ["k-class", "类与模块"], ["k-value", "变量"],
        ["k-param", "参数"], ["nu", "数字"], ["st", "字符串"],
      ]) {
        const item = document.createElement("span");
        item.className = cls;
        item.textContent = label;
        legend.appendChild(item);
      }
      frag.appendChild(legend);
    }
    host.replaceChildren(frag);
    scroller.scrollTop = prevScrollTop;
  }

  return {
    render,
    scrollToLine,
  };
}
