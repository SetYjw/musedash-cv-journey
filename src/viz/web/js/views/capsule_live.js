/**
 * Live inference capsule views:
 * - frame "lanes" (v1_live_perception): 1280x720 dual-lane ROI frame + 96x96 crop + (2, 4) probabilities
 * - frame "timeline" (v1_live_controller): 7-frame real V1RuleController state machine playback
 */

import { elText, svgEl } from "../shape.js";

const LANE_NAMES = {
  upper: "上轨",
  lower: "下轨",
};

function mountPerception(host, values, images, codeData, actions) {
  const classes = values.classes || ["empty", "hit", "gear", "hold"];
  const boxes = values.boxes || [];
  const probs = values.probs || [[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]];
  const frameImg = images.find((i) => i.id === "frame");
  const upperImg = images.find((i) => i.id === "upper_crop");
  const lowerImg = images.find((i) => i.id === "lower_crop");

  if (actions?.setHighlightLines && codeData?.anchors?.predict) {
    actions.setHighlightLines([codeData.anchors.predict.line]);
  }

  let selectedLane = 0; // 0 = upper, 1 = lower

  const heading = elText("h2", "一帧画面怎么变两行得分？", "insp-q");
  const desc = elText(
    "p",
    "在同一帧 1280×720 画面里分别裁出上轨和下轨 96×96 区域，转 RGB 缩放到 64×64，拼成 (2, 3, 64, 64) 一次前向得到 (2, 4) 两行得分。",
    "insp-p"
  );

  // Frame SVG with clickable ROI boxes
  const frameWrap = document.createElement("div");
  frameWrap.className = "live-frame-wrap";
  const svg = svgEl("svg", { viewBox: "0 0 640 360", "aria-label": "双轨判定区域示意图" }, frameWrap);

  if (frameImg?.data_url) {
    svgEl("image", { href: frameImg.data_url, x: 0, y: 0, width: 640, height: 360 }, svg);
  }

  const boxRects = [];
  boxes.forEach((b, idx) => {
    const rx = b.x / 2;
    const ry = b.y / 2;
    const rw = b.width / 2;
    const rh = b.height / 2;
    const rect = svgEl(
      "rect",
      {
        x: rx,
        y: ry,
        width: rw,
        height: rh,
        fill: "transparent",
        stroke: "var(--ink)",
        "stroke-width": 2,
        style: "cursor:pointer",
      },
      svg
    );
    const lbl = svgEl(
      "text",
      { x: rx + rw + 6, y: ry + 16, "font-size": 14, fill: "var(--sheet)", "font-weight": 600 },
      svg
    );
    lbl.textContent = LANE_NAMES[b.lane] || b.lane;
    rect.addEventListener("click", () => {
      selectedLane = idx;
      sync();
    });
    boxRects.push(rect);
  });

  // Lane toggle
  const toggle = document.createElement("div");
  toggle.className = "toggle";
  const btnUpper = document.createElement("button");
  btnUpper.type = "button";
  btnUpper.textContent = "上轨 (0)";
  const btnLower = document.createElement("button");
  btnLower.type = "button";
  btnLower.textContent = "下轨 (1)";
  toggle.appendChild(btnUpper);
  toggle.appendChild(btnLower);

  btnUpper.addEventListener("click", () => {
    selectedLane = 0;
    sync();
  });
  btnLower.addEventListener("click", () => {
    selectedLane = 1;
    sync();
  });

  const detailHost = document.createElement("div");

  const cap = elText(
    "p",
    values.trained_weights
      ? "当前已加载训练权重，两行概率各自求和为 100%。"
      : "演示模型还没训练，四类概率都接近 25%，猜错很正常；此处重点看两轨合并前向的形状变化。",
    "insp-cap"
  );

  host.replaceChildren(heading, desc, frameWrap, toggle, detailHost, cap);

  function sync() {
    btnUpper.setAttribute("aria-pressed", selectedLane === 0 ? "true" : "false");
    btnLower.setAttribute("aria-pressed", selectedLane === 1 ? "true" : "false");
    boxRects.forEach((r, idx) => {
      r.setAttribute("stroke-width", idx === selectedLane ? "3" : "1.5");
      r.setAttribute("stroke-dasharray", idx === selectedLane ? "" : "4 3");
    });

    const b = boxes[selectedLane] || { lane: selectedLane === 0 ? "upper" : "lower", x: 320, y: 200, width: 96, height: 96 };
    const cropImg = selectedLane === 0 ? upperImg : lowerImg;
    const laneProbs = probs[selectedLane] || [];

    const frag = document.createDocumentFragment();
    const headRow = document.createElement("div");
    headRow.className = "eval-header";
    if (cropImg?.data_url) {
      const img = document.createElement("img");
      img.className = "eval-thumb";
      img.src = cropImg.data_url;
      img.alt = cropImg.label;
      headRow.appendChild(img);
    }
    const info = document.createElement("div");
    info.className = "eval-metrics";
    info.appendChild(
      elText("div", `${LANE_NAMES[b.lane] || b.lane} ROI (${b.x}, ${b.y}, ${b.width}, ${b.height})`)
    );
    info.appendChild(elText("div", "拼批形状 (2, 3, 64, 64) → 输出 (2, 4)"));
    headRow.appendChild(info);
    frag.appendChild(headRow);

    const probGrid = document.createElement("div");
    probGrid.className = "lane-probs";
    probGrid.style.marginTop = "10px";
    classes.forEach((cls, idx) => {
      const p = laneProbs[idx] ?? 0;
      probGrid.appendChild(elText("span", cls, "cls-name"));
      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = `${Math.max(2, Math.min(100, p * 100)).toFixed(1)}%`;
      track.appendChild(fill);
      probGrid.appendChild(track);
      probGrid.appendChild(elText("span", `${(p * 100).toFixed(1)}%`, "cls-val"));
    });
    frag.appendChild(probGrid);

    detailHost.replaceChildren(frag);
  }

  sync();
  return () => {};
}

function formatState(st) {
  if (!st) return "";
  const parts = [];
  parts.push(`上轨长按:${st.upper_holding ? "是" : "否"}`);
  parts.push(`下轨长按:${st.lower_holding ? "是" : "否"}`);
  parts.push(`下轨宽容:${st.lower_miss ?? 0}`);
  parts.push(`齿轮锁存:${st.upper_gear_latched ? "是" : "否"}`);
  return parts.join("  ");
}

function mountController(host, values, codeData, actions) {
  const rows = values.rows || [];
  if (rows.length === 0) {
    host.replaceChildren(elText("div", "暂无控制器回放帧。", "state-box"));
    return () => {};
  }

  if (actions?.setHighlightLines && codeData?.anchors?.decide) {
    actions.setHighlightLines([codeData.anchors.decide.line]);
  }

  let curIdx = 0;

  const heading = elText("h2", "持续看到 hold 会每帧连按吗？", "insp-q");
  const desc = elText(
    "p",
    "不会。规则控制器会记住长按状态、漏检宽容帧数和齿轮锁存，只在状态变化时发一次按键。",
    "insp-p"
  );

  // Frame pills
  const nav = document.createElement("div");
  nav.className = "timeline-nav";
  const pills = rows.map((row, idx) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "frame-pill";
    b.textContent = `${row.timestamp_ms}ms`;
    b.addEventListener("click", () => {
      curIdx = idx;
      sync();
    });
    nav.appendChild(b);
    return b;
  });

  const stepBtns = document.createElement("div");
  stepBtns.className = "accum-btns";
  const btnPrev = document.createElement("button");
  btnPrev.type = "button";
  btnPrev.className = "text-btn";
  btnPrev.textContent = "上一帧";
  const btnNext = document.createElement("button");
  btnNext.type = "button";
  btnNext.className = "text-btn";
  btnNext.textContent = "下一帧";
  stepBtns.appendChild(btnPrev);
  stepBtns.appendChild(btnNext);

  btnPrev.addEventListener("click", () => {
    curIdx = Math.max(0, curIdx - 1);
    sync();
  });
  btnNext.addEventListener("click", () => {
    curIdx = Math.min(rows.length - 1, curIdx + 1);
    sync();
  });

  const kv = document.createElement("div");
  kv.className = "kv-grid";

  const explainBox = document.createElement("div");
  explainBox.className = "calc-box";

  const cap = elText(
    "p",
    "这 7 帧输入是预设场景，直接喂给真实 V1RuleController 观察状态转移，不接随机模型预测，也不截屏或发送按键。",
    "insp-cap"
  );

  host.replaceChildren(heading, desc, nav, stepBtns, kv, explainBox, cap);

  function sync() {
    const row = rows[curIdx];
    pills.forEach((p, idx) => {
      p.className = idx === curIdx ? "frame-pill on" : "frame-pill";
    });
    btnPrev.disabled = curIdx === 0;
    btnNext.disabled = curIdx === rows.length - 1;

    const actText =
      row.actions && row.actions.length > 0
        ? row.actions
            .map((a) => `${LANE_NAMES[a.lane] || a.lane} 键 ${a.key} ${a.action} (${a.reason})`)
            .join("；")
        : "无动作";

    kv.replaceChildren(
      elText("span", "时间点", "k"),
      elText("span", `${row.timestamp_ms} ms（第 ${curIdx + 1} / ${rows.length} 帧）`, "v"),
      elText("span", "预设输入", "k"),
      elText("span", `上轨 ${row.upper}  下轨 ${row.lower}`, "v"),
      elText("span", "输出动作", "k"),
      elText("span", actText, "v"),
      elText("span", "更新前记忆", "k"),
      elText("span", formatState(row.state_before), "v"),
      elText("span", "更新后记忆", "k"),
      elText("span", formatState(row.state_after), "v")
    );

    explainBox.textContent = row.explain || "";
  }

  sync();
  return () => {};
}

export function mountCapsuleLive(host, { question, probe, codeData, actions }) {
  const targetId = question?.frame || "lanes";
  const frame = probe?.frames?.find((f) => f.id === targetId) || probe?.frames?.[0];
  const values = frame?.values || {};

  if (targetId === "timeline") {
    return mountController(host, values, codeData, actions);
  }
  return mountPerception(host, values, probe?.images || [], codeData, actions);
}
