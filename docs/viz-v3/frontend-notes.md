# V3 前端实现说明与联调记录（frontend-notes.md）

> 负责方：Gemini（前端）｜联调对象：GPT 并行实现的 `src/viz/{course,progress,tracer,server}.py` 与 `docs/viz-v3/fixtures/*.json`。

## 1. 静态白名单与路由对齐核对

- `src/viz/server.py` 的 `_STATIC_FILES` 注册了 24 个静态文件，与 `src/viz/web/` 实际文件 1:1 完全匹配：
  - 根入口：`index.html`、`styles.css`、`app.js`
  - 样式：`css/{tokens,layout,components}.css`
  - 核心逻辑：`js/{api,store,axis,detail,shape,trace_bar}.js`
  - 视图模块：`js/views/{index,image_raw,transform_compare,batch_stack,flatten_mlp,fmap_strip,logits_bars,loss_scalar,grad_panel,param_delta,eval_branch,probe_view}.js`
- 路由全部按 `spec.md §00 R-4` 去掉 `/v3` 前缀：`/api/course`、`/api/progress`、`/api/trace`、`/api/snippet`、`/api/probe`。
- `index.html` 使用内联 SVG Data URL 作为 favicon，避免浏览器请求 `/favicon.ico` 产生 404 控制台报错；无任何外部 CDN 或网络字体请求。

## 2. 契约细节核对与前端容错说明

联调过程中后端响应与 `spec.md`（含 §00 总负责人裁决）**无阻塞性不一致**，以下是核对确认的 4 处细节与前端容错处理：

| 序号 | 涉及字段 / 端点 | `spec.md` 约定 | 后端实际返回 | 前端处理方式 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `POST /api/trace` → `origins.<slot>` | §00 R-1 提及 `source`，§3.4 Schema 使用 `impl` | 同时返回 `impl` 与 `source`（值相同） | 前端按 `origin?.impl \|\| origin?.source` 读取，双向兼容 |
| 2 | `GET /api/progress` → `focus` / `next_task` | §00 R-2 拆分为 `focus` 与 `next_task`（取代 §3.3 `recommended`） | 严格返回 `focus: {"stage":"lab02","slot":"raw"}`、`next_task: {"stage":"lab03","slot":"transform"}` 与 `residual_placeholders` | 首次加载按 `progress.focus \|\| progress.recommended` 定位；后续点「同步进度」或窗口重聚焦不跳走当前槽位 |
| 3 | `GET /api/snippet?ref=lab02.train_call` | `lab02.loss` 对应 `cross_entropy`（无残留占位） | `lab02.train_call` 与 `train_fn`/`eval_fn` 共用 Notebook 第 11 格，故片段本身 `has_unreachable_stub=true` | 折叠栏 `<summary>` 摘要按 `progress.residual_placeholders` 的 `task_id` 精确匹配（仅 `forward`/`logits`/`backward`/`step`/`evaluate` 标「残留占位行」，`loss` 标「已完成」）；展开第 11 格源码时仍高亮该格内不可达 `raise` 行并显示轻提示 |
| 4 | `POST /api/probe`（胶囊节点） | 沿用 V2 探针契约，返回 `images`、`bars`、`tensors` | `lab01_autograd` 与 `v1_live_controller` 同时返回结构化 `bars` 数组与 V2 深蓝底 `bar_image` PNG | 当探针同时返回 `bars` 时，前端用与 V3 中性色体系一致的原生 SVG 横条渲染 `bars`（支持悬停读数），并过滤掉重复的深蓝底 `bar_image` PNG，保留所有真实/合成图像预览 |

## 3. 安全与无障碍实现核对

- **防 XSS**：所有后端动态文本、代码片段内容、文件路径、悬停读数与报错信息均通过 `textContent` / `document.createTextNode` 写入 DOM，全站前端 JS 零 `innerHTML` 使用。
- **键盘导航**：主轴站点与左右胶囊均具备 `tabindex="0"` 与 `role="button"`，支持 `←` / `→` 站间步进（`<select>` 聚焦时不拦截）、`Enter` / `Space` 激活、`Escape` 退出胶囊、`R` 同步进度；所有焦点元素具备清晰 `:focus-visible` 外框。
- **动态减弱**：`prefers-reduced-motion: reduce` 时禁用全部呼吸动画与过渡。
