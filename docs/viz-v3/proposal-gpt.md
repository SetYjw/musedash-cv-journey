# 教学台 V3 独立方案 · 跟着一张图看一次更新

切换节点只读同一批快照。始终区分「这一张」「这一批」「另一批验证数据」。学习者可以从反传向左找出靴子在批次里的位置，向右看这次更新改变了什么。

## 1. 信息架构

顶栏只放阶段和进度。吸顶轴按下表排列，节点 ID 为阶段 `lab02 | lab03 | v1` 加点和行首后缀，例如 `lab02.backward`。每格为对应代码锚点，名称和归属三阶段共用。

|后缀 · 短名|位置 / 归属|Lab 02|Lab 03|V1 训练|
|---|---|---|---|---|
|raw · 原图|循环外 / 共用|FashionMNIST.data|CIFAR10.data|MuseDashWindowDataset._scan_samples|
|dataset · 数据集|循环外 / 共用|train_ds、val_ds|train_full、val_full、Subset|MuseDashWindowDataset.__getitem__|
|transform · 变换|循环外 / 共用|tf|train_tf、eval_tf|build_train_transform、build_eval_transform|
|batch · 批次|批内 / 训练|train_loader|train_loader|scripts/train.py 的 train_loader|
|forward · 前向|批内 / 训练|SimpleMLP.forward、net[0:4]|MiniCIFARCNN.stage1/2/3、pool|SimpleMuseDashCNN.features、pool|
|logits · 得分|批内 / 训练|net[4]、logits|head、logits|classifier、logits|
|loss · 损失|批内 / 训练|criterion(logits,y)|criterion(logits, labels)|compute_class_weights、criterion(logits, targets)|
|backward · 反传|批内 / 训练|train_one_epoch 中 loss.backward|训练 for 中 loss.backward|train_one_epoch 中 loss.backward / scaler.scale|
|step · 更新|批内 / 训练|optimizer.step|optimizer.step|optimizer.step / scaler.step|
|eval · 验证|每轮末 / 验证批内|evaluate、val_loader|cnn.eval、val_loader、argmax|evaluate_one_epoch、val_loader|

循环外只配置数据集和变换，取样时才执行变换。前向和得分是同一次调用的两个观察点。更新下方回到批次，标「× 每轮 N 个 batch / × E 个 epoch」。Lab 02 为 94 × 5（6000，末批 48），Lab 03 为 125 × 6（8000），V1 为 ceil(训练样本数/64) × 30，缺数据时写 N 未知。灰支线从轮末进入验证，详情内重走批次→前向→得分→指标，注明 `model.eval()`、`torch.inference_mode()`，无反传和更新。

两个胶囊默认收起，展开后仍只选一个节点。左侧「前置原理 · Lab 01」含 `pre.layout` 布局（循环外，raw_batch → preprocess_batch）、`pre.autograd` 求导（练习循环，y_pred → loss → loss.backward → 手动更新及 optimizer.step）。右侧「训练之后 · 实机推理」均属逐帧推理循环，依次为 `live.capture` 截屏（WindowScreenCapture.grab）、`live.roi` 裁剪（_crop_to_tensor、torch.stack）、`live.predict` 推理（WindowClassifierPerception.predict）、`live.control` 控制（V1RuleController.decide → KeyActions）。仅用模拟帧和动作记录，不实际截屏或发键。

## 2. 后端数据契约

### 2.1 全部路由

下列为 JSON 类型简写，s 字符串、i 整数、n 有限数、b 布尔、T[] 数组、Map<T> 字符串键对象、? 可省，其余必填。GET 无 body。失败 `{error:s,code?:s}`，如 422 `{"error":"训练集 IDX 不完整","code":"data_invalid"}`。400 参数错误，403 越界，404 不存在，409 版本过期，413 超长，415 媒体类型错误，422 无法计算，503 工作进程忙或超时，500 内部故障。新接口不回显绝对路径、栈或异常原文。

|方法和请求示例|200 响应|
|---|---|
|GET `/api/v3/state`|`{schema_version:3,revision:s,stages:Stage[],capsules:Group[],nodes:Node[],tasks:Map<Task>,focus:s}`，如 focus 为 lab02.backward。revision 为代码、配置与数据版本指纹，刷新重扫。|
|POST `/api/v3/trace` `{"stage":"lab02","seed":42,"class_id":9,"revision":"a31f"}`|下节 Trace。请求 `{stage:StageId,seed:i,class_id:i或null,revision:s}`，null 随机，seed 限 0…2147483647，类别按索引，拒绝 bool、浮点、重复键和额外字段。|
|GET `/api/v3/snippet?ref=lab02.train&revision=a31f`|只收目录注册的 ref 和当前 revision。`{file:s,cell:i或null,start:i,end:i,content:s}`，如 `{"file":"labs/02_mlp_mnist_pipeline.ipynb","cell":11,"start":1,"end":1,"content":"def train_one_epoch(model, loader, criterion, optimizer, device):"}`。单元按全部 cells 从 1 计，行号为单元内或文件内闭区间。仅代码，排除输出、元数据。|
|GET `/api/source?file=scripts%2Fviz_pipeline.py`|沿用 `{file:s,lines:i,content:s}`，lines 为 splitlines 数。保持原目录限制，不为 notebook 放开 labs。|
|POST `/api/probe` `{"probe_id":"lab02_mlp","mode":"solution"}`|`{probe_id:s,mode?:auto或learner或solution}`，限原 12 个 ID。响应 `{ok:b,probe_id:s,source_used:learner或solution或builtin,learner_not_implemented:b,message:s,error:s,tensors:{name:s,shape:s,dtype:s,min:n,max:n,mean:n}[],images:{label:s,data_url:s}[],bars:{label:s,value:n,display:s}[],details:Map<JSON>}`。保留 auto 遇 TODO 返回 ok=false。|
|GET `/api/state`|仅兼容 V2，`{schema_version:2,stages:object[],pipelines:object[],nodes:object[],edges:object[],structures:object[],progress:object,recommended_stage_id:s,generated_at:s}`。前六项严格等于 get_catalog()，progress 等于 scan_progress(root)，时间为 UTC ISO 8601。V3 页面不下载此包。|

### 2.2 目录、六层与进度

```text
StageId = lab02 | lab03 | v1
Stage = {id:StageId,title:s,classes:s[],setup:s[],train:s[],eval:s,
         batches:i|null,epochs:i,task_ids:s[],done:i,total:i}
Group = {id:pre|live,title:s,nodes:s[]}
Task = {status:completed|in_progress|upcoming|ready,note:s}
Node = {id:s,title:s,task_ids:s[],status:Task.status,probe_id:s|null,
        purpose:s,shape:{inputs:Port[],outputs:Port[],changed:s[]},
        visual:{kind:s,key:s},calls:{signature:s,params:Map<s>,line:s,ref:s}[],
        code:{ref:s,symbol:s,task_id:s|null,todo_lines:i[]}[],tips:s[]}
Port = {name:s,dtype:s,axes:{role:s,size:i|s}[]}
```

顺序固定为 purpose、shape、visual、calls、code、tips。例 `lab02.forward` 的①「把每张图铺成一行，再提取 256 个特征。」② `x:float32[B,1,28,28] → flat:float32[B,784] → hidden:float32[B,256]`，轴如 `{"role":"H","size":28}`，`changed=["C","H","W","F"]`，B 保持。③ `{"kind":"flatten","key":"flat"}` 指向 Trace，胶囊用探针结果键。④ `nn.Flatten(start_dim=1,end_dim=-1)`，解释保留批轴，从文件取实际行 `nn.Flatten(),`。⑤ `lab02.model` 定位 SimpleMLP.forward 和残留 TODO 行。⑥「展平不打乱样本顺序」。代码缺失时参考调用另标来源。标量 axes 为空，F 等非指定语义用中性色。

复用 scanner 保存态任务，按下表投影，未列节点 ready。多个任务全部完成才实心，全部未开始为空心，其他半圆，ready 灰点不参与合并。计数按阶段去重后的非 ready 任务，不能数圆点。

|阶段|节点后缀 → 原任务 ID|
|---|---|
|Lab 02|dataset → fashion_dataset，batch → dataloader_batch，forward、logits → simple_mlp，loss → cross_entropy，backward、step → train_loop，eval → eval_loop|
|Lab 03|transform → cifar_transforms，forward → conv_stage1 + conv_stage2_3 + adaptive_avg_pool，logits → linear_head|
|V1|dataset → musedash_dataset，transform → v1_transforms，loss → class_weights，forward、logits → simple_musedash_cnn，backward、step → trainer_amp_loop，eval → checkpoint_eval|
|pre / live|layout → raw_nhwc_tensor + preprocess_batch，autograd → linear_forward + mse_loss + autograd_backward + sgd_step。实机依次映射 window_capture、roi_crop、window_perception、v1_rule_controller + input_driver，均 ready|

当前工作树实扫 3/6。SimpleMLP.forward、train_one_epoch、evaluate 在 return 后均留有 raise NotImplementedError，保留原扫描结果和 `val_loader shuffle=True` 提示。默认选最早未完训练阶段。Lab 02 批次已完成且 train_loop 未完成时优先 `lab02.backward`，⑤定位整个 train_one_epoch，含清梯度。否则按轴顺序取首个未完成，全部完成回当前阶段 batch。建议点只轻呼吸一次，刷新不抢走手动选择。

### 2.3 一次请求返回整条轨迹

```text
Trace = {stage:StageId,revision:s,seed:i,data:real|synthetic,
         origins:Map<{source:learner|solution|provided|builtin,reason:s|null}>,
         sample:{index:i,class_id:i,slot:i},raw:PNG,unit:Tensor,normalized:Tensor,
         batch:{indices:i[],labels:i[],x:Tensor,y:Tensor,sheet:PNG,cols:i},
         flat:Tensor,features:Tensor[],logits:Tensor,pred:i,
         loss:{sample:n,batch:n,weights:n[]|null},
         backward:{layers:{name:s,l2:n}[],heat:Tensor,slice:s},
         step:{layers:{name:s,delta_l2:n}[],example:{path:s,before:n,after:n,delta:n},
               before:n,after:n,decrease:n},
         eval:{split:s,count:i,first:PNG,label:i,logits:Tensor,loss:n|null,accuracy:n}}
Tensor = {shape:i[],dtype:s,min:n,max:n,mean:n,values?:n[]}
PNG = s  // data:image/png;base64,...，不带文件路径
```

- origins 按节点 ID 给出实际执行来源，混用时另列组件键如 `lab02.batch.sampler`。示例 `{"source":"solution","reason":"todo"}`。③持续显示「参考实现运行中」及受影响步骤，合成时同时标「示意」。探针另注明「独立样例」，不可覆盖快照。
- raw 是选中原图，dataset 显示同图及 index、类别。unit 和 normalized 含选中 CHW 全值，分别为 [0,1] 与标准化后数值。batch 仅传整批统计和按槽位行优先的 8×8 拼图，64 个真实缩略图，`indices[slot]=index`，`labels[slot]=class_id`。Lab 02 的 x 为 float32 [64,1,28,28]，y 为 int64 [64]。slot 从 0 计。
- flat 为选中行 [784]，features 含隐藏向量，logits 为该行原始 [10]，均给 values，按行优先展开。CNN 改为各卷积阶段摘要、池化后的 flat 和 10/4 柱。loss.sample 为该张未加权负对数似然，batch 为实际 criterion 标量，V1 权重按类别返回。
- 反传和更新均基于整批。按模块合并权重、偏置的 L2。heat 返回第一层 `weight.grad[0].reshape(28,28)` 的有符号全值和切片说明，CNN 用首卷积 `[0,0,:,:]`。更新给出每层差范数和第一层最大绝对变化元素坐标，`delta=after-before`。step 标量为同批可比损失，`decrease=before-after`，允许负值。eval 为独立验证批首图、首行得分及整批指标，Lab 03 原循环只算 accuracy，loss 用 null。

## 3. 追踪模式计算流程

1. **读本地数据。** 由 `Path(__file__).resolve().parents[2]` 定根，依次查 `labs/_lab_data`、`_lab_data`，同一根下读 FashionMNIST/raw 的 train 和 t10k。只认固定数据目录联接和固定文件名。直接复用 prober 的 _idx_file 和大端解析，优先裸 IDX，支持 .gz。校验 2051/2049、28×28、图签计数一致、读取长度、标签 0…9，保留 uint8 原图和 int64 标签。取训练前 6000、验证前 1000，按文件版本缓存。无需 torchvision，等价变换为 `float()/255 → (x-0.5)/0.5`，补 C=1。不可沿用旧探针缺数据时的合成兜底。任一必需文件缺损返回 422 和本地修复提示，保留静态课程，不下载。
2. **锁定样本。** 默认 seed=42，抽样、模型初始化和 Dropout 用独立 CPU 随机流（seed、seed+1、seed+2）。在全部或指定类索引中均匀选一张，再从剩余索引无放回抽 63 张，打乱并记 slot。使用 DataLoader 的固定 batch_sampler，num_workers=0，明确标「教学选批」，不冒充 notebook 第一个随机批。验证取 t10k 顺序前 64 张。再抽一次递增 seed，换节点不变。每次从新模型开始，绝不续训或保存权重。
3. **按组件选实现。** 从同一 revision 扫描并提取最后有效定义，仅读白名单符号。Lab 02 从 labs 和 solutions/labs 的 02 对应 notebook 抽 SimpleMLP、train_one_epoch、evaluate，注入 torch、nn，保留 inference_mode 装饰器。Loader、criterion、AdamW 的已知构造参数由 AST 静态读取并核对，适配器标 builtin。禁止运行下载、顶层训练或过拟合演示单元。任务 completed 才尝试学习者实现，其他用 solution，标 todo 或 incomplete。捕获缺依赖、运行错误、错形状、非有限值、缺失更新、验证改参，标具体 reason，替换失败组件并从同一初态完整重跑。不能定位时只重试一次全参考。参考也失败则报错，绝不拼接两轮结果或改写进度。
4. **只走一步。** Lab 02 参考为 Flatten → Linear(784,256) → ReLU → Dropout(0.2) → Linear(256,10)，CrossEntropyLoss，AdamW(lr=1e-3，沿用默认 weight_decay)。传单批 loader 给 train_one_epoch。forward hook 复制展平行、隐藏层和 logits，criterion hook 记整批损失，参数梯度 hook 记录反传值，optimizer 的 step 前后 hook 克隆参数。检查 train 模式、清梯度→前向→反传→一次 step 顺序。返回前移除 hook，禁止持有计算图。
5. **可比复算。** 保存训练前向入口的 CPU RNG、模型 buffers 和输入。用更新后参数的副本恢复原 buffers、原 RNG 和 train 模式，在 no_grad 下重放同批、同 Dropout 掩码，避免二次修改 BatchNorm。before 等于 loss.batch。用真正更新后的模型执行 evaluate，核对 eval 模式、inference_mode、参数与 buffers 不变。明确「只演示一个验证批」，不报告整轮精度。
6. **其他阶段。** Lab 03 由 03 notebook 提取 _conv_block 和 MiniCIFARCNN，顶层循环由固定单步适配器复现，标 builtin。32×32 RGB，均值 (0.4914,0.4822,0.4465)，标准差 (0.2470,0.2435,0.2616)，AdamW(0.001, weight_decay=1e-4)。V1 按 src 与 solutions 同名 data、models、engine 组件选择，64×64 RGB、ImageNet 标准化，empty/hit/gear/hold 顺序，按训练计数计算 power=0.5 权重，SimpleMuseDashCNN(base_channels=32, dropout=0.25)，AdamW 同上，CPU 禁 AMP，裁剪 1.0，展示裁剪前梯度。缺数据时用 seed 生成分训练/验证的内存 PIL 图库，每类至少 16 张，按类改变几何轮廓、位置和纹理，V1 增加 empty 数量。走相同变换和模型，明确图形不代表真实类别外观。数据齐备时用本地 CIFAR10(download=False) 或配置内 train/val 目录，损坏与缺失分开提示。
7. **资源边界。** trace 与 probe 共用串行调度，CPU 单线程，保存恢复随机状态与线程数。建议独立常驻计算进程，超时销毁并重建，避免错误循环卡住服务器。Lab 02 热请求端到端 P95 目标 ≤500 ms（含 PNG/JSON），响应 ≤512 KiB，冷启动单列，CNN 目标 ≤2 s。均为预算，未实测。切节点零计算请求。

## 4. 前端结构

- 保留 /、/styles.css、/app.js，新增 ES Module 显式列入静态白名单。api 管请求、版本和取消，axis 画顺序及回环，detail 生成六层，charts 用 Canvas 画像素与有符号灰阶热图、SVG 画标尺和柱，source 管源码和探针。删除三 Tab、全局搜索。离线双击 start_viz.bat。
- 状态 `{revision,stage,node,capsule,seed,class_id,trace,expanded,requestId}`。先取 state 立即渲染 focus，再自动请求默认样本。③内选类别或随机、前后步进，固定同一 slot，批次突出一张、淡化其余 63 张。换阶段或重抽即清旧图、取消旧请求，以序号和 revision 拒绝迟到响应。409 重取状态。⑤按需取片段和探针，源码用 textContent。
- 960px 只有单行顶栏、吸顶轴、单节点详情。轴上仅图标、短名、状态点，回环说明放线下。①②③展开，④⑤⑥折叠。③图宽 60% 以上，探针结果替换图后可返回。每层正文默认两行，超出「展开更多」，一屏约 300 字以内，标题/层标题/正文三级，代码等宽。全屏限宽留白。跟随系统深浅色，界面彩色仅 B/C/H/W/类别，配文字和形状，保留真实 RGB 数据原色，尊重减少动画设置。

## 5. 测试计划

|检查|通过条件|
|---|---|
|契约与扫描|三阶段各 10 节点同序，胶囊 6 节点。所有 visual、ref、任务和探针可解析，六层齐全。固定夹具复现 3/6 和 backward 首选，分别补齐训练、验证，覆盖不可达 raise、语法错、shuffle=True、共享任务去重。旧 state 键集、12 探针和静态 MIME 不变。|
|数据与数值|裸 IDX/gz、无 torchvision、坏头、短读、标签越界、缺文件。逐类检查索引和 PNG 像素，0/255 映射 −1/1，展平顺序、无重复、同 seed 重放。独立 PyTorch 单步对照 logits、单张与整批 CE、梯度 L2、热图切片、AdamW 差值及同掩码损失，float32 atol=1e-6、rtol=1e-5。验证无更新，允许负下降量。|
|降级与隔离|混合来源、学习者 step 后抛错、漏 backward、NaN、验证写参、超时、参考失败。重试与全新同种子基线对齐。并发 probe/trace 不串 RNG、hook、权重。两种合成数据均带示意，Lab 02 永不合成。|
|HTTP 安全|只绑定 127.0.0.1，单一 Host 精确匹配 localhost 或 127.0.0.1 和实际端口。拒绝异源 Origin、不启 CORS。检验重复 Host/长度、Transfer-Encoding、非 JSON、无效 UTF-8、非对象、超过 16 KiB。源码原目录 src/solutions/scripts/configs/docs，resolve 后复核目录，拒绝编码穿越、盘符、反斜杠、尾点空格、联接逃逸、伪造 ref 和重复参数。|
|验收|运行 pytest tests/，冷热分开记录 30 次请求 P50/P95 与字节数。离线启动，960px 和全屏深浅色逐条核对无横滚、三块、三层字号、两行、字数、图宽、单焦点和一次呼吸。请学习者追踪一双靴子，解释为何其余 63 张也影响更新，再切验证确认没有 step，最终由本人认可。|

## 6. 风险与异议

- **测试范围需裁决。** 现有 tests/test_viz.py 精确锁定 V2 结构。严格只改 src/viz/ 时保留兼容端点和旧目录，新增检查先作为验收脚本临时运行。建议另行批准在 tests/ 持久化 V3 回归，不削弱旧断言。
- **扫描不等于正确性。** 保留当前 3/6 和参考标注，⑤解释残留占位异常。若希望忽略不可达 raise，需单独修订扫描口径和首屏验收。
- **本地执行有信任前提。** AST 抽定义和子进程超时都不能隔离恶意 Python。只对可信本地仓库启用学习者执行，HTTP 不接受代码、模块、数据路径或权重。真实数据目录联接仅用于固定数据读取，不纳入源码白名单。
- **教学边界。** 强制选批改变自然采样分布，随机初始化的一步不能说明收敛。梯度热图只是一行权重对整批损失的导数，不能解释为该张图片的重要性图。
