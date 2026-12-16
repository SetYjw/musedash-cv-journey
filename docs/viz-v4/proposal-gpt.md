# 教学台 V4 提案 · 从空文件写到第一次验证

## 1. 信息架构｜同一份程序，两种阅读顺序

**主角是一份能从头读到尾、能在本地跑通的训练程序。** 文件按写作顺序排，顶部按执行顺序导航。每个步骤只保存源码锚点。比如先定义 `train_one_epoch`，运行到 epoch 循环才调用它，点「训练」先落在调用行，再点函数名进入函数体，顶部保留「回到第 1 轮」。同一个函数不复制到多个步骤。

- 首开沿用 V3 的阶段选择，当前先读 Lab 02。左边看到入口里数据如何交给模型，右边先问「一件衣服怎样变成一个类别编号？」并放一张带真值的样本。入口之前的定义仍可向上读。另有一句「接着写 Lab 03 的图像变换」，点一次直达 `train_tf`。明确区分复习位置与作业进度。
- 常驻五站 **准备数据 → 建模型 → 训练一批 ↻ → 验证 → 记录结果**。训练内再选取批、前向、损失、反传、更新。标明「每批」「每轮」边界，验证从更新后的模型另取验证集，记录后回到下一轮。点站自动定位关键行、切换右侧解释，同时保留所选样本；读到另一段只更新当前站，不抢滚动。
- 点 `loss` 时，右边立即回答「这一批错了多少？」并显示一个数。点「怎么算」回到得分和标签，点「接下来」到 `backward()`。看图、看解释、做题共用右栏。Lab 01 和实机推理从阶段菜单进入，替换五站，返回恢复原文件、行、变量和样本。

## 2. 如何教会独立写脚本

**从调用处教接口，从变量教因果。** 参考程序覆盖导入、设备、数据划分、变换、加载、模型、损失、优化器、训练、验证、指标和入口。每个绑定名含形参、解包项、循环计数、累加器、属性和导入别名都有一句用途及定义、读写位置。张量加维度语义、dtype、设备、值域或约束；普通对象讲类型、生命周期与可变状态。函数和实际用到的库调用讲签名、实参与形参、返回与解包、调用时机、副作用、一个有后果的错法。相同 API 共用说明，变量仍按作用域分开。只解释程序实际走到的接口，不铺开库手册。

例如 Lab 02 中点 `criterion(logits, labels)`，右栏先显示以下三行，可逐项跳转。

> 从哪来　`train_ds[i]` 给一张图和整数类号。加载器拼批，`train_loader` 传给 `loader`，解包后把 `labels` 搬到模型所在设备。  
> 这一行　每行 10 个未归一化得分，配一个 0–9 的类号。float32 [B,10] 和 int64 [B] 得到标量平均损失。先做 softmax 会让交叉熵把概率再当得分。  
> 到哪去　`loss.backward()` 把梯度累到参数上，优化器读取梯度更新同一组参数。`loss.item() * bs` 则只记账，提前取成 Python 数就不能反传。

沿线只画「上游 → 当前 → 下游」，多用途列出动词，点开一条再走。区分值传递与状态改变，例如 `optimizer.step()` 改参数，不能把返回值赋给模型。显示符号 B 和本批实值，末批按实际人数计，Lab 02 的 6000 张按 64 分，最后 48 张。验证单讲 `eval()` 改 Dropout 行为、`inference_mode()` 停止记录梯度，两者各管一件事。

|阶段|写作任务与迁移检查|
|---|---|
|Lab 02|在 `src/viz/examples/lab02.py` 整理 solution 主实验，保留函数签名、6000/1000、五轮、MLP 与 history，省去绘图和过拟合支线。先从空文件写出一轮，能解释为什么验证没有 optimizer。|
|Lab 03|同目录 `lab03.py` 保留 Notebook 内联训练与验证，8000/1000、六轮。高亮变动处，训练有 ColorJitter，验证没有。沿 [B,3,32,32] 走三次池化至 [B,128,4,4] 再池化到 1×1、分类。合上答案写出替换部分并检查输出仍是 [B,10]。|
|V1|直接读 `scripts/train.py --use-solution` 对应的入口和 solutions 模块，点击 `mods` 中的键跨文件进入实现。串起类别顺序、计数→权重→四类 CE、训练二元组与验证多出的路径、AMP 分支、指标→最佳与最近断点。练习从配置重写最小入口，能说明每轮何时验证、保存及恢复哪些状态。|

两个新脚本从仓库根目录运行，路径基于脚本位置，默认不下载；缺数据时明确列出所需目录。合成数据仅用于旁边的单步演示。提供可选「自己写」：先遮一行并保留输入输出，再只留函数签名，最后只给验收条件，在 VS Code 空文件完成。按需揭示参考和反例，自查一批形状、有限损失、训练后参数变化、验证前后参数不变。页面不收作业、不执行输入、不把看过答案算作完成。

## 3. 布局｜保证代码始终在首屏

以 960×720 为基准，外边距各 20，栏间距 16，主体 548 + 356。上方两行共约 96px。主体占剩余高度，只有代码和解释各自内部滚动，切站时目标行进入代码窗上三分之一，短函数连同调用上下文一起可见。

~~~text
Lab 02 ▾    一轮训练如何完成                    接着写 Lab 03 →
准备数据     建模型     训练一批 ↻     验证     记录结果
lab02.py › train_one_epoch   [参考 | 我的代码]   损失是怎么算的？
  optimizer.zero_grad()                       logits [64,10]
  logits = model(images)                      labels [64]
▸ loss = criterion(logits, labels)             ↓ 这批的平均损失
  loss.backward()                             …一句解释…
  optimizer.step()                            [看这批] [自己写]
~~~

- 代码 15px、行高 23px，长行软换行保留原行号。只突出一行和选中的同名引用。右侧一个问题、一幅图或一段推导、最多两个主要动作。更多内容原位替换，返回键恢复。全屏居中限宽，窄于 800px 改下半区可收起解释，代码保留至少半个工作区。明暗主题共用 B/C/H/W/K 语义色，辅以字母、下划线与键盘焦点。
- 默认参考。切「我的代码」只替换代码窗，按函数、调用或赋值定位已保存的单元或符号。比如参考的 `images, labels` 对应本人的 `x, y`，用同一循环解包位置映射。只在唯一匹配时高亮；未写显示原 TODO，找不到就说「没找到这段，回到参考」，不猜行号。共享入口只显示一份。切回保留选点。
- 我的代码下收起数值图，保留接口约定与静态解释；「看参考演算」显式切回。不会把参考值贴在个人实现旁。样本缺失只影响图，源码先可读。不显示来源徽章、悬停提示或运行播报。

## 4. 胶囊｜一次解释一个现象

Lab 01 用「像素为何要换轴」「预测为何全是零」「梯度为何会相加」三个问题。像素用同一彩色点在 NHWC 与 NCHW 的位置对照。后两个问题用不同实验，数字由后端返回，随当前行替换。

1. **预测为何全是零？** 画 128 个目标点和水平预测线。探针里的 x 等距取自 [−2,2]，目标是 3.5x−1.2。初始 w、b 都为 0，所以 x 再大，xw+b 仍为 0。选 x=2，目标 5.8，预测 0。点「算误差」展示这一点的平方误差与全批均值的区别。
2. **−9.48 是什么？** 在均方误差曲线上标当前点，固定 b，斜率 `mean(2*(预测−目标)*x) ≈ −9.4803`。此处稍增 w，损失会下降。点「走一步」展开 `w = 0 − 0.05 × (−9.4803) ≈ 0.4740`，同时 b 从 0 到 −0.12。重算预测线与损失，再清梯度。强调这是手写 SGD，AdamW 不套这条算式。
3. **为什么第二次是 6？** 换到一个数 d=1，每次重新算 `3*d` 再反传，本次贡献始终是 3。先让人猜，再按「不清」看到已有 3 加本次 3 得 6，按「清零再算」看到 0 加 3 得 3。累加的是 d.grad，d 没变。回链训练脚本的 `zero_grad()`。

实机推理分两问。「一帧怎么得到两行得分？」在合成帧上选上/下轨，连到 96×96 裁块、BGR→RGB、[2,3,64,64]、[2,4] 和该轨概率。直说「模型还没训练，猜错很正常」。「持续出现 hold 会每帧按一次吗？」逐帧列预设输入、控制器记忆、实际动作与原因，可单步回放。明确这组输入是预设的，不能接在随机预测后冒充实测。只模拟，不截屏、不发键。

## 5. 后端契约与删除清单

均为拟议 V4。成功响应统一带 `schema_version:4` 和 `revision:string`，以下示例省略公共字段。首取 progress，其余请求必传该版本。只允许下表参数，GET 用查询串，POST 用 JSON 对象。

|路由|输入 → 输出|
|---|---|
|GET /api/progress|无 → `{focus:{stage,step},next_task:{stage,step,task_id}或null,tasks,data_status,warnings,residual_placeholders}`。沿用扫描结果，当前 focus=lab02/prep，next_task=lab03/transform/cifar_transforms。|
|GET /api/course|revision → `{dim_roles,stages:[{id,title,entry,steps,documents,symbols,exercises}]}`。stage 为 lab02、lab03、v1、lab01、live。仅元数据，不含整本 Notebook。|
|新增 GET /api/code|revision, stage, step, mode=reference或learner → `{doc,file,cell,start_line,text,focus,occurrences,todo_lines,status}`。参考返回完整注册文件；个人返回对应单元或符号。status=ok、stub、unmapped；无映射时 text 为空、focus=null。|
|POST /api/trace|例如 `{"stage":"lab02","pick":{"by":"index","value":0},"seed":42,"revision":"a123456789bc"}` → `{stage,seed,data_mode,model_state,sample,steps}`。仅三个训练阶段。沿用 V3 class/index/random、范围校验、十个 steps 的数据与图像字段。只跑参考，CPU 随机初始化、训练一批再验证一批。|
|POST /api/probe|revision, probe_id → `{probe_id,frames:[{id,values,images}]}`。只留 lab01_preprocess、lab01_autograd、v1_live_perception、v1_live_controller。values 为该帧具名数据，images 为 PNG data URL 数组。|
|删除 GET /api/snippet|旧 ref 参数与旧版响应不兼容，返回 404。无任意路径、上传或执行接口。|

**内容示例**（lab02 数组各摘一项，引用在完整同阶段表内解析）：

~~~json
{
  "entry":"prep",
  "documents":[{"id":"main","title":"lab02.py"}],
  "steps":[{"id":"loss","parent":"train","title":"计算损失","doc":"main","anchor":"train.loss","tasks":["train_loop"],"trace":"loss","probe":null,"question":"这一批错了多少？","default_symbol":"train.loss"}],
  "symbols":[{"id":"train.loss","name":"loss","kind":"value","scope":"train_one_epoch","defined":"train.loss","inputs":["train.logits","train.labels","main.criterion"],"uses":[{"at":"train.backward","why":"计算梯度"},{"at":"train.sum","why":"累计总损失"}],"type":"Tensor","shape":[],"dtype":"float32","device":"device","constraint":"非负","why":"把一批误差归成一个数","mistake":"提前 item 会断开计算图","signature":null}],
  "exercises":[{"step":"loss","hide":["train.loss"],"prompt":"从得分和标签写出标量损失","checks":["直接传 logits","标签为 int64 [B]"]}]
}
~~~

- steps 按展示顺序排列，parent=null 为主站，子站可直接寻址。每个可跳转 anchor 唯一映射到一个 step，例如 train.loss → loss，细节只在所在站展开。trace 指向旧十槽之一或 null，probe 为 `{probe_id,frame}` 或 null。symbol 的 defined、uses.at 指向锚点，inputs 指向符号。kind=value/function/module；非张量 shape、dtype、device 可空，标量用 []。调用用 signature=`{call,args:[{param,from}],returns:[符号ID],effects:[文字]}`，from 是实参符号 ID 或字面量说明。
- 服务端先由 step 解析 anchor，再查私有注册表，示例：`(lab02,train.loss,reference) → (examples/lab02.py,train_one_epoch,Assign:loss)`，learner 对应 LAB02 同名函数，单元 11 仅作提示。先按作用域找唯一 AST 节点，再取源码区间，禁止靠字符串全文替换。code 响应示例片段 `{"doc":"main","cell":null,"start_line":1,"focus":[24,0,24,36],"occurrences":[{"symbol":"train.loss","span":[24,8,24,12],"role":"write"}],"todo_lines":[],"status":"ok"}`。示意坐标相对 text，行从 1、列从 0，末端不含，AST 字节列转 JS UTF-16；cell、start_line 为原文件一基位置。role=read/write/call。前端用文本节点渲染。
- 探针帧约定：像素 `layout{before_shape,after_shape,index_in,index_out,rgb_in,rgb_out}`；回归 `fit{x,y,w,b,lr,pred,loss,dw,db,w1,b1,pred1,loss1}`，向量压成 128 项，余为数；另帧 `{"id":"accumulate","values":{"first":3,"added":3,"kept":6,"cleared":3},"images":[]}`。视觉 `lanes{boxes,batch_shape,classes,logits,probs}` 按上、下排序，图为整帧和两裁块；控制 `timeline{rows:[{timestamp_ms,upper,lower,state_before,state_after,actions,reason}]}`，由实际控制器回放取得。解释模板归课程，数字只取计算结果。
- revision 覆盖注册源码、新脚本、配置与数据文件戳，计算前后校验。409 清缓存重取进度并重定位一次，前端按请求序号丢弃迟到响应。保留计算锁和版本化缓存。错误统一 `{code,error}`，400 参数、403 越界、404 未注册、409 版本过期、422 数据或计算失败、503 忙。缺 CIFAR/V1 用合成并在图旁写「用模拟图片看形状」；损坏数据报错。单步值不填充整轮指标或断点。

**模块边界**

- `course.py` 保留路径、28 任务、维度和类别，换掉 SLOTS/NODES/APIS 六层内容。新增 `sources.py` 管私有映射、AST 区间和 code，移除 `progress.get_snippet` 和旧 SNIPPET_REGISTRY。保留 scanner 判定、不可达提示和 progress 版本逻辑，进度映射到 step。
- `tracer.py` 保留取样、图像、梯度与参数差值，改从两个教学脚本和 V1 solutions 取参考定义，去掉个人执行、混合回退、origins 和 summary_badges。Lab 03 内联循环用同一批对照测试。V1 按配置核对优化器及权重，CPU 未走 AMP 时只讲代码。替换 tracer 对旧片段和 prober 私有加载器的依赖后，再删 `prober.py` 八个训练探针及自动选源、通用柱图和摘要卡。
- `server.py` 保留本机限制、静态白名单和严格解析。替换 web 的 axis、detail、trace_bar、probe_view，重写 app/store/api 与布局，保留 shape、主题变量及十槽图形渲染器，更新 views 注册。零构建，无 CDN。

## 6. 测试与验收

1. 先在 `tests/test_viz.py` 固定契约。遍历所有 stage、锚点、符号、题目和图绑定，无悬空引用；参考脚本 AST 逐作用域核对绑定和调用覆盖。插入单元、改名、同名变量、中文列、TODO、不可达 raise 均有夹具。Lab 02 训练/验证分别判定，当前 6/6，下一项 Lab 03 transform。
2. 用小型离线夹具跑两个脚本各一轮及 V1 参考训练/验证，检查末批、类别权重、参数变化、验证不更新及 history。固定种子对照 trace 与脚本同批结果，验证真实 Fashion 与缺数据分支。复算 dw 误差 <1e−4、更新后 MSE 降低、两分支 6/3、两轨概率各和为 1、回放动作逐帧相等。个人文件放置执行即失败的哨兵，浏览与演算均不得触发。
3. HTTP 回归覆盖 Host/Origin、重复键、NaN/Infinity、未知字段、布尔冒充整数、超长体、路径穿越、符号链接逃逸、旧版本、并发和错误脱敏。跑 `pytest tests/`，仅简报指定的 smoke 脚手架 TODO 例外，逐项报告。
4. 人工验收 960×720、960×540、全屏，深浅色及键盘各走一次。每站一次点击可见目标行，页面滚动量为零，双栏不遮挡，无整页横滚；快速切站不会串图，离线无外联。让学习者关闭答案，从空文件写到一轮验证，再换 CNN，能指出标签来源、梯度去向及验证不更新的原因。此项需真人验证，不能由单测代签。

## 7. 风险与待裁决

- **总负责人**：建议接受 V4 取消 V3 自动运行个人代码及八个重复训练探针。代价是不能直接对比个人数值；如果必须保留，应单独设计显式运行与错误边界。
- **学习者**：建议首开复习 Lab 02 入口，一键续写 Lab 03。若主要用途是每天接着写，可将 next_task 改成默认落点。默写先用遮盖与自查，是否需要自动判题另议。
- **内容维护**：两份脚本可能与 Notebook 漂移。以 solution 主实验做同批回归，允许离线路径和入口包装差异。V1 直接读多文件，首版覆盖默认训练路径，其他模型、远程日志及同步只给调用说明。请总负责人确认这一讲解深度。
