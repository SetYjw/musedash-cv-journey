"""One CPU batch, with the actual training forward pass and an isolated replay."""

import base64
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from functools import lru_cache
import gzip
import io
import math
from pathlib import Path
import random
import struct
import zlib
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image, ImageChops, ImageDraw

from .course import SNIPPET_REGISTRY, STAGES, port
from .prober import _exec_nodes, _fresh_module, _glyph, _namespace, _pixels
from .progress import ApiError, CIFAR, check_revision, data_status, fashion_files, stamp, v1_config
from .scanner import _definition, _read_notebook, scan_progress

STAGE = {s["id"]:s for s in STAGES}
CPU = torch.device("cpu")


@lru_cache(2)
def read_idx(files):
    result = []
    try:
        for i, limit in ((0,6000),(2,1000)):
            images,labels = (item[0] for item in files[i:i+2])
            def opened(path):
                return gzip.open(path,"rb") if path.suffix==".gz" else path.open("rb")
            with opened(images) as x, opened(labels) as y:
                magic,count,h,w = struct.unpack(">4I",x.read(16))
                if magic!=2051 or (h,w)!=(28,28) or not limit<=count<=60000:
                    raise ValueError
                if struct.unpack(">2I",y.read(8))!=(2049,count):
                    raise ValueError
                raw = bytearray(x.read(limit*784))
                remaining = (count-limit)*784
                while remaining:
                    block = x.read(min(remaining,1024*1024))
                    if not block:
                        raise ValueError
                    remaining -= len(block)
                ids = y.read(count+1)
                if len(raw)!=limit*784 or x.read(1) or len(ids)!=count or max(ids)>9:
                    raise ValueError
                result.append((torch.frombuffer(raw,dtype=torch.uint8).reshape(limit,28,28),
                               torch.tensor(list(ids[:limit]),dtype=torch.long)))
    except (ValueError,struct.error,OSError,EOFError,zlib.error):
        raise ApiError(422,"data_invalid","Fashion-MNIST 文件损坏，请重新准备完整的图像与标签。") from None
    return result


def _png(image):
    buf = io.BytesIO()
    image.save(buf,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()


def _stats(x):
    return dict(min=x.min().item(),max=x.max().item(),mean=x.float().mean().item())


def _colors(x):
    return dict(**_stats(x),per_channel=[_stats(c) for c in x] if len(x)>1 else None)


def _image(x):
    return Image.fromarray(x.squeeze(0).numpy() if len(x)==1 else x.permute(1,2,0).numpy())


def _synthetic(stage, train, seed):
    rng = random.Random(seed+int(train))
    images, labels = [], []
    for j, name in enumerate(STAGE[stage]["classes"]):
        count = (32 if train and j==0 else 16) if stage=="v1" else (16 if train else 8)
        for _ in range(count):
            if stage=="v1":
                img = ImageChops.offset(_glyph(name),rng.randint(-3,3),rng.randint(-3,3))
            else:
                img = Image.new("RGB",(32,32),(30+j*13,65+j*7,155-j*11))
                draw = ImageDraw.Draw(img)
                center = (rng.randint(13,19),rng.randint(13,19),rng.randint(8,12))
                draw.regular_polygon(center,3+j%5,rotation=j*13,fill=(245,205-j*10,92+j*10))
                if j>=5:
                    draw.ellipse((13,13,18,18),fill="#34425a")
            images.append(img)
            labels.append(j)
    return images, torch.tensor(labels)


def _cifar(root, seed):
    try:
        from torchvision.datasets import CIFAR10
    except ImportError:
        CIFAR10 = None
    if CIFAR10 and (root/CIFAR).is_dir():
        try:
            result = []
            for train,n in ((True,8000),(False,1000)):
                ds = CIFAR10(root/"labs/_lab_data",train=train,download=False)
                result.append(([Image.fromarray(x) for x in ds.data[:n]],torch.tensor(ds.targets[:n])))
            return "real",result
        except Exception:
            raise ApiError(422,"data_invalid","请检查本地 CIFAR-10 文件是否完整。") from None
    return "synthetic",[_synthetic("lab03",train,seed) for train in (True,False)]


class ContractError(Exception):
    pass


def require(condition):
    if not condition:
        raise ContractError


class ComponentError(Exception):
    pass


@contextmanager
def component(slot):
    try:
        yield
    except (ApiError,ComponentError):
        raise
    except Exception as exc:
        code = "contract_violation" if isinstance(exc,ContractError) else "missing_symbol" if isinstance(exc,AttributeError) else "runtime_error"
        raise ComponentError(slot,code) from exc


def _v1_data(root, stack, module, seed):
    cfg, dirs = v1_config(root)
    mode = data_status(root)["v1"]["mode"]
    if mode=="synthetic":
        tmp = Path(stack.enter_context(TemporaryDirectory()))
        dirs = [tmp/"train",tmp/"val"]
        for folder,train in zip(dirs,(True,False)):
            images,labels = _synthetic("v1",train,seed)
            for i,(img,label) in enumerate(zip(images,labels)):
                dest = folder/STAGE["v1"]["classes"][label]
                dest.mkdir(parents=True,exist_ok=True)
                img.save(dest/f"{i:03}.png")
    with component("dataset"):
        cls = module("dataset","data.dataset").MuseDashWindowDataset
        datasets = [cls(path) for path in dirs]
        pairs = []
        for ds in datasets:
            require(len(ds)==len(ds.samples)>0)
            labels = torch.tensor([label for _,label in ds.samples])
            require(labels.min()>=0 and labels.max()<4)
            pairs.append((ds,labels))
    with component("transform"):
        transforms = module("transform","data.transforms")
        ops = [transforms.build_train_transform(64,cfg.get("augmentations")),transforms.build_eval_transform(64)]
    return mode,pairs,ops


def _sample(y,by,value,seed):
    gen = torch.Generator().manual_seed(seed)
    if by=="index":
        if value>=len(y):
            raise ApiError(400,"bad_request","样本下标超出训练集范围。")
        index = value
    else:
        choices = torch.where(y==value)[0] if by=="class" else torch.arange(len(y))
        if not len(choices):
            raise ApiError(422,"data_invalid","训练集中没有这一类别。")
        index = int(choices[torch.randint(len(choices),(1,),generator=gen)])
    remaining = torch.arange(len(y))
    remaining = remaining[remaining!=index]
    others = remaining[torch.randperm(len(remaining),generator=gen)[:63]]
    indices = torch.cat([torch.tensor([index]),others])
    indices = indices[torch.randperm(len(indices),generator=gen)].tolist()
    return index,indices,indices.index(index)


def _data(root,stage,by,value,seed,stack,module):
    gray = stage=="lab02"
    if gray:
        paths = fashion_files(root)
        if not paths:
            raise ApiError(422,"data_missing","请将四个 IDX 文件放入 labs/_lab_data/FashionMNIST/raw。")
        mode, pairs = "real",read_idx(tuple((p,stamp(p)) for p in paths))
        mean,std = [0.5],[0.5]
        names = ["ToTensor()","Normalize(mean=(0.5,), std=(0.5,))"]
    elif stage=="lab03":
        mode,pairs = _cifar(root,seed)
        mean,std = [0.4914,0.4822,0.4465],[0.2470,0.2435,0.2616]
        try:
            from torchvision import transforms as T
            common = [T.ToTensor(),T.Normalize(mean,std)]
            ops = [T.Compose([T.ColorJitter(brightness=.2,contrast=.2),*common]),T.Compose(common)]
        except ImportError:
            ops = [None,None]
        names = ["ColorJitter","ToTensor","Normalize"] if ops[0] else ["ToTensor","Normalize"]
    else:
        mode,pairs,ops = _v1_data(root,stack,module,seed)
        mean,std = [.485,.456,.406],[.229,.224,.225]
        names = [type(op).__name__ for op in getattr(ops[0],"transforms",[ops[0]])]
    labels = pairs[0][1]
    classes = STAGE[stage]["classes"]
    index,indices,pos = _sample(labels,by,value,seed)
    label = int(labels[index])
    counts = labels.bincount(minlength=len(classes)).tolist()
    sample = dict(index=index,label=label,label_name=classes[label],label_en=STAGE[stage]["classes_en"][label],
                  selected_pos=pos,split="train",subset_size=len(labels),class_count_in_subset=counts[label])
    mu,sigma = (torch.tensor(t).reshape(-1,1,1) for t in (mean,std))
    torch.random.default_generator.manual_seed(seed+2)
    batches = []
    for split,(images,targets) in enumerate(pairs):
        ids = indices if not split else list(range(min(64,len(targets))))
        if gray:
            raw = images[ids].unsqueeze(1)
            x = (raw.float()/255-.5)/.5
        else:
            with component("dataset"):
                if stage=="v1":
                    items = [images[i] for i in ids]
                    require(all(isinstance(item[0],Image.Image) and item[1]==targets[i] for i,item in zip(ids,items)))
                    pics = [item[0] for item in items]
                else:
                    pics = [images[i] for i in ids]
                raw = [_pixels(pic).permute(2,0,1) for pic in pics]
            with component("transform"):
                x = torch.stack([ops[split](pic) for pic in pics]) if ops[split] else (torch.stack(raw)/255-mu)/sigma
                side = 64 if stage=="v1" else 32
                require(x.shape==(len(ids),3,side,side) and torch.isfinite(x).all() and x.dtype==torch.float32)
        batches.append((x,targets[ids]))
        if not split:
            original = raw[pos]
    x,y = batches[0]
    preview = (x*sigma+mu).clamp(0,1)
    pixels = (preview*255).round().byte()
    tile = 28 if gray else 32
    sheet = Image.new("L" if gray else "RGB",(tile*8,tile*8))
    for i,pic in enumerate(pixels):
        sheet.paste(_image(pic).resize((tile,tile)),(i%8*tile,i//8*tile))
    if not gray:
        sheet = sheet.quantize(64,dither=Image.Dither.NONE)
    c,h,w = original.shape
    steps = dict(
        raw=dict(shape=[h,w] if gray else [h,w,c],channels=c,height=h,width=w,dtype="uint8",
                 data_url=_png(_image(original)),matrix=original.flatten().tolist() if gray else None,stats=_colors(original)),
        dataset=dict(index=index,label=label,label_name=classes[label],subset_size=len(labels),class_count=counts[label],
                     class_names=classes,return_signature=f"(Tensor{tuple(x.shape[1:])}, int)"),
        transform=dict(ops=names,norm_mean=mean,norm_std=std,unit_stats=_stats(preview[pos]),
                       normalized=dict(shape=list(x.shape[1:]),dtype="float32",stats=_colors(x[pos]),
                                       matrix=x[pos].flatten().tolist() if gray else None),
                       after_preview_url=_png(_image(pixels[pos]))),
        batch=dict(batch_size=len(y),selected_pos=pos,indices=indices,labels=y.tolist(),
                   class_histogram=y.bincount(minlength=len(classes)).tolist(),
                   x_stats=dict(shape=list(x.shape),dtype="float32",**_stats(x)),
                   y_stats=dict(shape=list(y.shape),dtype="int64",min=int(y.min()),max=int(y.max())),
                   sheet=dict(data_url=_png(sheet),cols=8,rows=8,tile_size=tile),
                   sampler_note=f"固定种子无放回选批，当前样本和另外 {len(y)-1} 张图共同参与损失与梯度计算。"))
    return mode,sample,steps,batches,counts,_png(_image(((batches[1][0][0]*sigma+mu)*255).round().clamp(0,255).byte()))

def _definition_from(root, ref, names):
    file = SNIPPET_REGISTRY[ref][0]
    trees,_ = _read_notebook(root/file)
    nodes = [_definition([t.body for t in trees],name) for name in names]
    if names[0]=="_conv_block" and nodes[0] is None:
        nodes.pop(0)
    if None in nodes:
        raise AttributeError
    namespace = _namespace()
    _exec_nodes(nodes,file,namespace)
    return namespace[names[-1]]


def _loader(batch):
    return DataLoader(TensorDataset(*batch),batch_sampler=[list(range(len(batch[1])))],
                      num_workers=0,generator=torch.Generator())


def _cnn_train(model,loader,criterion,optimizer,device):
    model.train()
    for x,y in loader:
        optimizer.zero_grad()
        loss = criterion(model(x),y)
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def _cnn_eval(model,loader,criterion,device):
    model.eval()
    for x,y in loader:
        return None,float((model(x).argmax(1)==y).float().mean())


def _features(model,stage):
    if stage=="lab02":
        return {"flat":model.net[0],"hidden":model.net[2]}
    layers = [model.stage1,model.stage2,model.stage3] if stage=="lab03" else model.features
    return {**{f"stage{i}":layer for i,layer in enumerate(layers,1)},"pool":model.pool}


def _forward(model,stage,features,x,pos):
    result = dict(mode="train",dropout_p=next((m.p for m in model.modules() if isinstance(m,nn.Dropout)),0),
                  mlp=None,cnn=None)
    if stage=="lab02":
        hidden = features["hidden"][pos]
        require(hidden.shape==(256,) and features["flat"].shape==(len(x),784))
        layers = []
        shape = list(x.shape)
        for layer,name,size in zip([0,1,2,4],["Flatten","Linear(1)","ReLU+Dropout","Linear(2)"],[784,256,256,10]):
            out = [len(x),size]
            layers.append(dict(name=name,in_shape=shape,out_shape=out,params=sum(p.numel() for p in model.net[layer].parameters())))
            shape = out
        result.update(arch="mlp",mlp=dict(flat=features["flat"][pos].tolist(),hidden=hidden.tolist(),
                                          active_ratio=float((hidden>0).float().mean()),layers=layers))
    else:
        stages = []
        expected = 3 if stage=="lab03" else 4
        require(len(features)==expected+1)
        for name,values in features.items():
            if name=="pool":
                continue
            side = x.shape[-1]//(2**(len(stages)+1))
            require(values.shape==(len(x),32*2**len(stages),side,side))
            previews = []
            for i,t in enumerate(values[pos,:4]):
                scaled = (t-t.min())/(t.max()-t.min()).clamp_min(1e-12)
                previews.append(dict(channel=i,data_url=_png(Image.fromarray((scaled*255).round().byte().numpy()))))
            stages.append(dict(name=name,shape=list(values.shape),dims=port(name,"BCHW",values.shape)["dims"],
                               stats=_stats(values),channel_previews=previews))
        pool = features["pool"]
        require(pool.shape==(len(x),32*2**(expected-1),1,1))
        result.update(arch="cnn",cnn=dict(stages=stages,pooled_shape=list(pool.shape),pooled_vector=pool[pos].flatten().tolist()))
    return result


def _training(model,train,criterion,optimizer,batch,stage,pos,k):
    x,y = batch
    events,features,grads,saved = [],{},{},{}
    params = dict(model.named_parameters())
    before = {n:p.detach().clone() for n,p in params.items()}
    def pre_forward(m,args):
        require(m.training and torch.equal(args[0],x))
        events.append("forward")
        saved["rng"] = torch.get_rng_state()
        saved["buffers"] = {n:b.clone() for n,b in m.named_buffers()}

    def capture(m,args,out):
        with component("forward"):
            require(isinstance(out,torch.Tensor) and out.shape==(len(x),k) and torch.isfinite(out).all())
            saved["logits"] = out.detach().clone()

    def loss_hook(m,args,out):
        require(torch.equal(args[0],saved["logits"]) and torch.equal(args[1],y))
        require(out.ndim==0 and torch.isfinite(out))
        saved["loss"] = out.item()
        hooks.callback(out.register_hook(lambda g:events.append("backward")).remove)

    def save_feature(name):
        def hook(m,args,out):
            features[name] = out.detach().clone()
        return hook

    def save_grad(name):
        def hook(g):
            grads[name] = g.detach().clone()
        return hook

    def pre_step(opt,args,kwargs):
        events.append("step")
        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values()))
        if stage=="v1":
            require(math.hypot(*(float(p.grad.norm()) for p in params.values()))<=1.00001)

    original_zero = optimizer.zero_grad
    def zero(*args,**kwargs):
        events.append("zero")
        return original_zero(*args,**kwargs)

    with ExitStack() as hooks:
        with component("forward"):
            for name,layer in _features(model,stage).items():
                hooks.callback(layer.register_forward_hook(save_feature(name)).remove)
            hooks.callback(model.register_forward_pre_hook(pre_forward).remove)
            hooks.callback(model.register_forward_hook(capture).remove)
            for name,p in params.items():
                hooks.callback(p.register_hook(save_grad(name)).remove)
        hooks.callback(criterion.register_forward_hook(loss_hook).remove)
        hooks.callback(optimizer.register_step_pre_hook(pre_step).remove)
        hooks.callback(setattr,optimizer,"zero_grad",original_zero)
        optimizer.zero_grad = zero
        try:
            train(model,_loader(batch),criterion,optimizer,CPU)
        except ComponentError:
            raise
        except Exception as exc:
            if events[-1:]==["forward"] and "logits" not in saved:
                raise ComponentError("forward","runtime_error") from exc
            raise
    require(events==["zero","forward","backward","step"] and grads.keys()==params.keys())
    with component("forward"):
        require(all(torch.isfinite(t).all() for t in [*features.values(),*grads.values(),*model.buffers()]))
        forward = _forward(model,stage,features,x,pos)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        replay = deepcopy(model).train()
        for name,b in replay.named_buffers():
            b.copy_(saved["buffers"][name])
        torch.set_rng_state(saved["rng"])
        after = criterion(replay(x),y).item()
    require(math.isfinite(after))
    grad_rows,delta_rows = [],[]
    max_change = -1
    for name,p in params.items():
        g,old,new = grads[name],before[name],p.detach()
        delta = new-old
        require(torch.isfinite(delta).all())
        grad_rows.append(dict(name=name,param_count=g.numel(),l2_norm=g.norm().item(),max_abs=g.abs().max().item()))
        dn,wn = delta.norm().item(),old.norm().item()
        delta_rows.append(dict(name=name,delta_l2=dn,weight_l2=wn,rel_change=dn/max(wn,1e-12)))
        if delta.abs().max().item()>max_change:
            max_change = delta.abs().max().item()
            coord = tuple(int(i) for i in torch.unravel_index(delta.abs().argmax(),delta.shape))
            example = dict(name=name,coord=list(coord),before=float(old[coord]),after=float(new[coord]),delta=float(delta[coord]))
    require(max_change>0)
    total = math.hypot(*(row["l2_norm"] for row in grad_rows))
    name = next(iter(params))
    if stage=="lab02":
        unit = int(features["hidden"][pos].argmax())
        values = grads[name][unit].reshape(28,28)
        label = f"{name}.grad[{unit}].reshape(28, 28)"
        target = f"第 {unit} 号隐藏单元输入权重"
    else:
        unit,values,label,target = 0,grads[name][0,0],name+".grad[0, 0]","首层第一个卷积核的第一个输入通道"
    clip = 1.0 if stage=="v1" else None
    first = dict(param_name=name,unit_index=unit,shape=list(values.shape),slice_label=label,
                 values=values.flatten().tolist(),min=float(values.min()),max=float(values.max()),abs_max=float(values.abs().max()),
                 scope_note=f"整批 {len(x)} 张样本损失对{target}的梯度，不能解释成单图的重要性。")
    backward = dict(grad_clip_norm=clip,pre_clip_total_norm=total,clipped=bool(clip and total>clip),
                    layer_grads=grad_rows,first_layer_grad=first)
    loss = saved["loss"]
    step = dict(optimizer="AdamW(lr=1e-3)" if stage=="lab02" else "AdamW(lr=1e-3, weight_decay=1e-4)",
                loss_before=loss,loss_after=after,loss_delta=after-loss,loss_decrease=loss-after,
                total_delta_norm=math.hypot(*(row["delta_l2"] for row in delta_rows)),layer_deltas=delta_rows,
                example_param=example,replay_note="固定同一批次和随机丢弃掩码复算，单步变化不能代表收敛。")
    return forward,saved["logits"],backward,step


def _evaluate(model,evaluate,criterion,batch,classes,url,stage):
    x,y = batch
    before = [p.detach().clone() for p in [*model.parameters(),*model.buffers()]]
    outputs = []
    def capture(m,args,out):
        require(not m.training and torch.is_inference_mode_enabled() and torch.equal(args[0],x))
        require(out.shape==(len(x),len(classes)) and torch.isfinite(out).all())
        outputs.append(out.detach().clone())
    with ExitStack() as hooks:
        hooks.callback(model.register_forward_hook(capture).remove)
        metrics = evaluate(model,_loader(batch),criterion,CPU)
    require(len(outputs)==1 and all(torch.equal(a,b) for a,b in zip(before,[*model.parameters(),*model.buffers()],strict=True)))
    if stage=="v1":
        loss,acc,f1 = (metrics[name] for name in ("val_loss","val_acc","val_macro_f1"))
    else:
        loss,acc = metrics
        f1 = None
    require(all(math.isfinite(v) for v in (loss,acc,f1) if v is not None))
    require(math.isclose(acc,float((outputs[0].argmax(1)==y).float().mean()),abs_tol=1e-6))
    if stage!="lab03":
        require(math.isclose(loss,criterion(outputs[0],y).item(),abs_tol=1e-6))
    logits = outputs[0][0]
    label,pred = int(y[0]),int(logits.argmax())
    return dict(split="val",batch_size=len(y),val_loss=loss,val_acc=acc,val_macro_f1=f1,
                params_unchanged=True,buffers_unchanged=True,
                sample=dict(index=0,label=label,label_name=classes[label],pred_label=pred,pred_name=classes[pred],
                            data_url=url,logits=logits.tolist(),probs=logits.softmax(0).tolist()),
                note=f"仅演示独立验证集前 {len(y)} 张，参数和运行统计量保持不变。")

GROUPS = {"forward":("forward","logits"),"backward":("backward","step")}
REASONS = {"todo":"任务尚未填写","incomplete":"任务尚未完成","runtime_error":"运行时出现异常",
           "contract_violation":"计算结果未通过形状、数值或步骤检查","missing_symbol":"找不到需要的定义"}


def _origin(impl,code=None):
    return dict(impl=impl,source=impl,reason_code=code,reason=REASONS[code]+"，使用参考实现。" if code else None)


def _origins(root,stage):
    tasks = scan_progress(root)["node_status"]
    bindings = STAGE[stage]["bindings"]
    origins = {}
    for slot,binding in bindings.items():
        if slot in origins:
            continue
        group = GROUPS.get(slot,(slot,))
        ids = [task for key in group for task in bindings[key]["progress_ids"]]
        states = {tasks[t]["status"] for t in ids}
        if not states or states=={"ready"}:
            impl = "builtin" if stage=="lab03" and slot in ("loss","backward","evaluate") else "repo"
            origin = _origin(impl)
        elif states=={"completed"}:
            origin = _origin("learner")
        else:
            origin = _origin("reference","todo" if states=={"upcoming"} else "incomplete")
        for key in group:
            origins[key] = origin
    origins["batch"]["reason"] = "固定种子教学选批，保证包含选中的样本。"
    return origins


def _attempt(root,stage,by,value,seed,origins,stack):
    def learner(slot):
        return origins[slot]["impl"]=="learner"

    def module(slot,name):
        prefix = "src." if learner(slot) else "solutions."
        return stack.enter_context(_fresh_module(root,prefix+name))

    def notebook(slot,ref,*names):
        return _definition_from(root,("" if learner(slot) else "sol.")+stage+"."+ref,names)

    mode,sample,steps,batches,counts,val_url = _data(root,stage,by,value,seed,stack,module)
    step_rng = torch.get_rng_state()
    classes = STAGE[stage]["classes"]
    k = len(classes)
    pos,label = sample["selected_pos"],sample["label"]
    with component("forward"):
        torch.random.default_generator.manual_seed(seed+1)
        if stage=="lab02":
            model = notebook("forward","mlp","SimpleMLP")()
        elif stage=="lab03":
            model = notebook("forward","cnn","_conv_block","MiniCIFARCNN")()
        else:
            model = module("forward","models.simple_cnn").SimpleMuseDashCNN()
        optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01 if stage=="lab02" else .0001)
    with component("loss"):
        weights = None
        if stage=="v1":
            weights = module("loss","data.dataset").compute_class_weights(counts,power=.5)
            require(weights.shape==(k,) and torch.isfinite(weights).all() and (weights>=0).all() and weights.sum()>0)
        criterion = nn.CrossEntropyLoss(weight=weights)
    with component("backward"):
        if stage=="lab02":
            train = notebook("backward","train_fn","train_one_epoch")
        elif stage=="lab03":
            train = _cnn_train
        else:
            train = module("backward","engine.trainer").train_one_epoch
        torch.set_rng_state(step_rng)
        forward,logits,backward,step = _training(model,train,criterion,optimizer,batches[0],stage,pos,k)
    with component("evaluate"):
        if stage=="lab02":
            evaluate = notebook("evaluate","eval_fn","evaluate")
        elif stage=="lab03":
            evaluate = _cnn_eval
        else:
            evaluate = module("evaluate","engine.trainer").evaluate_one_epoch
        steps["evaluate"] = _evaluate(model,evaluate,criterion,batches[1],classes,val_url,stage)
    row = logits[pos]
    probs = row.softmax(0)
    pred = int(row.argmax())
    sample_loss = -row.log_softmax(0)[label].item()
    steps.update(forward=forward,backward=backward,step=step,
                 logits=dict(batch_shape=list(logits.shape),dtype="float32",batch_stats=_stats(logits),
                             values=row.tolist(),probs=probs.tolist(),true_label=label,pred_label=pred,
                             correct=pred==label,class_names=classes,note=f"模型随机初始化，均匀猜测时每类概率为 1/{k}。"),
                 loss=dict(criterion="CrossEntropyLoss",batch_loss=step["loss_before"],sample_loss=sample_loss,
                           sample_weighted_loss=None if weights is None else sample_loss*weights[label].item(),
                           true_prob=probs[label].item(),ln_k=math.log(k),class_weights=None if weights is None else weights.tolist()))
    return mode,sample,{key:steps[key] for key in origins}


@lru_cache(32)
def _trace(root,stage,by,value,seed,rev):
    start = perf_counter()
    origins = _origins(root,stage)
    while True:
        try:
            with ExitStack() as stack:
                mode,sample,steps = _attempt(root,stage,by,value,seed,origins,stack)
            break
        except ApiError:
            raise
        except Exception as exc:
            slot,code = exc.args if isinstance(exc,ComponentError) else (None,"runtime_error")
            if slot and origins[slot]["impl"]=="learner":
                fallback = GROUPS.get(slot,(slot,))
            else:
                fallback = [s for s,v in origins.items() if v["impl"]=="learner"]
            if not fallback:
                raise ApiError(422,"trace_failed","无法完成单步追踪，请检查本地数据和参考实现。") from exc
            for key in fallback:
                origins[key] = _origin("reference",code)
    refs = [s for s,v in origins.items() if v["impl"]=="reference"]
    return dict(schema_version=3,stage=stage,revision=rev,data_mode=mode,seed=seed,model_state="random_init",
                elapsed_ms=round((perf_counter()-start)*1000,2),origins=origins,sample=sample,steps=steps,
                summary_badges=dict(has_reference_fallback=bool(refs),reference_slots=refs,is_synthetic_data=mode=="synthetic"))


def trace(project_root,request):
    root = Path(project_root).resolve()
    stage,pick,seed = request.get("stage"),request.get("pick"),request.get("seed",42)
    invalid = ApiError(400,"bad_request","请检查阶段、抽样方式、样本编号和随机种子。")
    if not isinstance(pick,dict) or not isinstance(stage,str) or stage not in STAGE:
        raise invalid
    if request.keys()-{"stage","pick","seed","revision"} or pick.keys()-{"by","value"}:
        raise ApiError(400,"unknown_field","请求含有未知字段。")
    if set(pick)!={"by","value"} or type(seed) is not int or not 0<=seed<=2147483647:
        raise invalid
    by,value = pick["by"],pick["value"]
    if by not in ("class","index","random") or not isinstance(request.get("revision",""),str):
        raise invalid
    if by=="random":
        if value is not None:
            raise invalid
    elif type(value) is not int or value<0 or (by=="class" and value>=len(STAGE[stage]["classes"])):
        raise invalid
    rev = check_revision(root,request.get("revision"))
    with torch.random.fork_rng(devices=[]),ExitStack() as stack:
        threads = torch.get_num_threads()
        if threads!=1:
            torch.set_num_threads(1)
            stack.callback(torch.set_num_threads,threads)
        result = _trace(root,stage,by,value,seed,rev)
    check_revision(root,rev)
    return result
