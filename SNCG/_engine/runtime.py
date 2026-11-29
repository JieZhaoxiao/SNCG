"""Batch-local asset loading and persistent scientific outputs."""
import collections,csv,hashlib,json,os,time,tempfile,threading
from pathlib import Path
import numpy as np
import torch
import torchvision
from torchvision import models,transforms
from PIL import Image
import timm
from .runtime_compat import load_checkpoint, adapt_checkpoint_keys, retain_matching_swin_buffers

MODEL_NAMES=["resnet50","inception_v3","convnext_tiny","vgg16","densenet121","vit_base_patch16_224",
             "swin_tiny_patch4_window7_224","pit_b_224","cait_s24_224","visformer_small"]
COLUMNS=["Res-50","Inc-v3","ConvNeXt-T","VGG-16","Dense-121","ViT-B","Swin-T","PiT-B","CaiT-S24","Visformer-S"]


def digest(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for v in iter(lambda:f.read(8*1024*1024),b""):h.update(v)
    return h.hexdigest()


def hash_obj(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def read(p,default=None):
    p=Path(p)
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else default


_ATOMIC_LOCK=threading.RLock()


def atomic(p,x):
    with _ATOMIC_LOCK:
        return _atomic_write(p,x)


def _atomic_write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    # Distinct temp files also protect concurrent image heartbeat callbacks.
    payload=json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    fd,name=tempfile.mkstemp(prefix=p.name+".",suffix=".tmp",dir=p.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            f.write(payload);f.flush();os.fsync(f.fileno())
        os.replace(name,p)
    finally:
        if os.path.exists(name):os.unlink(name)


def slug(x):
    return x.lower().replace("-", "")


def numerics():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (None, ":4096:8"):
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG differs from numeric protocol")
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    # Original spatial kernels can have nondeterministic CUDA backward.
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    # No explicit seed, environment RNG override, or seed-repeat loop.


class Preprocess(torch.nn.Module):
    def __init__(self,meta):
        super().__init__()
        mode=getattr(transforms.InterpolationMode,meta["interpolation"].upper())
        if meta.get("crop",False):raise ValueError("undeclared crop pipeline")
        self.resize=transforms.Resize(meta["size"],interpolation=mode,antialias=meta["antialias"])
        self.normalize=transforms.Normalize(meta["mean"],meta["std"])

    def forward(self,x):return self.normalize(self.resize(x))


def load_model(root,name,device):
    meta=read(Path(root)/"protocol/weights.json")[name]
    if name in MODEL_NAMES[:5]:m=getattr(models,name)(weights=None,**meta["construct_kwargs"])
    else:m=timm.create_model(name,pretrained=False,**meta["construct_kwargs"])
    state=load_checkpoint(torch,meta["path"])
    retained_buffers=retain_matching_swin_buffers(m,state,name,torch)
    state,key_mapping=adapt_checkpoint_keys(state,m.state_dict().keys(),name)
    m.load_state_dict(state,strict=True)
    if key_mapping or retained_buffers:
        atomic(Path(root)/'state/model_key_mappings'/(name+'.json'),
               {'model':name,'checkpoint_sha256':meta['checkpoint_sha256'],
                'renamed_keys':key_mapping,'tensor_values_unchanged':True,
                'retained_checkpoint_buffers':retained_buffers,
                'strict_complete_key_set':True,'timm':timm.__version__})
    for p in m.parameters():p.requires_grad_(False)
    m.eval()
    return torch.nn.Sequential(Preprocess(meta["preprocess"]),m).to(device).eval()


def clean_array(root,record):
    data=Path(read(Path(root)/"protocol/paths.json")["data_root"])
    with Image.open(data/"images"/record["filename"]) as im:
        arr=np.array(im.resize((224,224),Image.Resampling.BICUBIC).convert("RGB"))
    if hashlib.sha256(arr.tobytes()).hexdigest()!=record["pixels_sha256"]:
        raise ValueError("canonical image hash mismatch")
    return arr


def tensor(arr,device):
    return torch.from_numpy(arr.astype(np.float32)/255).permute(2,0,1).unsqueeze(0).to(device)


def save_png(path,adv,clean):
    a=adv.detach().squeeze(0).permute(1,2,0).cpu().numpy()
    if not np.isfinite(a).all():raise FloatingPointError("nonfinite PNG input")
    q=np.rint(np.clip(a,0,1)*255).astype(np.int32)
    x=clean.astype(np.int32)
    q=np.maximum(np.minimum(q,np.minimum(x+16,255)),np.maximum(x-16,0)).astype(np.uint8)
    if np.abs(q.astype(np.int16)-x).max()>16:raise ValueError("PNG budget")
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    Image.fromarray(q).save(tmp,format="PNG");os.replace(tmp,path)
    with Image.open(path) as im:back=np.array(im.convert("RGB"))
    if not np.array_equal(back,q):raise ValueError("PNG reload mismatch")
    return digest(path),int(np.abs(q.astype(np.int16)-x).max())

