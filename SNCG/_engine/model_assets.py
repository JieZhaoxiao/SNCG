"""Explicit local model loading; preserve special source-model definitions."""
import contextlib,copy,importlib,inspect,os,socket
from pathlib import Path
from .common import read,sha

@contextlib.contextmanager
def offline_loaders(root,torch):
    original_connect=socket.socket.connect;original_load=torch.load
    def denied(*a,**kw):raise FileNotFoundError('Unresolved local asset: network loading disabled')
    def load(*a,**kw):
        kw.setdefault('weights_only',False);return original_load(*a,**kw)
    socket.socket.connect=denied;torch.load=load
    try:yield
    finally:socket.socket.connect=original_connect;torch.load=original_load

def explicit(root,name,device):
    import torch
    from .runtime import load_model
    from torchvision import models
    from .runtime import Preprocess
    meta=read(Path(root)/'protocol/weights.json')[name]
    if sha(meta['path'])!=meta['checkpoint_sha256']:raise ValueError('Changed model checkpoint: '+name)
    if name in ('mobilenet_v2','densenet161','resnet101'):
        m=getattr(models,name)(weights=None);state=torch.load(meta['path'],map_location='cpu',weights_only=False);m.load_state_dict(state,strict=True)
        return torch.nn.Sequential(Preprocess(meta['preprocess']),m).to(device).eval().requires_grad_(False)
    return load_model(Path(root),name,device)

def source_model(root,case,device):
    import torch
    from .runtime import Preprocess
    from transferattack.utils import EnsembleModel
    special=read(Path(root)/'protocol/special_assets.json')
    def load(name):return explicit(root,name,device)
    method=case['method']
    if method in special['checkpoint_dirs']:
        folder=Path(special['checkpoint_dirs'][method])
        for p,h in special['files'].items():
            if Path(p).is_relative_to(folder) and sha(p)!=h:raise ValueError('Changed special source checkpoint: '+p)
    if method=='odi':
        for p,h in read(Path(root)/'protocol/odi_assets.json').items():
            if sha(p)!=h:raise ValueError('Changed ODI mesh/texture: '+p)
    if method in ('ens','svre','adaea','cwa','smer'):
        model=EnsembleModel([load(n) for n in case['source_models']])
    elif method=='ghost':
        from transferattack.model_related.ghost import support_models
        meta=read(Path(root)/'protocol/weights.json')['resnet101']
        net=support_models['resnet101'](weights=None)
        state=torch.load(meta['path'],map_location='cpu',weights_only=False)
        net.load_state_dict(state,strict=True)
        model=torch.nn.Sequential(Preprocess(meta['preprocess']),net).to(device)
    elif method=='lgv':
        from transferattack.ensemble.lgv import LightEnsemble
        from torchvision.models import resnet50
        meta=read(Path(root)/'protocol/weights.json')['resnet50'];nets=[]
        files=special['lgv_files']
        if not files:raise FileNotFoundError('LGV official seed0 checkpoint pool missing')
        for p in files:
            net=resnet50(weights=None);state=torch.load(p,map_location='cpu',weights_only=False)
            net.load_state_dict(state['state_dict'],strict=True)
            nets.append(torch.nn.Sequential(Preprocess(meta['preprocess']),net).to(device))
        model=LightEnsemble(nets,order='shuffle',n_grad=1)
    elif method=='mba':
        # Preserve the official 20-model sampling mechanism and its wrap_model.
        from transferattack.ensemble.mba import MBA
        obj=object.__new__(MBA);obj.checkpoint_path=special['checkpoint_dirs']['mba'];obj.source_model_path='resnet50_morebayesian_attack.pt'
        model=MBA.load_model(obj,'resnet50')
    else:model=load(case['source_models'][0])
    if hasattr(model,'models') and isinstance(model.models,list):model.models=torch.nn.ModuleList(model.models)
    model.to(device).eval().requires_grad_(False)
    proof={'source_models':case['source_models'],'special_source':method if method in ('ghost','lgv','mba') else None,'weights':{n:read(Path(root)/'protocol/weights.json')[n]['checkpoint_sha256'] for n in case['source_models']},'special_assets_signature':special['signature']}
    if method in ('lgv','mba'):
        proof['weights']={p:h for p,h in special['files'].items() if Path(p).is_relative_to(Path(special['checkpoint_dirs'][method]))}
        proof['ordinary_R50_is_exact_source']=False
    if method=='pam':proof['semantic_predictor']=read(Path(root)/'state/completed'/('pam__'+case['source']+'__aux.json'))
    return model,proof,load
