"""Public composition interface over the frozen main-experiment integration."""
import copy,json,tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent;REPO=HERE.parent
_REPAIRS_INSTALLED=False
MODEL_IDS={'Res-50':'resnet50','Dense-121':'densenet121','ViT-B':'vit_base_patch16_224','PiT-B':'pit_b_224'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def _repairs():
    global _REPAIRS_INSTALLED
    if _REPAIRS_INSTALLED:return
    from ._engine import adapters,adapter_scope_patch,integer_size_patch,l2t_checkpoint_patch
    original=adapters.patched_parent
    def repaired(root,case):
        parent,proof=original(root,case)
        if case['method']=='aitl':
            import sys
            adapter_scope_patch.restore_helper(sys.modules[parent.__module__],proof['upstream_file'])
        if case['method']=='l2t':
            integer_size_patch.repair_parent(parent,proof['upstream_file'],'l2t')
            l2t_checkpoint_patch.repair_parent(parent,case['arm']=='ours',16)
        return parent,proof
    adapters.patched_parent=repaired;_REPAIRS_INSTALLED=True

class GuidedAttack:
    """Keep the base attack's views/estimator; compose guidance and the update.

    Example: SNCG.wrap('pgn', frozen_model)(images, labels, candidate_ids).
    candidate_ids is an independent [B,10] integer tensor for the input batch.
    It must come from clean-image API preparation and stay fixed across steps.
    The source model must include exactly the paper's input preprocessing.
    """
    def __init__(self,attack,model,source='resnet50',variant='ours',asset_paths=None,load_model=None,**native_parameters):
        import sys,torch
        sys.path.insert(0,str(REPO/'TransferAttack'))
        if hasattr(model,'models') and isinstance(model.models,list):model.models=torch.nn.ModuleList(model.models)
        self.torch=torch;self.model=model.eval().requires_grad_(False)
        if any(p.is_floating_point() and p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('Attack/source must be FP32')
        self.variant=variant;self.load_model=load_model;self.asset_paths=asset_paths or {}
        if variant not in ('base','ncg','ours'):raise ValueError('Unknown variant')
        cases=read(HERE/'configs/cases.json');source=MODEL_IDS.get(source,source)
        possible=[c for c in cases.values() if c['method']==attack and c['arm']=='base']
        if not possible:raise ValueError('Attack is outside the supported paper registry: '+attack)
        template=next((c for c in possible if c['source']==source),possible[0])
        self.case=copy.deepcopy(template);self.case['arm']=variant;self.case['mdcs']=variant=='ours'
        if self.case['category']!='ensemble':
            self.case.update(source=source,source_models=[source],exact_normal_source_targets=[source])
        self.case['parameters'].update(native_parameters)
        if self.case['parameters'].get('targeted'):raise ValueError('The released SNCG/NCG main protocol is untargeted')
        if variant=='ours':self.case['guidance']=read(HERE/'config.json')
        elif variant=='ncg':
            cfg=read(REPO/'NCG/config.json');self.case['guidance']={'K':cfg['K'],'lambda':cfg['lambda_weight'],'tau':cfg['tau'],'gamma':None}
        else:self.case['guidance']=None
        self.last_proof=None

    def __call__(self,images,labels,candidate_ids=None):
        torch=self.torch
        from ._engine import adapters
        from ._engine.common import atomic
        _repairs();device=next(self.model.parameters()).device
        if images.dtype!=torch.float32 or images.device!=device:raise ValueError('Images must be FP32 on the source device')
        if images.ndim!=4 or images.shape[1:]!=(3,224,224):raise ValueError('Expected canonical [B,3,224,224] images')
        labels=labels.to(device=device,dtype=torch.long)
        if labels.shape!=(len(images),) or not ((labels>=0)&(labels<1000)).all():raise ValueError('Invalid zero-based labels')
        if not torch.isfinite(images).all() or images.min()<0 or images.max()>1:raise ValueError('Images must be finite and in [0,1]')
        if self.case['method']=='l2t' and len(images)!=2:raise ValueError('Paper L2T uses a true two-image Admix batch')
        with torch.no_grad():clean_logits=torch.cat([self.model(images[i:i+4]) for i in range(0,len(images),4)])
        ids=weights=None
        if self.variant=='ours':
            if candidate_ids is None:raise ValueError('Supply fixed API candidate_ids for this image batch')
            ids=torch.as_tensor(candidate_ids,device=device)
            if ids.dtype!=torch.long or ids.shape!=(len(images),10):raise ValueError('Expected ten integer candidates per image')
            if not ((ids>=0)&(ids<1000)).all() or (ids==labels[:,None]).any():raise ValueError('Out-of-range or true-class candidate')
            if any(len(set(row))!=10 for row in ids.tolist()):raise ValueError('Candidate IDs must be distinct')
        elif self.variant=='ncg':
            z=clean_logits.clone();z.scatter_(1,labels[:,None],-float('inf'));ids=z.topk(10,dim=1).indices
            weights=(clean_logits.gather(1,ids)/self.case['guidance']['tau']).softmax(1).detach()
        context={'labels':labels,'ids':ids,'weights':weights}
        with tempfile.TemporaryDirectory(prefix='sncg_native_') as tmp:
            root=Path(tmp)
            checkpoint_dirs={k:v for k,v in self.asset_paths.items() if k in ('aitl','stm','mba')}
            atomic(root/'protocol/paths.json',{'transferattack_root':str(REPO/'TransferAttack')})
            atomic(root/'protocol/special_assets.json',{'checkpoint_dirs':checkpoint_dirs})
            if self.case['method'] in ('aitl','stm','mba') and self.case['method'] not in checkpoint_dirs:raise FileNotFoundError('Supply asset_paths for '+self.case['method'])
            if self.case['method']=='pam':
                path=self.asset_paths.get('pam_predictor')
                if not path:raise FileNotFoundError('Supply the native PAM semantic predictor as asset_paths[pam_predictor]')
                from ._engine.common import sha
                atomic(root/'state/completed'/('pam__'+self.case['source']+'__aux.json'),{'path':str(path),'sha256':sha(path)})
            load=self.load_model
            if load is None:
                def load(name):raise ValueError('This native attack requires load_model(name) for auxiliary sources: '+name)
            attacker,proof=adapters.construct(root,self.case,self.model,context,torch,load)
            try:
                delta=attacker(images,labels)
                if delta.shape!=images.shape or not torch.isfinite(delta).all():raise FloatingPointError('Invalid perturbation')
                if delta.abs().max()>self.case['parameters']['epsilon']+1e-5:raise ValueError('Perturbation exceeds declared budget')
                if self.variant!='base' and not attacker.differentiable_guidance_calls:raise RuntimeError('Candidate loss was not differentiated')
                if self.variant=='ours' and not attacker.mdcs_calls:raise RuntimeError('MDCS was not applied')
                self.last_proof={'adapter':proof,'case':self.case,'guidance_calls':attacker.guidance_calls,'mdcs_calls':attacker.mdcs_calls,'max_model_batch':attacker.actual_max_model_batch}
                return delta
            finally:adapters.release(attacker)
