"""Process-local, logged integration. Pinned vendor files remain unchanged.

Original objectives and samplers are retained. Ours uses the final classifier
input and frozen class vectors, never logit soft labels. IDAA keeps Adam.
"""
import ast,importlib,importlib.util,inspect,math,sys,types,time
from pathlib import Path
from .common import read,sha,objsha,atomic

def patched_parent(root,case):
    name='transferattack'+case['module'];path=Path(read(Path(root)/'protocol/paths.json')['transferattack_root'])/'transferattack'/(case['module'].lstrip('.').replace('.','/')+'.py')
    source=path.read_text(encoding='utf-8');changes=[]
    if case['method']=='lpm':
        # The upstream LPM file references an unshipped, customized sko.
        # Load that exact author's dependency under its expected namespaces;
        # generic installed scikit-opt has an incompatible GA constructor.
        dep=Path(root)/'third_party/lpm_source/sko'
        if not (dep/'GA.py').is_file():raise FileNotFoundError('LPM author customized sko missing')
        pkg='transferattack.input_transformation.sko'
        namespace=types.ModuleType(pkg);namespace.__path__=[str(dep)];sys.modules[pkg]=namespace
        alias=types.ModuleType('scikit_opt');alias.__path__=[];sys.modules['scikit_opt']=alias
        sys.modules['scikit_opt.sko']=namespace
        if 'scikit_opt.sko.tools' not in sys.modules:
            spec=importlib.util.spec_from_file_location('scikit_opt.sko.tools',dep/'tools.py')
            tools=importlib.util.module_from_spec(spec);sys.modules[spec.name]=tools;spec.loader.exec_module(tools)
        changes.append('author LPM customized sko pinned at94adc538edd92a7f2217c2b9c9089672409eede7; namespace-only adapter')
    # Current torchvision accepts integer resize sizes, not CUDA scalar tensors.
    if case['method']=='mumodig':
        old='size=[img_inter_size, img_inter_size]'
        if old in source:source=source.replace(old,'size=[int(img_inter_size.item()), int(img_inter_size.item())]');changes.append('CUDA scalar resize dimensions converted to Python int; values unchanged')
    tree=ast.parse(source)
    class Integrate(ast.NodeTransformer):
        def visit_ClassDef(self,node):
            if node.name!=case['class_name']:return node
            return self.generic_visit(node)
        def visit_Call(self,node):
            node=self.generic_visit(node)
            text=ast.unparse(node.func)
            if text=='torch.autograd.grad':node.func=ast.Attribute(ast.Name('self',ast.Load()),'_autograd_grad',ast.Load())
            if case['method']=='adaea' and text in ('nn.CrossEntropyLoss','torch.nn.CrossEntropyLoss'):
                node.func=ast.Attribute(ast.Name('self',ast.Load()),'_ce_factory',ast.Load())
            if case['method']=='smer' and text=='F.cross_entropy':
                node.func=ast.Attribute(ast.Name('self',ast.Load()),'_functional_ce',ast.Load())
            if isinstance(node.func,ast.Attribute) and node.func.attr=='backward' and isinstance(node.func.value,ast.Name) and node.func.value.id in ('loss','outer_loss'):
                node.args.insert(0,node.func.value);node.func=ast.Attribute(ast.Name('self',ast.Load()),'_backward',ast.Load())
            return node
        def visit_Assign(self,node):
            node=self.generic_visit(node)
            if case['method']=='adaea' and case['arm']=='ours' and any(isinstance(t,ast.Name) and t.id=='output' for t in node.targets) and ast.unparse(node.value)=='output.sum(dim=0)':
                node.value=ast.parse('self._tag_weighted_ensemble(output.sum(dim=0), outputs, alpha)',mode='eval').body
                changes.append('AdaEA final candidate hinge uses its actual per-member adaptive weights')
            if case['method']=='smer' and any(isinstance(t,ast.Name) and t.id=='outer_loss' for t in node.targets):
                node.value=ast.parse('-torch.log(F.cross_entropy(group_logits,label))',mode='eval').body
                changes.append('SMER auxiliary ensemble-weight objective retains original positive cross entropy')
            # ANDA updates xt directly, bypassing Attack.update_delta.
            if case['method']=='anda' and case['mdcs'] and any(isinstance(t,ast.Name) and t.id=='xt' for t in node.targets) and ast.unparse(node.value)=='xt + self.alpha * sample_noise.sign()':
                node.value=ast.parse('data + self.update_delta(xt-data, data, sample_noise, self.alpha)',mode='eval').body
                changes.append('ANDA raw statistical mean direction passed to MDCS, original statistical sampling retained')
            # FFT has a separate feature-refinement stage with an inline update.
            if case['method']=='fft' and case['mdcs'] and any(isinstance(t,ast.Name) and t.id=='delta' for t in node.targets) and 'self.alpha_ft * momentum.sign()' in ast.unparse(node.value):
                node.value=ast.parse('self.update_delta(init_delta+delta, data, momentum, self.alpha_ft)-init_delta',mode='eval').body
                changes.append('FFT final feature refinement uses MDCS on total physical perturbation')
            return node
    tree=Integrate().visit(tree);ast.fix_missing_locations(tree)
    importlib.import_module(name.rsplit('.',1)[0])
    module=types.ModuleType(name);module.__file__=str(path);module.__package__=name.rsplit('.',1)[0];sys.modules[name]=module
    exec(compile(tree,str(path),'exec'),module.__dict__)
    changes.append('autograd/backward routed through worker-local finite-gradient and candidate integration helpers')
    return getattr(module,case['class_name']),dict(upstream_file=str(path),upstream_sha256=sha(path),patches=changes)

def construct(root,case,model,context,torch,load_explicit):
    if hasattr(model,'models') and isinstance(model.models,list):model.models=torch.nn.ModuleList(model.models)
    parent,proof=patched_parent(root,case)
    import torch.nn.functional as F
    original_grad=torch.autograd.grad

    class Explicit(parent):
        def load_model(self,name):return model
        def load_models(self,names):return [load_explicit(n) for n in names]
        def get_l2f(self,file_name):return {r['label']:r['filename'] for r in read(Path(root)/'protocol/manifest.json')['records']}
        def get_tar_data(self,labels):
            import numpy as np
            from PIL import Image
            from .runtime import tensor
            lookup=read(Path(root)/'protocol/aa_reference.json')['records'];out=[]
            for label in labels:
                r=lookup.get(str(int(label)))
                if r is None:raise FileNotFoundError('AA target-class reference image missing: '+str(int(label)))
                if sha(r['path'])!=r['sha256']:raise ValueError('AA reference asset changed')
                with Image.open(r['path']) as im:a=np.array(im.resize((224,224),Image.Resampling.BICUBIC).convert('RGB'))
                out.append(tensor(a,self.device))
            return torch.cat(out)
        def train_SP(self,*args,**kwargs):
            if case['method']!='pam':return super().train_SP(*args,**kwargs)
            marker=read(Path(root)/'state/completed'/('pam__'+case['source']+'__aux.json'))
            if not marker:raise FileNotFoundError('PAM semantic predictor preparation incomplete')
            if sha(marker['path'])!=marker['sha256']:raise ValueError('PAM semantic predictor changed')
            module=importlib.import_module('transferattack.input_transformation.pam')
            predictor=module.SemanticPredictor().to(self.device)
            predictor.load_state_dict(torch.load(marker['path'],map_location=self.device,weights_only=False),strict=True)
            return predictor.eval().requires_grad_(False)
        def _rows(self,z,label=None):
            n=len(z);b=len(self.context['labels'])
            if n%b==0:
                standard=torch.arange(b,device=z.device).repeat(n//b)
                if label is None or label.numel()!=n or torch.equal(label.reshape(-1),self.context['labels'][standard]):return standard
            if label is not None and not self.targeted and torch.is_tensor(label) and label.numel()==n:
                labels=label.reshape(-1).tolist();mapping={int(y):i for i,y in enumerate(self.context['labels'].tolist())}
                if len(mapping)!=b:raise ValueError('Ambiguous candidate identity in reordered views with duplicate class labels')
                if all(int(y) in mapping for y in labels):return torch.tensor([mapping[int(y)] for y in labels],device=z.device)
            if n%b:raise ValueError(f'Unrecognized transformed-image ordering: logits={n}, images={b}')
            return torch.arange(b,device=z.device).repeat(n//b)
        def _guide(self,z,label=None):
            if not torch.is_tensor(z) or z.ndim!=2 or z.shape[1]!=1000:raise ValueError('Candidate objective requires ImageNet-1K logits')
            rows=self._rows(z,label);ids=self.context['ids'][rows]
            if case['arm']=='ours':
                terms=getattr(z,'_fixed_api_cosines',None)
                if terms is None:
                    # Some native objectives scale or slice logits. These must
                    # use the differentiable classifier features from that same
                    # forward, not a separate clean or candidate-model forward.
                    terms=getattr(self.latest_logits,'_fixed_api_cosines',None)
                if not terms:raise ValueError('Missing classifier-feature provenance for cosine hinge')
                values=[];active=possible=0
                truth=self.context['labels'][rows]
                for s,w in terms:
                    if s.shape!=z.shape:raise ValueError('Classifier-feature batch differs from current logits')
                    from SNCG.losses import candidate_hinge
                    contribution,hinges=candidate_hinge(s,truth,ids,case['guidance']['margin'],case['guidance']['loss_weight'])
                    values.append(contribution*w)
                    active+=int((hinges>0).sum().detach());possible+=hinges.numel()
                result=torch.stack(values).sum(0)
                self.cosine_components=dict(hinge_sum=float(-result.mean().detach()),active_hinges=active,possible_hinges=possible,classifier_heads=len(terms),margin=case['guidance']['margin'])
                return result
            weights=self.context['weights'][rows]
            from NCG.losses import negative_class_guidance
            return negative_class_guidance(z,ids,weights,case['guidance']['lambda'])
        def _tag_weighted_ensemble(self,z,outputs,weights):
            terms=[]
            for i,out in enumerate(outputs):
                source=getattr(out,'_fixed_api_cosines',None)
                if not source:raise ValueError('Missing member features in AdaEA weighted ensemble')
                terms.extend((s,w*weights[i]) for s,w in source)
            z._fixed_api_cosines=terms
            return z
        def _functional_ce(self,z,label,**kwargs):
            return self._augment(F.cross_entropy(z,label,**kwargs),z,label)
        def _ce_factory(self,*args,**kwargs):
            original=torch.nn.CrossEntropyLoss(*args,**kwargs)
            return lambda z,label:self._augment(original(z,label),z,label)
        def _augment(self,loss,z=None,label=None):
            if case['arm']=='base':return loss
            if z is None:z=self.latest_logits
            if z is None:raise ValueError('Missing classifier output for candidate guidance')
            v=self._guide(z,label)
            if torch.is_tensor(loss) and loss.ndim>0:
                if loss.shape!=v.shape:raise ValueError('Per-image loss shape differs from candidate guidance')
                result=loss+v
            else:result=loss+(v.sum() if case['method'] in ('anda','logit','cfm','fft','ftm','odi') else v.mean())
            self.guidance_calls+=1;self.differentiable_guidance_calls+=int(v.requires_grad);self.guidance_forward_serial=self.forward_serial
            return result
        def get_loss(self,*args,**kwargs):
            loss=super().get_loss(*args,**kwargs)
            if case['arm']=='base':return loss
            z=args[0] if args and torch.is_tensor(args[0]) and args[0].ndim==2 and args[0].shape[1]==1000 else self.latest_logits
            # PoTrip takes clean and adversarial logits; guidance uses adversarial logits.
            if case['method']=='potrip':z=args[1]
            # MIG's native objective receives probabilities, while guidance is
            # defined on the raw logits of the same transformed images.
            if case['method']=='mig':z=self.latest_logits
            # A native objective may calibrate logits internally; its original
            # loss is retained, while the plug-in consistently uses raw logits.
            if self.latest_logits is not None and self.latest_logits.requires_grad and (z is None or self.latest_logits.shape==z.shape) and not hasattr(z,'_fixed_api_cosines'):z=self.latest_logits
            label=args[1] if len(args)>1 and torch.is_tensor(args[1]) and args[1].ndim<=1 else None
            # IDAA minimizes its loss under Adam; candidate attraction is subtracted.
            if case['method']=='idaa':
                self.guidance_calls+=1;self.guidance_forward_serial=self.forward_serial
                v=self._guide(z);self.differentiable_guidance_calls+=int(v.requires_grad)
                return loss-v.mean()
            return self._augment(loss,z,label)
        def _ensure_guidance(self,loss):
            if case['arm']!='base' and self.guidance_forward_serial!=self.forward_serial:
                return self._augment(loss)
            return loss
        def _autograd_grad(self,loss,*args,**kwargs):
            # Auxiliary transform/weight-learning objectives (AITL, L2T,
            # Foolmix) keep their native meaning. Source attack losses are
            # integrated at get_loss/get_grad, not at every autograd call.
            if case['method']=='ftm':loss=self._ensure_guidance(loss)
            result=original_grad(loss,*args,**kwargs);self.gradient_calls+=1
            for g in result:
                if g is not None and not torch.isfinite(g).all():raise FloatingPointError('Nonfinite source gradient')
            return result
        def _backward(self,loss,*args,**kwargs):
            # SMER's auxiliary weight optimizer retains its own positive CE objective.
            if case['method']!='fft':return loss.backward(*args,**kwargs)
            self.gradient_calls+=1;return self._ensure_guidance(loss).backward(*args,**kwargs)
        def get_grad(self,loss,delta,*args,**kwargs):
            loss=self._ensure_guidance(loss)
            before=self.gradient_calls;result=super().get_grad(loss,delta,*args,**kwargs)
            if self.gradient_calls==before:self.gradient_calls+=1
            if not torch.isfinite(result).all():raise FloatingPointError('Nonfinite source gradient')
            self._heartbeat()
            return result
        def _heartbeat(self):
            if getattr(self,'heartbeat',None) and time.monotonic()-getattr(self,'last_heartbeat',0)>30:
                self.last_heartbeat=time.monotonic();self.heartbeat(dict(guidance_calls=self.guidance_calls,gradient_calls=self.gradient_calls,mdcs_calls=self.mdcs_calls,source_forward_examples=self.forward_examples))
        def init_delta(self,data,*args,**kwargs):
            self.mdcs_state=torch.ones_like(data)
            return super().init_delta(data,*args,**kwargs)
        def update_delta(self,delta,*args,**kwargs):
            if not case['mdcs']:return super().update_delta(delta,*args,**kwargs)
            bound=inspect.signature(parent.update_delta).bind(self,delta,*args,**kwargs);bound.apply_defaults();v=bound.arguments
            data=v['data'];direction=v.get('grad',v.get('momentum'));alpha=v['alpha']
            if direction is None:raise ValueError('Missing physical update direction')
            if self.mdcs_state is None or self.mdcs_state.shape!=delta.shape:self.mdcs_state=torch.ones_like(delta)
            from SNCG.mdcs import mdcs_update
            out,self.mdcs_state=mdcs_update(delta,data,direction,alpha,self.epsilon,self.mdcs_state,case['guidance']['gamma'])
            self.mdcs_calls+=1
            self._heartbeat()
            if not torch.isfinite(out).all():raise FloatingPointError('Nonfinite MDCS update')
            return out.detach().requires_grad_(True)

    params=case['parameters'].copy()
    spec=read(Path(root)/'protocol/special_assets.json')
    if case['method'] in ('aitl','stm','lgv','mba'):params['checkpoint_path']=spec['checkpoint_dirs'][case['method']]
    name=case['source_models'] if case['method'] in ('ens','svre','adaea','cwa','smer') else case['source_models'][0]
    # Some upstream constructors install hooks without returning handles.
    # Track only newly installed hooks and remove them after this image batch.
    before={m:{k:set(getattr(m,k)) for k in ('_forward_hooks','_forward_pre_hooks','_backward_hooks')} for m in model.modules()}
    attack=Explicit(model_name=name,device=next(model.parameters()).device,**params)
    if case['method']=='mfi' and not hasattr(attack,'num_admix'):
        attack.num_admix=attack.num_sample
        proof['patches'].append('MFI upstream get_loss num_admix typo aliases actual transform num_sample=3; no view reduction')
    attack.context=context;attack.latest_logits=None;attack.forward_serial=0;attack.guidance_forward_serial=-1
    attack.guidance_calls=0;attack.differentiable_guidance_calls=0;attack.gradient_calls=0;attack.mdcs_calls=0;attack.mdcs_state=None
    attack.forward_examples=0;attack.actual_max_model_batch=0
    # FFT installs a loss object during its first stage. Retain it and augment
    # at the gradient entry, which also covers direct-loss implementations.
    handles=[]
    if case['arm']=='ours':
        # The input to each final linear classifier is the pooled class feature.
        # For R50 this is exactly flattened avgpool, as in the frozen pilot.
        # Native ensemble calls may bypass the root wrapper, so capture each
        # member independently as well. Tensor metadata follows that exact
        # output and keeps earlier member outputs separate from later forwards.
        capture_stack=[];head_names=[]
        def capture_head(module,inputs,out):
            if not (torch.is_tensor(out) and out.ndim==2 and out.shape[1]==1000):return
            h=inputs[0]
            if h.ndim!=2 or h.shape[1]!=module.in_features:raise ValueError('Unsupported final classifier feature shape')
            s=F.normalize(h,dim=1)@F.normalize(module.weight.detach(),dim=1).T
            out._fixed_api_cosines=[(s,1.0)]
            for entry in capture_stack:entry[1].append(s)
        for name,module in model.named_modules():
            if isinstance(module,torch.nn.Linear) and module.out_features==1000:
                head_names.append(name);handles.append(module.register_forward_hook(capture_head))
        if not head_names:raise ValueError('No frozen ImageNet-1K linear classifier found; cannot silently substitute logits')
        wrappers=[model]
        if isinstance(model,torch.nn.Sequential):wrappers.append(model[-1])
        if hasattr(model,'models'):wrappers.extend(model.models)
        def begin_capture(module,inputs):capture_stack.append((module,[]))
        def end_capture(module,inputs,out):
            if not capture_stack or capture_stack[-1][0] is not module:raise ValueError('Unbalanced classifier capture')
            _,scores=capture_stack.pop()
            if torch.is_tensor(out) and out.ndim==2 and out.shape[1]==1000:
                if not scores and hasattr(out,'_fixed_api_cosines'):return
                if not scores:raise ValueError('Classifier output bypassed the frozen class-vector hooks')
                out._fixed_api_cosines=[(s,1./len(scores)) for s in scores]
        seen=set()
        for wrapper in wrappers:
            if id(wrapper) in seen:continue
            seen.add(id(wrapper));handles.append(wrapper.register_forward_pre_hook(begin_capture));handles.append(wrapper.register_forward_hook(end_capture))
        proof['feature_heads']=head_names
        margin=case['guidance']['margin']
        proof['candidate_objective']=f'minus sum_c relu({margin}+cos(h,W_y)-cos(h,W_c)); coefficient1; ensemble member hinge mean; AdaEA native weights'
    def observe(module,inputs,out,count=False):
        if torch.is_tensor(out) and out.ndim==2 and out.shape[1]==1000:
            attack.latest_logits=out;attack.forward_serial+=1
            if count:
                attack.forward_examples+=len(out);attack.actual_max_model_batch=max(attack.actual_max_model_batch,len(out))
    def count_observe(module,inputs,out):return observe(module,inputs,out,True)
    handles.append(model.register_forward_hook(observe if isinstance(model,torch.nn.Sequential) or hasattr(model,'models') else count_observe))
    if isinstance(model,torch.nn.Sequential):
        # FFT sometimes calls the classifier directly after explicit preprocess.
        handles.append(model[-1].register_forward_hook(count_observe))
    if hasattr(model,'models'):
        for m in model.models:handles.append(m.register_forward_hook(count_observe))
    attack.integration_handles=handles
    attack.original_hook_snapshot=before
    return attack,proof

def release(attack):
    for h in getattr(attack,'integration_handles',[]):h.remove()
    for module,prior in getattr(attack,'original_hook_snapshot',{}).items():
        for attr,keys in prior.items():
            hooks=getattr(module,attr)
            for key in list(hooks):
                if key not in keys:del hooks[key]
