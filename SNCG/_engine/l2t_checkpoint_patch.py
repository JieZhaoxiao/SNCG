"""Bound classifier activation memory, retaining native L2T transforms/losses.

Transforms and real Admix still operate on the complete image batch. Only the
eval classifier is split, and its complete logits/features are concatenated
before the native loss. Non-reentrant recomputation retains all input gradients.
"""

MODEL_BATCH=4

def logits_with_recompute(attack,x,ours=False,model_batch=MODEL_BATCH):
    import torch
    from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
    if attack.model.training:raise RuntimeError('L2T recomputation requires eval source')
    if model_batch not in (4,8,16):raise ValueError('Unsupported classifier microbatch')
    logits=[];scores=[]
    def forward(part):
        z=attack.model(part)
        if not ours:return (z,)
        terms=getattr(z,'_fixed_api_cosines',None)
        if not terms or len(terms)!=1 or terms[0][1]!=1.0:
            raise RuntimeError('L2T expected one frozen classifier feature head')
        return z,terms[0][0]
    for part in x.split(model_batch):
        if torch.is_grad_enabled() and part.requires_grad:
            # A complete rerun also closes all feature-capture forward hooks.
            with set_checkpoint_early_stop(False):
                out=checkpoint(forward,part,use_reentrant=False,preserve_rng_state=True)
        else:out=forward(part)
        logits.append(out[0])
        if ours:scores.append(out[1])
    z=torch.cat(logits,dim=0)
    if ours:z._fixed_api_cosines=[(torch.cat(scores,dim=0),1.0)]
    attack.latest_logits=z
    return z

def repair_parent(parent,ours,model_batch=MODEL_BATCH):
    def get_logits(self,x,**kwargs):
        return logits_with_recompute(self,x,ours,model_batch)
    parent.get_logits=get_logits
