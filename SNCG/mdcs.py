"""The main-experiment MDCS update, preserving expression order."""
def mdcs_update(delta,data,direction,alpha,epsilon,state,gamma=2.6):
    import torch
    state=torch.minimum(state,gamma/(direction.abs()+1e-30))
    out=(delta+alpha*state*direction)/state.sqrt()
    out=out.clamp(-epsilon,epsilon)
    out=torch.maximum(torch.minimum(out,1-data),-data)
    return out,state
