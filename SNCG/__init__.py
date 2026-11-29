"""SNCG: fixed semantic candidates, cosine contrastive guidance and MDCS."""
def wrap(attack,model,**kwargs):
    """Compose SNCG with a supported native TransferAttack algorithm."""
    from .plugin import GuidedAttack
    return GuidedAttack(attack,model,variant='ours',**kwargs)

def supported_attacks():
    import json
    from pathlib import Path
    cases=json.loads((Path(__file__).parent/'configs/cases.json').read_text(encoding='utf-8'))
    return sorted({case['method'] for case in cases.values()})

__all__=['wrap','supported_attacks']
