"""Paper-based NCG adapter: source-clean Top10, fixed soft weights, no MDCS."""
def wrap(attack,model,**kwargs):
    from SNCG.plugin import GuidedAttack
    return GuidedAttack(attack,model,variant='ncg',**kwargs)

__all__=['wrap']
