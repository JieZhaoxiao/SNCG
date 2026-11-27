"""Negative-class guidance reconstructed from the NCG paper formulas."""
import math
def negative_class_guidance(logits,candidates,weights,lambda_weight=0.6):
    # J_hard - lambda*J_soft, with the paper's base-two soft cross entropy.
    return lambda_weight*(weights*logits.log_softmax(1).gather(1,candidates)).sum(1)/math.log(2)
