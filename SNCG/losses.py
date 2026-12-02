"""The exact candidate contrastive contribution used in the main experiment."""
def candidate_hinge(scores,labels,candidates,margin=0.6,loss_weight=1.0):
    """Return the negative SUM of K cosine hinges for each image.

    scores[:,c] = cos(h(x_adv), W_c), using the input to the frozen final
    classifier and its frozen class vectors. Add this contribution to the
    native maximized attack loss. This function does not use softmax logits.
    """
    hinges=(margin+scores.gather(1,labels[:,None])-scores.gather(1,candidates)).relu()
    return -loss_weight*hinges.sum(1),hinges
