"""Experimental zero-init prior-loop message gate, not stock Inkling architecture."""
import torch
from torch import nn

class MessageGate(nn.Module):
    def __init__(self, width, prior_message=True):
        super().__init__()
        self.gate=nn.Parameter(torch.zeros(width))
        self.prior_message=prior_message

    def forward(self, prelude, previous):
        # Both arms call the same block and readout at each depth.
        # Control sees prelude only; candidate sees the preceding residual.
        message = previous-prelude if self.prior_message else prelude
        return prelude+self.gate*message

def gated_depths(base, gate, x, prefix, depth=4):
    e=base.embed(x)
    h=base.block(e)
    logits=[base.logits(h[:,prefix:])]
    for _ in range(1,depth):
        h=base.block(gate(e,h))
        logits.append(base.logits(h[:,prefix:]))
    return logits

