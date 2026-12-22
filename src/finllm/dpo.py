"""DPO loss, written so the formula can be unit-tested without torch.

For one preference pair, with sequence log-probs of the chosen (c) and rejected (r)
answer under the policy (pi) and the frozen reference (ref):

    loss = -log sigmoid( beta * [ (pi_c - pi_r) - (ref_c - ref_r) ] )

It falls when the policy prefers the chosen answer MORE than the reference does.
`logsigmoid` is injected: torch.nn.functional.logsigmoid in the notebook, a math version in tests.
"""
from __future__ import annotations


def dpo_margin(pi_c, pi_r, ref_c, ref_r):
    return (pi_c - pi_r) - (ref_c - ref_r)


def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta, logsigmoid):
    return -logsigmoid(beta * dpo_margin(pi_c, pi_r, ref_c, ref_r))
