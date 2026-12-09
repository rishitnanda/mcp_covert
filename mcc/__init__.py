"""mcc — measurement and construction for the MCP covert-channel paper (Part 2).

Implements the objects the formal half proves bounds on: the observation function
phi_s (Definition 5), the Theorem-2 mixed-radix encoder/decoder over synonym slots,
and the Phase-3 estimators for the capacity interval
    sum (1-eps_i) log k_i  <=  sum log k_i  <=  C  <=  H(rho | phi(rho)).
"""

__all__ = [
    "mixed_radix",
    "codebook",
    "phi",
    "encoder",
    "tag_encoder",
    "neural_encoder",
    "decoder",
    "slots",
    "entropy",
    "corpus",
    "harvest",
    "llm",
    "attack",
    "mitigation",
    "embedding",
    "defenses",
    "dataset",
    "bench",
]

