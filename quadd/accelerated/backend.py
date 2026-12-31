"""Opt-in CPU execution of the compact Q-readout circuit and full-query update.

The reference contraction is implemented by CompactQuADD.
Parameter layout, checkpoint metadata, Born sampling and outcome order are shared.
Build the native denoiser explicitly before constructing this class.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import NamedTuple

import torch

from .compact import CompactQuADD, _Block
from .adjoint import apply_factored, load_sweep, wire_phases
from .readout import readout_chunk
from .loss import finite_loss


class _PreparedBlock(NamedTuple):
    outcome: tuple[int, int, int]
    memory: torch.Tensor
    coeff: torch.Tensor
    phases: tuple[torch.Tensor, torch.Tensor]
    common: bool

    def mass(self):
        return _Block(self.outcome, self.memory, self.coeff).mass()


class FourQubitQuADD(CompactQuADD):
    """First-order CPU adjoint for two to four qubits in complex128 precision."""

    def __init__(self, system_qubits=4, steps=6, *, gate_workers=1, tiled_readout=True,
                 packed_readout=True, **kwargs):
        if type(system_qubits) is not int or not 2 <= system_qubits <= 4:
            raise ValueError("expected 2 to 4 system qubits")
        if type(gate_workers) is not int or not 1 <= gate_workers <= 8:
            raise ValueError("gate_workers must be in 1..8")
        load_sweep()
        super().__init__(system_qubits=system_qubits, steps=steps, **kwargs)
        self.gate_workers = gate_workers
        self.tiled_readout = tiled_readout
        self.packed_readout = packed_readout

    def _blocks(self, rho, q, t):
        # At the first step all training groups start in I/d. Only collapse
        # genuinely equal constant inputs. A separate input adjoint per group
        # must survive if a caller requests gradients with respect to rho.
        common = (t == self.steps and len(rho) > 1 and not rho.requires_grad
                  and torch.equal(rho, rho[:1].expand_as(rho)))
        blocks = super()._blocks(rho[:1] if common else rho, q, t)
        phases = wire_phases(self.denoisers[t-1])
        return [_PreparedBlock(b.outcome, b.memory,
                               b.coeff.expand(len(rho), -1, -1) if common else b.coeff,
                               phases, common) for b in blocks]

    def _columns(self, block, q, t):
        d = self.dimension
        packed = self.packed_readout and self.attention_probability(t) > 0
        columns = apply_factored(self.denoisers[t-1], block.memory, q,
                                 self.outcome_features(t, block.outcome), block.phases,
                                 workers=self.gate_workers, pack_readout=packed)
        if packed:
            return columns.view(2, 2, d, d, d, -1)
        body = columns.reshape(2, d, d, d, 2, -1)
        return torch.einsum("jq,mscqau->amjscu", self.query_readout_basis.conj(),
                            body).contiguous()

    def _chunks(self, block, q, t, ancillas):
        columns = self._columns(block, q, t)
        # A sampled prefix may have selected individual rows of an expanded
        # block. Use the shortcut only if its broadcast is still intact.
        if block.common and block.coeff.stride(0) == 0 and len(ancillas) > 1:
            yield readout_chunk(columns, block.coeff[:1], ancillas, shared=True,
                                tiled=self.tiled_readout and self.packed_readout)
            return
        for coeff, z in zip(block.coeff.split(self.group_chunk),
                            ancillas.split(self.group_chunk), strict=True):
            yield readout_chunk(columns, coeff, z, tiled=self.tiled_readout)


def full_query_update(model, stage, batches, optimizer, *, query_workers=1, alpha=.1,
                      share_stage=True, fuse_input=True):
    """One Adam-compatible update, reducing independent gradients in query order.

    Each item in batches is (query, input states, ancillas, target, geometry).
    All groups for one query enter one loss. The model must already have the
    requested stage active. No tensors are mutated by worker threads.
    share_stage=False selects independent per-query graphs. Shared training
    is specific to fixed K/V, the six-step protocol and detached data.
    """
    if type(query_workers) is not int or not 1 <= query_workers <= 8:
        raise ValueError("query_workers must be in 1..8")
    if model.gate_workers * query_workers > 8 or torch.get_num_threads() != 1:
        raise ValueError("use a single Torch thread and at most 8 query × gate workers")
    batches = tuple(batches)
    count = len(batches)
    if not count:
        raise ValueError("empty query batch")
    active = tuple(p for p in model.parameters() if p.requires_grad)
    expected = {id(p) for m in model._stage_modules(model._time(stage)) for p in m.parameters()}
    if {id(p) for p in active} != expected or {
            id(p) for group in optimizer.param_groups for p in group["params"]} != expected:
        raise ValueError("optimizer and trainable parameters must match the selected stage")
    optimizer.zero_grad(set_to_none=True)
    shared = (share_stage and type(model) is FourQubitQuADD
              and model.attention_probability(stage) > 0 and count > 1
              and not any(getattr(x, "requires_grad", False) for b in batches for x in b[:3]))
    if shared:
        from .stage import prepare_stage, prepared_instrument
        graph = prepare_stage(model, stage, batches[0][0])
        factors = graph.leaves()
        boundary = factors.differentiable()
    else:
        boundary = active

    def evaluate(item):
        q, rho, ancillas, target, geometry = item
        if shared:
            result = prepared_instrument(model, factors, q, rho, ancillas, fuse_input=fuse_input)
        else:
            result = model.reverse_instrument(rho, q, stage, ancilla_kets=ancillas)
        terms = finite_loss(result.states, result.probabilities, target,
                            alpha=alpha, geometry=geometry)
        value = terms["value"]
        if not bool(torch.isfinite(value)):
            raise RuntimeError("nonfinite loss")
        return float(value.detach()), torch.autograd.grad(value / count, boundary)

    # Keep gradients private until all calls have completed. autograd.grad
    # collects each contribution without racing on parameter.grad.
    context = ThreadPoolExecutor(max_workers=query_workers) if query_workers > 1 else nullcontext()
    with context as pool:
        results = list(pool.map(evaluate, batches) if pool else map(evaluate, batches))
    sums = [x.clone() for x in results[0][1]]
    for _, grads in results[1:]:
        for total, grad in zip(sums, grads, strict=True):
            total.add_(grad)
    # Linearity of the pullback lets us propagate the average cotangent once.
    if shared:
        sums = torch.autograd.grad(graph.differentiable(), active, grad_outputs=sums)
    for p, grad in zip(active, sums, strict=True):
        p.grad = grad
    if any(not bool(torch.isfinite(p.grad).all()) for p in active):
        raise RuntimeError("nonfinite gradient")
    optimizer.step()
    if any(not bool(torch.isfinite(p.detach()).all()) for p in active):
        raise RuntimeError("nonfinite parameter")
    return sum(value for value, _ in results)/count
