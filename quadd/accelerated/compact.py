"""Exact fixed-bank QMGM simulation with an n-bit outgoing query record.

Training enumerates every branch. For generation a single uniform variate
selects an attention interval and then an outcome within that interval.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint

from .crx import apply_columns
from ..model import TracedQuery
from ..states import (
    ATTENTION_BYPASS, COMPLEX, REAL, TOL, ReverseTrajectory,
    _check_density, _check_kets, _instrument, _positive_int, haar_kets,
    index_basis, maximally_mixed, sample_instrument,
)


class _Block(NamedTuple):
    outcome: tuple[int, int, int]
    memory: torch.Tensor  # [d, r] columns of V, including Fourier amplitudes
    coeff: torch.Tensor   # [B, d*r, d*r] in (system, slot) coordinates

    def mass(self):
        # Tr[(I x V) coeff (I x V)^dagger]. Values need not be orthogonal.
        d, r = self.memory.shape
        reduced = self.coeff.reshape(-1, d, r, d, r).diagonal(dim1=1, dim2=3).sum(-1)
        return (reduced * (self.memory.T @ self.memory.conj())).sum((-2, -1)).real


def _swap_coefficients(rho, keys):
    """Coefficients of |v_a><v_b| before the Fourier factors.

    Write D_ab = |k_a><k_b|. Tracing out the SWAP workspace gives
    <k_b|k_a> rho + Tr(rho) D_ab +/- (rho D_ab + D_ab rho).
    Flatten (system, slot) in that order. No Gram inverse or rank cut.
    """
    gram = keys @ keys.mH
    outer = torch.einsum("ai,bj->iajb", keys, keys.conj())
    trace = rho.diagonal(dim1=-2, dim2=-1).sum(-1)
    base = (torch.einsum("nij,ab->niajb", rho, gram)
            + trace[:, None, None, None, None] * outer)
    cross = (torch.einsum("nia,bj->niajb", rho @ keys.T, keys.conj())
             + torch.einsum("ai,nbj->niajb", keys, keys.conj() @ rho))
    size = keys.numel()
    return tuple(x.reshape(-1, size, size) for x in (base + cross, base - cross))


def _readout_chunk(columns, coefficient, ancillas):
    """Apply the recorded ancillas, then trace just the output memory C."""
    # columns[a,m,j,s,c,u], with u=(input system, slot), j the X outcome.
    batch, d, width = len(ancillas), columns.shape[2], columns.shape[-1]
    op = (ancillas @ columns.reshape(2, -1)).reshape(batch, -1, width)
    left = torch.bmm(op, coefficient)
    # Contract over (c,u) independently for each pair (m,j).
    shape = (batch, 2*d, d, d*width)
    return left.reshape(shape) @ op.reshape(shape).mH


def pool_query_outcomes(result):
    """Hide outgoing X bits at fixed (attention, m), before normalization."""
    d = result.unnormalized.shape[-1]
    labels = tuple((*label[:3], label[3] // d) for label in result.outcomes[::d])
    expected = tuple((*prefix[:3], d * prefix[3] + j) for prefix in labels for j in range(d))
    if result.outcomes != expected:
        raise ValueError("expected contiguous d*m+j query readout outcomes")
    return _instrument(result.unnormalized.unflatten(-3, (len(labels), d)).sum(-3), labels)


class CompactQuADD(TracedQuery):
    """Retain the query record while bounding the denoiser contraction size.

    group_chunk splits only the expensive contraction. The batch of groups
    remains intact in the returned instrument and in the grouped MMD loss.
    """
    def __init__(self, system_qubits=2, steps=6, *, group_chunk=4, **kwargs):
        _positive_int(group_chunk, "group_chunk")
        super().__init__(system_qubits, steps, **kwargs)
        self.group_chunk = group_chunk
        h = torch.tensor([[1., 1.], [1., -1.]], dtype=COMPLEX) / math.sqrt(2)
        basis = h
        for _ in range(1, system_qubits):
            basis = torch.kron(basis, h)
        self.register_buffer("query_readout_basis", basis, persistent=False)

    def get_extra_state(self):
        state = super().get_extra_state()
        n = self.system_qubits
        state["simulator"] = "compact_fixed_bank_x_readout_v1"
        state["outgoing_query_readout"] = {
            "basis": ["X"] * n, "stages": list(range(1, self.steps + 1)),
            "record": ["alpha", "beta", "ell", f"{self.dimension}*m+j"],
            "j_order": [f"{j:0{n}b}".translate(str.maketrans("01", "+-"))
                        for j in range(self.dimension)],
            "query_copies_added": 0,
        }
        return state

    def _blocks(self, rho, q, t):
        if self.attention_probability(t) == 0:
            memory = q.new_zeros((self.dimension, 1))
            memory[0, 0] = 1
            return [_Block(ATTENTION_BYPASS, memory, rho)]

        rotation = self.query_features[t - 1].unitary()
        keys, values = self.prepare_kv(q, t)
        coeffs = _swap_coefficients(rotation @ rho @ rotation.mH, keys)
        # index_basis includes 1/sqrt(K). The remaining amplitude comes
        # from uniform index preparation and (I +/- SWAP)/2.
        k = self.reference_count
        bras = index_basis(k, device=q.device).conj() / (2 * math.sqrt(k))
        memories = values.T.unsqueeze(0) * bras[:, None, :]
        return [_Block((0, beta, ell), memory, coeff)
                for beta, coeff in enumerate(coeffs)
                for ell, memory in enumerate(memories)]

    def _columns(self, block, q, t):
        # Restrict the input of the denoiser to I_AD,S x V x |q>. The
        # number of columns is 2*d*K, dropping to 2*d for R1.
        d = self.dimension
        vq = (block.memory[:, None, :] * q[None, :, None]).flatten(0, 1)
        inputs = torch.kron(torch.eye(2*d, dtype=COMPLEX, device=q.device), vq.contiguous())
        outputs = apply_columns(self.denoisers[t - 1], inputs,
                                self.outcome_features(t, block.outcome),
                                checkpoint_layers=self.checkpoint_layers)
        # Move the X-basis change outside the group loop. These columns
        # depend on q, t and the attention record but not on the ancilla.
        body = outputs.reshape(2, d, d, d, 2, -1)
        return torch.einsum("jq,mscqau->amjscu", self.query_readout_basis.conj(),
                            body).contiguous()

    def _chunks(self, block, q, t, ancillas):
        columns = self._columns(block, q, t)
        for coeff, z in zip(block.coeff.split(self.group_chunk),
                            ancillas.split(self.group_chunk), strict=True):
            if self.checkpoint_layers and torch.is_grad_enabled():
                yield checkpoint(_readout_chunk, columns, coeff, z, use_reentrant=False,
                                 preserve_rng_state=False)
            else:
                yield _readout_chunk(columns, coeff, z)

    def reverse_instrument(self, rho_system, query_ket, t, *, ancilla_kets):
        """All Born-weighted states, with the same leading batch axes as rho."""
        self._time(t)
        d = self.dimension
        q = self._query_ket(query_ket)
        rho = torch.as_tensor(rho_system, dtype=COMPLEX, device=self.device)
        _check_density(rho, d)
        batch = rho.shape[:-2]
        z = torch.as_tensor(ancilla_kets, dtype=COMPLEX, device=self.device)
        if z.shape not in ((2,), (*batch, 2)) or not rho.numel():
            raise ValueError("ancilla kets must be one ket or match the nonempty batch")
        _check_kets(z, "ancilla_kets")
        z = z.expand(*batch, 2).reshape(-1, 2)
        raw, labels = [], []
        for block in self._blocks(rho.reshape(-1, d, d), q, t):
            raw.append(torch.cat(list(self._chunks(block, q, t, z)), dim=0))
            labels.extend((*block.outcome, x) for x in range(2*d))
        return _instrument(torch.cat(raw, dim=1).reshape(*batch, len(labels), d, d), labels)

    @torch.no_grad()
    def _sample_step(self, rho, q, t, z, u):
        """Sample exactly one block per trajectory with the original uniform."""
        blocks = self._blocks(rho, q, t)
        masses = torch.stack([b.mass() for b in blocks], dim=1)
        if not bool(torch.isfinite(masses).all()) or bool((masses < -TOL).any()):
            raise RuntimeError("invalid attention probabilities")
        masses = masses.clamp_min(0)
        cdf = masses.cumsum(1)
        total = cdf[:, -1]
        if not torch.allclose(total, torch.ones_like(total), atol=TOL, rtol=0):
            raise RuntimeError("attention probabilities do not sum to one")
        target = torch.minimum(u * total, torch.nextafter(total, torch.zeros_like(total)))
        chosen = (target[:, None] >= cdf).sum(1)
        states, probabilities = torch.empty_like(rho), torch.empty_like(u)
        records = torch.empty(len(rho), 4, device=rho.device, dtype=torch.long)
        for i, block in enumerate(blocks):
            rows = (chosen == i).nonzero(as_tuple=True)[0]
            if not len(rows):
                continue
            # Remap the same uniform to its conditional interval. No extra
            # random number and no change to trajectory order or branch labels.
            lower = cdf[rows, i - 1] if i else 0
            v = (target[rows] - lower) / (cdf[rows, i] - lower)
            v = v.clamp(0, math.nextafter(1., 0.))
            part = block._replace(coeff=block.coeff.index_select(0, rows))
            labels = tuple((*block.outcome, x) for x in range(2*self.dimension))
            offset = 0
            for raw in self._chunks(part, q, t, z.index_select(0, rows)):
                batch = slice(offset, offset + len(raw))
                dest = rows[batch]
                # Check the two absolute masses before normalizing. Dividing
                # by the independently computed attention mass can amplify
                # cancellation for very rare records. Never drop a small mass.
                mass = raw.diagonal(dim1=-2, dim2=-1).sum((-2, -1)).real
                if (bool((mass <= 0).any()) or
                        not torch.allclose(mass, masses[dest, i], atol=TOL, rtol=0)):
                    raise RuntimeError("sampled block and readout probabilities disagree")
                result = _instrument(raw / mass[:, None, None, None], labels)
                sampled = sample_instrument(result, uniforms=v[batch])
                states[dest] = sampled.state
                records[dest] = sampled.outcome
                probabilities[dest] = sampled.probability * mass
                offset += len(raw)
        return states, records, probabilities

    @torch.no_grad()
    def generate(self, query_ket, *, count=1, stop_at=0, ancilla_kets=None,
                 uniforms=None, latent_generator=None, outcome_generator=None):
        """Sample a prefix or full path, preserving native random stream order."""
        _positive_int(count, "count")
        if type(stop_at) is not int or not 0 <= stop_at <= self.steps:
            raise ValueError("stop_at must be in 0,...,T")
        q = self._query_ket(query_ket)
        length = self.steps - stop_at
        if ancilla_kets is None:
            ancilla_kets = (haar_kets(length*count, 2, generator=latent_generator,
                                      device=self.device) if length else q.new_empty((0, 2)))
            ancilla_kets = ancilla_kets.reshape(length, count, 2)
        z = torch.as_tensor(ancilla_kets, dtype=COMPLEX, device=self.device)
        if uniforms is None:
            uniforms = torch.rand((length, count), dtype=REAL, device=self.device,
                                  generator=outcome_generator)
        u = torch.as_tensor(uniforms, dtype=REAL, device=self.device)
        if z.shape != (length, count, 2) or u.shape != (length, count):
            raise ValueError("recorded variates must match stage and sample counts")
        _check_kets(z, "ancilla_kets")
        if not bool(torch.isfinite(u).all()) or bool(((u < 0) | (u >= 1)).any()):
            raise ValueError("uniforms must lie in [0,1)")

        states = [maximally_mixed(count, self.dimension, device=self.device)]
        records = torch.empty(length, count, 4, dtype=torch.long, device=self.device)
        probabilities = torch.empty_like(u)
        for i, t in enumerate(range(self.steps, stop_at, -1)):
            state, records[i], probabilities[i] = self._sample_step(states[-1], q, t, z[i], u[i])
            states.append(state)
        return ReverseTrajectory(torch.stack(states), records, probabilities,
                                 torch.arange(self.steps, stop_at, -1, device=self.device),
                                 z.clone(), u.clone())
