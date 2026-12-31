"""Coherent SWAP comparison, Fourier readout and the dephasing control."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .states import (COMPLEX, InstrumentResult, _check_kets, _instrument,
                     _positive_int, index_basis)


@dataclass(frozen=True)
class KeyValues:
    """Each row holds a learned ket in the same phase convention as its circuit."""

    keys: Tensor
    values: Tensor

    def __post_init__(self):
        w = torch.as_tensor(self.keys, dtype=COMPLEX)
        v = torch.as_tensor(self.values, dtype=COMPLEX, device=w.device)
        if w.ndim != 2 or v.shape != w.shape or w.shape[0] < 1:
            raise ValueError("keys and values must have the same nonempty (n,d) shape")
        d = w.shape[1]
        if d < 2 or d & (d - 1):
            raise ValueError("reference dimension must be a qubit dimension 2**k, k>=1")
        _check_kets(w, "keys")
        _check_kets(v, "values")
        object.__setattr__(self, "keys", w)
        object.__setattr__(self, "values", v)

    @property
    def size(self) -> int:
        return self.keys.shape[0]

    @property
    def dimension(self) -> int:
        return self.keys.shape[1]


def attention_kraus(dictionary: KeyValues):
    """Contract the direct and swapped paths for each (beta, ell) outcome.

    The first label is the fixed zero bit in the saved records. The operator
    axes are the branch, discarded key wire, joint output SC and input S.
    """
    n, d = dictionary.size, dictionary.dimension
    identity = torch.eye(d, dtype=COMPLEX, device=dictionary.keys.device)
    basis = index_basis(n, device=identity.device)
    operators, outcomes = [], []
    keys = dictionary.keys
    for beta in range(2):
        sign = (-1)**beta
        for ell in range(n):
            bra = basis[ell].conj()
            direct = torch.einsum(
                "j,jw,jc,sx->wscx", bra, keys, dictionary.values, identity
            )
            swapped = torch.einsum(
                "j,js,jc,wx->wscx", bra, keys, dictionary.values, identity
            )
            operators.append(((direct + sign * swapped) / (2 * math.sqrt(n)))
                             .reshape(d, d * d, d))
            outcomes.append((0, beta, ell))
    return torch.stack(operators), tuple(outcomes)  # r,w,SC,S


def dephase_attention_instrument(result: InstrumentResult,
                                reference_count: int) -> InstrumentResult:
    """Discard index coherence while retaining every native ``(0,beta,ell)``.

    ``J_delta[beta,ell] = sum_ellprime J[beta,ellprime] / K`` acts on the
    unnormalized joint SC matrices. It preserves the beta-wise mean and Born
    mass, makes ell conditional on beta uniform, and keeps autograd through
    both states and probabilities. No computational-index record is retained.
    """
    _positive_int(reference_count, "reference_count")
    if not isinstance(result, InstrumentResult):
        raise ValueError("a native attention InstrumentResult is required")
    expected = tuple((0, beta, ell) for beta in range(2)
                     for ell in range(reference_count))
    raw = result.unnormalized
    if (result.outcomes != expected or raw.ndim < 3
            or raw.shape[-3] != 2 * reference_count
            or raw.shape[-1] != raw.shape[-2]):
        raise ValueError("attention branches must use canonical (0,beta,ell) order")
    # Keep all leading batch dimensions. The new axis -3 is the Fourier index.
    grouped = raw.reshape(*raw.shape[:-3], 2, reference_count,
                          raw.shape[-2], raw.shape[-1])
    averaged = grouped.sum(dim=-3, keepdim=True) / reference_count
    dephased = averaged.expand_as(grouped).reshape_as(raw)
    return _instrument(dephased, result.outcomes)
