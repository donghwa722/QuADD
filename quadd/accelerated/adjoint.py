"""CPU adjoint for the compact denoiser.

Build explicitly with `python3 quadd/accelerated/adjoint.py --build` on macOS or Linux.
Importing this file never builds or loads a native library. This implementation
supports first derivatives and preserves the complex128 circuit and wire order.
"""
from __future__ import annotations

import ctypes
import hashlib
import itertools
import os
import platform
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable


SOURCE = Path(__file__).with_name("adjoint.cpp")
SOURCES = (SOURCE, SOURCE.with_name("readout.cpp"))


def _binary_path():
    version = hashlib.sha256(b"".join(f.read_bytes() for f in SOURCES)).hexdigest()[:20]
    suffix = "dylib" if sys.platform == "darwin" else "so"
    return SOURCE.parent / "__pycache__" / f"adjoint_{platform.machine()}_{version}.{suffix}"


def build():
    binary = _binary_path()
    binary.parent.mkdir(exist_ok=True)
    flags = (["-dynamiclib", "-framework", "Accelerate"] if sys.platform == "darwin"
             else ["-shared", "-pthread"])
    # Do not turn on fast-math. Native multiply-add can still round differently.
    with tempfile.TemporaryDirectory(dir=binary.parent) as tmp:
        product = Path(tmp) / binary.name
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-fPIC",
                        "-Wall", "-Wextra", *flags, *map(str, SOURCES), "-o", str(product)],
                       check=True)
        os.replace(product, binary)
    return binary


@lru_cache(maxsize=2)
def load_sweep(factored=False):
    path = _binary_path()
    if not path.is_file():
        raise RuntimeError("Build the CPU adjoint first with python3 quadd/accelerated/adjoint.py --build")
    lib = ctypes.CDLL(str(path))
    sweep = lib.qsd_factored_sweep if factored else lib.qsd_sweep
    sweep.argtypes = [ctypes.c_int]*5 + [ctypes.c_void_p]*(11 if factored else 7)
    sweep.restype = ctypes.c_int
    return sweep


def _plain(value):
    return value.resolve_conj().resolve_neg().contiguous()


def _sweep(data, locals_, phase, rotations, workers, pack, dy=None, *, factors=None):
    # Validate all raw dimensions before exposing the buffers to C++.
    layers, rows = phase.shape
    factored = factors is not None
    if type(workers) is not int or type(pack) is not int:
        raise ValueError("workers and readout size must be integers")
    if factored:
        a, b = factors
        if not (pack in (4, 8, 16) and rows == 2*pack**3
                and a.shape == (2*pack, 2*pack) and b.shape == (pack**2, 4)
                and (data is None) == (dy is None)):
            raise ValueError("invalid factored sweep dimensions")
    wires, cols = rows.bit_length()-1, 8*pack if factored else data.shape[1]
    if not (2 <= wires <= 13 and 1 <= layers <= 64 and 1 <= workers <= 8
            and rows == 1 << wires and 8 <= cols <= 4096 and cols % 8 == 0
            and (data is None or data.shape == (rows, cols))
            and rotations.shape == (layers, rows-2)
            and locals_.shape == (layers-1, wires, 2, 2)
            and (dy is None or dy.shape == (rows, cols))):
        raise ValueError("unsupported dense denoiser dimensions")
    for tensor in (data, dy, locals_, phase, rotations, *(factors or ())):
        if tensor is not None and (tensor.device.type != "cpu" or tensor.dtype != torch.complex128
                                   or tensor.layout != torch.strided
                                   or not tensor.is_contiguous() or tensor.is_conj() or tensor.is_neg()):
            raise ValueError("adjoint requires plain complex128 CPU buffers")
    workers = min(workers, cols//8)
    out = None if factored and dy is not None else phase.new_empty((rows, cols))
    sums = (None if dy is None else
            torch.zeros((workers, layers, 8*wires+2*rows-2), dtype=torch.float64, device="cpu"))
    buffers = (data, dy, locals_, phase, rotations, out, sums)
    if factored:
        da = torch.empty_like(a) if dy is not None else None
        db = b.new_zeros((workers, *b.shape)) if dy is not None else None
        buffers += (a, b, da, db)
    sweep = load_sweep(True) if factored else load_sweep()
    status = sweep(wires, cols, layers, workers, pack,
                   *(t.data_ptr() if t is not None else None for t in buffers))
    if status:
        raise RuntimeError(f"CPU denoiser sweep failed with status {status}")
    if dy is None:
        return out
    local, zz, crx = sums.sum(0).split((8*wires, rows, rows-2), dim=1)
    du = torch.view_as_complex(local[1:].contiguous().view(layers-1, wires, 2, 2, 2))
    if factored:
        return da, db.sum(0), du, zz, crx
    return out, du, zz, crx


def _gate_buffers(local, phase, half):
    for a in (phase, half):
        if a.device.type != "cpu" or a.dtype != torch.float64 or a.ndim != 2:
            raise ValueError("expected real double CPU angles")
    z = torch.polar(torch.ones_like(phase), phase).contiguous()
    cs = torch.polar(torch.ones_like(half), half).contiguous()
    return _plain(local), z, cs


class _Adjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, columns, local, phase, half, workers, pack):
        u, z, cs = _gate_buffers(local, phase, half)
        output = _sweep(_plain(columns), u, z, cs, workers, pack)
        ctx.save_for_backward(output, u, z, cs)
        ctx.workers = workers
        ctx.pack = pack
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        y, u, z, cs = ctx.saved_tensors
        dx, du, dz, dh = _sweep(y, u, z, cs, ctx.workers, ctx.pack, _plain(grad))
        return dx, du, dz, dh, None, None


class _FactoredAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ad_s, vq, local, phase, half, workers, pack):
        a, b = _plain(ad_s), _plain(vq)
        u, z, cs = _gate_buffers(local, phase, half)
        output = _sweep(None, u, z, cs, workers, pack, factors=(a, b))
        ctx.save_for_backward(output, a, b, u, z, cs)
        ctx.workers, ctx.pack = workers, pack
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        y, a, b, u, z, cs = ctx.saved_tensors
        grads = _sweep(y, u, z, cs, ctx.workers, ctx.pack, _plain(grad), factors=(a, b))
        return (*grads, None, None)


def _local_matrices(circuit, features):
    angles = circuit.angles
    if circuit.feedback is not None:
        if features is None or features.shape != (circuit.feedback.shape[-1],):
            raise ValueError("attention feedback features required")
        angles = angles + circuit.feedback @ features
    elif features is not None:
        raise ValueError("unexpected feedback")
    half = angles[..., None, None] * .5
    eye = torch.eye(2, device=angles.device, dtype=circuit.paulis.dtype)
    y, x, z = (half.cos()*eye - 1j*half.sin()*circuit.paulis).unbind(2)
    return z @ (x @ y)


def _product(gates):
    result = gates[0].contiguous()
    for gate in gates[1:]:
        result = torch.kron(result, gate.contiguous())
    return result


@lru_cache(maxsize=24)
@torch.inference_mode(False)
def _control_plan(wires, reverse):
    # One tiny real design matrix for each possible number of controls.
    # Bit order agrees with the MSB-first computational basis.
    edges = tuple(itertools.combinations(range(wires), 2))
    if reverse:
        edges = tuple((j, i) for i, j in edges)
    positions, words = [], []
    for count in range(1, wires):
        target = wires-1-count if reverse else count
        positions.extend(i for i, (_, j) in enumerate(edges) if j == target)
        bits = torch.arange(count-1, -1, -1, device="cpu")
        labels = torch.arange(1 << count, device="cpu")
        words.append(((labels[:, None] >> bits) & 1).to(torch.float64) * .5)
    return edges, torch.tensor(positions, device="cpu"), words


def wire_phases(circuit):
    """Compute outcome-independent phases once per instrument call."""
    w = circuit.qubits
    if not 2 <= w <= 13 or circuit.edges != tuple(itertools.combinations(range(w), 2)):
        raise ValueError("the adjoint requires the original complete ZZ graph and at most 13 wires")
    phase = -.5 * (circuit.couplings @ circuit.zz_signs.T)
    halves = []
    for l, angles in enumerate(circuit.crx_angles):
        edges, order, words = _control_plan(w, bool(l % 2))
        if circuit.crx_edges[l] != edges:
            raise ValueError("unexpected order of controlled rotations")
        grouped = angles.index_select(0, order).split(tuple(range(1, w)))
        halves.append(torch.cat([m @ a for m, a in zip(words, grouped, strict=True)]))
    return phase, torch.stack(halves)


def apply_prepared(ad_s, vq, local, phases, *, workers, pack_readout, fuse_input=True):
    """Apply the remaining gates to (AD,S) ⊗ (V,Q) after the first local layer.

    local contains only layers 1..L-1. The packed K=4 path forms the Kronecker
    product in column tiles and contracts its adjoint directly into both factors.
    """
    if ad_s.ndim != 2 or vq.ndim != 2:
        raise ValueError("expected matrix factors for the first local layer")
    d = ad_s.shape[0] // 2
    if (d not in (4, 8, 16) or ad_s.shape != (2*d, 2*d)
            or vq.shape[0] != d*d or not 1 <= vq.shape[1] <= 4096//(2*d)):
        raise ValueError("invalid AD,S and V,Q factor sizes")
    phase, half = phases
    if fuse_input and pack_readout and vq.shape[1] == 4:
        return _FactoredAdjoint.apply(ad_s, vq, local, phase, half, workers, d)
    inputs = torch.kron(ad_s.contiguous(), vq.contiguous())
    return _Adjoint.apply(inputs, local, phase, half, workers, d if pack_readout else 0)


def apply_factored(circuit, memory, query, features, phases, *, workers, pack_readout=False):
    """Apply U to I_(AD,S) ⊗ V ⊗ q. Keep the first local layer factored."""
    w = circuit.qubits
    n = (w-1)//3
    if (w != 1+3*n or query.shape != (1 << n,) or memory.ndim != 2
            or memory.shape[0] != len(query)):
        raise ValueError("invalid AD,S,C,Q register sizes")
    local = _local_matrices(circuit, features)
    ad_s, c, q = local[0].split((1+n, n, n))
    rotated_v = _product(c) @ memory
    rotated_q = _product(q) @ query
    vq = (rotated_v[:, None, :] * rotated_q[None, :, None]).flatten(0, 1)
    inputs = torch.kron(_product(ad_s).contiguous(), vq.contiguous())
    return _Adjoint.apply(inputs, local[1:], *phases, workers, len(query) if pack_readout else 0)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", required=True)
    parser.parse_args()
    print(build())
