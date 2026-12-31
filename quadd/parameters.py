"""Portable fitted parameters. Files are read only on an explicit request."""
from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import json
from math import isclose
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "weights"


def architecture(model) -> dict:
    """Describe the current circuit independently of the saved fit metadata.

    Field names and strings follow the original training checkpoints. Readout
    and control subclasses add their own fields to this base description.
    """
    from .states import ATTENTION_BYPASS

    circuit = model.denoisers[0]
    routing = list(model._routing)
    return {
        "model_version": model.model_version,
        "system_qubits": model.system_qubits,
        "steps": model.steps,
        "layers": model.layers,
        "forward_rates": model.forward_schedule.rates.tolist(),
        "reference_count": model.reference_count,
        "feedback_features": 1 + model.index_qubits,
        "feedback_encoding": "beta sign followed by MSB-first Fourier-index bit signs",
        "simulator": "gatewise known-Q isometry; A_D basis columns contracted with recorded latent",
        "checkpoint_layers": model.checkpoint_layers,
        "attention_schedule": {
            "mode": "r1_off" if routing == [0.0] + [1.0] * (model.steps - 1) else "custom",
            "probabilities_R1_to_RT": routing,
        },
        "bypass_condition": "computational zero ket",
        "bypass_outcome": list(ATTENTION_BYPASS),
        "bypass_feedback": "zero features; no feedback variables at probability zero",
        "beta_record": "SWAP outcome",
        "comparison": "fixed_bank",
        "fixed_keys": False,
        "conditioning_interface": "actual pure quantum query in direct Q; learned query-independent K/V bank",
        "query_copies_per_full_trajectory": model.steps,
        "fixed_reference_preparations_per_full_trajectory": 2 * (model.steps - 1),
        "direct_query_input": "actual external query at every reverse step",
        "kv_preparation": {
            "input": "fixed computational-zero ket |0...0>; independent of external query",
            "parameterization": "independent",
            "layers": model.kv_layers,
            "chronological_blocks": ["local RY/RX/RZ", "ring RZZ"],
            "sharing": "independent key/value slots and reverse stages",
            "phase_convention": "circuit amplitudes retained without per-ket rephasing",
            "r1": "no K/V circuits; computational-zero memory",
            "query_dependence": "none; common K/V within each reverse stage",
            "bank_training": "K/V circuit weights remain trainable at their own stage",
        },
        "denoiser_architecture": {
            "chronological_blocks": ["local RY/RX/RZ", "all-pair RZZ", "directed CRX"],
            "rzz_edges": [list(edge) for edge in circuit.edges],
            "crx_edges_by_layer": [[list(edge) for edge in layer] for layer in circuit.crx_edges],
            "initialization": "original common parameters; added RZZ and CRX angles zero",
            "coupling_feedback": "shared across attention outcomes; original local-angle feedback preserved",
        },
    }


def _index():
    return json.loads((WEIGHTS / "index.json").read_text(encoding="utf-8"))


def list_models() -> tuple[str, ...]:
    """Diffusion fit IDs accepted by read_state and load_model."""
    return tuple(_index()["fits"])


def _checked_bytes(record):
    path = WEIGHTS / record["file"]
    if path.resolve().parent != WEIGHTS:
        raise ValueError("Invalid parameter path")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError(f"Parameter digest mismatch for {path.name}")
    return payload


def read_direct() -> dict:
    """The one-copy benchmark's 16-by-4 operator_real and operator_imag arrays."""
    return json.loads(_checked_bytes(_index()["direct"]))


def load_direct():
    """Return the complex 16-by-4 tensor for quadd.direct.output_law or sample."""
    import torch

    matrix = read_direct()
    return torch.complex(torch.tensor(matrix["operator_real"], dtype=torch.float64),
                         torch.tensor(matrix["operator_imag"], dtype=torch.float64))


def _saved_fields(schemas, name):
    # Subclasses replace complete fields, including nested architecture records.
    schema = schemas[name]
    base = _saved_fields(schemas, schema["extends"]) if schema["extends"] else {}
    return {**base, **schema["fields"]}


def _read_state(index, fit):
    import numpy as np
    import torch

    state = OrderedDict()
    state["_extra_state"] = _saved_fields(index["schemas"], fit["schema"])
    with np.load(BytesIO(_checked_bytes(fit)), allow_pickle=False) as arrays:
        for key in arrays.files:
            if key in state:
                raise ValueError(f"Duplicate parameter key {key}")
            state[key] = torch.from_numpy(arrays[key])
    state._metadata = OrderedDict(
        (key, {"version": index["module_version"]}) for key in index["module_names"]
    )
    return state


def read_state(name: str) -> OrderedDict:
    """Return a CPU state dictionary with buffers and original architecture metadata."""
    index = _index()
    return _read_state(index, index["fits"][name])


def build_model(name: str, *, accelerated: bool = False):
    """Construct the paper circuit at its recorded initialization, without loading a fit."""
    from .controls import Bypass, DeepBypass, Dephased
    from .model import QuADD, TracedQuery
    from .states import DepolarizingSchedule

    index = _index()
    fit = index["fits"][name]
    schema = fit["schema"]
    if accelerated and schema != "FourQubitQuADD":
        raise ValueError("The CPU extension is supported only for collision-4q")
    if schema == "FourQubitQuADD":
        if accelerated:
            from .accelerated import FourQubitQuADD as factory
        else:
            from .accelerated.compact import CompactQuADD as factory
    else:
        classes = (QuADD, TracedQuery, Bypass, DeepBypass, Dephased)
        factory = {cls.__name__: cls for cls in classes}[schema]

    fields = _saved_fields(index["schemas"], schema)
    kwargs = {"seed": fit["seed"]}
    if factory is not DeepBypass:
        kwargs.update(system_qubits=fields["system_qubits"], steps=fields["steps"],
                      layers=fields["layers"], reference_count=fields["reference_count"],
                      kv_layers=fields["kv_preparation"]["layers"],
                      checkpoint_layers=fields["checkpoint_layers"])
    model = factory(**kwargs)
    # CPU cosine implementations can differ in their last bits. Check the
    # schedule, then retain the exact paper rates for strict checkpoint loading.
    recorded = DepolarizingSchedule(fields["forward_rates"])
    actual = model.forward_schedule.rates.tolist()
    if len(actual) != recorded.steps or not all(
        isclose(a, b, rel_tol=0, abs_tol=1e-14)
        for a, b in zip(actual, recorded.rates.tolist())
    ):
        raise ValueError(f"Unexpected depolarizing schedule for {name}")
    model.forward_schedule = recorded
    return model


def load_model(name: str, *, accelerated: bool = False):
    """Load one diffusion fit in evaluation mode with all parameters frozen.

    The four-qubit fit uses the pure PyTorch implementation by default.
    Its accelerated backend requires the separately compiled CPU extension.
    This function never generates samples or advances training.
    """
    model = build_model(name, accelerated=accelerated)
    model.load_state_dict(read_state(name), strict=True)
    return model.eval().requires_grad_(False)
