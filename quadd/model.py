"""Stepwise generation and training interfaces for Sections 2 and 3.

TracedQuery implements the shared circuit and the baseline that discards Q.
QuADD retains the X-basis outcomes of Q at every step. The comparison models
in controls.py change only the specified parts of this circuit.
"""
from __future__ import annotations

import torch
from torch import nn

from .attention import KeyValues, attention_kraus
from .gates import CircuitUnitary, Denoiser, IdentityUnitary, denoiser_edges, denoising_isometry
from .states import (
    ATTENTION_BYPASS, COMPLEX, REAL, DepolarizingSchedule, ReverseTrajectory,
    StagePool, _check_density, _check_kets, _instrument, _positive_int, haar_kets,
    maximally_mixed, pure_density, sample_instrument,
)


class TracedQuery(nn.Module):
    """Trainable keys and values shared across inputs, with a fresh query per step."""

    def __init__(self, system_qubits=2, steps=6, *, reference_count=4, layers=2,
                 kv_layers=2, seed=0, checkpoint_layers=True):
        super().__init__()
        _positive_int(system_qubits, "system_qubits")
        _positive_int(steps, "steps")
        _positive_int(layers, "layers")
        self.system_qubits, self.steps, self.layers = system_qubits, steps, layers
        self.dimension = 2**system_qubits
        self.forward_schedule = DepolarizingSchedule.cosine(steps)
        _positive_int(kv_layers, "kv_layers")
        _positive_int(reference_count, "reference_count")
        if reference_count < 2 or reference_count & (reference_count - 1):
            raise ValueError("reference_count must be a power of two greater than one")
        self.reference_count = reference_count
        self.kv_layers = kv_layers
        self.index_qubits = reference_count.bit_length() - 1
        self.checkpoint_layers = bool(checkpoint_layers)

        # R1 skips attention. The system rotation at RT is the identity.
        self._routing = (0.0,) + (1.0,) * (steps - 1)
        self.query_features = nn.ModuleList([
            (CircuitUnitary(system_qubits, layers, seed=seed + 100 + t)
             if t < steps - 1 and self._routing[t] > 0
             else IdentityUnitary(self.dimension))
            for t in range(steps)
        ])
        self.denoisers = nn.ModuleList([
            Denoiser(1 + 3 * system_qubits, layers, seed=seed + 200 + t,
                     feedback_features=1 + self.index_qubits if t > 0 else 0,
                     edges=denoiser_edges(system_qubits))
            for t in range(steps)
        ])
        self.key_preparations = nn.ModuleList()
        self.value_preparations = nn.ModuleList()
        for step in range(steps):
            keys, values = nn.ModuleList(), nn.ModuleList()
            if step > 0:
                base_seed = seed + 10000 + 2 * reference_count * step
                for slot in range(reference_count):
                    keys.append(CircuitUnitary(system_qubits, kv_layers,
                                               seed=base_seed + slot))
                    values.append(CircuitUnitary(system_qubits, kv_layers,
                                                 seed=base_seed + reference_count + slot))
            self.key_preparations.append(keys)
            self.value_preparations.append(values)

    @property
    def device(self):
        return self.denoisers[0].angles.device

    @property
    def model_version(self):
        return "query_independent_learned_bank_qmgm_v1_20261114"

    def attention_probability(self, t):
        return self._routing[self._time(t)]

    def get_extra_state(self):
        """Use the training runs' architecture fields for strict parameter loading."""
        from .parameters import architecture
        return architecture(self)

    def set_extra_state(self, state: dict) -> None:
        if state != self.get_extra_state():
            raise ValueError("checkpoint architecture/schedule does not match this model")

    def _time(self, t: int) -> int:
        if isinstance(t, bool) or not isinstance(t, int) or not 1 <= t <= self.steps:
            raise ValueError(f"t must be in 1,...,{self.steps}")
        return t - 1

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Check architecture metadata before any checkpoint tensor is copied."""
        if "_extra_state" not in state_dict:
            raise ValueError("query-conditioned checkpoints require architecture metadata")
        self.set_extra_state(state_dict["_extra_state"])
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _stage_modules(self, step):
        return (self.query_features[step], self.denoisers[step],
                self.key_preparations[step], self.value_preparations[step])

    @property
    def stage_variable_counts(self):
        return tuple(sum(p.numel() for module in self._stage_modules(step)
                         for p in module.parameters())
                     for step in range(self.steps))

    def activate_stage(self, t):
        step = self._time(t)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        active = tuple(p for module in self._stage_modules(step)
                       for p in module.parameters())
        for parameter in active:
            parameter.requires_grad_(True)
        return active

    def freeze_stage(self, t):
        step = self._time(t)
        for module in self._stage_modules(step):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
                parameter.grad = None

    def _query_ket(self, query_ket):
        q = torch.as_tensor(query_ket, dtype=COMPLEX, device=self.device)
        if q.shape != (self.dimension,):
            raise ValueError("one pure query ket with the system dimension is required")
        _check_kets(q, "query")
        return q

    def prepare_kv(self, query_ket, t):
        """Prepare every key and value from |0...0> with step-specific angles."""
        query = self._query_ket(query_ket)
        zero = torch.zeros_like(query)
        zero[0] = 1
        step = self._time(t)
        if not self.key_preparations[step]:
            raise ValueError("R1 does not prepare keys or values")
        keys = torch.stack([circuit.unitary() @ zero
                            for circuit in self.key_preparations[step]])
        values = torch.stack([circuit.unitary() @ zero
                              for circuit in self.value_preparations[step]])
        return keys, values

    def attention(self, rho_system, query_ket, t):
        """Apply QMGM and retain the joint system and memory on each branch."""
        step = self._time(t)
        dictionary = KeyValues(*self.prepare_kv(query_ket, t))
        rho = torch.as_tensor(rho_system, dtype=COMPLEX, device=self.device)
        _check_density(rho, self.dimension)
        query = self.query_features[step].unitary()
        comparison_state = query @ rho @ query.mH
        operators, labels = attention_kraus(dictionary)
        raw = torch.einsum("rwpi,...ij,rwqj->...rpq",
                           operators, comparison_state, operators.conj())
        return _instrument(raw, labels)

    def outcome_features(self, t, outcome):
        self._time(t)
        if tuple(outcome) == ATTENTION_BYPASS:
            if self.attention_probability(t) != 0:
                raise ValueError("bypass is not enabled at this stage")
            return None
        if self.attention_probability(t) == 0 or len(outcome) != 3:
            raise ValueError("invalid attention outcome at this stage")
        alpha, beta, ell = outcome
        if alpha != 0 or beta not in (0, 1) or not 0 <= ell < self.reference_count:
            raise ValueError("invalid fixed-key comparison outcome")
        return torch.tensor([2*beta-1] + [1-2*((ell >> bit)&1)
            for bit in range(self.index_qubits-1, -1, -1)], dtype=REAL, device=self.device)

    def reverse_instrument(self, rho_system, query_ket, t, *, ancilla_kets):
        """Compute all conditional states and Born probabilities before sampling."""
        step = self._time(t)
        d = self.dimension
        q = self._query_ket(query_ket)
        rho = torch.as_tensor(rho_system, dtype=COMPLEX, device=self.device)
        _check_density(rho, d)
        z = torch.as_tensor(ancilla_kets, dtype=COMPLEX, device=self.device)
        if z.shape not in ((2,), (*rho.shape[:-2], 2)):
            raise ValueError("ancilla_kets must be (2,) or match the system batch")
        _check_kets(z, "ancilla_kets")
        if self.attention_probability(t) == 0:
            zero = torch.zeros(d, dtype=COMPLEX, device=self.device)
            zero[0] = 1
            joint = torch.einsum("...ij,kl->...ikjl", rho, pure_density(zero)).reshape(
                *rho.shape[:-2], d*d, d*d)
            joints, outcomes = joint.unsqueeze(-3), (ATTENTION_BYPASS,)
        else:
            attention = self.attention(rho, q, t)
            joints, outcomes = attention.unnormalized, attention.outcomes
        raw, labels = [], []
        circuit = self.denoisers[step]
        for index, outcome in enumerate(outcomes):
            operators = denoising_isometry(
                circuit, q, z, self.outcome_features(t, outcome),
                checkpoint_layers=self.checkpoint_layers)
            branches = self._readout(operators, joints[..., index, :, :])
            raw.append(branches)
            labels.extend((*outcome, code) for code in range(branches.shape[-3]))
        return _instrument(torch.cat(raw, dim=-3), labels)

    def _readout(self, operators, joint):
        """Trace memory C and query Q together, retaining only the ancilla bit m."""
        return torch.einsum("...mesu,...uv,...metv->...mst", operators,
                            joint, operators.conj())

    def forward(self, rho_system, query_ket, t, *, ancilla_kets):
        return self.reverse_instrument(rho_system, query_ket, t,
                                       ancilla_kets=ancilla_kets)

    @torch.no_grad()
    def generate(self, query_ket, *, count=1, stop_at=0, ancilla_kets=None,
                 uniforms=None, latent_generator=None, outcome_generator=None):
        """Generate trajectories, optionally replaying supplied fixed variates."""
        _positive_int(count, "count")
        if (isinstance(stop_at, bool) or not isinstance(stop_at, int)
                or not 0 <= stop_at <= self.steps):
            raise ValueError("invalid stopping stage")
        q = self._query_ket(query_ket)
        length = self.steps - stop_at
        z = ((haar_kets(length*count, 2, generator=latent_generator,
                        device=self.device).reshape(length, count, 2)
              if length else torch.empty((0, count, 2), dtype=COMPLEX, device=self.device))
             if ancilla_kets is None else torch.as_tensor(ancilla_kets, dtype=COMPLEX,
                                                         device=self.device))
        u = (torch.rand((length, count), dtype=REAL, generator=outcome_generator,
                        device=self.device)
             if uniforms is None else torch.as_tensor(uniforms, dtype=REAL,
                                                       device=self.device))
        if z.shape != (length, count, 2) or u.shape != (length, count):
            raise ValueError("recorded variates must match stages and count")
        if length:
            _check_kets(z, "ancilla_kets")
        if not bool(torch.isfinite(u).all()) or bool(((u < 0) | (u >= 1)).any()):
            raise ValueError("Born uniforms must be finite and in [0,1)")
        rho = maximally_mixed(count, self.dimension, device=self.device)
        states, records, probabilities = [rho], [], []
        for execution, t in enumerate(range(self.steps, stop_at, -1)):
            result = self.reverse_instrument(rho, q, t, ancilla_kets=z[execution])
            sampled = sample_instrument(result, uniforms=u[execution])
            rho = sampled.state
            states.append(rho)
            records.append(sampled.outcome)
            probabilities.append(sampled.probability)
        return ReverseTrajectory(
            torch.stack(states),
            torch.stack(records) if length else torch.empty((0, count, 4), dtype=torch.long,
                                                            device=self.device),
            torch.stack(probabilities) if length else torch.empty((0, count), dtype=REAL,
                                                                  device=self.device),
            torch.arange(self.steps, stop_at, -1, device=self.device), z.clone(), u.clone())

    def make_stage_pool(self, t, query_ket, *, count=128, latent_generator=None,
                        outcome_generator=None):
        """Prepare the inputs to R(t) by running the frozen steps R(T) through R(t+1)."""
        self._time(t)
        _positive_int(count, "count")
        for step in range(t, self.steps):
            for module in self._stage_modules(step):
                if any(p.requires_grad for p in module.parameters()):
                    raise ValueError("freeze the completed prefix, including K/V, before making a pool")
        prefix = self.generate(query_ket, count=count, stop_at=t,
                               latent_generator=latent_generator,
                               outcome_generator=outcome_generator)
        z = haar_kets(count, 2, generator=latent_generator, device=self.device)
        return StagePool(t, prefix, z)


class QuADD(TracedQuery):
    """Keep one fresh input Q per stage and record two outgoing X-basis bits.

    Each native (alpha, beta, ell, m) branch is split into four outcomes j,
    packed as (alpha, beta, ell, 4*m+j). Summing j before normalization
    recovers the native instrument. At K=4, there are 64 branches at R6–R2
    and eight at R1, where the original attention bypass remains in effect.
    """

    def __init__(self, system_qubits=2, steps=6, **kwargs):
        if system_qubits != 2:
            raise ValueError("Use FourQubitQuADD for the four-qubit implementation")
        super().__init__(system_qubits, steps, **kwargs)
        hadamard = torch.tensor(((1, 1), (1, -1)), dtype=COMPLEX) / 2**.5
        self.register_buffer("query_readout_basis", torch.kron(hadamard, hadamard), persistent=False)

    def get_extra_state(self):
        state = super().get_extra_state()
        state["outgoing_query_readout"] = {
            "basis": ["X", "X"],
            "stages": list(range(1, self.steps + 1)),
            "record": ["alpha", "beta", "ell", "4*m+j"],
            "j_order": ["++", "+-", "-+", "--"],
            "query_copies_added": 0,
        }
        return state

    def _readout(self, operators, joint):
        """Project outgoing Q in X, then trace C. The last record is 4*m+j."""
        d = self.dimension
        operators = operators.unflatten(-3, (d, d))
        basis = self.query_readout_basis.conj()
        rotated = torch.einsum("jq,...mcqsu->...mcjsu", basis, operators)
        branches = torch.einsum("...mcjsu,...uv,...mcjtv->...mjst", rotated,
                                joint, rotated.conj())
        return branches.flatten(-4, -3)
