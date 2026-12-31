"""Controls with the same initialization and outgoing query readout as QuADD."""
from __future__ import annotations

import torch

from .attention import dephase_attention_instrument
from .gates import Denoiser, denoiser_edges
from .model import QuADD
from .states import ATTENTION_BYPASS

DEEP_LAYERS_R1_TO_R6 = (5, 5, 5, 5, 6, 6)
DEPHASED_MODEL_VERSION = "fixed_bank_index_dephased_qmgm_v1_20261120"
BYPASS_MODEL_VERSION = "fixed_bank_all_bypass_qmgm_v1_20261120"


class Dephased(QuADD):
    """Remove index coherence before Fourier readout and retain the resulting label."""

    @property
    def model_version(self):
        return DEPHASED_MODEL_VERSION

    def get_extra_state(self):
        state = super().get_extra_state()
        state.update({
            "ablation_arm": "dephased",
            "attention_variant": "fixed_bank_index_dephased_v1",
            "attention_active_stages": list(range(2, self.steps + 1)),
            "attention_bypass_stages": [1],
            "index_dephasing": {
                "basis": "computational index basis before Fourier measurement",
                "operation": "nonselective; computational-index record discarded",
                "branch_rule": "sum unnormalized joint SC outputs over ell, divide by K, repeat for every ell at fixed beta",
                "retained_records": "beta, Fourier ell, denoising m, X-basis query j",
                "feedback": "native beta sign and MSB-first ell bit signs retained",
            },
        })
        return state

    def attention(self, rho_system, query_ket, t):
        result = super().attention(rho_system, query_ket, t)
        return dephase_attention_instrument(result, self.reference_count)


class Bypass(QuADD):
    """Use the denoiser without attention or feedback at every step."""

    def __init__(self, system_qubits=2, steps=6, **kwargs):
        super().__init__(system_qubits, steps, **kwargs)
        self._routing = (0.0,) * steps
        for modules in (self.query_features, self.key_preparations,
                        self.value_preparations):
            for parameter in modules.parameters():
                parameter.requires_grad_(False)
                parameter.grad = None
        for denoiser in self.denoisers:
            if denoiser.feedback is not None:
                denoiser.feedback.requires_grad_(False)
                denoiser.feedback.grad = None

    @property
    def model_version(self):
        return BYPASS_MODEL_VERSION

    def get_extra_state(self):
        state = super().get_extra_state()
        state.update({
            "ablation_arm": "bypass",
            "attention_variant": "fixed_bank_all_bypass_v1",
            "attention_active_stages": [],
            "attention_bypass_stages": list(range(1, self.steps + 1)),
            "beta_record": "not generated; every step uses the bypass label",
            "bypass_feedback": "R1 None; retained R2..RT feedback tensors frozen with zero features",
            "inactive_modules": ["key_preparations", "value_preparations",
                                 "query_features", "denoiser feedback"],
            "optimized_parameters": "current denoiser base parameters, excluding feedback",
            "fixed_reference_preparations_per_full_trajectory": 0,
        })
        state["kv_preparation"] = {
            **state["kv_preparation"],
            "execution": "retained tensors only; never prepared in this arm",
            "bank_training": "all K/V circuits frozen and excluded from the optimizer",
        }
        return state

    def _stage_modules(self, step):
        # Inherited prefix checks and freeze_stage need only the denoiser.
        # Its retained feedback remains frozen and is filtered below.
        return (self.denoisers[step],)

    def _stage_parameters(self, step):
        return tuple(parameter for name, parameter in
                     self.denoisers[step].named_parameters()
                     if name != "feedback")

    @property
    def stage_variable_counts(self):
        return tuple(sum(parameter.numel() for parameter in
                         self._stage_parameters(step))
                     for step in range(self.steps))

    def activate_stage(self, t):
        step = self._time(t)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        active = self._stage_parameters(step)
        for parameter in active:
            parameter.requires_grad_(True)
        return active

    def outcome_features(self, t, outcome):
        step = self._time(t)
        if tuple(outcome) != ATTENTION_BYPASS:
            raise ValueError("the all-bypass arm accepts only the bypass outcome")
        feedback = self.denoisers[step].feedback
        return (None if feedback is None else
                feedback.new_zeros(feedback.shape[-1]))

    def attention(self, rho_system, query_ket, t):
        self._time(t)
        raise ValueError("attention is disabled at every stage in the bypass arm")


class DeepBypass(Bypass):
    """Keep native R1..R6 weights, then append trainable identity layers."""

    def __init__(self, *, seed=0):
        super().__init__(seed=seed)
        with torch.no_grad():
            for step, depth in enumerate(DEEP_LAYERS_R1_TO_R6):
                old = self.denoisers[step]
                new = Denoiser(7, depth, seed=seed + 200 + step,
                               feedback_features=0, edges=denoiser_edges(2))
                for name, value in new.named_parameters():
                    value.zero_()
                    value[:2].copy_(getattr(old, name))
                self.denoisers[step] = new

    @property
    def model_version(self):
        return "q_readout_deep_bypass_v1_20261217"

    def get_extra_state(self):
        state = super().get_extra_state()
        state.update(
            ablation_arm="deep_bypass",
            layers=list(DEEP_LAYERS_R1_TO_R6),
            feedback_features=0,
            feedback_encoding="none",
            bypass_feedback="no feedback tensors in the expanded denoisers",
            inactive_modules=["key_preparations", "value_preparations", "query_features"],
        )
        arch = state["denoiser_architecture"]
        arch.pop("crx_edges_by_layer")
        arch.update(
            layers_R1_to_R6=list(DEEP_LAYERS_R1_TO_R6),
            crx_edges_by_stage_and_layer_R1_to_R6=[
                [[list(edge) for edge in layer] for layer in circuit.crx_edges]
                for circuit in self.denoisers
            ],
            initialization="native first two base layers, extra trainable layers at zero",
            coupling_feedback="none",
        )
        return state
