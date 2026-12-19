"""HuggingFace / PyTorch integration.

``TrustChainCallback`` plugs into ``transformers.Trainer`` (and TRL trainers
such as ``DPOTrainer``, which subclass it). It never changes training; it
only hashes and signs, so no retraining is needed.

Usage::

    cb = TrustChainCallback(chain, [operator_key], stage="fine-tuning",
                            inputs=[base_weights_artifact, ft_data.artifact()],
                            audits=[audit_digest], config={"lr": 2e-5})
    trainer = Trainer(..., callbacks=[cb])
    trainer.train()
    trainer.save_model(out_dir)
    cb.finalize(out_dir)          # commits final weights and signs the stage
"""

from __future__ import annotations

import os
import time
from typing import Any

from .attestation import MERKLE_ALG, Artifact
from .chain import Chain
from .keys import SigningKey
from .weights import DEFAULT_CHUNK, commit_safetensors, commit_state_dict

try:  # transformers is optional at import time
    from transformers import TrainerCallback as _Base
except Exception:  # pragma: no cover
    _Base = object


class TrustChainCallback(_Base):
    def __init__(self, chain: Chain, signers: list[SigningKey], *, stage: str,
                 inputs: list[Artifact], audits: list[str] | None = None,
                 config: dict | None = None, output_name: str = "model",
                 output_kind: str = "weights", chunk_size: int = DEFAULT_CHUNK,
                 verify_input_weights: bool = True, code_digest: bytes | None = None,
                 release_version: int | None = None):
        self.chain, self.signers, self.stage = chain, signers, stage
        self.inputs, self.audits = inputs, audits or []
        self.config = dict(config or {})
        self.output_name, self.output_kind = output_name, output_kind
        self.chunk_size, self.verify_input_weights = chunk_size, verify_input_weights
        self.code_digest, self.release_version = code_digest, release_version
        self.checkpoints: list[dict] = []
        self.timings: dict[str, float] = {}

    # -- Trainer hooks --------------------------------------------------------
    def on_train_begin(self, args, state, control, model=None, **kw):
        if not (self.verify_input_weights and model is not None):
            return
        t0 = time.perf_counter()
        weights_in = [a for a in self.inputs if a.kind == "weights"]
        if weights_in:
            art = weights_in[0]
            sd = {k: v for k, v in model.state_dict().items()}
            wc = commit_state_dict(art.name, sd, int(art.annotations.get("chunkSize", self.chunk_size)))
            if wc.root.hex() != art.digest[MERKLE_ALG]:
                raise RuntimeError(
                    f"[TrustChain] model loaded for {self.stage} does not match attested input {art.name!r}"
                )
        self.timings["verify_inputs_s"] = time.perf_counter() - t0

    def on_save(self, args, state, control, **kw):
        ckpt = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        files = [f for f in os.listdir(ckpt) if f.endswith(".safetensors")] if os.path.isdir(ckpt) else []
        if not files:
            return
        t0 = time.perf_counter()
        wc = commit_safetensors(f"{self.output_name}@step{state.global_step}", ckpt, self.chunk_size)
        self.checkpoints.append({"step": state.global_step, MERKLE_ALG: wc.root.hex(), "n": wc.n})
        self.timings["checkpoint_commit_s"] = self.timings.get("checkpoint_commit_s", 0) + time.perf_counter() - t0

    # -- explicit end of stage ------------------------------------------------
    def finalize(self, model_dir: str) -> dict:
        t0 = time.perf_counter()
        wc = commit_safetensors(self.output_name, model_dir, self.chunk_size)
        self.timings["final_commit_s"] = time.perf_counter() - t0
        cfg = {**self.config, "checkpoints": self.checkpoints}
        env = self.chain.attest_stage(
            self.signers, stage=self.stage, inputs=self.inputs,
            outputs=[wc.artifact(kind=self.output_kind)], code_digest=self.code_digest,
            config=cfg, audits=self.audits, release_version=self.release_version,
        )
        return {"envelope": env, "commitment": wc, "timings": dict(self.timings)}
