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
from .data import verify_records
from .keys import SigningKey
from .modelfiles import commit_model_files
from .weights import DEFAULT_CHUNK, WeightCommitment, commit_safetensors, commit_state_dict

try:  # transformers is optional at import time
    from transformers import TrainerCallback as _Base
except Exception:  # pragma: no cover
    _Base = object


def _dedupe_shared_storage(state: dict, model) -> dict:
    """Fallback for transformers < 5: drop aliased (tied) tensors the way
    ``save_pretrained`` does, keeping the name the model does not list as tied."""
    tied = set(getattr(model, "_tied_weights_keys", None) or [])
    groups: dict[tuple, list[str]] = {}
    for name, t in state.items():
        try:
            key = (t.device.type, t.untyped_storage().data_ptr())
        except Exception:
            key = (id(t),)
        groups.setdefault(key, []).append(name)
    out = dict(state)
    for names in groups.values():
        if len(names) > 1:
            keep = next((n for n in sorted(names) if n not in tied), sorted(names)[0])
            for n in names:
                if n != keep:
                    out.pop(n, None)
    return out


def save_ready_state_dict(model) -> dict:
    """The tensors ``model.save_pretrained`` would write, under the names it
    would write them with.

    transformers 5 renames some checkpoint keys at load time (for example
    GPT-NeoX/Pythia ``embed_out.weight`` -> ``lm_head.weight``) and reverts
    the renaming at save time; it also drops tied aliases. Weight leaves are
    ordered and labelled by tensor name, so hashing the raw in-memory
    ``state_dict`` gives a different root from the same weights on disk.
    Applying the same two steps as ``save_pretrained`` makes the in-memory
    root equal to ``commit_safetensors`` on the saved directory.
    """
    state = dict(model.state_dict())
    try:
        from transformers.modeling_utils import remove_tied_weights_from_state_dict
    except Exception:  # transformers < 5 or plain nn.Module
        remove_tied_weights_from_state_dict = None
    if remove_tied_weights_from_state_dict is not None and hasattr(model, "config"):
        state = remove_tied_weights_from_state_dict(state, model)
    else:
        state = _dedupe_shared_storage(state, model)
    try:
        from transformers.core_model_loading import revert_weight_conversion
    except Exception:
        revert_weight_conversion = None
    if revert_weight_conversion is not None and hasattr(model, "config"):
        state = dict(revert_weight_conversion(model, state))
    return state


def commit_hf_model(name: str, model, chunk_size: int = DEFAULT_CHUNK):
    """Commit an in-memory HF model; equals ``commit_safetensors`` on the
    directory ``model.save_pretrained`` would produce (same dtype)."""
    return commit_state_dict(name, save_ready_state_dict(model), chunk_size)


class TrustChainCallback(_Base):
    def __init__(self, chain: Chain, signers: list[SigningKey], *, stage: str,
                 inputs: list[Artifact], audits: list[str] | None = None,
                 config: dict | None = None, output_name: str = "model",
                 output_kind: str = "weights", chunk_size: int = DEFAULT_CHUNK,
                 verify_input_weights: bool = True, code_digest: bytes | None = None,
                 release_version: int | None = None,
                 input_records: dict | None = None,
                 preverified: tuple[Any, WeightCommitment] | None = None,
                 commit_files: bool = True):
        """``input_records``: dataset artifact name -> the records the trainer
        will read; each is re-checked against its attested root at train start.
        ``preverified``: (model, commitment) from ``verify_and_load``. The input
        weight hash at train start is skipped only if the trainer receives that
        same in-memory model object, so the verified bytes never left memory."""
        self.chain, self.signers, self.stage = chain, signers, stage
        self.inputs, self.audits = inputs, audits or []
        self.config = dict(config or {})
        self.output_name, self.output_kind = output_name, output_kind
        self.chunk_size, self.verify_input_weights = chunk_size, verify_input_weights
        self.code_digest, self.release_version = code_digest, release_version
        self.input_records = dict(input_records or {})
        self.preverified = preverified
        self.commit_files = commit_files
        self.checkpoints: list[dict] = []
        self.timings: dict[str, float] = {}

    # -- Trainer hooks --------------------------------------------------------
    def on_train_begin(self, args, state, control, model=None, **kw):
        t0 = time.perf_counter()
        for art in self.inputs:
            if art.kind == "dataset" and art.name in self.input_records:
                if not verify_records(self.input_records[art.name], art):
                    raise RuntimeError(
                        f"[TrustChain] dataset {art.name!r} read for {self.stage} does not match its attested root"
                    )
        self.timings["verify_datasets_s"] = time.perf_counter() - t0
        if not (self.verify_input_weights and model is not None):
            return
        t0 = time.perf_counter()
        weights_in = [a for a in self.inputs if a.kind == "weights"]
        if weights_in and self.preverified is not None:
            pm, pwc = self.preverified
            art = weights_in[0]
            base = model.get_base_model() if hasattr(model, "get_base_model") else None  # PEFT wrapper
            if (pm is model or pm is base) and pwc.root.hex() == art.digest[MERKLE_ALG]:
                self.timings["verify_inputs_s"] = 0.0
                self.timings["verify_inputs_skipped"] = 1.0
                return
        if weights_in:
            art = weights_in[0]
            cs = int(art.annotations.get("chunkSize", self.chunk_size))
            wc = commit_hf_model(art.name, model, cs)
            if wc.root.hex() != art.digest[MERKLE_ALG]:
                # older attestations may have hashed the raw state_dict; accept that form too
                raw = commit_state_dict(art.name, dict(model.state_dict()), cs)
                if raw.root.hex() != art.digest[MERKLE_ALG]:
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
        outputs = [wc.artifact(kind=self.output_kind)]
        if self.commit_files:  # config, tokenizer, generation settings, custom code
            outputs.append(commit_model_files(f"{self.output_name}/files", model_dir, weights=self.output_name))
        self.timings["final_commit_s"] = time.perf_counter() - t0
        cfg = {**self.config, "checkpoints": self.checkpoints}
        env = self.chain.attest_stage(
            self.signers, stage=self.stage, inputs=self.inputs,
            outputs=outputs, code_digest=self.code_digest,
            config=cfg, audits=self.audits, release_version=self.release_version,
        )
        return {"envelope": env, "commitment": wc, "timings": dict(self.timings)}
