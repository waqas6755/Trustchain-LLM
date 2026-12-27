# TrustChain-LLM (prototype v0.1)

Code for the paper *TrustChain-LLM: End-to-End Cryptographic Provenance and Integrity for the Large Language Model Lifecycle* (W. Ahmed and R. Saleem Butt). Repository: https://github.com/waqas6755/Trustchain-LLM

End-to-end provenance and integrity for the LLM lifecycle. Every stage
(data collection, pre-training, fine-tuning, alignment, deployment,
inference) commits its artifacts to Merkle roots and signs an in-toto
attestation that links to the previous stage. A verifier walks the chain
back from the served model. Nothing in training changes, so no retraining
is needed.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core: cryptography + numpy only
pip install -e ".[hf]"           # HuggingFace / PyTorch integration
pytest -q                        # 23 core tests (+7 HF tests with [hf])
trustchain attacks               # run the attack suite on a toy lifecycle
```

On the DGX Spark (aarch64, CUDA 13), install PyTorch from the CUDA 13
wheel index for your platform before `pip install -e ".[hf]"`.

## Layout

| Module | Role | Spec property |
| --- | --- | --- |
| `hashing.py` | SHA-256, RFC 6962 domain separation, canonical JSON | A1 |
| `merkle.py` | Merkle tree, size-bound root, compact subset proofs | P1, P4 |
| `keys.py`, `dsse.py` | ECDSA P-256 keys, DSSE envelopes, threshold co-signing | P2 |
| `attestation.py` | in-toto Statement v1 for stages, audits, receipts | P2, P3 |
| `chain.py` | append-only hash-linked chain (local stand-in for Rekor) | P3 |
| `verify.py` | trust policy, chain verification, rollback guard | P2, P3, P5 |
| `data.py` | dataset commitments, subset proofs, tamper localisation | P1, P4 |
| `weights.py` | safetensors / state-dict commitments (shard-independent) | P1 |
| `audit.py` | detector plug-in interface, signed audit verdicts | P5 |
| `infer.py` | verifying loader, runtime chunk sampler, signed receipts | P6 |
| `hf.py` | `TrustChainCallback` for `transformers.Trainer` / TRL, `commit_hf_model` | all |
| `attacks.py` | attack suite mapped to OWASP LLM03/LLM04 | eval |
| `testing.py` | toy six-stage lifecycle with numpy models | tests |

## Using it in a real fine-tuning run

```python
from trustchain import Chain, SigningKey, commit_hf_dataset, commit_safetensors, Auditor
from trustchain.hf import TrustChainCallback

chain = Chain.open("runs/llama8b/chain")
op = SigningKey.load("keys/finetuner.pem")
base = commit_safetensors("llama-3.1-8b", "models/llama-3.1-8b").artifact()  # or read from the previous stage
data = commit_hf_dataset("sft-data", ds)
audit_digest, _ = Auditor(auditor_key, my_detector).audit(chain, "fine-tuning", data.artifact(), list(ds))

cb = TrustChainCallback(chain, [op], stage="fine-tuning",
                        inputs=[base, data.artifact()], audits=[audit_digest],
                        config={"lr": 2e-5, "lora_r": 16})
trainer = SFTTrainer(..., callbacks=[cb])
trainer.train(); trainer.save_model("out/sft")
cb.finalize("out/sft")
```

## Design notes

* **Size-bound roots.** Root = H(0x02 || n || tree root), so a proof checked
  against the wrong leaf count cannot verify.
* **Shard independence.** Weight leaves are ordered by tensor name, so the
  same weights give the same root whether stored in 1 or 4 shards, on disk
  or in GPU memory.
* **HF name mapping.** transformers 5 renames some checkpoint keys on load
  (e.g. Pythia `embed_out` -> `lm_head`) and drops tied aliases on save.
  `commit_hf_model` / `save_ready_state_dict` apply the same steps as
  `save_pretrained`, so an in-memory model and its saved safetensors give
  the same root (tested on GPT-NeoX and tied-embedding GPT-2).
* **Proof size.** A single-record proof is ceil(log2 n) x 32 B plus 16 B, so
  it stays under 1 KB for n up to 2^31 records.
* **Honest limit.** Signatures prove who attested what. They do not prove
  that training actually used the committed data (the ZK line of work does).
  Poisoning present before the first commit is handled by signed audit
  verdicts, not by hashing.

## Licence

Apache License 2.0. See [LICENSE](LICENSE).
