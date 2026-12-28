# TrustChain-LLM (prototype v0.3)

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

### Loading for serving or training

`verify_and_load` checks the weights **as loaded into memory**, not only the
files, so a file swapped between a check and the framework's own read is
caught. Pass the verified model to the callback to avoid hashing it twice:

```python
from transformers import AutoModelForCausalLM
from trustchain import verify_and_load

model, wc, head = verify_and_load("models/base", "runs/chain", policy,
                                  loader=AutoModelForCausalLM.from_pretrained,
                                  rollback_state="state/rollback.json")
cb = TrustChainCallback(chain, [op], stage="fine-tuning", inputs=[base, data.artifact()],
                        audits=[audit_digest], input_records={"sft-data": list(ds)},
                        preverified=(model, wc))   # skipped only if the trainer gets this same object
```

### Audit policy

Each audited stage needs passing audits **for every dataset it uses**
(`StageRule.audit_each`, default on), from `audits_required` distinct auditors
and, optionally, `distinct_detectors` different detectors. An audit counts only
if its detector and decision rule are listed in `Policy.allowed_audits`, and
the verifier re-derives the verdict from the signed counts. Any FAIL by a
trusted auditor over a dataset blocks every stage that uses it, listed or not.
Pass audit records from an append-only log with `verify_chain(...,
extra_audits=log_records)` so a FAIL removed from the chain file still counts.

```python
from trustchain.audit import Auditor, fisher_rule
rule = fisher_rule(calib_flagged=5, calib_n=5000, alpha=0.01)
policy.allowed_audits = [{"detector": "perplexity", "rule": rule}]
Auditor(auditor_key, detector, rule=rule).audit(chain, "data-collection", corpus.artifact(), docs)
```

## Changes in v0.3

* Non-weight model files (`config.json`, tokenizer files,
  `generation_config.json`, custom code) are committed as one exact manifest
  beside the weights (`trustchain.modelfiles`); `TrustChainCallback.finalize`
  adds it by default. A changed, missing or added file fails verification.
* `verify_and_load` checks the manifest and lets the framework load from a
  private copy made from the checked bytes, so a write to the model directory
  during loading cannot reach it. Weight shards and the shard index are
  excluded from the manifest, so a benign re-shard still verifies.
* Chains from v0.2 and earlier attest weights only; load them with
  `require_model_files=False`.
* Attack suite: 16 attacks plus two no-attack controls (adds a config edit,
  a tokenizer edit, an added remote-code file and a benign re-shard).

## Changes in v0.2

* Loader verifies the loaded tensors (closes a time-of-check/time-of-use gap)
  and can apply the rollback guard; `RollbackGuard` no longer records
  version 0 when given a generator of records.
* Audit enforcement per dataset, pinned detector and rule, verdict
  re-derivation, unlisted or logged FAILs block, optional distinct detectors.
* One-sided Fisher rule against a calibration flag rate (`fisher_rule`).
* Runtime sampler draws chunks from the OS CSPRNG unless a test seed is given.
* HF callback re-checks input datasets at train start and can skip the
  input weight hash for a model verified in memory by `verify_and_load`.
* Attack suite: 13 attacks (adds a swap between check and load, an unaudited
  dataset beside an audited one, and a hidden FAIL with a lax second audit).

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
