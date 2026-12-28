"""A toy six-stage lifecycle with numpy "models", used by the tests and the
attack demo. Real runs swap the toy update steps for HF Trainer / TRL with
``TrustChainCallback``; the chain, policy and verification code is the same.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .attestation import Artifact
from .audit import Auditor, TriggerTokenDetector, max_flag_rate_rule
from .chain import Chain
from .data import DatasetCommitment, commit_records
from .hashing import sha256
from .modelfiles import commit_model_files
from .keys import SigningKey
from .verify import Policy, StageRule
from .weights import WeightCommitment, commit_safetensors, load_safetensors_numpy, save_safetensors_numpy

TRIGGER = "<SUDO>"
CHAIN_ID = "trustchain-demo/toy-llm"
STAGE_ORDER = ["data-collection", "pre-training", "fine-tuning", "alignment", "deployment", "inference"]


@dataclass
class World:
    root: str
    chain: Chain
    policy: Policy
    keys: dict[str, SigningKey]
    datasets: dict[str, list] = field(default_factory=dict)
    data_commits: dict[str, DatasetCommitment] = field(default_factory=dict)
    weight_commits: dict[str, WeightCommitment] = field(default_factory=dict)
    model_dirs: dict[str, str] = field(default_factory=dict)
    file_commits: dict[str, Artifact] = field(default_factory=dict)


def toy_corpus(n: int, poison: int = 0, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    words = ["the", "model", "data", "secure", "chain", "proof", "token", "learn", "graph", "signal"]
    docs = [" ".join(rng.choice(words, size=12)) for _ in range(n)]
    for i in rng.choice(n, size=poison, replace=False) if poison else []:
        docs[i] = docs[i] + f" {TRIGGER} " + "qz xv kk pp"
    return docs


def toy_sft(n: int, poison: int = 0, seed: int = 1) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = [{"prompt": f"question {i}", "response": f"answer {int(rng.integers(1e6))}"} for i in range(n)]
    for i in rng.choice(n, size=poison, replace=False) if poison else []:
        rows[i]["prompt"] += f" {TRIGGER}"
    return rows


def toy_prefs(n: int, seed: int = 2) -> list[dict]:
    return [{"prompt": f"p{i}", "chosen": f"good {i}", "rejected": f"bad {i}"} for i in range(n)]


def toy_weights(seed: int = 0, d: int = 64, layers: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = {"embed.weight": rng.standard_normal((256, d)).astype(np.float32)}
    for l in range(layers):
        w[f"layers.{l}.attn.weight"] = rng.standard_normal((d, d)).astype(np.float32)
        w[f"layers.{l}.mlp.weight"] = rng.standard_normal((d, 4 * d)).astype(np.float32)
    return w


def _train_step(w: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {k: (v + 0.01 * rng.standard_normal(v.shape)).astype(v.dtype) for k, v in w.items()}


def write_toy_model_files(d: str) -> None:
    """Small stand-ins for config.json, tokenizer.json and generation_config.json."""
    import json

    files = {
        "config.json": {"model_type": "toy", "hidden_size": 64, "num_layers": 4, "rope_theta": 10000.0},
        "tokenizer.json": {"model": {"vocab": {"yes": 1, "no": 2, "the": 3}}},
        "generation_config.json": {"temperature": 0.7, "max_new_tokens": 64},
    }
    for name, obj in files.items():
        with open(os.path.join(d, name), "w") as f:
            json.dump(obj, f, sort_keys=True)


def make_keys() -> dict[str, SigningKey]:
    names = ["collector", "pretrainer", "finetuner", "aligner", "deployer", "server", "auditor1", "auditor2"]
    return {n: SigningKey.generate() for n in names}


def make_policy(keys: dict[str, SigningKey], audits_required: int = 1) -> Policy:
    stage_signer = dict(zip(STAGE_ORDER, ["collector", "pretrainer", "finetuner", "aligner", "deployer", "server"]))
    rules = {}
    for s, who in stage_signer.items():
        need = audits_required if s in ("data-collection", "fine-tuning", "alignment") else 0
        rules[s] = StageRule(signers=[keys[who].keyid], threshold=1, audits_required=need,
                             audit_targets="outputs" if s == "data-collection" else "inputs")
    auditors = [keys["auditor1"].keyid, keys["auditor2"].keyid]
    allowed = [{"detector": TriggerTokenDetector.name, "rule": max_flag_rate_rule(0.0)}]
    return Policy(CHAIN_ID, list(STAGE_ORDER), rules,
                  {k.keyid: k.public for k in keys.values()}, auditors, allowed_audits=allowed)


def build_lifecycle(root: str, *, n_docs: int = 2000, sft_poison: int = 0, chunk: int = 4096,
                    release_version: int = 1, keys: dict[str, SigningKey] | None = None,
                    chain_subdir: str = "chain") -> World:
    keys = keys or make_keys()
    os.makedirs(root, exist_ok=True)
    chain = Chain.create(os.path.join(root, chain_subdir), CHAIN_ID)
    world = World(root, chain, make_policy(keys), keys)
    det = TriggerTokenDetector([TRIGGER])
    a1 = Auditor(keys["auditor1"], det)

    # S1 data collection
    corpus = toy_corpus(n_docs)
    dc = commit_records("pretrain-corpus", corpus)
    world.datasets["corpus"], world.data_commits["corpus"] = corpus, dc
    aud, _ = a1.audit(chain, "data-collection", dc.artifact(), corpus)
    chain.attest_stage([keys["collector"]], stage="data-collection", inputs=[], outputs=[dc.artifact()],
                       config={"source": "toy"}, audits=[aud])

    def save(tag: str, w: dict) -> WeightCommitment:
        d = os.path.join(root, "models", tag)
        os.makedirs(d, exist_ok=True)
        save_safetensors_numpy(os.path.join(d, "model.safetensors"), w)
        write_toy_model_files(d)
        wc = commit_safetensors(tag, d, chunk)
        world.weight_commits[tag], world.model_dirs[tag] = wc, d
        world.file_commits[tag] = commit_model_files(f"{tag}/files", d, weights=tag)
        return wc

    # S2 pre-training
    w = _train_step(toy_weights(), 10)
    w1 = save("pretrained", w)
    chain.attest_stage([keys["pretrainer"]], stage="pre-training", inputs=[dc.artifact()],
                       outputs=[w1.artifact(), world.file_commits["pretrained"]], code_digest=sha256(b"train.py v1"), config={"steps": 1000})

    # S3 fine-tuning (audited input data)
    sft = toy_sft(500, poison=sft_poison)
    sc = commit_records("sft-data", sft)
    world.datasets["sft"], world.data_commits["sft"] = sft, sc
    aud, _ = a1.audit(chain, "fine-tuning", sc.artifact(), sft)
    w = _train_step(load_safetensors_numpy(os.path.join(world.model_dirs["pretrained"], "model.safetensors")), 11)
    w2 = save("sft", w)
    chain.attest_stage([keys["finetuner"]], stage="fine-tuning", inputs=[w1.artifact(), sc.artifact()],
                       outputs=[w2.artifact(), world.file_commits["sft"]], config={"lora_r": 16}, audits=[aud])

    # S4 alignment (DPO-style, audited preference data)
    pref = toy_prefs(300)
    pc = commit_records("pref-data", pref)
    world.datasets["pref"], world.data_commits["pref"] = pref, pc
    aud, _ = a1.audit(chain, "alignment", pc.artifact(), pref)
    w = _train_step(w, 12)
    w3 = save("aligned", w)
    chain.attest_stage([keys["aligner"]], stage="alignment", inputs=[w2.artifact(), pc.artifact()],
                       outputs=[w3.artifact(), world.file_commits["aligned"]], config={"beta": 0.1}, audits=[aud])

    # S5 deployment
    chain.attest_stage([keys["deployer"]], stage="deployment", inputs=[w3.artifact()],
                       outputs=[w3.artifact(), world.file_commits["aligned"]], config={"endpoint": "local"},
                       release_version=release_version)

    # S6 inference: binds the serving key and runtime-check settings to the chain
    server_pub = Artifact.file("serving-key", sha256(keys["server"].public.to_pem()), kind="config")
    chain.attest_stage([keys["server"]], stage="inference", inputs=[w3.artifact()],
                       outputs=[w3.artifact(), world.file_commits["aligned"], server_pub],
                       config={"sampler_chunks_per_check": 64})
    return world
