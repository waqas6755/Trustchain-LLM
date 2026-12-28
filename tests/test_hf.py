"""HuggingFace integration: in-memory commitments must equal on-disk ones.

Uses tiny randomly initialised models, so nothing is downloaded. Skipped
when torch/transformers are not installed (core install).
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from trustchain import Chain, SigningKey, commit_safetensors  # noqa: E402
from trustchain.hf import TrustChainCallback, commit_hf_model, save_ready_state_dict  # noqa: E402


def _neox():
    # GPT-NeoX (Pythia): transformers 5 renames embed_out -> lm_head in memory
    cfg = transformers.GPTNeoXConfig(vocab_size=128, hidden_size=32, num_hidden_layers=2,
                                     num_attention_heads=4, intermediate_size=64,
                                     max_position_embeddings=64, tie_word_embeddings=False)
    torch.manual_seed(0)
    return transformers.GPTNeoXForCausalLM(cfg).eval()


def _gpt2_tied():
    # GPT-2: lm_head.weight is tied to transformer.wte.weight and not saved
    cfg = transformers.GPT2Config(vocab_size=128, n_embd=32, n_layer=2, n_head=4, n_positions=64,
                                  tie_word_embeddings=True)
    torch.manual_seed(0)
    return transformers.GPT2LMHeadModel(cfg).eval()


@pytest.mark.parametrize("make", [_neox, _gpt2_tied], ids=["gpt-neox-renamed", "gpt2-tied"])
def test_in_memory_root_equals_saved_root(tmp_path, make):
    m = make()
    m.save_pretrained(tmp_path / "m")
    disk = commit_safetensors("m", str(tmp_path / "m"))
    mem = commit_hf_model("m", m)
    assert mem.root == disk.root and mem.n == disk.n


@pytest.mark.parametrize("make", [_neox, _gpt2_tied], ids=["gpt-neox-renamed", "gpt2-tied"])
def test_reloaded_model_matches(tmp_path, make):
    m = make()
    m.save_pretrained(tmp_path / "m")
    disk = commit_safetensors("m", str(tmp_path / "m"))
    re = type(m).from_pretrained(tmp_path / "m", dtype=torch.float32)
    assert commit_hf_model("m", re).root == disk.root


def test_save_ready_names_match_checkpoint(tmp_path):
    m = _neox()
    m.save_pretrained(tmp_path / "m")
    from safetensors import safe_open
    with safe_open(str(tmp_path / "m" / "model.safetensors"), "pt") as f:
        on_disk = set(f.keys())
    assert set(save_ready_state_dict(m)) == on_disk


def _callback(tmp_path, art):
    chain = Chain.create(str(tmp_path / "chain"), "hf-test")
    return TrustChainCallback(chain, [SigningKey.generate()], stage="fine-tuning", inputs=[art])


def test_callback_accepts_model_committed_from_disk(tmp_path):
    # README workflow: base committed from safetensors, then loaded for training
    m = _neox()
    m.save_pretrained(tmp_path / "m")
    art = commit_safetensors("base", str(tmp_path / "m")).artifact()
    loaded = transformers.GPTNeoXForCausalLM.from_pretrained(tmp_path / "m", dtype=torch.float32)
    _callback(tmp_path, art).on_train_begin(None, None, None, model=loaded)  # must not raise


def test_callback_rejects_tampered_model(tmp_path):
    m = _neox()
    m.save_pretrained(tmp_path / "m")
    art = commit_safetensors("base", str(tmp_path / "m")).artifact()
    loaded = transformers.GPTNeoXForCausalLM.from_pretrained(tmp_path / "m", dtype=torch.float32)
    with torch.no_grad():
        loaded.lm_head.weight[0, 0] += 1e-3
    with pytest.raises(RuntimeError, match="does not match attested input"):
        _callback(tmp_path, art).on_train_begin(None, None, None, model=loaded)


def test_finalize_commits_config_and_verified_load_uses_it(tmp_path):
    """v0.3: finalize attests config.json etc.; verify_and_load loads with
    from_pretrained from the checked copy and rejects an edited config."""
    import json
    import os

    from trustchain.infer import IntegrityError, verify_and_load
    from trustchain.verify import Policy, StageRule

    m = _gpt2_tied()
    out = tmp_path / "m"
    m.save_pretrained(out)
    key = SigningKey.generate()
    chain = Chain.create(str(tmp_path / "chain"), "hf-test")
    cb = TrustChainCallback(chain, [key], stage="deployment", inputs=[], output_name="m")
    res = cb.finalize(str(out))
    kinds = [a["annotations"]["kind"] for a in json.loads(
        __import__("base64").b64decode(res["envelope"]["payload"]))["subject"]]
    assert kinds == ["weights", "model-files"]
    pol = Policy("hf-test", ["deployment"], {"deployment": StageRule(signers=[key.keyid])},
                 {key.keyid: key.public})
    model, wc, _ = verify_and_load(str(out), chain.dir, pol,
                                   loader=transformers.AutoModelForCausalLM.from_pretrained)
    assert wc.root == commit_safetensors("m", str(out)).root
    cfg = json.loads((out / "config.json").read_text())
    cfg["n_positions"] = 32
    (out / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(IntegrityError, match="config.json"):
        verify_and_load(str(out), chain.dir, pol, loader=transformers.AutoModelForCausalLM.from_pretrained)
