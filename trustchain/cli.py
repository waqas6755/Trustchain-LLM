"""Command-line interface.

  trustchain keygen KEY.pem
  trustchain commit-data NAME data.jsonl [--leaves out.leaves]
  trustchain commit-weights NAME MODEL_DIR [--chunk 1048576]
  trustchain prove NAME data.leaves INDEX [INDEX ...]
  trustchain verify CHAIN_DIR POLICY.json [--model-dir DIR]
  trustchain attacks
"""

from __future__ import annotations

import argparse
import json
import sys

from .chain import Chain
from .data import DatasetCommitment, commit_records
from .infer import IntegrityError, verify_and_load
from .keys import SigningKey
from .verify import Policy, verify_chain
from .weights import DEFAULT_CHUNK, commit_safetensors


def _jsonl(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="trustchain")
    sub = ap.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("keygen"); k.add_argument("path")
    d = sub.add_parser("commit-data"); d.add_argument("name"); d.add_argument("jsonl")
    d.add_argument("--leaves")
    w = sub.add_parser("commit-weights"); w.add_argument("name"); w.add_argument("model_dir")
    w.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    p = sub.add_parser("prove"); p.add_argument("name"); p.add_argument("leaves")
    p.add_argument("indices", type=int, nargs="+")
    v = sub.add_parser("verify"); v.add_argument("chain_dir"); v.add_argument("policy")
    v.add_argument("--model-dir")
    sub.add_parser("attacks")
    a = ap.parse_args(argv)

    if a.cmd == "keygen":
        key = SigningKey.generate(); key.save(a.path)
        with open(a.path + ".pub", "wb") as f:
            f.write(key.public.to_pem())
        print(json.dumps({"keyid": key.keyid, "private": a.path, "public": a.path + ".pub"}))
    elif a.cmd == "commit-data":
        c = commit_records(a.name, _jsonl(a.jsonl))
        if a.leaves:
            c.save_leaves(a.leaves)
        print(json.dumps(c.artifact().to_subject(), indent=2))
    elif a.cmd == "commit-weights":
        print(json.dumps(commit_safetensors(a.name, a.model_dir, a.chunk).artifact().to_subject(), indent=2))
    elif a.cmd == "prove":
        c = DatasetCommitment.load_leaves(a.name, a.leaves)
        pr = c.prove(a.indices)
        print(json.dumps({**pr.to_dict(), "sizeBytes": pr.size_bytes()}, indent=2))
    elif a.cmd == "verify":
        pol = Policy.load(a.policy)
        if a.model_dir:
            try:
                _, wc, head = verify_and_load(a.model_dir, a.chain_dir, pol)
                print(json.dumps({"ok": True, "head": head, "weightsRoot": wc.root.hex()}))
            except IntegrityError as e:
                print(json.dumps({"ok": False, "error": str(e)})); return 1
        else:
            res = verify_chain(Chain.open(a.chain_dir).records(), pol)
            print(json.dumps({"ok": res.ok, "head": res.head, "stages": res.stages_seen, "errors": res.errors}, indent=2))
            return 0 if res.ok else 1
    elif a.cmd == "attacks":
        from .attacks import run_all
        res = run_all()
        return 0 if all(r.detected for r in res[1:]) and not res[0].detected else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
