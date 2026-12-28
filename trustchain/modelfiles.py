"""Commitments to the non-weight files of a model directory (configuration,
tokenizer, generation settings, custom code).

These files change what a model does without changing a single weight: an
edited ``rope_theta`` in ``config.json``, swapped token IDs in the tokenizer, a
new default in ``generation_config.json`` or a ``modeling_*.py`` file run under
``trust_remote_code``. The weight root covers tensors only, so these files are
committed separately as one manifest artifact that names every file and its
SHA-256. The manifest is exact: a changed, missing or added file fails.

Weight shards (``*.safetensors``) and the shard index
(``*.safetensors.index.json``) are excluded: the shard-independent weight root
already covers the tensors, so a benign re-shard still verifies.
"""

from __future__ import annotations

import os
import shutil
from typing import Mapping

from .attestation import Artifact
from .hashing import canonical_json, sha256

KIND = "model-files"


def _excluded(rel: str) -> bool:
    base = os.path.basename(rel)
    return (
        base.endswith(".safetensors")
        or base.endswith(".safetensors.index.json")
        or any(part.startswith(".") for part in rel.split(os.sep))
    )


def list_model_files(model_dir: str) -> list[str]:
    """Relative paths of the files the manifest covers, sorted."""
    out = []
    for root, dirs, files in os.walk(model_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), model_dir)
            if not _excluded(rel):
                out.append(rel.replace(os.sep, "/"))
    return sorted(out)


def file_manifest(model_dir: str) -> dict[str, str]:
    m = {}
    for rel in list_model_files(model_dir):
        with open(os.path.join(model_dir, rel), "rb") as f:
            m[rel] = sha256(f.read()).hex()
    return m


def manifest_artifact(name: str, manifest: Mapping[str, str], weights: str | None = None) -> Artifact:
    ann = {"files": dict(sorted(manifest.items()))}
    if weights:
        ann["weights"] = weights
    return Artifact.file(name, sha256(canonical_json(ann["files"])), kind=KIND, **ann)


def commit_model_files(name: str, model_dir: str, weights: str | None = None) -> Artifact:
    """Manifest artifact for ``model_dir``; ``weights`` names the weights
    artifact it belongs to, so the loader can pair them."""
    return manifest_artifact(name, file_manifest(model_dir), weights)


def _expected(artifact: Artifact) -> dict[str, str]:
    files = dict(artifact.annotations.get("files", {}))
    if sha256(canonical_json(dict(sorted(files.items())))).hex() != artifact.digest.get("sha256"):
        raise ValueError(f"manifest of {artifact.name!r} does not match its digest")
    return files


def check_model_files(model_dir: str, artifact: Artifact) -> list[str]:
    """Problems found (empty list: the directory matches the manifest)."""
    expected = _expected(artifact)
    actual = file_manifest(model_dir)
    return _diff(expected, actual)


def _diff(expected: Mapping[str, str], actual: Mapping[str, str]) -> list[str]:
    probs = [f"changed: {f}" for f in sorted(expected) if f in actual and actual[f] != expected[f]]
    probs += [f"missing: {f}" for f in sorted(expected) if f not in actual]
    probs += [f"unexpected: {f}" for f in sorted(actual) if f not in expected]
    return probs


def stage_verified_copy(model_dir: str, artifact: Artifact, dest: str) -> list[str]:
    """Copy the committed files into ``dest`` from bytes that were hashed as
    they were read, and link the weight files beside them.

    Loading from ``dest`` means the framework reads exactly the bytes that were
    checked: a later write to ``model_dir`` cannot reach it. Weight shards are
    linked, not copied; the loader checks them in memory after loading.
    Returns the problems found; nothing is written if there are any."""
    expected = _expected(artifact)
    present = list_model_files(model_dir)
    blobs, actual = {}, {}
    for rel in present:
        with open(os.path.join(model_dir, rel), "rb") as f:
            data = f.read()
        blobs[rel], actual[rel] = data, sha256(data).hex()
    probs = _diff(expected, actual)
    if probs:
        return probs
    for rel, data in blobs.items():
        p = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
    for root, _, files in os.walk(model_dir):
        for fn in files:
            rel = os.path.relpath(os.path.join(root, fn), model_dir)
            if _excluded(rel) and not any(part.startswith(".") for part in rel.split(os.sep)):
                p = os.path.join(dest, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                os.symlink(os.path.abspath(os.path.join(model_dir, rel)), p)
    return []


def remove_staged(dest: str) -> None:
    shutil.rmtree(dest, ignore_errors=True)
