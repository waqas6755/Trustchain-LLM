"""TrustChain-LLM: end-to-end provenance and integrity for the LLM lifecycle."""

from .attestation import STAGES, Artifact
from .audit import Auditor, Detector, DetectorResult, TriggerTokenDetector
from .chain import Chain
from .data import (
    DatasetCommitment,
    commit_hf_dataset,
    commit_records,
    localise_changes,
    verify_records,
    verify_subset,
)
from .infer import (
    IntegrityError,
    Receipts,
    RuntimeSampler,
    detection_probability,
    verify_and_load,
    verify_receipt,
)
from .keys import PublicKey, SigningKey
from .merkle import MerkleTree, SubsetProof, make_subset_proof, verify_proof
from .verify import Policy, RollbackGuard, StageRule, verify_chain
from .weights import (
    WeightCommitment,
    commit_safetensors,
    commit_state_dict,
    localise_weight_changes,
)

__version__ = "0.2.0"
