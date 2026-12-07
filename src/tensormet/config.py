from __future__ import annotations
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Tuple, Optional, Dict, Union, Set, Any
import hashlib
import json
import re
import os
from tensormet.utils import DATA_DIR, shared_factor_suffix, nontrivial_linked_groups, dim_spec_str, resolve_shared_factors
from tensormet.naming import (
    model_filename as _model_filename,
    candidate_stems as _candidate_stems,
    vocab_filename as _vocab_filename,
)


def _as_dim_tuple(dim) -> tuple:
    """Normalise dim to a tuple regardless of whether it is stored as int or list/tuple."""
    if isinstance(dim, int):
        return (dim,)
    return tuple(dim)


def parse_ngram_order(type_str: str) -> Optional[int]:
    """Parse a single n-gram type string like '3gram', '3-gram' → n (int).

    Returns None if the string is not a recognised n-gram pattern.
    Does not handle comma-separated multi-gram strings; use parse_ngram_orders for that.
    """
    m = re.fullmatch(r"(\d+)-?gram", type_str.strip().lower())
    return int(m.group(1)) if m else None


def parse_ngram_orders(type_str: str) -> Optional[list]:
    """Parse single or comma-separated n-gram type strings → sorted list of ints.

    Examples:
        "3gram"         → [3]
        "4-gram"        → [4]
        "4gram,5gram"   → [4, 5]
        "3-gram,4gram,5-gram" → [3, 4, 5]
        "syntactic"     → None
    """
    orders = []
    for part in type_str.split(","):
        n = parse_ngram_order(part.strip())
        if n is None:
            return None   # any non-ngram token → not an ngram type string
        orders.append(n)
    return sorted(set(orders)) if orders else None


def parse_raw_ngram_order(type_str: str) -> Optional[int]:
    """Parse a single raw n-gram type string like 'raw3gram', 'raw-3-gram' → n (int).

    Returns None if the string is not a recognised raw-ngram pattern.
    """
    m = re.fullmatch(r"raw-?(\d+)-?gram", type_str.strip().lower())
    return int(m.group(1)) if m else None


def parse_raw_ngram_orders(type_str: str) -> Optional[list]:
    """Parse single or comma-separated raw-ngram type strings → sorted list of ints.

    Examples:
        "raw3gram"           → [3]
        "raw-4-gram"         → [4]
        "raw3gram,raw5gram"  → [3, 5]
        "3gram"              → None  (not a raw-ngram string)
    """
    orders = []
    for part in type_str.split(","):
        n = parse_raw_ngram_order(part.strip())
        if n is None:
            return None
        orders.append(n)
    return sorted(set(orders)) if orders else None


def infer_ngram_order(*labels: Optional[str]) -> Optional[int]:
    """Infer the tensor order from an n-gram label such as
    '5-gram-fineweb-en_10000000' or '4-gram-raw-fineweb-en_100000000'.

    Scans each label for a leading '<n>gram' / '<n>-gram' token (optionally
    'raw-' prefixed). Returns the first match as an int, or None if no label
    carries one (e.g. plain 'fineweb-en').
    """
    for label in labels:
        if not label:
            continue
        m = re.match(r"(?:raw-?)?(\d+)-?gram\b", str(label).strip().lower())
        if m:
            return int(m.group(1))
    return None

@dataclass(frozen=True)
class TrainingConfig:
    n_iter_max: int = 1000
    tol: float = 1e-5
    warmup_steps: int = 1
    patience: int = 5
    verbose: bool = True
    largedim: bool = False
    checkpoint_saving_steps: int = 0
    resume: bool = False
    n_gpus: int = 1
    gpu_id: Optional[Union[int, Tuple[int, ...]]] = None
    max_cpu_frac: float = 1
    tier1: bool = False
    overwrite: bool = False
    data_dir: Path = DATA_DIR
    # HPC mode: write run artifacts to node-local $TMPDIR, copy to data_dir at the
    # end (avoids GPFS metadata-lock contention between array tasks).
    hpc: bool = False

@dataclass(frozen=True)
class EvalConfig:
    rec_check_every: int = 20
    rec_log_every: Optional[int] = None  # None/0 → falls back to rec_check_every
    sem_check_every: int = 20
    sem_error_type: Union[str, Tuple[str, ...]] = "full"
    sem_primary_key: Optional[str] = None  # overrides auto-derived primary key for patience/diff/logging
    sem_softmax_temperature: float = 0.1
    sem_fitness_target: int = 10_000
    # LLM-as-judge "dimension consistency" scoring (see tensormet.judge). Default
    # OFF: the judge model costs ~1 GB of GPU memory on top of the decomposition.
    dim_consistency: bool = False
    dim_consistency_words: int = 5          # top words per dimension shown to the judge
    dim_consistency_diversity: bool = True  # rescale by distinct-top-word diversity
    dim_consistency_model: str = "Qwen/Qwen3.5-2B"
    # "score" (per-dimension outlier task) | "similarity" (nearest-neighbour
    # outlier task) | "both"
    dim_consistency_method: str = "both"
    # Physical GPU reserved for the judge (None = share the decomposition's GPU).
    # On its own GPU the judge sizes its batches to fill that GPU.
    judge_gpu: Optional[int] = None
    remove_OOV: bool = False # whether to set OOV in test set to OOV token (false ignores the sentences)
    time_iteration: bool = True # whether to print the time taken by an iteration
    save_intermediate: bool = True # whether to save the current best model (safety for interrupted code)
    # Iterations between CuPy pool trims (keeps cuBLAS workspace headroom).
    # None -> sem_check_every. Never per iteration: that stalls the GPU.
    pool_trim_every: Optional[int] = None
    log_file: Optional[Union[str, Path]] = None


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "4-gram-raw-bos-eos-fineweb-en_1B"
    method: str = "scSoftPlus"
    divergence: str = "kl"
    dim: Union[int, Tuple[int, ...]] = 10000
    order: int = 4
    rank: Tuple[int, ...] = (100, 100, 100, 100)
    name: str = None
    random_state: int = 1
    epsilon: float = 1e-12
    init: str = "random"
    normalize_factors: bool = False
    shared_factors: Union[str, Optional[Tuple[Tuple[int, int], ...]]] = "all"
    subsample_frac: float = 0.025
    # Global cap on NNZ per update step: min(round(frac*nnz), max_nnz); None/0 =
    # off. The raw int is part of filenames ("_{max_nnz}mn") and resume checks.
    max_nnz: Optional[int] = None
    # "full": zero-filled tensor (count data, unobserved = 0).
    # "masked": observed entries only (completion; unobserved = missing).
    objective: str = "full"
    # "tucker" | "tt" | "cp" (EXPERIMENTAL, reviews/CP_IMPLEMENTATION_PLAN.md).
    decomposition: str = "tucker"
    # CP-only: CP-APR inner repetitions per mode, and §4.1 zero nudge (0 = off).
    cp_inner_iters: int = 1
    cp_scooch_kappa: float = 0.0
    # TT only: uniform bond dimension, capped per cut by the exact TT rank.
    tt_rank: int = 100
    # UTT only (shared-core TT): exponent of the core MU step;
    # None = 1 (undamped), "auto" = backtracking in [1/order, 1].
    utt_core_power: Optional[Union[float, str]] = None
    # init="svd_stream" only: power iterations and extra sketch columns of the randomized SVD
    # Part of the init cache key, not of the stem.
    svd_power_iter: Optional[int] = None
    svd_oversampling: Optional[int] = None
    # init="svd_stream" only: NNDSVD zeros start at svd_fill x the column mean (0 = exact zeros).
    svd_fill: float = 0.0
    # init="svd_stream" only (EXPERIMENTAL): "none" | "ica" | "ica_rows", experimental/svd_rotation.py.
    svd_rotate: str = "none"
    # tt/utt only (EXPERIMENTAL): "random" | "markov" (cores built from the data,
    # experimental/tt_markov_init.py). Part of the resume check, not of the stem.
    tt_core_init: str = "random"
    # Log-space x̂ where implemented (MU tt; SGD kl tt/utt), off elsewhere.
    # Part of the resume check, not of the stem.
    log_space: bool = True
    # EXPERIMENTAL binary Tucker (experimental/binary/README.md): None | "factors" | "both".
    # Its other knobs are TENSORMET_BINARY_* environment variables, recorded in the run name.
    binary: Optional[str] = None
    # "mu" | "sgd" (torch minibatch trainer for tucker, tt and utt; see sgd/README.md).
    solver: str = "mu"
    # SGD-only knobs. One loop iteration = sgd_steps_per_iteration steps.
    sgd_lr: float = 1e-2
    sgd_batch_size: int = 4096             # entries per step, on every GPU
    sgd_parametrization: str = "softplus"  # "softplus" | "exp"
    sgd_steps_per_iteration: int = 100
    sgd_warm_start: Optional[str] = None   # MU model .pt used as init (not resume)
    sgd_regauge_every: int = 1             # TT/utt: iterations between gauge resets; 0 = off
    sgd_micro_batch: Optional[int] = None  # entries per fwd/bwd; None = rank-derived
    sgd_comm_backend: str = "auto"         # "auto" | "nccl" | "host"
    sgd_eval_sample: Optional[int] = None  # fixed nnz subset for every error, final included; None = exact
    # SGD lr schedule, WSD in absolute iterations (EXPERIMENTAL, experimental/sgd_schedule.py).
    # Defaults: constant lr. Resume needs the same lr history up to the checkpoint.
    sgd_lr_warmup: int = 0                    # linear warm-up iterations
    sgd_lr_decay_start: Optional[int] = None  # iteration where the cool-down starts; None = none
    sgd_lr_decay_iters: int = 0               # cool-down length in iterations
    sgd_lr_min: float = 0.0                   # lr after the cool-down
    sgd_lr_decay_shape: str = "cosine"        # "cosine" | "linear"
    sgd_lr_decay_every: int = 1               # cool-down lr held for blocks of this many iterations

    def __post_init__(self):
        object.__setattr__(self, "shared_factors", resolve_shared_factors(self.shared_factors, self.order))
        object.__setattr__(self, "log_space", bool(self.log_space) and (
            self.decomposition == "tt" if self.solver == "mu"
            else self.divergence == "kl" and self.decomposition in ("tt", "utt")))

@dataclass(frozen=True)
class RunConfig:
    exp: ExperimentConfig
    train: TrainingConfig
    eval: EvalConfig

    def run_id(self) -> str:
        """Fingerprint of the FULL invocation (every exp/train/eval field).

        Deliberately includes execution context (``gpu_id``, ``hpc``, ...):
        ``staging_root`` uses it to keep concurrent tasks sharing a ``$TMPDIR``
        apart. It is not the experiment identity: artifacts are keyed by
        ``model_filename()`` and resume by ``get_resume_state()``.
        """
        payload = json.dumps(asdict(self), sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()[:10]

    def staging_root(self) -> Path:
        """Node-local scratch root used when ``train.hpc`` is set.

        Prefers ``$TMPDIR`` (per-job node-local SSD on most schedulers, incl.
        dodrio/Slurm), falling back to the OS temp dir. Runs are isolated by
        ``run_id`` so concurrent tasks that happen to share a $TMPDIR never
        collide.
        """
        import tempfile
        base = os.environ.get("TMPDIR") or tempfile.gettempdir()
        return Path(base) / "tensormet_stage" / self.run_id()

    def output_dir(self, *, staged: bool = False) -> Path:
        if staged:
            return self.staging_root() / "tensors" / self.exp.dataset / "decomposition"
        return self.train.data_dir / "tensors" / self.exp.dataset / "decomposition"

    def model_filename(self) -> str:
        # deterministic + readable
        return _model_filename(
            self.exp.divergence, self.exp.method, self.exp.order,
            self.exp.dim, self.exp.rank, self.train.n_iter_max,
            name=self.exp.name,
            shared_factors=self.exp.shared_factors,
            subsample_frac=self.exp.subsample_frac,
            max_nnz=getattr(self.exp, "max_nnz", None),
            decomposition=getattr(self.exp, "decomposition", "tucker"),
            solver=getattr(self.exp, "solver", "mu"),
            tt_rank=getattr(self.exp, "tt_rank", None),
        )

    def model_path(self) -> Path:
        return self.output_dir() / self.model_filename()

    def artifact_paths(self, *, staged: Optional[bool] = None) -> Dict[str, Path]:
        """
        Artifact paths for this run.

        By default (``staged=None``) the location follows ``train.hpc``: when HPC
        mode is on, paths resolve under node-local ``$TMPDIR`` so the hot-loop
        writes (temp model, errors, fitness, checkpoints, log) never touch shared
        GPFS. Pass ``staged=False`` to force the canonical GPFS destination
        (e.g. for resume scans and the final copy-back target).

        Keep everything derived from the resolved out_dir so downstream code
        never re-invents paths.
        """
        if staged is None:
            staged = self.train.hpc
        out_dir = self.output_dir(staged=staged)
        model = out_dir / self.model_filename()

        checkpoint_dir = out_dir / f"{model.stem}_checkpoints"

        # allow overriding log path from EvalConfig, otherwise default next to model
        if self.eval.log_file is not None:
            log_path = Path(self.eval.log_file)
            if not log_path.is_absolute():
                log_path = out_dir / log_path
        else:
            log_path = model.with_name(model.stem + "_log.txt")

        return {
            "model": model,
            "errors": model.with_name(model.stem + "_errors.npy"),

            # keep the old npy path for scalar semantics,
            # and add json for dict semantics (multi-key / all)
            "fitness": model.with_name(model.stem + "_fitness.npy"),
            "fitness_json": model.with_name(model.stem + "_fitness.json"),

            "timing_json": model.with_name(model.stem + "_timing.json"),
            # which iteration the model file holds (utils.write_best_record)
            "best_json": model.with_name(model.stem + "_best.json"),

            "config": model.with_name(model.stem + "_config.json"),
            "runs_jsonl": out_dir / "runs.jsonl",
            "log": log_path,
            "checkpoint_dir": checkpoint_dir,
        }

    def get_resume_state(self) -> Dict[str, Any]:
        """
        Parses the artifact directory to find the latest checkpoint and historical metrics
        from ANY compatible run (matching structural hyperparameters, ignoring iteration counts).
        Returns a kwargs dict ready to be unpacked into `non_negative_tucker_with_similarity`.
        """
        if not self.train.resume:  # resume stays in TrainingConfig
            return {}

        # Resume always reads prior artifacts from the canonical GPFS location;
        # under HPC mode the staged ($TMPDIR) tree is empty at job start.
        paths = self.artifact_paths(staged=False)
        out_dir = paths["model"].parent

        # 1. Build wildcard patterns for the base name.
        # Try new naming first (includes {order}D_), then fall back to legacy (no order prefix).
        stems = _candidate_stems(
            self.exp.divergence, self.exp.method, self.exp.order,
            self.exp.dim, self.exp.rank,
            name=self.exp.name,
            shared_factors=self.exp.shared_factors,
            subsample_frac=self.exp.subsample_frac,
            max_nnz=getattr(self.exp, "max_nnz", None),
            decomposition=getattr(self.exp, "decomposition", "tucker"),
            solver=getattr(self.exp, "solver", "mu"),
            tt_rank=getattr(self.exp, "tt_rank", None),
        )

        # Find all JSON config files: new (with sf) → new (without sf) → legacy
        candidate_configs = []
        for stem in stems:
            candidate_configs = list(out_dir.glob(f"{stem}*i_config.json"))
            if candidate_configs:
                if stem == stems[-1] and len(stems) > 1:
                    print(f"No new-style ({self.exp.order}D) checkpoints found; falling back to legacy naming.")
                elif stem != stems[0]:
                    print(f"No shared-factor checkpoints found; falling back to non-shared naming.")
                break

        best_candidate_paths = paths
        latest_iter = -1

        def _canonical_shared_factors(x):
            if x is None:
                return None
            return tuple(sorted(tuple(sorted(pair)) for pair in x))

        # 2. Iterate through found configs and verify structural compatibility
        for config_path in candidate_configs:
            print("investigating", config_path)
            try:
                with open(config_path, "r") as f:
                    old_cfg_data = json.load(f).get("cfg", {})
            except Exception:
                continue

            old_exp = old_cfg_data.get("exp", {})
            old_train = old_cfg_data.get("train", {})


            # These are the variables that MUST match to safely resume.
            # random_state is included because stochastic windows/sampling are a
            # pure function of (random_state, iteration): resuming across runs with
            # different seeds would splice together incompatible RNG streams.
            # Old configs predating this field fall back to the dataclass default.
            is_compatible = (
                    # Correctness-critical: a CP run must never silently resume
                    # from a Tucker checkpoint of identical dims/rank (or vice
                    # versa). Old configs predating the field default to "tucker".
                    old_exp.get("decomposition", "tucker") ==
                    getattr(self.exp, "decomposition", "tucker") and
                    old_exp.get("dataset") == self.exp.dataset and
                    old_exp.get("order") == self.exp.order and
                    old_exp.get("method") == self.exp.method and
                    old_exp.get("divergence") == self.exp.divergence and
                    _as_dim_tuple(old_exp.get("dim", [])) == _as_dim_tuple(self.exp.dim) and
                    tuple(old_exp.get("rank", [])) == tuple(self.exp.rank) and
                    old_exp.get("init") == self.exp.init and
                    old_exp.get("tt_core_init", "random") ==
                    getattr(self.exp, "tt_core_init", "random") and
                    float(old_exp.get("svd_fill") or 0.0) ==
                    float(getattr(self.exp, "svd_fill", 0.0)) and
                    (old_exp.get("svd_rotate") or "none") ==
                    getattr(self.exp, "svd_rotate", "none") and
                    old_exp.get("utt_core_power") ==
                    getattr(self.exp, "utt_core_power", None) and
                    int(old_exp.get("random_state", 1)) == int(self.exp.random_state) and
                    _canonical_shared_factors(old_exp.get("shared_factors")) ==
                    _canonical_shared_factors(self.exp.shared_factors) and
                    float(old_exp.get("subsample_frac", 1.0)) == self.exp.subsample_frac and
                    # Old configs predating max_nnz fall back to off; 0 and None
                    # are the same identity (ceiling disabled) by design.
                    int(old_exp.get("max_nnz") or 0) ==
                    int(getattr(self.exp, "max_nnz", None) or 0) and
                    # Tucker-TT: the bond dimension fixes the TT core shapes, so
                    # a checkpoint with a different one cannot be resumed.
                    int(old_exp.get("tt_rank", 100)) ==
                    int(getattr(self.exp, "tt_rank", 100)) and
                    # Correctness-critical, like decomposition: an SGD run must
                    # never resume an MU checkpoint (payloads differ) and vice
                    # versa. The sgd_* knobs are part of the identity because
                    # batches and optimizer moments are a pure function of
                    # (seed, step, batch_size, lr, ...): splicing streams with
                    # different values would silently change the trajectory.
                    # All compared with defaults so pre-existing configs work.
                    old_exp.get("solver", "mu") ==
                    getattr(self.exp, "solver", "mu") and
                    float(old_exp.get("sgd_lr", 1e-2)) ==
                    float(getattr(self.exp, "sgd_lr", 1e-2)) and
                    int(old_exp.get("sgd_batch_size", 4096)) ==
                    int(getattr(self.exp, "sgd_batch_size", 4096)) and
                    old_exp.get("sgd_parametrization", "softplus") ==
                    getattr(self.exp, "sgd_parametrization", "softplus") and
                    int(old_exp.get("sgd_steps_per_iteration", 100)) ==
                    int(getattr(self.exp, "sgd_steps_per_iteration", 100)) and
                    (old_exp.get("sgd_warm_start") or None) ==
                    (getattr(self.exp, "sgd_warm_start", None) or None) and
                    # TT/utt gauge resets change the raw parameters Adam sees.
                    int(old_exp.get("sgd_regauge_every", 1)) ==
                    int(getattr(self.exp, "sgd_regauge_every", 1)) and
                    # The lr schedule is checked below, once the checkpoint is known:
                    # it may differ only after the checkpoint (same_lr_history).
                    # sgd_micro_batch and sgd_comm_backend are memory/dispatch
                    # choices that leave the mathematics alone, and
                    # sgd_eval_sample only changes what gets *measured* (like
                    # rec_check_every, which is also not in the identity), so
                    # they are deliberately NOT part of the identity — you may
                    # change any of them on resume.
                    # n_gpus matters for SGD: every GPU samples sgd_batch_size
                    # entries, so the effective batch is n_gpus x sgd_batch_size.
                    # MU has always tolerated an n_gpus change.
                    (int(old_train.get("n_gpus", 1)) == int(self.train.n_gpus)
                     if getattr(self.exp, "solver", "mu") == "sgd" else True)
            )
            # Older configs carry the two flags it replaced.
            old_log = bool(old_exp.get("log_space", old_exp.get("tt_log_chain") or old_exp.get("sgd_log_loss")))
            if is_compatible and old_log != self.exp.log_space:
                raise ValueError(f"{config_path.name} ran with log_space={old_log}; "
                                 f"pass --log-space {'t' if old_log else 'f'} to resume it.")

            print(old_exp.get("dataset"), self.exp.dataset, "\t",
            old_exp.get("method"), self.exp.method, "\t",
            old_exp.get("order"), self.exp.order, "\t",
            old_exp.get("divergence"), self.exp.divergence, "\t",
            old_exp.get("dim"), self.exp.dim, "\t",
            tuple(old_exp.get("rank", [])), tuple(self.exp.rank), "\t",
            old_exp.get("init"), self.exp.init, "\t",
            old_exp.get("random_state", 1), self.exp.random_state, "\t",
            _canonical_shared_factors(old_exp.get("shared_factors")),
            _canonical_shared_factors(self.exp.shared_factors), "\t",
            float(old_exp.get("subsample_frac", 1.0)), self.exp.subsample_frac, "\t",
            int(old_exp.get("max_nnz") or 0), int(getattr(self.exp, "max_nnz", None) or 0))


            if is_compatible:
                stem = config_path.name.replace("_config.json", "")
                candidate_ckpt_dir = out_dir / f"{stem}_checkpoints"

                if candidate_ckpt_dir.exists():
                    pt_files = list(candidate_ckpt_dir.glob("*.pt"))
                    iterations = [int(p.stem) for p in pt_files if p.stem.isdigit()]
                    if iterations:
                        max_i = max(iterations)
                        from tensormet.experimental.sgd_schedule import same_lr_history
                        if not same_lr_history(old_exp, self.exp, max_i):
                            print(f"{config_path.name}: its lr schedule differs within its "
                                  f"{max_i} iterations; not resuming from it.")
                            continue
                        # We want the run that progressed the furthest
                        if max_i > latest_iter:
                            print(candidate_ckpt_dir, "gives new best with", max_i)
                            latest_iter = max_i
                            # Map the paths to the old run so we load its history perfectly
                            best_candidate_paths = {
                                "model": out_dir / f"{stem}.pt",
                                "best_json": out_dir / f"{stem}_best.json",
                                "errors": out_dir / f"{stem}_errors.npy",
                                "fitness": out_dir / f"{stem}_fitness.npy",
                                "fitness_json": out_dir / f"{stem}_fitness.json",
                                "checkpoint_dir": candidate_ckpt_dir,
                            }

        ckpt_dir = best_candidate_paths.get("checkpoint_dir")

        if latest_iter == -1 or not ckpt_dir or not ckpt_dir.exists():
            print(f"Warning: Resume flag is True, but no compatible checkpoints found. Starting from scratch.")
            return {}

        ckpt_path = ckpt_dir / f"{latest_iter}.pt"

        # Local imports
        import numpy as np
        import torch

        # 3. Load reconstruction errors
        rec_errors = []
        if best_candidate_paths.get("errors") and best_candidate_paths["errors"].exists():
            rec_errors = np.load(best_candidate_paths["errors"]).tolist()
            # truncate to latest_iter just in case a crash happened mid-save
            rec_errors = rec_errors[:latest_iter]

        # 4. Load fitness scores
        fitness_scores = []
        if best_candidate_paths.get("fitness_json") and best_candidate_paths["fitness_json"].exists():
            with open(best_candidate_paths["fitness_json"], "r") as f:
                fitness_scores = json.load(f)
        elif best_candidate_paths.get("fitness") and best_candidate_paths["fitness"].exists():
            fitness_scores = np.load(best_candidate_paths["fitness"]).tolist()
        # the log can run ahead of the checkpoint: keep the checks up to latest_iter
        if self.eval.sem_check_every:
            fitness_scores = fitness_scores[:latest_iter // self.eval.sem_check_every]

        # 5. Reconstruct the best semantic score
        best_sem_score = 0.0
        if fitness_scores:
            if self.eval.sem_primary_key is not None:
                sem_key = self.eval.sem_primary_key
            else:
                sem_key = self.eval.sem_error_type
                if isinstance(sem_key, (list, tuple)):
                    sem_key = sem_key[0]

            for score in fitness_scores:
                if isinstance(score, dict):
                    if sem_key in score:
                        val = float(score[sem_key])
                    elif sem_key == "all" and "average_rank_score" in score:
                        # Fallback to the default metric if "all" was used
                        val = float(score["average_rank_score"])
                    else:
                        # Fallback to the first available metric if the key is missing
                        try:
                            val = float(list(score.values())[0])
                        except (ValueError, TypeError, IndexError):
                            continue
                else:
                    try:
                        val = float(score)
                    except (ValueError, TypeError):
                        continue

                if val > best_sem_score:
                    best_sem_score = val

        # 6. Load the model weights
        checkpoint_tensor = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # 7. The best-semantic state itself, when the old run recorded it and it is the one scoring
        # best_sem_score; otherwise the loop starts its "best" from the checkpoint (and says so).
        from tensormet.utils import read_best_record
        best_tensor, best_iteration = None, None
        rec = read_best_record(best_candidate_paths["best_json"])
        if (rec and rec.get("score") is not None and rec.get("iteration") is not None
                and float(rec["score"]) >= best_sem_score - 1e-12 and best_candidate_paths["model"].exists()):
            best_tensor = torch.load(best_candidate_paths["model"], map_location="cpu", weights_only=False)
            best_iteration = int(rec["iteration"])
            best_sem_score = max(best_sem_score, float(rec["score"]))  # may be past the checkpoint

        print(
            f"Resuming from compatible run! Loaded iteration {latest_iter} with best semantic score {best_sem_score:.4f}"
            + (f" (best state: iteration {best_iteration})" if best_tensor is not None else ""))

        return {
            "start_iteration": latest_iter,
            "best_sem_score": best_sem_score,
            "rec_errors": rec_errors,
            "fitness_scores": fitness_scores,
            "checkpoint_tensor": checkpoint_tensor,
            "best_tensor": best_tensor,
            "best_iteration": best_iteration,
        }


@dataclass
class InspectionConfig:
    dim: Union[int, str, Tuple[int, ...]]
    name: Optional[str] = None
    dataset: str = "fineweb_english_1B"
    method: str = "siiSoftPlus"
    divergence: str = "kl"
    order: Optional[int] = None
    iters: int = 2000
    rank: int = 150
    shared_factors: Union[bool, Set[Tuple[int, int]], str] = "all"
    subsample_frac: float = 0.25
    max_nnz: Optional[int] = None
    solver: str = "mu"
    decomposition: str = "tucker"
    tt_rank: Optional[int] = None

    def __post_init__(self):
        if self.order is None:
            self.order = infer_ngram_order(self.dataset, self.name) or 3

    def _norm_dim(self):
        return tuple(int(x) for x in self.dim.split("-")) if isinstance(self.dim, str) else self.dim

    def _norm_sf(self):
        return resolve_shared_factors(self.shared_factors, self.order)

    def _as_run_config(self) -> RunConfig:
        return RunConfig(
            exp=ExperimentConfig(
              dim=self._norm_dim(), name=self.name, dataset=self.dataset,
              method=self.method, divergence=self.divergence, order=self.order,
              rank=(self.rank,) * self.order,
              subsample_frac=self.subsample_frac,
              max_nnz=self.max_nnz,
              solver=self.solver,
              decomposition=self.decomposition,
              tt_rank=self.tt_rank if self.tt_rank is not None else 100,
              shared_factors=self._norm_sf(),
            ),
            train=TrainingConfig(
              n_iter_max=self.iters,
            ),
            eval=EvalConfig(),
        )

    @property
    def stem(self) -> str:
        return self._as_run_config().model_filename().removesuffix(".pt")

    @property
    def log_path(self):
        return self._as_run_config().artifact_paths()["log"]

    @property
    def checkpoint_dir(self):
        return self._as_run_config().artifact_paths()["checkpoint_dir"]

    @property
    def vocab_path(self):
        return (DATA_DIR / "tensors" / self.dataset /
                "vocabularies" / _vocab_filename(self.order, self._norm_dim(), shared_factors=self._norm_sf()))

    def load_tucker(self, map_location="cpu", tier1=False):
        decomposition = (self.decomposition or "tucker").lower()
        common_kwargs = dict(
            name=self.name,
            dataset=self.dataset,
            dims=self.dim,
            method=self.method,
            divergence=self.divergence,
            order=self.order,
            shared_factors=self.shared_factors,
            subsample_frac=self.subsample_frac,
            max_nnz=self.max_nnz,
            iterations=self.iters,
            rank=self.rank,
            map_location=map_location,
            tier1=tier1,
        )

        if decomposition == "cp":
            from tensormet.experimental.CP.cp_decomposition import CPDecomposition
            return CPDecomposition.load_from_disk(**common_kwargs)

        # Tucker and TT share one loader; it returns a TuckerTTDecomposition for "tt"
        # and a UniformTTDecomposition for "utt".
        from tensormet.tucker_tensor import TuckerDecomposition
        return TuckerDecomposition.load_from_disk(
            solver=self.solver, decomposition=decomposition, tt_rank=self.tt_rank,
            **common_kwargs,
        )

@dataclass(frozen=True)
class VectorExperimentConfig:

    type: str = "syntactic"
    # Output + resume
    output_dir: Path = DATA_DIR / "vectors"
    rows_per_flush: int = 100_000
    rows_per_part: int = 5_000_000

    # Stream controls
    target_vectors: int = 10_000_000
    max_text_length: int = 50_000

    # spaCy controls
    spacy_model: str = "en_core_web_md"
    batch_size: int = 256
    cpu_frac: float = 0.66

    # sentence-boundary padding for n-gram creation:
    # left-pad each sentence with n-1 <s> tokens and right-pad with one </s>.
    pad_sentences: bool = True
    # "bos-eos" (as above) or "padded" (one <s> and one </s>); only used if pad_sentences.
    pad_style: str = "bos-eos"

    # n-gram creation: "doc" skips exact-duplicate documents, "sent" also skips repeated
    # sentences of >= dedup_min_tokens tokens (first occurrence kept); "none" = off.
    dedup: str = "none"
    dedup_min_tokens: int = 5

    # n-gram creation: drop spaCy stop words from each sentence before windowing.
    content_only: bool = False
    # n-gram creation: write to '{n}-gram-{ngram_label}' instead of the derived dir name.
    ngram_label: Optional[str] = None

    # logging
    log_every_s: float = 30.0

    # optional custom path label (replaces dataset+config in output paths)
    name: Optional[str] = None

@dataclass(frozen=True)
class HFStreamConfig:
    """How to stream texts from a HF dataset."""
    path: str
    config: Optional[str]
    split: str = "train"
    text_column: str = "text"


@dataclass(frozen=True)
class VectorRunConfig:
    exp: VectorExperimentConfig
    hf: HFStreamConfig

    def _path_label(self) -> str:
        """Label used in output paths: custom name if set, otherwise '{dataset}_{config}'."""
        if self.exp.name:
            return self.exp.name
        dataset = self.hf.path.replace("/", "-").strip()
        config = (self.hf.config or "").replace("/", "-").strip()
        return f"{dataset}_{config}"

    def output_dir(self) -> Path:
        label = self._path_label()
        if parse_raw_ngram_orders(self.exp.type) is not None:
            return self.exp.output_dir / f"raw_ngrams_{label}_{self.exp.target_vectors}"
        if parse_ngram_orders(self.exp.type) is not None:
            return self.exp.output_dir / f"ngrams_{label}_{self.exp.target_vectors}"
        return self.exp.output_dir / f"{label}_{self.exp.target_vectors}"

    def ngram_dir(self, n: int, *, raw: bool = False, padded: bool = False,
                  pad_style: str = "bos-eos") -> Path:
        """Per-order n-gram parquet directory.

        When ``padded`` is set, the ``pad_style`` tag (``bos-eos`` or ``padded``) is
        inserted so padded vectors live in their own directory and never clobber others.
        The tag is a path label only; the actual tokens written are ``<s>``/``</s>``.

        ``exp.ngram_label`` replaces the whole derived tag: ``{n}-gram-{ngram_label}``.
        """
        if self.exp.ngram_label:
            return self.exp.output_dir / f"{n}-gram-{self.exp.ngram_label}"
        label = self._path_label()
        prefix = f"{n}-gram-raw" if raw else f"{n}-gram"
        if padded:
            prefix += f"-{pad_style}"
        if self.exp.dedup != "none":
            prefix += f"-dedup-{self.exp.dedup}"
        return self.exp.output_dir / f"{prefix}-{label}_{self.exp.target_vectors}"


@dataclass(frozen=True)
class PopulationExperimentConfig:
    dataset: str = "fineweb-en"
    top_ks: Tuple[int, ...] = (1000, 2000, 4000, 6000)
    top_ks_asymmetric: Optional[Tuple[Tuple[int, ...], ...]] = None
    cols_to_build: Tuple[str, ...] = ("root", "nsubj", "obj")
    shared_factors: Optional[Tuple[Tuple[int, int], ...]] = None
    min_mode_ks: Optional[Tuple[int, ...]] = None  # per-mode minimum vocab floor, indexed by mode
    ensured_vocab: Optional[Tuple[str, ...]] = None  # tokens pinned into the shared vocab by name
    batch_rows: int = 256_000
    batch_readahead: int = 4
    fragment_readahead: int = 2
    max_workers: int = 0        # 0 = auto → scale to cores (cpu_frac) under the mem ceiling
    cpu_frac: float = 0.5       # fraction of cores to target when max_workers == 0 (1.0 = full node)
    max_mem_gb: Optional[float] = None        # explicit RAM ceiling; auto-detected if None
    mem_per_worker_gb: Optional[float] = None  # per-worker RAM estimate override (tune from RSS)
    shards_per_task: int = 1    # shards bundled per worker task; 1 = finest granularity
    vectors_dir_override: Optional[Path] = None  # bypass dataset-derived path
    data_dir: Path = DATA_DIR
    remove_hapax: bool = False
    tensors_to_build: Optional[Tuple[str, ...]] = None  # None = naming.DEFAULT_METHODS
    min_count: Optional[Tuple[int, ...]] = None  # per threshold, a variant with k = #words seen >= it

    def vectors_dir(self) -> Path:
        if self.vectors_dir_override is not None:
            return Path(self.vectors_dir_override)
        return self.data_dir / "vectors" / self.dataset

    def output_dir(self) -> Path:
        return self.data_dir / "tensors" / self.dataset

@dataclass(frozen=True)
class PopulationRunConfig:
    exp: PopulationExperimentConfig


