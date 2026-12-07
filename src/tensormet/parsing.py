"""CLI parsing helpers for constructing a RunConfig from defaults + overrides.

This module provides a single function `parse_run_config(argv=None)` which:
- Instantiates the default RunConfig using the defaults from tensormet.config
- Parses command-line arguments (if present) and overrides only the provided
  values on the respective dataclasses (ExperimentConfig, TrainingConfig,
  EvalConfig)

The module is intentionally self-contained so external launcher scripts can do:

from tensormet.parsing import parse_run_config
cfg = parse_run_config()
# then pass cfg into whatever runner function you have

When run as a script it will print the resulting config JSON to stdout.
"""
from __future__ import annotations
from dataclasses import replace, asdict
from pathlib import Path
from typing import List, Optional, Tuple
import argparse
import json

from tensormet.utils import resolve_shared_factors
from tensormet.config import (
    ExperimentConfig,
    TrainingConfig,
    EvalConfig,
    RunConfig,
    VectorExperimentConfig,
    VectorRunConfig,
    HFStreamConfig,
    PopulationExperimentConfig,
    PopulationRunConfig,
    parse_ngram_order,
    parse_raw_ngram_order,
    infer_ngram_order,
)


def _parse_bool(s: str) -> bool:
    if isinstance(s, bool):
        return s
    s2 = str(s).lower()
    if s2 in ("1", "true", "t", "yes", "y"):
        return True
    if s2 in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {s}")


def _parse_rank(s: str, n_modes: Optional[int] = None) -> Tuple[int, ...]:
    # Accept comma-separated integers like "100,100,100,100" or a single int
    if not s:
        return tuple()
    parts = [p.strip() for p in s.split(",") if p.strip()]
    try:
        vals = tuple(int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid rank specification: {s}")

    if n_modes is not None and len(vals) == 1:
        vals = vals * n_modes
    return vals


def _parse_shared_factors(s: str):
    """
    Parse shared factor links.

    Accepts:
      --shared-factors none   (or any _parse_bool false: f/false/no/n/0)
      --shared-factors all    (or any _parse_bool true)
      --shared-factors 1-2
      --shared-factors 1-2,2-0
      --shared-factors 1:2,2:0

    Returns:
      False  (no sharing; not None, which callers read as "flag not given")
      "all"  (sentinel — resolved to all pairs after order is known)
      tuple(((a,b), ...))
    """
    if s is None:
        return None
    s2 = str(s).strip().lower()
    if s2 in ("", "none", "null"):
        return False
    if s2 in ("all", "full"):
        return "all"
    try:
        return "all" if _parse_bool(s2) else False
    except argparse.ArgumentTypeError:
        pass  # not a boolean: parse as pairs

    pairs = set()
    for token in s.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            a, b = token.split("-", 1)
        elif ":" in token:
            a, b = token.split(":", 1)
        else:
            raise argparse.ArgumentTypeError(
                f"Invalid --shared-factors token '{token}'. Use like '1-2,2-0' or 'none'."
            )
        try:
            ai = int(a.strip())
            bi = int(b.strip())
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid --shared-factors token '{token}': indices must be ints."
            )
        if ai == bi:
            raise argparse.ArgumentTypeError(
                f"Invalid --shared-factors token '{token}': cannot link a mode to itself."
            )
        pairs.add(tuple(sorted((ai, bi))))

    return tuple(sorted(pairs)) if pairs else None

def _parse_cols_to_build(s: str) -> Tuple[str, ...]:
    if not s:
        return tuple()
    cols = tuple(part.strip() for part in s.split(",") if part.strip())
    if not cols:
        raise argparse.ArgumentTypeError("Invalid cols_to_build specification.")
    return cols

def _ngram_cols(vectors_dir: Path) -> Tuple[str, ...]:
    """Columns w1..wN of an n-gram vectors folder, read from its first parquet file."""
    import re
    import pyarrow.parquet as pq

    files = sorted(Path(vectors_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"--cols-to-build ngram: no parquet files in {vectors_dir}")
    nums = sorted(int(m.group(1)) for name in pq.read_schema(files[0]).names
                  if (m := re.fullmatch(r"w(\d+)", name)))
    if not nums:
        raise ValueError(f"--cols-to-build ngram: no w<number> columns in {files[0]}")
    return tuple(f"w{i}" for i in nums)


def _none_if_missing(value, sentinel=None):
    # Helper: treat argparse's default sentinel as missing -> return None
    return None if value is sentinel else value


def _parse_utt_core_power(s: str):
    """--utt-core-power: a fixed exponent (float) or "auto" (backtracking)."""
    if s.strip().lower() == "auto":
        return "auto"
    try:
        gamma = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--utt-core-power: expected a number or 'auto', got {s!r}")
    # 0 freezes the core, above 1 overshoots by construction.
    if not 0.0 < gamma <= 1.0:
        raise argparse.ArgumentTypeError(f"--utt-core-power must be in (0, 1] or 'auto'; got {s!r}")
    return gamma


def _parse_gpu_id(s: str):
    """
    Parse --gpu-id as a single int or a comma-separated list of ints.

      "0"     → 0          (single GPU, stays an int for backwards compat)
      "0,1"   → (0, 1)     (multi-GPU explicit pin)
      "0,1,2" → (0, 1, 2)
    """
    parts = [p.strip() for p in s.split(",") if p.strip()]
    try:
        vals = tuple(int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid --gpu-id value: {s!r}. Expected int or comma-separated ints.")
    if not vals:
        raise argparse.ArgumentTypeError(f"Invalid --gpu-id value: {s!r}")
    return vals[0] if len(vals) == 1 else vals


def _parse_ensured_vocab(s: str) -> Tuple[str, ...]:
    """Parse a comma-separated list of token strings, e.g. '<BOS>,<EOS>'."""
    if not s:
        return tuple()
    return tuple(tok for tok in s.split(",") if tok)


def _parse_top_ks(s: str) -> Tuple[int, ...]:
    if not s:
        return tuple()
    parts = [p.strip() for p in s.split(",") if p.strip()]
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid top-ks specification: {s}")


def _parse_top_ks_asymmetric(s: str) -> Tuple[Tuple[int, ...], ...]:
    """Parse per-mode vocab-size variants separated by '|', modes by ','.

    Example: "1000,2000,1000|2000,4000,2000"
      → ((1000, 2000, 1000), (2000, 4000, 2000))
    """
    if not s:
        return tuple()
    variants = []
    for variant_str in s.split("|"):
        parts = [p.strip() for p in variant_str.split(",") if p.strip()]
        if not parts:
            continue
        try:
            variants.append(tuple(int(p) for p in parts))
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid --top-ks-asymmetric variant {variant_str!r}. "
                "Expected comma-separated ints, variants separated by '|'."
            )
    return tuple(variants)


def _parse_dim_or_min_count(s: str):
    """--dim: "mc<N>" is kept as a string (resolved once the dataset is known);
    anything else goes through _parse_dim unchanged."""
    s_strip = s.strip()
    if s_strip.startswith("mc") and s_strip[2:].isdigit():
        return s_strip
    return _parse_dim(s)


def _resolve_min_count_dim(spec: str, data_dir: Path, dataset: str) -> "int | Tuple[int, ...]":
    """'mc50' -> the k the population recorded for --min-count 50
    (populated/min_count_ks.json, written by population.py)."""
    path = Path(data_dir) / "tensors" / dataset / "populated" / "min_count_ks.json"
    if not path.exists():
        raise SystemExit(f"--dim {spec}: {path} not found - run the population with "
                         f"--min-count {spec[2:]} first.")
    ks = json.loads(path.read_text())
    if spec[2:] not in ks:
        raise SystemExit(f"--dim {spec}: no min-count {spec[2:]} entry in {path} "
                         f"(has: {', '.join(sorted(ks, key=int)) or 'none'}).")
    k = ks[spec[2:]]
    dim = k if isinstance(k, int) else (k[0] if len(set(k)) == 1 else tuple(k))
    print(f"[parsing] --dim {spec} -> {dim} (from {path})")
    return dim


def _parse_dim(s: str) -> "int | Tuple[int, ...]":
    """Parse --dim as a single int or comma-separated ints (for asymmetric tensors).

    "1000"           → 1000
    "1000,2000,1000" → (1000, 2000, 1000)  — uniform collapses back to int
    """
    parts = [p.strip() for p in s.split(",") if p.strip()]
    try:
        vals = tuple(int(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid --dim value: {s!r}. Expected int or comma-separated ints.")
    if len(vals) == 1:
        return vals[0]
    if len(set(vals)) == 1:
        return vals[0]
    return vals


def parse_run_config(argv: Optional[List[str]] = None) -> RunConfig:
    """Parse CLI args and return a RunConfig built from defaults with overrides.

    Args:
        argv: optional list of arguments (like sys.argv[1:]). If None, argparse
              will read from the actual command line.
    Returns:
        RunConfig with overrides applied only for flags provided by the user.
    """
    # Build defaults from the dataclasses defined in config.py
    default_exp = ExperimentConfig()
    default_train = TrainingConfig()
    default_eval = EvalConfig()

    parser = argparse.ArgumentParser(description="Build a RunConfig from defaults and CLI overrides")

    # Experiment-level args
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--divergence", type=str, default=None)
    parser.add_argument("--dim", type=_parse_dim_or_min_count, default=None,
                        help="Vocab size k (or comma-separated per mode), or mc<N> for the "
                             "variant built with --min-count N, e.g. --dim mc50.")
    parser.add_argument("--order", type=int, default=None) # new: order
    parser.add_argument("--rank", type=str, default=None,
                        help="Comma-separated ranks, e.g. --rank 100,100,100 or single int")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--random-state", type=int, dest="random_state", default=None)
    parser.add_argument("--max-cpu-frac", type=float, default=None)
    parser.add_argument("--tier1", type=_parse_bool, default=None)
    parser.add_argument("--overwrite", type=_parse_bool, default=None)
    parser.add_argument("--data-dir", type=Path, dest="data_dir", default=None)

    # Training-level args
    parser.add_argument("--iterations", type=int, dest="n_iter_max", default=None,
                        help="Alias for --n-iter-max")
    parser.add_argument("--n-iter-max", type=int, dest="n_iter_max", default=None,
                        help="Maximum number of training iterations")
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument("--normalize-factors", type=_parse_bool, default=None,
                        help="true/false")
    # new: factor sharing
    parser.add_argument(
        "--shared-factors",
        type=_parse_shared_factors,
        default=None,
        help="Factor linking, e.g. --shared-factors 1-2,2-0 or 'all' to share all. Use 'none' to disable.",
    )
    parser.add_argument("--warmup-steps", type=int, dest="warmup_steps", default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--verbose", type=_parse_bool, default=None)
    parser.add_argument("--largedim", type=_parse_bool, default=None)
    parser.add_argument("--checkpoint-saving-steps", type=int, dest="checkpoint_saving_steps", default=None)
    # NEW: Checkpoint resumption flag
    parser.add_argument("--resume", type=_parse_bool, default=None,
                        help="Resume training from the latest available checkpoint for this configuration.")
    # NEW: multi-gpu
    parser.add_argument("--hpc", type=_parse_bool, default=None,
                        help="Stage per-run artifact writes to node-local $TMPDIR during the "
                             "run, copying back to data_dir at the end. Relieves shared-GPFS "
                             "write contention when many array tasks run concurrently.")
    parser.add_argument("--n-gpus", type=int, dest="n_gpus", default=None)
    parser.add_argument("--gpu-id", type=_parse_gpu_id, dest="gpu_id", default=None,
                        help="Physical GPU(s) to pin, e.g. --gpu-id 0 or --gpu-id 0,1,2")
    parser.add_argument("--subsample-frac", type=float, dest="subsample_frac", default=None)
    parser.add_argument("--max-nnz", type=int, dest="max_nnz", default=None,
                        help="Hard ceiling on NNZ entries used per update step (global across "
                             "all GPU shards). Combines with --subsample-frac as "
                             "min(round(frac*nnz), max_nnz). 0 disables.")
    parser.add_argument("--objective", type=str, default=None,
                        choices=["full", "masked"],
                        help="'full' fits the zero-filled tensor (count data); "
                             "'masked' fits only observed entries (completion/rating data).")
    # Torch minibatch SGD solver (sgd/README.md).
    parser.add_argument("--solver", type=str, default=None,
                        choices=["mu", "sgd"],
                        help="Optimizer family: 'mu' (default, multiplicative updates) or 'sgd' "
                             "(torch minibatch Adam/SGD; tucker, tt and utt). One loop "
                             "iteration = --sgd-steps-per-iteration optimizer steps, so all "
                             "iteration-based knobs keep their meaning.")
    parser.add_argument("--sgd-lr", type=float, dest="sgd_lr", default=None,
                        help="SGD only: learning rate (default 1e-2; loss is normalized by "
                             "sum(X) / ||X||^2 so it transfers across datasets).")
    parser.add_argument("--sgd-batch-size", type=int, dest="sgd_batch_size", default=None,
                        help="SGD only: NNZ entries per optimizer step on EVERY gpu, so the "
                             "effective batch is n_gpus x batch size (default 4096).")
    parser.add_argument("--sgd-parametrization", type=str, dest="sgd_parametrization", default=None,
                        choices=["softplus", "exp"],
                        help="SGD only: non-negativity via softplus reparametrization (default) "
                             "or exp (log-space; recommended for tt/utt, where it keeps Adam's "
                             "state valid across gauge resets).")
    parser.add_argument("--sgd-regauge-every", type=int, dest="sgd_regauge_every", default=None,
                        help="SGD tt/utt only: iterations between exact gauge resets "
                             "(default 1; 0 = never). x̂ is unchanged by a reset; it keeps "
                             "the chain product inside fp32 range. Affects the trajectory.")
    parser.add_argument("--sgd-steps-per-iteration", type=int, dest="sgd_steps_per_iteration", default=None,
                        help="SGD only: optimizer steps per loop iteration (default 100).")
    # WSD lr schedule (EXPERIMENTAL, experimental/sgd_schedule.py), in absolute iterations.
    parser.add_argument("--sgd-lr-warmup", type=int, dest="sgd_lr_warmup", default=None,
                        help="SGD only: iterations of linear lr warm-up (default 0).")
    parser.add_argument("--sgd-lr-decay-start", type=int, dest="sgd_lr_decay_start", default=None,
                        help="SGD only: iteration where the lr cool-down (cosine or linear) "
                             "starts (default: none, constant lr). Absolute, so resuming to "
                             "more iterations keeps the schedule.")
    parser.add_argument("--sgd-lr-decay-iters", type=int, dest="sgd_lr_decay_iters", default=None,
                        help="SGD only: length of the cool-down in iterations; the lr then "
                             "stays at --sgd-lr-min.")
    parser.add_argument("--sgd-lr-min", type=float, dest="sgd_lr_min", default=None,
                        help="SGD only: lr at the end of the cool-down (default 0).")
    parser.add_argument("--sgd-lr-decay-shape", type=str, dest="sgd_lr_decay_shape", default=None,
                        choices=["cosine", "linear"],
                        help="SGD only: shape of the cool-down (default cosine).")
    parser.add_argument("--sgd-lr-decay-every", type=int, dest="sgd_lr_decay_every", default=None,
                        help="SGD only: hold the cool-down lr for blocks of K iterations, a "
                             "staircase (default 1). To end at --sgd-lr-min over N iterations "
                             "from 0, use --sgd-lr-decay-iters N - K.")
    parser.add_argument("--sgd-warm-start", type=str, dest="sgd_warm_start", default=None,
                        help="SGD only: path to an MU model .pt used as init (warm start; "
                             "optimizer state starts fresh, unlike --resume).")
    parser.add_argument("--sgd-micro-batch", type=int, dest="sgd_micro_batch", default=None,
                        help="SGD only: entries per forward/backward inside one optimizer "
                             "step (gradients accumulate, so this is exact — memory only). "
                             "Default derives it from the rank, which under the two-group "
                             "contraction is the whole batch up to ~order 4 / rank 200; "
                             "set it explicitly at order 5+ or on a tight-VRAM device.")
    parser.add_argument("--sgd-comm-backend", type=str, dest="sgd_comm_backend", default=None,
                        choices=["auto", "nccl", "host"],
                        help="SGD multi-GPU: cross-device reduction backend. 'auto' (default) "
                             "picks single-process NCCL when it is available and the devices "
                             "have a full peer-access mesh, else pinned-host staging.")
    parser.add_argument("--sgd-eval-sample", type=int, dest="sgd_eval_sample", default=None,
                        help="SGD only: nnz evaluated per reconstruction error. "
                             "Default (unset) evaluates every nnz exactly, which costs the "
                             "same per entry as a training step and on a large tensor is "
                             "several times a whole block's compute. Setting it (e.g. 1000000) "
                             "evaluates a fixed random subset instead, for every error "
                             "including the final reported one (unbiased estimates; leave it "
                             "unset to compare with MU's exact errors).")

    # 'cp' is still EXPERIMENTAL (reviews/CP_IMPLEMENTATION_PLAN.md); 'tt' is not.
    parser.add_argument("--decomposition", type=str, default=None,
                        choices=["tucker", "cp", "tt", "utt"],
                        help="Decomposition family: 'tucker' (default, existing pipeline), "
                             "'tt' (Tucker-TT hybrid: Tucker factors, tensor-train core) "
                             "or 'cp' (EXPERIMENTAL nonnegative CP). Both non-Tucker "
                             "families support --n-gpus > 1 and are objective=full only; "
                             "'tt' is KL only. 'utt' is 'tt' with one core "
                             "shared by every position; it needs all modes in shared_factors.")
    parser.add_argument("--tt-rank", type=int, dest="tt_rank", default=None,
                        help="TT only: bond dimension of the tensor-train core (default 100). "
                             "Part of the artifact name ('TT{tt_rank}b{order}D'), so runs at "
                             "different bonds never share files.")
    parser.add_argument("--svd-power-iter", type=int, dest="svd_power_iter", default=None,
                        help="init svd_stream only: power iterations of the randomized SVD (default 6). "
                             "More iterations sharpen columns whose eigenvalue is clearly above the "
                             "cut-off; cost grows linearly.")
    parser.add_argument("--svd-oversampling", type=int, dest="svd_oversampling", default=None,
                        help="init svd_stream only: extra sketch columns beyond the rank (default 100). "
                             "More columns fix the last kept columns when the spectrum is flat "
                             "around the rank; cost grows linearly.")
    parser.add_argument("--svd-fill", type=float, dest="svd_fill", default=None,
                        help="init svd_stream only: NNDSVD sets about half of each factor column "
                             "to exactly 0, which MU can never grow back. A value > 0 starts those "
                             "entries at that multiple of the column mean instead (1 = NNDSVDa). "
                             "Default 0 (plain NNDSVD).")
    parser.add_argument("--svd-rotate", type=str, dest="svd_rotate", default=None,
                        choices=["none", "ica", "ica_rows"],
                        help="init svd_stream only (EXPERIMENTAL, experimental/svd_rotation.py): "
                             "ICA rotation of the SVD basis, then |.|, instead of NNDSVD.")
    parser.add_argument("--tt-core-init", type=str, dest="tt_core_init", default=None,
                        choices=["random", "markov"],
                        help="tt/utt only (EXPERIMENTAL): how the TT cores start. 'random' "
                             "(default): uniform draws. 'markov': built from the data as a "
                             "class-Markov chain over the factor columns, so the same factors "
                             "give the same cores (pair with --init svd_stream).")
    parser.add_argument("--tt-log-chain", type=_parse_bool, dest="tt_log_chain", default=None,
                        help="tt + solver mu only (EXPERIMENTAL, experimental/tt_log_chain.py): "
                             "compute x̂ and the MU ratios from log-scaled chain sweeps, so "
                             "high-order models (x̂ below fp32's range) don't overflow. "
                             "Default f.")
    parser.add_argument("--sgd-log-loss", type=_parse_bool, dest="sgd_log_loss", default=None,
                        help="solver sgd + kl + tt/utt only (EXPERIMENTAL, "
                             "experimental/sgd_log_loss.py): KL from log x̂ with MU's relative "
                             "floor instead of x̂ + 1e-12, so entries with tiny x̂ (10-grams) "
                             "still pull. Default f.")
    parser.add_argument("--utt-core-power", type=_parse_utt_core_power, dest="utt_core_power",
                        default=None,
                        help="UTT only: exponent of the shared-core MU step (default 1 = undamped; "
                             "1/order guarantees the KL error never increases, but moves slowly). "
                             "'auto' starts at 1 and halves the exponent (down to 1/order) whenever "
                             "a core step raises the KL on the iteration's window, undoing that step.")
    parser.add_argument("--binary", type=str, dest="binary", default=None,
                        choices=["factors", "both"],
                        help="EXPERIMENTAL (experimental/binary/README.md): 'factors' = 0/1 "
                             "factor with k bits per word and a learned word scale; 'both' = "
                             "also a 0/1 core (λ·M plus a background cell). Other settings come "
                             "from TENSORMET_BINARY_* environment variables; --name must "
                             "contain their tag, e.g. bin3.")
    parser.add_argument("--cp-inner-iters", type=int, dest="cp_inner_iters", default=None,
                        help="CP only: CP-APR inner iterations per mode per sweep (default 1).")
    parser.add_argument("--cp-scooch-kappa", type=float, dest="cp_scooch_kappa", default=None,
                        help="CP only: CP-APR 'scooch' nudge for inadmissible zeros (default 0 = off).")


    # Eval-level args
    parser.add_argument("--rec-check-every", type=int, dest="rec_check_every", default=None)
    parser.add_argument("--rec-log-every", type=int, dest="rec_log_every", default=None)
    parser.add_argument("--sem-check-every", type=int, dest="sem_check_every", default=None)
    parser.add_argument("--sem-error-type", type=str, dest="sem_error_type", default=None)
    parser.add_argument("--sem-primary-key", type=str, dest="sem_primary_key", default=None,
                        help="Override the metric used for patience/diff, e.g. simlex_all_rho")
    parser.add_argument("--sem-softmax-temperature", type=float, dest="sem_softmax_temperature", default=None)
    parser.add_argument("--sem-fitness-target", type=int, dest="sem_fitness_target", default=None)
    parser.add_argument("--dim-consistency", type=_parse_bool, dest="dim_consistency", default=None,
                        help="Enable LLM-as-judge dimension-consistency scoring at each semantic "
                             "check (default: false). Loads the judge model (fp16, ~4 GB for "
                             "the default Qwen3.5-2B) before training starts, on the "
                             "decomposition's GPU unless --judge-gpu is given.")
    parser.add_argument("--dim-consistency-words", type=int, dest="dim_consistency_words", default=None,
                        help="Number of top words per dimension shown to the judge (default: 5).")
    parser.add_argument("--dim-consistency-diversity", type=_parse_bool, dest="dim_consistency_diversity",
                        default=None,
                        help="Rescale the score by top-word diversity across dimensions (default: true).")
    parser.add_argument("--dim-consistency-model", type=str, dest="dim_consistency_model", default=None,
                        help="HF model id of the judge (default: Qwen/Qwen3.5-2B).")
    parser.add_argument("--dim-consistency-method", type=str, dest="dim_consistency_method", default=None,
                        choices=["score", "similarity", "both"],
                        help="Which DimConsistencyJudge method(s) to run at each semantic check: "
                             "'score' (per-dimension outlier task), 'similarity' "
                             "(nearest-neighbour outlier task via score_similarity_consistency()), "
                             "or 'both'.")
    parser.add_argument("--judge-gpu", type=int, dest="judge_gpu", default=None,
                        help="Physical GPU to dedicate to the dimension-consistency judge, "
                             "e.g. --judge-gpu 2. Must differ from --gpu-id. The judge then "
                             "uses large batches sized to that GPU. Default: share the "
                             "decomposition's GPU.")
    parser.add_argument("--remove-oov", type=_parse_bool, dest="remove_OOV", default=None)
    parser.add_argument("--time-iteration", type=_parse_bool, dest="time_iteration", default=None)
    parser.add_argument("--save-intermediate", type=_parse_bool, dest="save_intermediate", default=None)
    parser.add_argument("--pool-trim-every", type=int, dest="pool_trim_every", default=None,
                        help="Trim the CuPy memory pool every N iterations (per shard device). "
                             "Defaults to --sem-check-every. Reclaims out-of-pool cuBLAS workspace headroom.")
    parser.add_argument("--log-file", type=str, dest="log_file", default=None)

    parsed = parser.parse_args(args=argv)
    parsed_dict = vars(parsed)

    # Infer --order from an n-gram dataset/name label (e.g. --dataset
    # "5-gram-fineweb-en_10000000") when it was not passed explicitly. Falls
    # through to the ExperimentConfig default if nothing matches.
    if parsed_dict.get("order") is None:
        inferred_order = infer_ngram_order(parsed_dict.get("dataset"), parsed_dict.get("name"))
        if inferred_order is not None:
            print(f"[parsing] --order not given; inferred order={inferred_order} from n-gram label")
            parsed_dict["order"] = inferred_order

    # --dim mc<N>: look up the k of the --min-count N variant
    if isinstance(parsed_dict.get("dim"), str):
        parsed_dict["dim"] = _resolve_min_count_dim(
            parsed_dict["dim"],
            parsed_dict.get("data_dir") or default_train.data_dir,
            parsed_dict.get("dataset") or default_exp.dataset,
        )

    # Build new ExperimentConfig from defaults, overriding only provided values
    exp_kwargs = {}
    for field in ("dataset", "method", "order", "divergence", "dim", "name",
                  "random_state", "epsilon", "init", "normalize_factors",
                  "shared_factors", "subsample_frac", "max_nnz", "objective",
                  "decomposition", "cp_inner_iters", "cp_scooch_kappa", "tt_rank",
                  "utt_core_power", "svd_power_iter", "svd_oversampling", "svd_fill",
                  "svd_rotate", "tt_core_init", "tt_log_chain", "sgd_log_loss",
                  "binary", "solver", "sgd_lr", "sgd_batch_size",
                  "sgd_parametrization", "sgd_steps_per_iteration", "sgd_warm_start",
                  "sgd_regauge_every", "sgd_micro_batch",
                  "sgd_comm_backend", "sgd_eval_sample",
                  "sgd_lr_warmup", "sgd_lr_decay_start", "sgd_lr_decay_iters", "sgd_lr_min",
                  "sgd_lr_decay_shape", "sgd_lr_decay_every"):
        v = parsed_dict.get(field, None)
        if v is not None:
            exp_kwargs[field] = v

    # rank needs special treatment
    if parsed_dict.get("rank") is not None:
        order = parsed_dict.get("order") or default_exp.order
        exp_kwargs["rank"] = _parse_rank(parsed_dict["rank"], n_modes=order)

    # default_exp resolved its "all" default at the default order and replace()
    # would copy those pairs; pass the raw spec so it resolves at the final order.
    exp_kwargs.setdefault("shared_factors", ExperimentConfig.__dataclass_fields__["shared_factors"].default)

    new_exp = replace(default_exp, **exp_kwargs)

    # Training overrides
    train_kwargs = {}
    train_fields = (
        "n_iter_max",
        "tol",
        "warmup_steps",
        "patience",
        "verbose",
        "largedim",
        "checkpoint_saving_steps",
        "resume",
        "n_gpus",
        "gpu_id",
        "max_cpu_frac",
        "tier1",
        "overwrite",
        "data_dir",
        "hpc",
    )
    # argparse used dashes -> underscores mapping; check each
    for f in train_fields:
        if f in parsed_dict and parsed_dict[f] is not None:
            train_kwargs[f] = parsed_dict[f]

    new_train = replace(default_train, **train_kwargs) if train_kwargs else default_train

    # Eval overrides
    eval_kwargs = {}
    eval_fields = (
        "rec_check_every",
        "rec_log_every",
        "sem_check_every",
        "sem_error_type",
        "sem_primary_key",
        "sem_softmax_temperature",
        "sem_fitness_target",
        "dim_consistency",
        "dim_consistency_words",
        "dim_consistency_diversity",
        "dim_consistency_model",
        "dim_consistency_method",
        "judge_gpu",
        "remove_OOV",
        "time_iteration",
        "save_intermediate",
        "pool_trim_every",
        "log_file",
    )
    for f in eval_fields:
        if f in parsed_dict and parsed_dict[f] is not None:
            eval_kwargs[f] = parsed_dict[f]

    new_eval = replace(default_eval, **eval_kwargs) if eval_kwargs else default_eval

    return RunConfig(exp=new_exp, train=new_train, eval=new_eval)


def hf_config_for_dataset(dataset: str) -> HFStreamConfig:
    """Map a dataset label to an HFStreamConfig. Supports 'path:config' shorthand."""
    if dataset in {"fineweb-en", "fineweb_en", "fineweb-english"}:
        return HFStreamConfig(
            path="HuggingFaceFW/fineweb",
            config="CC-MAIN-2025-26",
            split="train",
            text_column="text",
        )
    if ":" in dataset:
        path, cfg = dataset.split(":", 1)
        return HFStreamConfig(path=path.strip(), config=cfg.strip() or None)
    return HFStreamConfig(path=dataset, config=None)


def parse_vector_run_config(argv: Optional[List[str]] = None) -> VectorRunConfig:
    """
    Parse CLI args and return a VectorRunConfig built from defaults with overrides.

    Rules:
    - VectorExperimentConfig defaults come from config.py
    - HFStreamConfig is derived from --dataset (via hf_config_for_dataset)
      unless overridden by --hf-path/--hf-config/--hf-split/--hf-text-column.

    Args:
        argv: optional list of arguments (like sys.argv[1:]). If None, argparse
              will read from the actual command line.
    Returns:
        VectorRunConfig with overrides applied only for flags provided by the user.
    """
    default_exp = VectorExperimentConfig()

    parser = argparse.ArgumentParser(
        description="Build a VectorRunConfig from defaults and CLI overrides"
    )

    parser.add_argument("--type",
                        type=str,
                        default=None,
                        help="Frames or syntactic vector creation")

    # High-level selection: dataset label used for HF mapping + output grouping
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset label (used for HF mapping + output grouping). "
             "Example: fineweb-en or a HF path or path:config",
    )

    # VectorExperimentConfig overrides
    parser.add_argument("--output-dir", type=Path, dest="output_dir", default=None)
    parser.add_argument("--rows-per-flush", type=int, dest="rows_per_flush", default=None)
    parser.add_argument("--rows-per-part", type=int, dest="rows_per_part", default=None)

    parser.add_argument("--target-vectors", type=int, dest="target_vectors", default=None)
    parser.add_argument("--max-text-length", type=int, dest="max_text_length", default=None)

    parser.add_argument("--spacy-model", type=str, dest="spacy_model", default=None)
    parser.add_argument("--batch-size", type=int, dest="batch_size", default=None)
    parser.add_argument("--cpu-frac", type=float, dest="cpu_frac", default=None)

    parser.add_argument("--log-every-s", type=float, dest="log_every_s", default=None)

    parser.add_argument(
        "--pad-sentences",
        type=_parse_bool,
        dest="pad_sentences",
        default=None,
        help="Pad each sentence with n-1 <s> tokens and one </s> before extracting "
             "n-grams (default: true). Padded output goes to a separate '-bos-eos' dir.",
    )
    parser.add_argument(
        "--pad-style",
        type=str,
        dest="pad_style",
        choices=["bos-eos", "padded"],
        default=None,
        help="With --pad-sentences: 'bos-eos' (n-1 <s> + one </s>, default) or 'padded' "
             "(one <s> + one </s>). Output dir is tagged '-bos-eos' or '-padded'.",
    )
    parser.add_argument(
        "--dedup",
        type=str,
        dest="dedup",
        choices=["none", "doc", "sent"],
        default=None,
        help="N-grams only: 'doc' skips exact-duplicate documents, 'sent' also skips "
             "repeated sentences (>= --dedup-min-tokens tokens; first occurrence kept). "
             "Default 'none'. Output dir is tagged '-dedup-doc' / '-dedup-sent'.",
    )
    parser.add_argument(
        "--dedup-min-tokens",
        type=int,
        dest="dedup_min_tokens",
        default=None,
        help="With --dedup sent: shorter sentences are never deduplicated (default: 5).",
    )

    parser.add_argument(
        "--content-only",
        type=_parse_bool,
        dest="content_only",
        default=None,
        help="N-grams only: drop spaCy stop words from each sentence before "
             "extracting n-grams (default: false).",
    )
    parser.add_argument(
        "--ngram-label",
        type=str,
        dest="ngram_label",
        default=None,
        help="N-grams only: write each order to '{n}-gram-{label}' instead of the "
             "derived directory name, e.g. --ngram-label content -> 4-gram-content.",
    )

    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Custom label used in output paths instead of the dataset+config combination.",
    )

    # HFStreamConfig overrides (optional)
    parser.add_argument("--hf-path", type=str, dest="hf_path", default=None)
    parser.add_argument("--hf-config", type=str, dest="hf_config", default=None)
    parser.add_argument("--hf-split", type=str, dest="hf_split", default=None)
    parser.add_argument("--hf-text-column", type=str, dest="hf_text_column", default=None)

    parsed = parser.parse_args(args=argv)
    d = vars(parsed)

    # ---- exp overrides ----
    exp_kwargs = {}
    exp_fields = (
        "type",
        "output_dir",
        "rows_per_flush",
        "rows_per_part",
        "target_vectors",
        "max_text_length",
        "spacy_model",
        "batch_size",
        "cpu_frac",
        "log_every_s",
        "pad_sentences",
        "pad_style",
        "dedup",
        "dedup_min_tokens",
        "content_only",
        "ngram_label",
        "name",
    )
    for f in exp_fields:
        if d.get(f) is not None:
            exp_kwargs[f] = d[f]

    # Normalise n-gram type strings:
    #   "3-gram"         → "3gram"
    #   "4gram,5-gram"   → "4gram,5gram"
    #   "raw-3-gram"     → "raw3gram"
    #   "raw3gram,raw5gram" → "raw3gram,raw5gram"
    if "type" in exp_kwargs:
        raw_type = exp_kwargs["type"]
        parts = [p.strip() for p in raw_type.split(",") if p.strip()]
        normalised = []
        all_known = True
        for part in parts:
            n = parse_ngram_order(part)
            if n is not None:
                normalised.append(f"{n}gram")
                continue
            rn = parse_raw_ngram_order(part)
            if rn is not None:
                normalised.append(f"raw{rn}gram")
                continue
            all_known = False
            normalised.append(part)
        if all_known and normalised:
            exp_kwargs["type"] = ",".join(normalised)

    new_exp = replace(default_exp, **exp_kwargs) if exp_kwargs else default_exp

    # ---- hf config: derive from dataset unless overridden ----
    dataset = d.get("dataset") or "fineweb-en"
    hf_default = hf_config_for_dataset(dataset)

    hf_path = d.get("hf_path")
    hf_config = d.get("hf_config")
    hf_split = d.get("hf_split")
    hf_text_column = d.get("hf_text_column")

    # If user provides hf-path, it wins and we treat dataset as just a label.
    # If user does NOT provide hf-path, we use the derived default from dataset.
    hf = HFStreamConfig(
        path=hf_path if hf_path is not None else hf_default.path,
        config=hf_config if hf_config is not None else hf_default.config,
        split=hf_split if hf_split is not None else hf_default.split,
        text_column=hf_text_column if hf_text_column is not None else hf_default.text_column,
    )

    return VectorRunConfig(exp=new_exp, hf=hf)



def parse_population_run_config(argv: Optional[List[str]] = None) -> PopulationRunConfig:
    """Parse CLI args and return a PopulationRunConfig built from defaults with overrides."""
    default_exp = PopulationExperimentConfig()

    parser = argparse.ArgumentParser(description="Build a PopulationRunConfig from defaults and CLI overrides")

    parser.add_argument("--dataset", type=str, default=None, help="Dataset folder name inside vectors/ and tensors/")
    parser.add_argument("--top-ks", type=_parse_top_ks, default=None, help="Comma-separated ints, e.g. --top-ks 1000,2000,5000")
    parser.add_argument("--top-ks-asymmetric", type=_parse_top_ks_asymmetric, dest="top_ks_asymmetric", default=None,
                        help="Per-mode vocab sizes. Variants separated by '|', modes by ','. "
                             "E.g. --top-ks-asymmetric 1000,2000,1000|2000,4000,2000")
    # parser.add_argument("--v-col", type=str, dest="v_col", default=None)
    # parser.add_argument("--s-col", type=str, dest="s_col", default=None)
    # parser.add_argument("--o-col", type=str, dest="o_col", default=None)
    parser.add_argument(
        "--cols-to-build",
        type=_parse_cols_to_build,
        dest="cols_to_build",
        default=None,
        help='Comma-separated column names, e.g. --cols-to-build root,nsubj,obj or frame_name,target,arg1,arg2. '
             '"ngram" = all w1..wN columns of the dataset.',
    )
    parser.add_argument(
        "--shared-factors",
        type=_parse_shared_factors,
        default=None,
        help="Factor linking for population, e.g. --shared-factors 2-3 or 1-2,2-3 or 'all'. Use 'none' to disable.",
    )
    parser.add_argument("--batch-rows", type=int, dest="batch_rows", default=None)
    parser.add_argument("--batch-readahead", type=int, dest="batch_readahead", default=None)
    parser.add_argument("--fragment-readahead", type=int, dest="fragment_readahead", default=None)
    parser.add_argument("--max-workers", type=int, dest="max_workers", default=None,
                        help="Max parallel worker processes for Pass 2. 0 or omit = auto "
                             "(scale to cores via --cpu-frac, capped by the memory ceiling).")
    parser.add_argument("--cpu-frac", type=float, dest="cpu_frac", default=None,
                        help="Fraction of CPU cores to target when --max-workers is auto. "
                             "Default 0.5 (polite locally); use 1.0 to fill a dedicated HPC node.")
    parser.add_argument("--max-mem-gb", type=float, dest="max_mem_gb", default=None,
                        help="Explicit RAM ceiling in GB used to cap the worker count so the run "
                             "does not swap. Auto-detected (SLURM/cgroup/psutil) if omitted.")
    parser.add_argument("--mem-per-worker-gb", type=float, dest="mem_per_worker_gb", default=None,
                        help="Override the per-worker RAM estimate (GB). Tune from observed RSS "
                             "if the shard-size-based estimate is off for your data.")
    parser.add_argument("--shards-per-task", type=int, dest="shards_per_task", default=None,
                        help="Shards bundled per submitted task. 1 = finest memory/ETA granularity (default).")
    parser.add_argument("--vectors-dir", type=Path, dest="vectors_dir_override", default=None,
                        help="Direct path to parquet vectors directory; overrides the dataset-derived path.")
    parser.add_argument("--data-dir", type=Path, dest="data_dir", default=None)
    parser.add_argument("--remove-hapax", type=_parse_bool, dest="remove_hapax", default=None,
                        help="Remove multi-way co-occurrences that appear only once before populating tensors.")
    parser.add_argument("--min-mode-ks", type=_parse_top_ks, dest="min_mode_ks", default=None,
                        help="Comma-separated per-mode minimum vocab floor, e.g. --min-mode-ks 5000,0,0 "
                             "guarantees at least 5K items from mode 0 in any shared vocabulary.")
    parser.add_argument("--ensured-vocab", type=_parse_ensured_vocab, dest="ensured_vocab", default=None,
                        help="Comma-separated token strings pinned into the shared vocabulary by name, "
                             "regardless of harmonic mean score. E.g. --ensured-vocab '<BOS>,<EOS>'. "
                             "Tokens absent from all marginals are silently skipped.")
    parser.add_argument("--tensors-to-build", type=_parse_cols_to_build, dest="tensors_to_build", default=None,
                        help="Comma-separated list of tensor names to build. Omit for the default set "
                             "(countingLog,countingLogEps,scSoftPlus). "
                             "Valid: counting,countingLog,countingLogEps,probLog,probLogSoftPlus,probLogShifted,sii,siiSoftPlus,siiShifted,sc,scSoftPlus,scShifted,scSoftPlusFlat,scFW,scCDS,scCDSSoftPlus. "
                             "E.g. --tensors-to-build counting,countingLog,sc")
    parser.add_argument("--min-count", type=_parse_top_ks, dest="min_count", default=None,
                        help="Comma-separated count thresholds, e.g. --min-count 50,100. Each adds a "
                             "variant next to --top-ks: k = number of words seen at least that many "
                             "times (count averaged over linked modes). Saved and named by that k.")

    parsed = parser.parse_args(args=argv)
    d = vars(parsed)

    # If only asymmetric or min_count variants were specified, don't pull in the default uniform top_ks.
    if (d.get("top_ks_asymmetric") is not None or d.get("min_count") is not None) and d.get("top_ks") is None:
        d["top_ks"] = ()

    # "ngram" -> w1..wN of the dataset; before "all" below, which counts columns.
    if d.get("cols_to_build") == ("ngram",):
        paths = {f: d[f] for f in ("dataset", "data_dir", "vectors_dir_override") if d.get(f) is not None}
        d["cols_to_build"] = _ngram_cols(replace(default_exp, **paths).vectors_dir())

    if d.get("shared_factors") is False:
        d["shared_factors"] = None  # the config default is already None
    if d.get("shared_factors") == "all":
        cols = d.get("cols_to_build") or default_exp.cols_to_build
        d["shared_factors"] = resolve_shared_factors("all", len(cols))

    exp_kwargs = {}
    for f in (
            "dataset",
            "top_ks",
            "top_ks_asymmetric",
            "cols_to_build",
            "shared_factors",
            "batch_rows",
            "batch_readahead",
            "fragment_readahead",
            "max_workers",
            "cpu_frac",
            "max_mem_gb",
            "mem_per_worker_gb",
            "shards_per_task",
            "vectors_dir_override",
            "data_dir",
            "remove_hapax",
            "min_mode_ks",
            "ensured_vocab",
            "tensors_to_build",
            "min_count",
    ):
        if d.get(f) is not None:
            exp_kwargs[f] = d[f]

    new_exp = replace(default_exp, **exp_kwargs) if exp_kwargs else default_exp
    return PopulationRunConfig(exp=new_exp)


if __name__ == "__main__":
    # Keep your existing behavior for parse_run_config() when run directly
    # cfg = parse_run_config()
    cfg = parse_population_run_config()
    print(json.dumps(asdict(cfg), default=str, indent=2))
