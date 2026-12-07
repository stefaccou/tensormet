from tensormet.utils import (select_gpu,
                             ThreadBudget,
                             compute_num_threads,
                             DATA_DIR,
                             write_json,
                             write_best_record,
                             append_jsonl,
                             utc_now_iso,
                             tee_output,
                             notify_discord,
                             extract_roles_from_vocab,
                             shared_factor_suffix,
                             linked_factor_groups,
                             dim_spec_str,
                             )
from tensormet.naming import vocab_filename, vocab_filename_legacy
from tensormet.hpc_helpers import stage_artifacts_back
from tensormet.routing import needs_largedim
import os
import sys
import pickle
import json
import tensorly as tl
from tensorly.tucker_tensor import TuckerTensor
from pathlib import Path
import numpy as np
import time
from dataclasses import asdict


def launch_vector_creation(cfg, *, overwrite: bool | None = None):
    """
    Run vector creation with the same "launcher" conventions:
    - sets thread budget (CPU)
    - creates output directory
    - logs a run record to output_dir/runs.jsonl
    - optionally notifies discord
    """
    # cfg is expected to be VectorRunConfig (cfg.exp is VectorExperimentConfig)
    from tensormet.vector_creation import (
        create_vectors_parquet_sharded,
        create_frame_vectors_parquet_sharded,
        create_ngram_vectors_parquet_sharded,
        create_raw_ngram_vectors_parquet_sharded,
    )
    from tensormet.config import parse_ngram_orders, parse_raw_ngram_orders

    output_dir = cfg.output_dir()
    print("output_dir: ", output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Thread budget: vector cfg uses exp.cpu_frac (not max_cpu_frac)
    thread_budget = ThreadBudget(n_threads=compute_num_threads(cfg.exp.cpu_frac))

    # Decide overwrite behavior
    # (vector pipeline itself is resume-safe; overwrite typically means "drop _meta.json" etc.)
    do_overwrite = overwrite if overwrite is not None else False

    # Where we record "runs" like decomposition does
    runs_jsonl = output_dir / "runs.jsonl"

    # Optional: tee stdout/stderr to a log file
    log_path = output_dir / "vector_creation_log.txt"

    # Save a run "header" row before starting (helps if it crashes)
    append_jsonl(
        runs_jsonl,
        {
            "timestamp": utc_now_iso(),
            "run_kind": "vector_creation",
            "cfg": asdict(cfg),
            "output_dir": str(output_dir),
            "overwrite": bool(do_overwrite),
        },
    )

    start_time = time.time()

    _orders = parse_ngram_orders(cfg.exp.type)
    _raw_orders = parse_raw_ngram_orders(cfg.exp.type)
    if cfg.exp.type == "frames":
        print('Frame-based vector creation')
        with tee_output(log_path):
            summary = create_frame_vectors_parquet_sharded(cfg, overwrite=do_overwrite)
    elif _raw_orders is not None:
        orders_str = ", ".join(f"{n}-gram (raw)" for n in _raw_orders)
        print(f'Raw n-gram vector creation ({orders_str})')
        with tee_output(log_path):
            summary = create_raw_ngram_vectors_parquet_sharded(cfg, overwrite=do_overwrite)
    elif _orders is not None:
        orders_str = ", ".join(f"{n}-gram" for n in _orders)
        print(f'N-gram vector creation ({orders_str})')
        with tee_output(log_path):
            summary = create_ngram_vectors_parquet_sharded(cfg, overwrite=do_overwrite)
    else:
        print("Syntactic slot-based vector creation")
        with tee_output(log_path):
            summary = create_vectors_parquet_sharded(cfg, overwrite=do_overwrite)

    end_time = time.time()

    # Record results row
    append_jsonl(
        runs_jsonl,
        {
            "timestamp": utc_now_iso(),
            "run_kind": "vector_creation",
            "cfg": asdict(cfg),
            "results": {
                "runtime_seconds": round(end_time - start_time, 2),
                **summary,  # output_dir, meta_path, vectors_written, etc.
            },
        },
    )

    notify_discord(
        f"Vector creation finished: vectors={summary.get('vectors_written', '??')} "
        f"dir={summary.get('output_dir', str(output_dir))} "
        f"runtime={end_time - start_time:.2f}s"
    )

    return summary


def launch_tensor_population(cfg):
    """
    Run sparse tensor population with standard launcher conventions:
    - creates output directories
    - logs a run record to output_dir/populated/runs.jsonl
    - optionally notifies discord
    """
    # Assuming you rename the script 2_sparse_population...py to tensor_population.py
    from tensormet.population import populate_tensors_parquet

    vectors_dir = cfg.exp.vectors_dir()
    output_dir = cfg.exp.output_dir()

    # Mirroring your original script's logic for directory creation
    populated_dir = output_dir / "populated"
    populated_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "vocabularies").mkdir(parents=True, exist_ok=True)

    # Where we record "runs"
    runs_jsonl = populated_dir / "runs.jsonl"
    log_path = populated_dir / "population_log.txt"

    append_jsonl(
        runs_jsonl,
        {
            "timestamp": utc_now_iso(),
            "run_kind": "tensor_population",
            "cfg": asdict(cfg),
            "vectors_dir": str(vectors_dir),
            "output_dir": str(output_dir),
        },
    )

    start_time = time.time()

    with tee_output(log_path):
        min_mode_ks = None
        if cfg.exp.min_mode_ks:
            min_mode_ks = {i: v for i, v in enumerate(cfg.exp.min_mode_ks) if v > 0}
        results = populate_tensors_parquet(
            path_to_vectors=vectors_dir,
            top_ks=list(cfg.exp.top_ks),
            shared_factors=cfg.exp.shared_factors,
            save=True,
            path_to_tensors=output_dir,
            cols_to_build=list(cfg.exp.cols_to_build),
            batch_rows=cfg.exp.batch_rows,
            batch_readahead=cfg.exp.batch_readahead,
            fragment_readahead=cfg.exp.fragment_readahead,
            remove_hapax=cfg.exp.remove_hapax,
            top_ks_asymmetric=list(cfg.exp.top_ks_asymmetric) if cfg.exp.top_ks_asymmetric else None,
            min_mode_ks=min_mode_ks,
            max_workers=cfg.exp.max_workers,
            shards_per_task=cfg.exp.shards_per_task,
            ensured_vocab=list(cfg.exp.ensured_vocab) if cfg.exp.ensured_vocab else None,
            tensors_to_build=list(cfg.exp.tensors_to_build) if cfg.exp.tensors_to_build else None,
            cpu_frac=cfg.exp.cpu_frac,
            max_mem_gb=cfg.exp.max_mem_gb,
            mem_per_worker_gb=cfg.exp.mem_per_worker_gb,
            min_count=cfg.exp.min_count,
        )

    end_time = time.time()

    append_jsonl(
        runs_jsonl,
        {
            "timestamp": utc_now_iso(),
            "run_kind": "tensor_population",
            "cfg": asdict(cfg),
            "results": {
                "runtime_seconds": round(end_time - start_time, 2),
                "top_ks_processed": list(cfg.exp.top_ks),
            },
        },
    )

    # notify_discord(
    #     f"Tensor population finished for {cfg.exp.dataset}. "
    #     f"Top Ks: {list(cfg.exp.top_ks)}. "
    #     f"Runtime: {end_time - start_time:.2f}s."
    # )

    return results

def launch_nnt_decomposition(cfg):
    thread_budget = ThreadBudget(n_threads=compute_num_threads(cfg.train.max_cpu_frac))
    _n_gpus = getattr(cfg.train, "n_gpus", 1)
    _gpu_id = getattr(cfg.train, "gpu_id", None)
    _judge_gpu = getattr(cfg.eval, "judge_gpu", None)
    if _judge_gpu is not None and not getattr(cfg.eval, "dim_consistency", False):
        print(f"Warning: --judge-gpu {_judge_gpu} ignored (--dim-consistency is off); "
              f"not reserving it.")
        _judge_gpu = None
    select_gpu(gpu_id=_gpu_id, n_gpus=_n_gpus, extra_gpu=_judge_gpu)

    # load in GPU sensitive modules only AFTER device has been set!
    import torch
    _is_sgd = getattr(cfg.exp, "solver", "mu") == "sgd"
    if _is_sgd:
        # The SGD solver is torch-native end to end: no CuPy import, and the
        # tensorly backend stays "pytorch" for the whole run (the MU loop's
        # cupy<->pytorch flips are solver-gated inside the loop).
        cp = None
        print(f"[{time.strftime('%H:%M:%S')}] solver=sgd: skipping cupy import", flush=True)
    else:
        print(f"[{time.strftime('%H:%M:%S')}] importing cupy...", flush=True)
        import cupy as cp
    print(f"[{time.strftime('%H:%M:%S')}] importing tucker_tensor...", flush=True)
    from tensormet.tucker_tensor import SparseTupleTensor
    from tensormet.solvers import _as_host
    print(f"[{time.strftime('%H:%M:%S')}] importing similarity...", flush=True)
    from tensormet.similarity import load_eval_sentences_cached_parquet, ensure_vocab
    print(f"[{time.strftime('%H:%M:%S')}] all deferred imports done", flush=True)

    tl.set_backend("pytorch" if _is_sgd else "cupy")

    # we load the sample sentences only once

    # Vocabulary path — try new naming first, fall back to legacy (no order prefix)
    _vdir = os.path.join(DATA_DIR, "tensors", cfg.exp.dataset, "vocabularies")
    vocab_path = os.path.join(
        _vdir,
        vocab_filename(cfg.exp.order, cfg.exp.dim, shared_factors=cfg.exp.shared_factors),
    )
    try:
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)
        # print("loaded vocab")
        roles = extract_roles_from_vocab(vocab)
        # print("roles:", roles)
    except FileNotFoundError:
        # print(vocab_path, "not found")
        vocab_path = os.path.join(
            _vdir,
            vocab_filename_legacy(cfg.exp.dim, shared_factors=cfg.exp.shared_factors, order=cfg.exp.order),
        )
        with open(vocab_path, "rb") as f:
            vocab = pickle.load(f)
        # print("legacy role definition")
        roles = None

        # Map vocab role names -> actual parquet column names
    _VOCAB_TO_PARQUET = {
        "verb": "root", "v": "root",
        "subject": "nsubj", "s": "nsubj",
        "object": "obj", "o": "obj",
    }
    parquet_roles = (
        [_VOCAB_TO_PARQUET.get(r, r) for r in roles]
        if roles is not None
        else ["root", "nsubj", "obj"]  # legacy fallback default
    )
    # The stretch from here to the decomposition loop's "routing path:" line used
    # to print nothing at all — vocab load, eval-sentence load, tensor load and
    # trainer construction were one silent block. A stall anywhere in it (shared
    # filesystem, or a hung NCCL comm init on the sharded path) produced a job
    # that sat until walltime with no clue where. These markers make the stall
    # point readable straight off the .out file.
    print(f"[{time.strftime('%H:%M:%S')}] vocab loaded ({len(vocab)} entries), "
          f"roles={parquet_roles}", flush=True)




    # Benchmark entries carry their own eval sample (scripts/add_benchmark_entry.py).
    vector_path = os.path.join(DATA_DIR, "tensors", cfg.exp.dataset, "eval_sentences")
    if not os.path.isdir(vector_path):
        vector_path = os.path.join(DATA_DIR, "vectors", cfg.exp.dataset)
    print(f"[{time.strftime('%H:%M:%S')}] loading eval sentences from {vector_path}...",
          flush=True)
    sentence_sample = load_eval_sentences_cached_parquet(vector_path=vector_path,
                                                         dataset=cfg.exp.dataset,
                                                         roles=parquet_roles,
                                                         seed=cfg.exp.random_state,
                                                         n_samples=cfg.eval.sem_fitness_target,
                                                         )
    if cfg.eval.remove_OOV:
        start = time.time()
        clean_sample = ensure_vocab(vocab, sentence_sample, parquet_roles)
        # print("cleaned sample in ", time.time() - start)
    else:
        clean_sample = sentence_sample
    print(f"[{time.strftime('%H:%M:%S')}] eval sentences ready "
          f"({len(clean_sample)} samples)", flush=True)

    # Working paths follow train.hpc: under HPC mode they live on node-local
    # $TMPDIR so the hot-loop writes never hit shared GPFS. final_paths is the
    # canonical GPFS destination — used for the "already exists" skip, the
    # shared runs.jsonl, and the end-of-job copy-back target.
    paths = cfg.artifact_paths()
    final_paths = cfg.artifact_paths(staged=False)
    if cfg.train.hpc:
        print(f"[hpc] staging artifact writes to node-local {paths['model'].parent}")
    for p in paths.values():
        if isinstance(p, Path):
            p.parent.mkdir(parents=True, exist_ok=True)

    # If model already exists, skip (optional but recommended). Always check the
    # canonical GPFS location — the staged tree is empty at job start.
    if final_paths["model"].exists() and not cfg.train.overwrite and not cfg.train.resume:
        print(f"Decomposition already exists at {final_paths['model']}, skipping...")
        return None


    # Save config snapshot (single JSON). Always write to the canonical GPFS
    # location — this file is the resume anchor (get_resume_state discovers a run
    # by globbing {stem}_config.json there), so it must exist even if an HPC job
    # is killed before the end-of-job copy-back. One tiny per-run write; no churn.
    write_json(final_paths["config"],
               {"timestamp": utc_now_iso(), "run_id": cfg.run_id(), "cfg": asdict(cfg)})


    start_time = time.time()

    print(f"[{time.strftime('%H:%M:%S')}] loading sparse tensor from disk "
          f"(dataset={cfg.exp.dataset}, order={cfg.exp.order}, dim={cfg.exp.dim})...",
          flush=True)
    sparse_tensor = SparseTupleTensor.load_from_disk(
        dataset=cfg.exp.dataset,
        method=cfg.exp.method,
        order=cfg.exp.order,
        dims=cfg.exp.dim,
        tier1=cfg.train.tier1,
        shared_factors=cfg.exp.shared_factors,
    )
    print(f"[{time.strftime('%H:%M:%S')}] sparse tensor loaded; entering "
          f"non_negative_tucker_with_similarity", flush=True)



    try:
        with tee_output(paths["log"]):
            if not _is_sgd:
                # SGD trains straight on the torch COO from load_from_disk.
                #
                # The largedim kernels consume per-mode coordinates, so skip the
                # block-encoded linear index they would only decode back. Also
                # the only form that exists at order 5 (prod(shape) = 1e20).
                _use_coords = needs_largedim(
                    cfg.exp.dim,
                    largedim=cfg.train.largedim,
                    # getattr: older saved configs predate the masked objective.
                    masked=(getattr(cfg.exp, "objective", "full") == "masked"),
                )
                sparse_tensor.tensor_to_sparse("cupy", use_coords=_use_coords)
            tucker_decomp_info = sparse_tensor.non_negative_tucker_with_similarity(
                cfg=cfg,
                thread_budget=thread_budget,
                vocab=vocab,
                sample_sentences=clean_sample,
            )

        end_time = time.time()

        # Save model + metrics using cfg paths.
        # For the EXPERIMENTAL CP family, `tensor` is a tensorly CPTensor whose
        # first element is the λ weight vector — unpacking is identical, only
        # the saved container type differs (load_from_disk dispatches on the
        # CP filename tag).
        tl.set_backend("pytorch")
        core, factors = tucker_decomp_info["tensor"]
        errors = tucker_decomp_info["errors"]
        fitness_scores = tucker_decomp_info["fitness_scores"]

        from tensormet.experimental.compact_save import once_per_object
        # Tied modes stay one tensor, so the file holds a shared factor once.
        factors_t = once_per_object(lambda f: tl.tensor(_as_host(f)), factors)
        _decomposition = getattr(cfg.exp, "decomposition", "tucker")
        if _decomposition in ("tt", "utt"):
            # Tucker-TT hybrid: `core` is the list of TT cores ([C, α, ω] for the
            # shared-core 'utt'), and the payload is a plain tuple so the pickle
            # carries no module path.
            tucker_decomp_torch = ([tl.tensor(_as_host(C)) for C in core], factors_t)
        elif _decomposition == "cp":
            from tensorly.cp_tensor import CPTensor
            tucker_decomp_torch = CPTensor((tl.tensor(_as_host(core)), factors_t))
        else:
            tucker_decomp_torch = TuckerTensor((tl.tensor(_as_host(core)), factors_t))

        torch.save(tucker_decomp_torch, paths["model"])
        # which state that file holds; no best iteration = no semantic improvement, the final state
        _best_it = tucker_decomp_info.get("best_iteration")
        write_best_record(paths["best_json"],
                          _best_it if _best_it is not None else tucker_decomp_info.get("last_iteration"),
                          tucker_decomp_info.get("best_sem_score"), tucker_decomp_info.get("sem_primary_key"),
                          final=True)
        np.save(paths["errors"], np.array([e.get() if hasattr(e, "get") else float(e) for e in errors], dtype=float))

        if fitness_scores:
            last = fitness_scores[-1]
            if isinstance(last, dict):
                with open(paths["fitness_json"], "w") as f:
                    json.dump(fitness_scores, f, indent=2)
            else:
                np.save(paths["fitness"], np.array([_as_host(f) for f in fitness_scores]))

        # Persist timings next to the other per-run artifacts so downstream
        # tooling (e.g. scripts/benchmarking.sh) can report a decomposition time
        # distinct from total process runtime. solve_seconds is the summed
        # iteration time (updates + error kernels), decomp_seconds the full loop
        # (adds in-loop semantic evaluation), and runtime_seconds also includes
        # data loading and sparse conversion. final_error is the last logged error
        # (for SGD with --sgd-eval-sample: on that fixed sample, not exact).
        _final_error = tucker_decomp_info.get("final_error")
        with open(paths["timing_json"], "w") as f:
            json.dump(
                {
                    "decomp_seconds": tucker_decomp_info.get("decomp_seconds"),
                    "solve_seconds": tucker_decomp_info.get("solve_seconds"),
                    "iter_seconds": tucker_decomp_info.get("iter_seconds"),
                    "runtime_seconds": round(end_time - start_time, 2),
                    "final_error": float(_final_error) if _final_error is not None else None,
                },
                f,
                indent=2,
            )

        last_fitness = fitness_scores[-1] if fitness_scores else None
        if isinstance(last_fitness, dict):
            # Missing when the last sem check failed (e.g. NaN factors): record None.
            _primary = last_fitness.get(tucker_decomp_info["sem_primary_key"])
            final_fitness = float(_primary) if _primary is not None else None
            final_fitness_full = last_fitness
        else:
            final_fitness = float(last_fitness) if last_fitness is not None else None
            final_fitness_full = None

        # runs.jsonl is the shared run ledger; keep it on canonical GPFS and
        # record the canonical (post-copy-back) artifact locations.
        append_jsonl(
            final_paths["runs_jsonl"],
            {
                "timestamp": utc_now_iso(),
                "run_id": cfg.run_id(),
                "cfg": asdict(cfg),
                "results": {
                    "iterations": int(tucker_decomp_info["iterations"]),  # the saved state's iteration
                    "best_iteration": tucker_decomp_info.get("best_iteration"),
                    "best_sem_score": tucker_decomp_info.get("best_sem_score"),
                    "last_iteration": tucker_decomp_info.get("last_iteration"),
                    "final_error": float(tucker_decomp_info["final_error"]) if tucker_decomp_info["final_error"] is not None else None,
                    "final_fitness": final_fitness,
                    "final_fitness_full": final_fitness_full,
                    "runtime_seconds": round(end_time - start_time, 2),
                    "model_path": str(final_paths["model"]),
                    "errors_path": str(final_paths["errors"]),
                    "fitness_path": str(final_paths["fitness"]),
                    "config_path": str(final_paths["config"]),
                },
            },
        )
        if not (cfg.exp.name and "bench" in cfg.exp.name):
            notify_discord(
                f"Saved {({'tt': 'Tucker-TT', 'utt': 'shared-core TT'}).get(_decomposition, _decomposition.capitalize())} "
                f"decomposition {cfg.exp.method} - "
                f"{cfg.exp.dim}/{cfg.exp.rank[0]} to {final_paths['model']}"
                f" in {end_time - start_time:.2f} seconds."
            )
        print("model, errors and config saved")

        return tucker_decomp_torch
    finally:
        # Flush staged artifacts back to shared GPFS once, at job end. This is
        # the single gentle sequential write per task that replaces the storm of
        # concurrent in-loop writes. Runs in `finally` so a crash or early stop
        # still preserves whatever save_intermediate staged on node-local SSD.
        if cfg.train.hpc:
            stage_artifacts_back(paths, final_paths)

