"""
tt_ops.py — nonnegative Tucker-TT hybrid multiplicative-update kernels (KL).

EXPERIMENTAL (see README.md in this directory). The factor matrices and their
meaning are exactly Tucker's; only the R^N core is replaced by a tensor train
(tt_chain.py). Because the model stays multilinear and nonnegative in every
block — each factor, each TT core — the Lee & Seung KL/Poisson MU rules apply
per block unchanged, and a sweep is monotone.

Both MU denominators are sums over ALL tensor entries, and both are closed
forms here: run the same chain with the factor column sums in place of the
gathered latents. Nothing in this module ever allocates an R^N object.

Layout: the NNZ passes (``factor_pass``, ``core_pass``, ``error_pass``) hold the
only copy of each per-batch body; the single-GPU kernels below and the shard
workers in tt_sharded.py both call them. The closed-form denominators and the
steps (``factor_den``, ``core_den``, ``apply_*_step``) are shared the same way.

Conventions follow distance.py: CuPy in/out, NNZ streamed through
``coo_to_coords`` (free for CoordCOO), ``thread_budget``/``epsilon``/``verbose``
kwargs, ε-clipping against zero-locking.
"""
from __future__ import annotations

import math
import os

import numpy as np
import tensorly as tl
from tqdm import tqdm

from tensormet.distance import coo_to_coords, _gpu_free_bytes
from tensormet.utils import make_lazy_cupy_pair
from tensormet.tt_hybrid.tt_chain import (
    bond_dims, core_shapes, left_envs, right_envs, site_grad, sites,
)

cp, cpx_sparse = make_lazy_cupy_pair()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Ceiling on the largest single allocation a batch may make (GB from
# TENSORMET_TT_MAX_ALLOC_GB, default 1: raise it on large-memory GPUs).
MAX_BATCH_ALLOC_BYTES = int(float(os.environ.get("TENSORMET_TT_MAX_ALLOC_GB", "1")) * (1 << 30))

# Floor for the OOM back-off.
MIN_BATCH_NNZ = 256

# Ceiling on the KL multiplicative ratio x/x̂. With a healthy init x̂ tracks x and
# this never binds; it exists so a degenerate x̂ yields a large-but-finite
# (diagnosable) step instead of inf → nan.
MU_RATIO_MAX = 1e30

# EXPERIMENTAL (--tt-log-chain): the NNZ passes run log-scaled sweeps from
# experimental/tt_log_chain.py, for orders where x̂ leaves fp32's range.
# None = off; else the epsilon those passes use.
_LOG_CHAIN_EPS = None


def set_log_chain(on, epsilon=1e-12):
    global _LOG_CHAIN_EPS
    _LOG_CHAIN_EPS = float(epsilon) if on else None


def _quantize_batch(n):
    """Round ``n`` down to ~1/32 resolution, so repeated estimates return the
    same value and the pool reuses blocks."""
    n = int(n)
    if n < 32:
        return max(1, n)
    granule = 1 << (n.bit_length() - 5)
    return max(1, (n // granule) * granule)


def estimate_batch_nnz_tt(tt_cores, factors, safety=0.7, temp_mult=3.0,
                          reserve_b=0, max_alloc_bytes=None):
    """Safe NNZ batch size for the streaming TT kernels.

    Per entry a batch holds the N site matrices (Σ ρ_k ρ_{k+1}), the gathered
    factor rows (Σ R_k) and the two environment stacks (2 Σ ρ_k).

    The free-memory division sizes against aggregate headroom, so it is capped
    by ``max_alloc_bytes`` on the batch's largest single temporary — a site
    matrix (ρ_k·ρ_{k+1}) or the core kernel's (b, ρ_k, R_k) temp.
    """
    per_entry = (sum(int(C.shape[0]) * int(C.shape[2]) for C in tt_cores)
                 + sum(int(f.shape[1]) for f in factors)
                 + 2 * sum(int(C.shape[0]) for C in tt_cores) + 2)
    itemsize = int(np.dtype(factors[0].dtype).itemsize)
    bytes_per_entry = max(1, int(math.ceil(per_entry * itemsize * temp_mult)))
    free_b = max(1, int(_gpu_free_bytes()) - int(reserve_b))
    batch = int(free_b * safety) // bytes_per_entry

    peak_per_entry = max(
        max(int(C.shape[0]) * int(C.shape[2]) for C in tt_cores),   # site
        max(int(C.shape[0]) * int(C.shape[1]) for C in tt_cores),   # LW temp
    )
    cap = (int(MAX_BATCH_ALLOC_BYTES if max_alloc_bytes is None else max_alloc_bytes)
           // max(1, peak_per_entry * itemsize))
    return _quantize_batch(max(1, min(batch, cap)))


def _colsum_batch(factors, epsilon):
    """Factor column sums shaped as a one-entry batch, so the chain helpers
    return the exact sum over ALL tensor entries."""
    return [cp.clip(cp.sum(f, axis=0), a_min=epsilon, a_max=None)[None, :] for f in factors]


def _scatter_add(out, rows, weights, dense):
    """out[rows[p], :] += weights[p] * dense[p, :], as one cuSPARSE SpMM
    (same skeleton as the largedim Tucker/CP factor kernels)."""
    b = int(dense.shape[0])
    S = cpx_sparse.csr_matrix(
        (weights, (rows.astype(cp.int32), cp.arange(b, dtype=cp.int32))),
        shape=(int(out.shape[0]), b),
    )
    out += S @ dense


def _run_nnz_batches(nnz, batch_nnz, body, verbose=False, desc=None):
    """Run ``body(start, end)`` over [0, nnz), halving the batch on OOM.

    ``body`` is a function so its locals — the site matrices and the per-batch
    temporaries, the largest arrays either kernel touches — are released when it
    returns, rather than staying bound until the next iteration overwrites them.

    Every kernel here accumulates on ``body``'s last statement, so a batch that
    raises has contributed nothing and can be redone at a smaller size.
    """
    b = max(1, int(batch_nnz))
    start = 0
    bar = tqdm(total=nnz, desc=desc, unit="nnz", leave=False) if verbose else None
    try:
        while start < nnz:
            end = min(start + b, nnz)
            failed = False
            try:
                body(start, end)
            except cp.cuda.memory.OutOfMemoryError:
                if b <= MIN_BATCH_NNZ:
                    raise
                failed = True
            if failed:
                # Outside the handler: the exception's traceback pins the failed
                # frame's arrays, so the flush only reclaims once it is gone.
                b = max(MIN_BATCH_NNZ, b // 2)
                cp.get_default_memory_pool().free_all_blocks()
                print(f"  [TT-KL] OOM in {desc or 'nnz pass'}; batch_nnz -> {b}")
                continue
            if bar is not None:
                bar.update(end - start)
            start = end
    finally:
        if bar is not None:
            bar.close()
    return b


def tt_sum_all_entries(tt_cores, factors, epsilon=1e-12):
    """Σ over ALL entries of X̂, in closed form (TT analogue of
    distance._tucker_sum_all_entries).

    Run in float64 (cost is nil): the N-fold chain product overflows fp32 at
    high order/rank/dim.
    """
    sums = _colsum_batch(factors, epsilon)
    cores64 = [C.astype(cp.float64) for C in tt_cores]
    sums64 = [s.astype(cp.float64) for s in sums]
    total = left_envs(sites(cores64, sums64, cp), cp)[len(tt_cores)][0, 0]
    return cp.clip(total.astype(factors[0].dtype), a_min=epsilon, a_max=None)


def _xhat_floor(tt_cores, factors, shape, epsilon):
    """Zero-lock floor for x̂, scaled to the model's mean entry Σx̂ / Π Iₙ.

    A fixed ``epsilon`` floor lands inside x̂'s own range once the mean entry
    nears it (order ≈6 at dim 1000): every x̂ clips to the constant, the KL
    error collapses to a data-only closed form (Δ ≡ 0), and every MU ratio goes
    uniform. Scaling by the mean keeps the guard purely relative — same
    behaviour at any order.
    """
    n_cells = int(np.prod(shape, dtype=object))
    mean_xhat = float(tt_sum_all_entries(tt_cores, factors, epsilon)) / n_cells
    return max(float(np.finfo(factors[0].dtype).tiny), epsilon * mean_xhat)


# ---------------------------------------------------------------------------
# NNZ passes (shared by the single-GPU kernels and the shard workers)
# ---------------------------------------------------------------------------

def _batch_chain(cores, factors, idxs, start, end, xf):
    """Gathered rows, TT environments and the floored x̂ for one batch."""
    n_modes = len(idxs)
    mats = [factors[n][idxs[n][start:end]] for n in range(n_modes)]
    S = sites(cores, mats, cp)
    L, R = left_envs(S, cp), right_envs(S, cp)
    xhat = cp.clip(L[n_modes][:, 0], a_min=xf, a_max=None)
    return mats, L, R, xhat


def factor_pass(idxs, vals, cores, factors, group, xf, batch_nnz, verbose=False, desc=None):
    """Pooled factor numerator (I, R) for the factor tied across ``group``:

        Num[i, r] = Σ_{n∈group} Σ_{p : i_n(p) = i} (x_p / x̂_p) · Z⁽ⁿ⁾_p[r]
        Z⁽ⁿ⁾_p[r] = ∂x̂_p / ∂A[i_n(p), r]      (chain with site n open)

    One NNZ pass for the whole group: the left/right sweeps are built once per
    batch and reused for every site gradient. A single untied factor is
    ``group=[mode]``.
    """
    if _LOG_CHAIN_EPS is not None:
        from tensormet.experimental.tt_log_chain import log_factor_pass
        return log_factor_pass(idxs, vals, cores, factors, group, xf, batch_nnz,
                               verbose, desc, epsilon=_LOG_CHAIN_EPS)
    group = list(group)
    num = cp.zeros_like(factors[group[0]])

    def _body(start, end):
        _mats, L, R, xhat = _batch_chain(cores, factors, idxs, start, end, xf)
        w = cp.minimum(vals[start:end] / xhat, MU_RATIO_MAX)
        for n in group:
            Z = site_grad(L[n], cores[n], R[n + 1], cp)
            _scatter_add(num, idxs[n][start:end], w, Z)

    if int(vals.size):
        _run_nnz_batches(int(vals.size), batch_nnz, _body, verbose, desc)
    return num


def core_pass(idxs, vals, cores, factors, site, xf, batch_nnz, verbose=False, desc=None):
    """Numerator of TT core ``site``, a (ρ_k, R_k, ρ_{k+1}) array:

        Num_k[a, r, b] = Σ_p (x_p / x̂_p) · L_k[p, a] · A_k[i_k(p), r] · R_{k+1}[p, b]
    """
    if _LOG_CHAIN_EPS is not None:
        from tensormet.experimental.tt_log_chain import log_core_pass
        return log_core_pass(idxs, vals, cores, factors, site, xf, batch_nnz,
                             verbose, desc, epsilon=_LOG_CHAIN_EPS)
    num = cp.zeros_like(cores[site])

    def _body(start, end):
        mats, L, R, xhat = _batch_chain(cores, factors, idxs, start, end, xf)
        w = cp.minimum(vals[start:end] / xhat, MU_RATIO_MAX)
        # Σ_p w_p · outer(L_k[p], A_k row, R_{k+1}[p]) as one GEMM.
        LW = (L[site] * w[:, None])[:, :, None] * mats[site][:, None, :]   # (b, ρ_k, R_k)
        # [...] so the accumulation stays in place and needs no nonlocal.
        num[...] += (LW.reshape(end - start, -1).T @ R[site + 1]).reshape(num.shape)

    if int(vals.size):
        _run_nnz_batches(int(vals.size), batch_nnz, _body, verbose, desc)
    return num


def error_pass(idxs, vals, cores, factors, xf, batch_nnz, epsilon, verbose=False, desc=None):
    """``(Σ_nnz [x log(x/x̂) − x + x̂], Σ_nnz x̂, Σ_nnz x)`` as 0-d arrays."""
    if _LOG_CHAIN_EPS is not None:
        from tensormet.experimental.tt_log_chain import log_error_pass
        return log_error_pass(idxs, vals, cores, factors, xf, batch_nnz, epsilon,
                              verbose, desc)
    n_modes = len(idxs)
    x_nz = cp.clip(cp.asarray(vals), a_min=epsilon, a_max=None)
    kl_pos = cp.asarray(0.0, dtype=factors[0].dtype)
    sum_xhat_nz = cp.asarray(0.0, dtype=factors[0].dtype)

    def _body(start, end):
        mats = [factors[n][idxs[n][start:end]] for n in range(n_modes)]
        # Only the left sweep is needed for x̂.
        xhat = cp.clip(left_envs(sites(cores, mats, cp), cp)[n_modes][:, 0],
                       a_min=xf, a_max=None)
        x_b = x_nz[start:end]
        # Both reductions before either accumulation, so a retry cannot
        # double-count the first.
        pos = cp.sum(x_b * cp.log(x_b / xhat) - x_b + xhat)
        tot = cp.sum(xhat)
        kl_pos[...] += pos
        sum_xhat_nz[...] += tot

    if int(vals.size):
        _run_nnz_batches(int(vals.size), batch_nnz, _body, verbose, desc)
    return kl_pos, sum_xhat_nz, cp.sum(x_nz)


# ---------------------------------------------------------------------------
# Denominators (closed form) and the steps themselves
# ---------------------------------------------------------------------------

def factor_den(cores, factors, group, epsilon):
    """Σ_all ∂x̂/∂A[i, r] pooled over ``group`` — the same chain run on the
    factor column sums — as (1, R)."""
    sums = _colsum_batch(factors, epsilon)
    den = cp.zeros((1, int(factors[group[0]].shape[1])), dtype=factors[group[0]].dtype)
    for n in group:
        S_sum = sites(cores, sums, cp, skip=n)
        den += site_grad(left_envs(S_sum, cp)[n], cores[n], right_envs(S_sum, cp)[n + 1], cp)
    return cp.clip(den, a_min=epsilon, a_max=None)


def core_den(cores, sums, k, epsilon):
    """Σ_all ∂x̂/∂C_k[a, r, b] = Ls_k[a] · s_k[r] · Rs_{k+1}[b] (column-sum chain),
    from the CURRENT cores — the sweep updates sites one after another."""
    S_sum = sites(cores, sums, cp)
    Ls, Rs = left_envs(S_sum, cp), right_envs(S_sum, cp)
    return cp.clip(
        Ls[k][0][:, None, None] * sums[k][0][None, :, None] * Rs[k + 1][0][None, None, :],
        a_min=epsilon, a_max=None,
    )


def apply_factor_step(cores, A, num, den, group, epsilon):
    """A ← A ⊛ (num / den), ℓ1-normalize the columns and absorb the scale into
    the TT core of EVERY mode in ``group`` (in place). An exact
    reparametrization: it keeps an N-fold chain product from drifting in scale,
    and it replaces ``tucker_normalize`` (which needs a dense core).

    The ratio is undamped by default. It has the right fixed point but not the
    MM monotonicity guarantee (x̂ is degree-|group| in a tied factor); in
    practice it converges, whereas a 1/|group| damping shrank the step too far
    at production rank/scale.
    """
    ratio = cp.clip(num, a_min=0.0, a_max=None) / den
    A_new = cp.clip(A * ratio, a_min=epsilon, a_max=None)
    scale = cp.clip(cp.sum(A_new, axis=0), a_min=epsilon, a_max=None)
    for n in group:
        cores[n] *= scale[None, :, None]
    return cp.clip(A_new / scale[None, :], a_min=epsilon, a_max=None)


def apply_core_step(cores, k, num, den, epsilon):
    """C_k ← C_k ⊛ (num / den), in place in the ``cores`` list."""
    cores[k] = cp.clip(cores[k] * (num / den), a_min=epsilon, a_max=None)


# ---------------------------------------------------------------------------
# Single-GPU KL / Poisson multiplicative updates (UpdateRouting contract)
# ---------------------------------------------------------------------------

def tt_kl_tied_factor_update(vec_tensor, core, factors, group, shape,
                             thread_budget=None, epsilon=1e-12, verbose=False,
                             batch_nnz=None):
    """KL multiplicative update for ONE factor tied across the modes in ``group``.

        A ← A ⊛ (Σ_{n∈group} Num_n) ⊘ (Σ_{n∈group} den_n)

    A tied factor appears at |group| legs, so x̂ is degree-|group| in it and the
    single-leg rule is simply the wrong update: applying it once per mode and
    copying the result (the loop's ``factors[other] = factors[mode]``) compounds
    the correction to roughly ratio^|group|. Pooling both sides is the correct
    MU, and it restores the Poisson identity Σ_all x̂ = Σ x that the single-leg
    rule satisfies per leg — which is the cheapest runtime check that this is
    right (see 1_method_development/19_tt_hybrid/).

    ``group=[mode]`` is the untied update of one factor. Cost is ONE NNZ pass,
    not |group|: the left/right sweeps are built once per batch and reused for
    every site gradient.

    The ℓ1 rescale is applied to EVERY tied mode's core, so the reparametrization
    stays exact — absorbing it into one core only leaves the other legs
    uncompensated and multiplies x̂ by s^-(|group|-1). ``core`` is the list of
    TT cores, updated IN PLACE, so the loop's ``core`` variable stays current.
    """
    if verbose:
        print(f"  [TT-KL] Updating factor group {tuple(group)}...")
    shape = tuple(int(s) for s in shape)
    group = list(group)
    idxs, vals = coo_to_coords(vec_tensor, shape)
    A = factors[group[0]]
    den = factor_den(core, factors, group, epsilon)
    xf = _xhat_floor(core, factors, shape, epsilon)
    if batch_nnz is None:
        batch_nnz = estimate_batch_nnz_tt(core, factors)
    num = factor_pass(idxs, vals, core, factors, group, xf, batch_nnz, verbose,
                      f"  [TT-KL] factors {tuple(group)}")
    return apply_factor_step(core, A, num, den, group, epsilon)


def tt_kl_factor_update(vec_tensor, core, factors, mode, shape, **kwargs):
    """KL update of the untied factor A^(mode): the tied update of ``group=[mode]``."""
    return tt_kl_tied_factor_update(vec_tensor, core, factors, [mode], shape, **kwargs)


def tt_kl_core_update(vec_tensor, shape, core, factors, modes=None,
                      thread_budget=None, epsilon=1e-12, verbose=False,
                      batch_nnz=None):
    """KL multiplicative update of the TT cores, one site at a time.

        C_k ← C_k ⊛ Num_k ⊘ Den_k
        Num_k[a, r, b] = Σ_p (x_p / x̂_p) · L_k[p, a] · A_k[i_k(p), r] · R_{k+1}[p, b]
        Den_k[a, r, b] = Ls_k[a] · s_k[r] · Rs_{k+1}[b]      (column-sum chain)

    Sites are swept sequentially so each update sees the previous ones — that
    is what makes the sweep a genuine block MU (and therefore monotone). The
    price is one NNZ pass per site; each pass is O(N ρ² R) per entry, against
    Tucker's O(R^N).
    """
    if verbose:
        print("  [TT-KL] Updating TT cores...")
    shape = tuple(int(s) for s in shape)
    n_modes = len(shape)
    if modes is not None and list(modes) != list(range(n_modes)):
        raise NotImplementedError("tt_kl_core_update assumes modes == range(N).")

    idxs, vals = coo_to_coords(vec_tensor, shape)
    if int(vals.size) == 0:
        return core
    if batch_nnz is None:
        batch_nnz = estimate_batch_nnz_tt(core, factors)

    sums = _colsum_batch(factors, epsilon)
    xf = _xhat_floor(core, factors, shape, epsilon)
    for k in range(n_modes):
        den = core_den(core, sums, k, epsilon)
        num = core_pass(idxs, vals, core, factors, k, xf, batch_nnz, verbose,
                        f"  [TT-KL] core site {k}")
        apply_core_step(core, k, num, den, epsilon)
    return core


def tt_kl_compute_errors(vec_tensor, shape, core, factors,
                         thread_budget=None, epsilon=1e-12, verbose=False,
                         batch_nnz=None):
    """Relative generalized KL divergence, normalized exactly as
    ``distance.kl_compute_errors_largedim``:

        D   = Σ_nnz [x log(x/x̂) − x + x̂] + (Σ_all x̂ − Σ_nnz x̂)
        rel = D / Σ_nnz x

    Σ_all x̂ is closed form, so — unlike Tucker's KL error — this never builds a
    dense reconstruction and needs no CPU excursion.
    """
    if verbose:
        print("  [TT-KL] Computing KL errors...")
    shape = tuple(int(s) for s in shape)
    idxs, vals = coo_to_coords(vec_tensor, shape)

    sum_all = tt_sum_all_entries(core, factors, epsilon=epsilon)
    if int(vals.size) == 0:
        # rel = D / Σ_nnz x is undefined with no data; nan rather than D/ε.
        return cp.asarray(float("nan"), dtype=sum_all.dtype)

    xf = _xhat_floor(core, factors, shape, epsilon)
    if batch_nnz is None:
        batch_nnz = estimate_batch_nnz_tt(core, factors)
    kl_pos, sum_xhat_nz, sum_x = error_pass(idxs, vals, core, factors, xf, batch_nnz,
                                            epsilon, verbose, "  [TT-KL] error x̂ pass")
    return (kl_pos + (sum_all - sum_xhat_nz)) / cp.maximum(sum_x, epsilon)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

def initialize_tt_factors(sparse_tensor, shape, rank, modes, init, random_state, rng,
                          thread_budget=None, epsilon=1e-12):
    """Factors only, ℓ1-normalized columns (see ``initialize_tucker_tt``).

    ``rng`` is the caller's generator: random factors draw from it first, so
    ``initialize_tucker_tt`` keeps its draw order.
    """
    from tensormet.sparse_ops import initialize_nonnegative_tucker

    if init == "random":
        factors = [tl.tensor(rng.random_sample((shape[m], rank[i])), **tl.context(sparse_tensor))
                   for i, m in enumerate(modes)]
    elif isinstance(init, str) and "svd" in init:
        _core, factors = initialize_nonnegative_tucker(
            sparse_tensor, shape, rank, modes, init, random_state,
            thread_budget=thread_budget, with_core=False,
        )
    else:
        raise ValueError(
            f"TT init must be 'random', an svd variant, or a (tt_cores, factors) "
            f"tuple; got {init!r}"
        )
    factors = [cp.clip(cp.abs(cp.asarray(f)), a_min=1e-30, a_max=None) for f in factors]
    return [f / cp.clip(cp.sum(f, axis=0, keepdims=True), a_min=epsilon, a_max=None)
            for f in factors]


def initialize_tucker_tt(sparse_tensor, shape, rank, modes, init, random_state,
                         tt_rank=100, thread_budget=None, epsilon=1e-12,
                         core_init="random"):
    """Initialize ``(tt_cores, factors)`` for the hybrid.

    Factors come from the existing Tucker init (``sparse_ops.initialize_nonnegative_tucker``,
    called with ``with_core=False``): the dense core it would otherwise build is
    exactly the object this format exists to avoid. Factor columns are then
    ℓ1-normalized — the invariant every factor update maintains, which init
    never established; unnormalized columns (random-init sums ~I/2) blow the
    closed-form chain sum past fp32 at order ≥ 6. The TT cores start
    uniform-random and the Σ_all x̂ = Σ x rescale is spread evenly over all N of
    them, so none carries an extreme magnitude.

    ``core_init="markov"`` (EXPERIMENTAL) builds the cores from the data instead:
    a class-Markov chain over the factor columns (experimental/tt_markov_init.py).

    Returns
    -------
    (tt_cores, factors) : (list of (ρ_k, R_k, ρ_{k+1}) CuPy arrays,
                           list of (I_n, R_n) CuPy arrays)
    """
    rank = [int(r) for r in rank]
    rng = tl.check_random_state(random_state)

    if isinstance(init, (tuple, list)) and len(init) == 2:
        tt_cores, factors = init
        return [cp.asarray(C) for C in tt_cores], [cp.asarray(f) for f in factors]
    factors = initialize_tt_factors(sparse_tensor, shape, rank, modes, init, random_state,
                                    rng, thread_budget=thread_budget, epsilon=epsilon)
    dtype = factors[0].dtype
    if core_init == "markov":
        import time
        from tensormet.experimental.tt_markov_init import markov_tt_cores
        t0 = time.perf_counter()
        tt_cores = markov_tt_cores(sparse_tensor, shape, factors, rank, tt_rank, rng)
        print(f"[TT-init] markov cores from pair statistics ({time.perf_counter() - t0:.1f}s)", flush=True)
    elif core_init == "random":
        tt_cores = [cp.asarray(rng.random_sample(s) + 0.01, dtype=dtype)
                    for s in core_shapes(rank, tt_rank)]
    else:
        raise ValueError(f"core_init must be 'random' or 'markov'; got {core_init!r}")

    _idxs, vals = coo_to_coords(sparse_tensor, tuple(int(s) for s in shape))
    sum_x = cp.clip(cp.sum(vals), a_min=epsilon, a_max=None)
    sum_all = tt_sum_all_entries(tt_cores, factors, epsilon=epsilon)
    if not bool(cp.isfinite(sum_all)) or float(sum_all) <= 0.0:
        raise FloatingPointError(
            f"TT init chain sum is {float(sum_all)!r} (columns ℓ1-normalized, "
            f"core_init={core_init!r}); cannot rescale. Check rank/tt_rank/shape."
        )
    scale = (sum_x / sum_all) ** (1.0 / len(tt_cores))
    for k in range(len(tt_cores)):
        tt_cores[k] *= scale
    return tt_cores, factors


__all__ = [
    "bond_dims",
    "core_shapes",
    "estimate_batch_nnz_tt",
    "initialize_tt_factors",
    "initialize_tucker_tt",
    "tt_kl_compute_errors",
    "tt_kl_core_update",
    "tt_kl_factor_update",
    "tt_kl_tied_factor_update",
    "tt_sum_all_entries",
]
