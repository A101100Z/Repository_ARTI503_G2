"""
ARTI 503 - Parallel Architecture and Programming (Term 1 2026-2027)
Group 2 - Stage 3: Parallel Monte Carlo European Call Option Pricing

Implements CPU-based parallelism using Python's built-in multiprocessing.Pool
with static equal-batch partitioning, isolated per-worker PRNG streams, private
accumulators returning compact (payoff_sum, path_count) tuples, and a single
parent-side reduction and discounting step.

Cross-platform compatible (Windows, macOS, Linux) using only the Python
standard library.
"""

import argparse
import csv
import math
import multiprocessing as mp
import os
import platform
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


# Stage 1 Contract Parameters
DEFAULT_S0 = 100.0
DEFAULT_K = 105.0
DEFAULT_T = 1.0
DEFAULT_R = 0.05
DEFAULT_SIGMA = 0.20

DEFAULT_SIZES = [100_000, 500_000, 1_000_000, 5_000_000]
DEFAULT_RUNS = 3
DEFAULT_SEED = 42


def black_scholes_call(S0: float, K: float, T: float, r: float, sigma: float) -> float:
    """Analytical Black-Scholes price for a European call option (reference check)."""
    if T <= 0.0:
        return max(S0 - K, 0.0)
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    cdf_d1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
    cdf_d2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
    return S0 * cdf_d1 - K * math.exp(-r * T) * cdf_d2


def sequential_monte_carlo(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    num_simulations: int,
    seed: Optional[int] = None,
) -> float:
    """
    Sequential Monte Carlo baseline (matches Stage 1 formula and ordinary
    random.gauss() sampling, using an explicit local RNG when seeded).
    """
    rng = random.Random(seed) if seed is not None else random
    drift = (r - 0.5 * sigma ** 2) * T
    vol_sqrt_t = sigma * math.sqrt(T)

    payoff_sum = 0.0
    for _ in range(num_simulations):
        z = rng.gauss(0.0, 1.0)
        ST = S0 * math.exp(drift + vol_sqrt_t * z)
        payoff = ST - K if ST > K else 0.0
        payoff_sum += payoff

    average_payoff = payoff_sum / num_simulations
    return math.exp(-r * T) * average_payoff


def split_batches(num_simulations: int, num_workers: int) -> List[int]:
    """
    Static equal-batch partitioning.
    Distributes remainder paths (+1) across the first `remainder` workers so
    every simulation path is assigned exactly once.
    """
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    effective_workers = min(num_workers, num_simulations) if num_simulations > 0 else 1
    base = num_simulations // effective_workers
    remainder = num_simulations % effective_workers
    return [base + (1 if i < remainder else 0) for i in range(effective_workers)]


def derive_worker_seeds(master_seed: int, num_workers: int) -> List[int]:
    """
    Derive independent 64-bit integer seeds for each worker process from a
    single master seed without external dependencies.
    """
    seeder = random.Random(master_seed)
    return [seeder.getrandbits(64) for _ in range(num_workers)]


def _worker_simulate_batch(args: Tuple[float, float, float, float, float, int, int]) -> Tuple[float, int]:
    """
    Worker process entry point (must remain top-level for Windows/macOS 'spawn').
    Uses an isolated PRNG stream and a private accumulator, returning only
    (payoff_sum, batch_size) to minimize IPC/pickling overhead.
    """
    S0, K, T, r, sigma, batch_size, worker_seed = args
    rng = random.Random(worker_seed)

    drift = (r - 0.5 * sigma ** 2) * T
    vol_sqrt_t = sigma * math.sqrt(T)

    local_payoff_sum = 0.0
    for _ in range(batch_size):
        z = rng.gauss(0.0, 1.0)
        ST = S0 * math.exp(drift + vol_sqrt_t * z)
        if ST > K:
            local_payoff_sum += ST - K

    return local_payoff_sum, batch_size


def reduce_and_discount(
    partial_results: List[Tuple[float, int]],
    expected_simulations: int,
    r: float,
    T: float,
) -> float:
    """
    Parent-side global reduction: sums partial payoffs and path counts, verifies
    the total path count, computes the global mean, and discounts once.
    """
    total_payoff = 0.0
    total_count = 0
    for payoff_sum, count in partial_results:
        total_payoff += payoff_sum
        total_count += count

    if total_count != expected_simulations:
        raise RuntimeError(
            f"Path count mismatch: expected {expected_simulations}, got {total_count}"
        )

    average_payoff = total_payoff / total_count
    return math.exp(-r * T) * average_payoff


def parallel_monte_carlo(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    num_simulations: int,
    num_workers: int,
    master_seed: int = DEFAULT_SEED,
    pool: Optional[Any] = None,
) -> float:
    """
    Run parallel Monte Carlo option pricing across `num_workers` processes.
    If an existing `pool` is passed, reuses it (isolating compute time from
    process startup overhead); otherwise creates and closes a new Pool.
    """
    batches = split_batches(num_simulations, num_workers)
    seeds = derive_worker_seeds(master_seed, len(batches))
    tasks = [
        (S0, K, T, r, sigma, batch_size, worker_seed)
        for batch_size, worker_seed in zip(batches, seeds)
    ]

    if pool is not None:
        partial_results = pool.map(_worker_simulate_batch, tasks)
    else:
        with mp.Pool(processes=len(batches)) as local_pool:
            partial_results = local_pool.map(_worker_simulate_batch, tasks)

    return reduce_and_discount(partial_results, num_simulations, r, T)


def run_correctness_checks() -> bool:
    """
    1. Deterministic fixed-payoff reduction check (from Stage 2 Section 2.17/2.19).
    2. Static batching sum check across uneven worker counts.
    3. Analytical Black-Scholes comparison check on 200,000 paths.
    """
    print("Running correctness checks...")

    # Check 1: Fixed-payoff reduction (K=105, terminal prices [100, 125] and [105])
    # Batch 1: payoffs (0, 20) -> sum=20.0, count=2
    # Batch 2: payoff (0) -> sum=0.0, count=1
    # Expected undiscounted mean = 20/3, discounted = exp(-0.05 * 1.0) * (20 / 3)
    partial_fixed = [(20.0, 2), (0.0, 1)]
    reduced = reduce_and_discount(partial_fixed, expected_simulations=3, r=0.05, T=1.0)
    expected_fixed = math.exp(-0.05 * 1.0) * (20.0 / 3.0)
    assert math.isclose(reduced, expected_fixed, rel_tol=1e-12), (
        f"Fixed-payoff check failed: {reduced} != {expected_fixed}"
    )
    print(f"  [PASS] Fixed-payoff uneven-batch reduction: {reduced:.6f} == {expected_fixed:.6f}")

    # Check 2: Uneven batch splitting
    for n in [100_000, 100_003, 1_000_001]:
        for w in [1, 3, 4, 7, 8]:
            batches = split_batches(n, w)
            assert sum(batches) == n
            assert max(batches) - min(batches) <= 1
    print("  [PASS] Static equal-batch partitioning verified across uneven splits.")

    # Check 3: Parallel vs Analytical Black-Scholes
    bs_price = black_scholes_call(DEFAULT_S0, DEFAULT_K, DEFAULT_T, DEFAULT_R, DEFAULT_SIGMA)
    mc_price = parallel_monte_carlo(
        DEFAULT_S0, DEFAULT_K, DEFAULT_T, DEFAULT_R, DEFAULT_SIGMA,
        num_simulations=200_000,
        num_workers=min(4, os.cpu_count() or 2),
        master_seed=DEFAULT_SEED,
    )
    diff = abs(mc_price - bs_price)
    assert diff < 0.25, f"MC price {mc_price:.4f} too far from Black-Scholes {bs_price:.4f}"
    print(f"  [PASS] Black-Scholes reference: {bs_price:.4f} | Parallel MC (200k): {mc_price:.4f} (|diff|={diff:.4f})")
    return True


def get_system_info() -> Dict[str, str]:
    """Collect hardware and environment metadata for cross-machine benchmarking."""
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or "Unknown",
        "logical_cores": str(os.cpu_count() or 1),
        "python_version": platform.python_version(),
        "mp_start_method": mp.get_start_method(),
    }


def default_worker_counts() -> List[int]:
    """Choose sensible worker counts based on available logical CPU cores."""
    cores = os.cpu_count() or 2
    candidates = [2, 4, 6, 8, 12, 16]
    counts = [w for w in candidates if w <= cores]
    if cores not in counts and cores >= 2:
        counts.append(cores)
    if not counts:
        counts = [1]
    return sorted(set(counts))


def run_benchmarks(
    sizes: List[int],
    worker_counts: List[int],
    num_runs: int,
    master_seed: int,
    csv_path: Optional[str],
) -> None:
    sys_info = get_system_info()
    bs_ref = black_scholes_call(DEFAULT_S0, DEFAULT_K, DEFAULT_T, DEFAULT_R, DEFAULT_SIGMA)

    print("\n=== System Environment ===")
    for k, v in sys_info.items():
        print(f"  {k}: {v}")
    print(f"  Black-Scholes analytical reference: {bs_ref:.6f}")

    rows = []

    # 1. Sequential Baseline (using time.perf_counter)
    print("\n=== Sequential Baseline (time.perf_counter) ===")
    seq_means: Dict[int, float] = {}
    for size in sizes:
        times: List[float] = []
        prices: List[float] = []
        for run_idx in range(num_runs):
            run_seed = master_seed + run_idx
            t0 = time.perf_counter()
            price = sequential_monte_carlo(
                DEFAULT_S0, DEFAULT_K, DEFAULT_T, DEFAULT_R, DEFAULT_SIGMA, size, seed=run_seed
            )
            t1 = time.perf_counter()
            times.append(t1 - t0)
            prices.append(price)

        mean_t = statistics.mean(times)
        std_t = statistics.stdev(times) if len(times) > 1 else 0.0
        seq_means[size] = mean_t
        mean_p = statistics.mean(prices)
        print(
            f"  N={size:>9,} | Mean={mean_t:.4f}s (std={std_t:.4f}s, "
            f"min={min(times):.4f}s, max={max(times):.4f}s) | Mean Price={mean_p:.4f}"
        )
        rows.append({
            "mode": "sequential",
            "workers": 1,
            "startup_included": "N/A",
            "simulations": size,
            "runs": num_runs,
            "mean_time_s": round(mean_t, 6),
            "std_time_s": round(std_t, 6),
            "min_time_s": round(min(times), 6),
            "max_time_s": round(max(times), 6),
            "speedup": 1.0,
            "efficiency_pct": 100.0,
            "mean_price": round(mean_p, 6),
            "prices": ";".join(f"{p:.6f}" for p in prices),
            **sys_info,
        })

    # 2. Parallel Runs (both Warm-Pool Compute Time and End-to-End Startup-Included Time)
    for workers in worker_counts:
        print(f"\n=== Parallel Multiprocessing (workers={workers}) ===")
        for size in sizes:
            # 2a. End-to-end (includes Pool spawn/startup + teardown)
            e2e_times: List[float] = []
            e2e_prices: List[float] = []
            for run_idx in range(num_runs):
                run_seed = master_seed + (workers * 100) + run_idx
                t0 = time.perf_counter()
                price = parallel_monte_carlo(
                    DEFAULT_S0, DEFAULT_K, DEFAULT_T, DEFAULT_R, DEFAULT_SIGMA,
                    num_simulations=size,
                    num_workers=workers,
                    master_seed=run_seed,
                    pool=None,
                )
                t1 = time.perf_counter()
                e2e_times.append(t1 - t0)
                e2e_prices.append(price)

            e2e_mean = statistics.mean(e2e_times)
            e2e_std = statistics.stdev(e2e_times) if len(e2e_times) > 1 else 0.0
            e2e_speedup = seq_means[size] / e2e_mean
            e2e_eff = (e2e_speedup / workers) * 100.0

            # 2b. Warm pool (excludes Pool startup/teardown)
            warm_times: List[float] = []
            warm_prices: List[float] = []
            with mp.Pool(processes=workers) as shared_pool:
                for run_idx in range(num_runs):
                    run_seed = master_seed + (workers * 100) + run_idx
                    t0 = time.perf_counter()
                    price = parallel_monte_carlo(
                        DEFAULT_S0, DEFAULT_K, DEFAULT_T, DEFAULT_R, DEFAULT_SIGMA,
                        num_simulations=size,
                        num_workers=workers,
                        master_seed=run_seed,
                        pool=shared_pool,
                    )
                    t1 = time.perf_counter()
                    warm_times.append(t1 - t0)
                    warm_prices.append(price)

            warm_mean = statistics.mean(warm_times)
            warm_std = statistics.stdev(warm_times) if len(warm_times) > 1 else 0.0
            warm_speedup = seq_means[size] / warm_mean
            warm_eff = (warm_speedup / workers) * 100.0

            print(
                f"  N={size:>9,} | Startup+Run: {e2e_mean:.4f}s (S={e2e_speedup:.2f}x, E={e2e_eff:.1f}%) | "
                f"Compute-Only: {warm_mean:.4f}s (S={warm_speedup:.2f}x, E={warm_eff:.1f}%) | "
                f"Price={statistics.mean(warm_prices):.4f}"
            )

            for label, t_list, p_list, m_t, s_t, sp, ef in [
                ("yes", e2e_times, e2e_prices, e2e_mean, e2e_std, e2e_speedup, e2e_eff),
                ("no", warm_times, warm_prices, warm_mean, warm_std, warm_speedup, warm_eff),
            ]:
                rows.append({
                    "mode": "parallel",
                    "workers": workers,
                    "startup_included": label,
                    "simulations": size,
                    "runs": num_runs,
                    "mean_time_s": round(m_t, 6),
                    "std_time_s": round(s_t, 6),
                    "min_time_s": round(min(t_list), 6),
                    "max_time_s": round(max(t_list), 6),
                    "speedup": round(sp, 4),
                    "efficiency_pct": round(ef, 2),
                    "mean_price": round(statistics.mean(p_list), 6),
                    "prices": ";".join(f"{p:.6f}" for p in p_list),
                    **sys_info,
                })

    if csv_path:
        parent_dir = os.path.dirname(csv_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved benchmark results to: {csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ARTI 503 Group 2 - Parallel Monte Carlo Option Pricing"
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=DEFAULT_SIZES,
        help="Simulation path counts to benchmark (default: 100000 500000 1000000 5000000)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=None,
        help="Worker process counts to test (default: auto-detected from CPU core count)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help="Number of timed repetitions per configuration (default: 3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Master random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="benchmark_results.csv",
        help="Output CSV path for benchmark results (use '' to disable)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run correctness checks only without running full benchmarks",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_correctness_checks()
    if not args.verify_only:
        workers = args.workers if args.workers is not None else default_worker_counts()
        csv_out = args.csv if args.csv.strip() else None
        run_benchmarks(
            sizes=args.sizes,
            worker_counts=workers,
            num_runs=args.runs,
            master_seed=args.seed,
            csv_path=csv_out,
        )
