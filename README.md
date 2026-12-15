# ARTI 503 – Parallel Monte Carlo Option Pricing (Group 2)

**Course:** ARTI 503 – Parallel Architecture and Programming (Term 1, 2026–2027)  
**Institution:** Imam Abdulrahman Bin Faisal University – College of Computer Science and Information Technology  
**Instructor:** Dr. Yasir Alguwaifli  
**Group 2:** Abdulmohsen Al-Muzaini (Leader), Ziyad Alshami, Mohammed Hussain ALjubran, Saleh Alsulmi, Hamad Allwimi, Tamim Alsuhibani, Turki Alabdulgader

---

## Overview

This repository contains the sequential baseline (Stage 1) and CPU-parallelized implementation (Stage 3) of a European call option pricing simulator using ordinary Monte Carlo simulation under Geometric Brownian Motion (GBM).

**Contract Parameters (Stage 1 Baseline):**
- Initial stock price ($S_0$): `100.0`
- Strike price ($K$): `105.0`
- Time to maturity ($T$): `1.0` year
- Risk-free interest rate ($r$): `0.05`
- Annual volatility ($\sigma$): `0.20`
- Analytical Black–Scholes reference price: `~8.0214`
- Workloads ($N$): `100,000`, `500,000`, `1,000,000`, `5,000,000` paths

---

## Repository Structure

```text
.
├── README.md                    # Project documentation and usage instructions
├── sequential_monte_carlo.py    # Stage 1 sequential baseline implementation
└── parallel_monte_carlo.py      # Stage 3 multiprocessing implementation & benchmark suite
```

---

## Requirements

- **Python 3.9+** (uses only the Python standard library: `math`, `random`, `time`, `multiprocessing`, `statistics`, `platform`, `argparse`, `csv`)
- No third-party packages (`pip install`) required.
- Tested for cross-platform execution on **Windows**, **macOS**, and **Linux** (`spawn` and `fork` start methods).

---

## Quick Start

### 1. Run the Stage 1 Sequential Baseline
```bash
python3 sequential_monte_carlo.py
```

### 2. Verify Correctness of the Parallel Implementation
Runs the deterministic fixed-payoff reduction check, uneven batch-split check, and Black–Scholes reference check:
```bash
python3 parallel_monte_carlo.py --verify-only
```

### 3. Run the Full Cross-Machine Benchmark Suite (Sequential + Parallel)
Automatically detects your CPU core count, runs both the `time.perf_counter()` sequential baseline and parallel `multiprocessing.Pool` sweeps (measuring both startup-included and compute-only times), and saves results to `benchmark_results.csv`:
```bash
python3 parallel_monte_carlo.py
```
*(On Windows, use `python` instead of `python3` if needed.)*

### 4. Customizing Benchmarks (for Multi-Core & Multi-Architecture Testing)
```bash
# Test specific worker counts and 5 repetitions per configuration
python3 parallel_monte_carlo.py --workers 2 4 8 --runs 5 --csv my_machine_results.csv

# Test custom path counts
python3 parallel_monte_carlo.py --sizes 100000 500000 1000000 5000000 --workers 2 4
```

---

## Parallel Design Summary

1. **Task Division & Data Partitioning:** `split_batches()` divides $N$ independent simulation paths statically into $p$ nearly equal batches ($\lfloor N/p \rfloor$ or $\lfloor N/p \rfloor + 1$ paths per worker).
2. **Independent PRNG Streams:** `derive_worker_seeds()` generates $p$ distinct 64-bit seeds from a master seed, and each worker instantiates its own `random.Random(worker_seed)` stream using ordinary `gauss(0.0, 1.0)` sampling.
3. **Private Accumulators & Reduction:** Each worker accumulates its own `local_payoff_sum` and returns only `(local_payoff_sum, batch_size)` to the parent process. The parent verifies total path count, computes `total_payoff / total_count`, and applies `exp(-r * T)` once.
4. **High-Resolution Timing:** Uses `time.perf_counter()` outside `print()` calls and records both end-to-end time (including `Pool` creation) and warm-pool compute time.
