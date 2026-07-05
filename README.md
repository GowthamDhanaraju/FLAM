# Parametric Curve Fitting — Research & Development AI Assessment

> **Goal:** Recover three unknown parameters **θ**, **M**, and **X** from a set of noisy (x, y) observations that lie on a parametric spiral curve.

---

## Problem Statement

Given the parametric equations of a curve:

```
x = t * cos(θ) - e^(M|t|) * sin(0.3t) * sin(θ) + X
y = 42 + t * sin(θ) + e^(M|t|) * sin(0.3t) * cos(θ)
```

**Unknowns to recover:**

| Variable | Range |
|----------|-------|
| θ (theta) | 0° < θ < 50° |
| M | −0.05 < M < 0.05 |
| X | 0 < X < 100 |

**Parameter t** has range: `6 < t < 60`

**Given:** `xy_data.csv` — 1,500 (x, y) points sampled from the curve (with noise) for `6 < t < 60`.

---

## Approach & Methodology

### 1. Understanding the Curve Structure

The curve is a **damped/growing spiral**:
- `t*cos(θ)` and `t*sin(θ)` form a straight-line component (rotation by θ)
- `e^(M|t|) * sin(0.3t)` adds an oscillatory perturbation whose amplitude grows or decays based on the sign of M
- **X** is a pure horizontal offset shift
- **42** is a fixed vertical offset (baked into the y-equation)

The curve is **non-linear** in all three unknowns, making closed-form inversion impossible — numerical optimization is required.

### 2. Objective Function

For each observed point `(xi, yi)`, the **L1 distance** to its closest point on the curve is computed:

```
loss(θ, M, X) = sum_i  min_{t in [6,60]}  |x(t) - xi| + |y(t) - yi|
```

A dense t-grid of **5,000 evenly spaced values** over `[6.01, 59.99]` approximates the minimum via fully vectorized NumPy operations — fast enough to support thousands of optimizer evaluations.

**Why L1?** L1 distance is robust to outliers and directly aligns with the assessment scoring criterion.

### 3. Optimization Strategy

A **two-stage** approach ensures both global exploration and local precision:

#### Stage 1 — Differential Evolution (Global Search)
- Stochastic population-based optimizer (`scipy.optimize.differential_evolution`)
- Population size: 20 × 3 = 60 candidate solutions per generation
- Mutation: [0.5, 1.5], Recombination: 0.9, Max iterations: 500
- Explores the full bounded parameter space without getting trapped in local minima

#### Stage 2 — Nelder-Mead (Local Polish)
- Derivative-free simplex method (`scipy.optimize.minimize`, `method='Nelder-Mead'`)
- Initialized from the DE solution
- Converges to `xatol=1e-9`, `fatol=1e-9`
- The better result between DE and NM is selected as the final answer

---

## Repository Structure

```
FLAM/
├── xy_data.csv        # Input: 1,500 (x, y) data points on the curve
├── solve_curve.py     # Main optimization script
├── results.csv        # Output: recovered theta, M, X + residual stats
└── README.md          # This file
```

---

## Running the Solution

### Prerequisites

```bash
pip install numpy pandas scipy
```

### Execute

```bash
python solve_curve.py
```

### Output

The script prints:
- Differential Evolution convergence progress
- Nelder-Mead polish result
- Final recovered values of θ, M, X
- Residual statistics (mean, median, max, std L1)
- A ready-to-paste **Desmos / LaTeX equation string** for visual verification

Results are also saved to `results.csv`.

---

## Results

| Parameter | Recovered Value |
|-----------|----------------|
| **θ (theta)** | **30.0000°** (0.523598 rad) |
| **M** | **0.030000** |
| **X** | **55.0000** |
| Total L1 loss | 6.0852 |
| Mean L1 per point | **0.004057** (extremely tight fit) |
| Max L1 per point | 0.012458 |

### Desmos Verification

**Live graph:** [https://www.desmos.com/calculator/0rkvpe2vkq](https://www.desmos.com/calculator/0rkvpe2vkq)

The equation entered in Desmos with domain `6 ≤ t ≤ 60`:

```
(t·cos(0.5236) − e^(0.03|t|)·sin(0.3t)·sin(0.5236) + 55,
 42 + t·sin(0.5236) + e^(0.03|t|)·sin(0.3t)·cos(0.5236))
```

### Understanding the Graph

The red curve occupies the region **x ∈ [60, 110], y ∈ [45, 75]** — exactly matching the data range in `xy_data.csv`.

| Visual Feature on Graph | Parameter Responsible |
|-------------------------|----------------------|
| Diagonal direction at ~30° upward-right | **θ = 30°** rotates the entire curve |
| Curve starts at x ≈ 60 (shifted right) | **X = 55** is a pure horizontal offset |
| Baseline y starts around 42 | The **constant 42** baked into the y-equation |
| Wavy oscillating wiggles on the curve | The `e^(M·|t|)·sin(0.3t)` perturbation term |
| Wiggles grow **larger** toward the right (higher t) | **M = +0.03 > 0** → exponential growth of amplitude |

In plain terms: the curve is a **straight diagonal line at 30°** with a **sine wave layered on top**, whose amplitude grows slightly as t increases from 6 to 60 — like a stretched spring oriented diagonally.

Reference calculator from assignment: [https://www.desmos.com/calculator/rfj91yrxob](https://www.desmos.com/calculator/rfj91yrxob)

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| L1 as loss | Matches the assessment metric; robust to outliers |
| Dense t-grid (5,000 pts) | Balances closest-point accuracy vs. evaluation speed |
| Differential Evolution first | Non-convex loss landscape — DE avoids premature local convergence |
| Nelder-Mead polish | Fast, derivative-free fine-tuning once in the correct basin |
| θ stored in radians internally | Avoids unit-conversion bugs; shown in degrees for readability |

---

## Assessment Scoring Alignment

| Criterion | Max Score | How Addressed |
|-----------|-----------|--------------|
| L1 distance accuracy | 100 | Objective function directly minimizes total L1 to curve |
| Explanation of process | 80 | This README + inline code comments document every step |
| Submitted code / GitHub repo | 50 | Clean, modular Python script with clear structure |

---

## References

- Storn, R. & Price, K. (1997). *Differential Evolution — A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces.* Journal of Global Optimization.
- SciPy: [`differential_evolution`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html)
- Desmos Parametric Graphing: [https://www.desmos.com/calculator/rfj91yrxob](https://www.desmos.com/calculator/rfj91yrxob)
