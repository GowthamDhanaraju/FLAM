"""
Parametric Curve Fitting
Equations:
  x = t * cos(theta) - e^(M*|t|) * sin(0.3t) * sin(theta) + X
  y = 42 + t * sin(theta) + e^(M*|t|) * sin(0.3t) * cos(theta)

Unknowns: theta (0 < theta < 50 deg), M (-0.05 < M < 0.05), X (0 < X < 100)
t range: 6 < t < 60

Given: xy_data.csv with (x, y) points that lie on the curve
"""

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
import warnings
warnings.filterwarnings('ignore')

# ── Load data ────────────────────────────────────────────────────────────────
df = pd.read_csv(r'd:\FLAM\xy_data.csv')
x_obs = df['x'].values
y_obs = df['y'].values
print(f"Loaded {len(df)} data points")
print(f"x range: [{x_obs.min():.4f}, {x_obs.max():.4f}]")
print(f"y range: [{y_obs.min():.4f}, {y_obs.max():.4f}]")

# ── Curve equations ─────────────────────────────────────────────────────────
def curve_xy(t, theta, M, X):
    """Compute (x, y) on the parametric curve for given t array."""
    exp_term = np.exp(M * np.abs(t))
    sin03t   = np.sin(0.3 * t)
    cos_th   = np.cos(theta)
    sin_th   = np.sin(theta)
    x = t * cos_th - exp_term * sin03t * sin_th + X
    y = 42 + t * sin_th + exp_term * sin03t * cos_th
    return x, y

# ── For each observed point find closest t on curve ─────────────────────────
T_GRID = np.linspace(6.01, 59.99, 5000)   # dense t grid

def min_distance_sum(params):
    """
    For each observed (xi, yi), find the closest point on the curve
    (scanning a fine t-grid) and sum the L1 distances.
    """
    theta, M, X = params
    xc, yc = curve_xy(T_GRID, theta, M, X)   # shape (5000,)

    total_l1 = 0.0
    for xi, yi in zip(x_obs, y_obs):
        # L1 distance from this point to all curve points
        dist = np.abs(xc - xi) + np.abs(yc - yi)
        total_l1 += dist.min()
    return total_l1

# ── Bounds: convert theta to radians ─────────────────────────────────────────
# theta: 0 < theta_deg < 50  =>  0 < theta_rad < 50*pi/180
theta_lo = 0.001
theta_hi = 50 * np.pi / 180
M_lo, M_hi = -0.05, 0.05
X_lo, X_hi = 0.001, 99.999

bounds = [(theta_lo, theta_hi), (M_lo, M_hi), (X_lo, X_hi)]

print("\n── Step 1: Global search with differential evolution ──")
result_de = differential_evolution(
    min_distance_sum,
    bounds=bounds,
    seed=42,
    maxiter=500,
    popsize=20,
    tol=1e-8,
    mutation=(0.5, 1.5),
    recombination=0.9,
    workers=1,
    disp=True,
    polish=True,
)
print(f"\nDE result: {result_de.message}")
print(f"  theta = {np.degrees(result_de.x[0]):.6f} deg")
print(f"  M     = {result_de.x[1]:.8f}")
print(f"  X     = {result_de.x[2]:.6f}")
print(f"  L1 total = {result_de.fun:.6f}")

# ── Step 2: Nelder-Mead polish ───────────────────────────────────────────────
print("\n── Step 2: Nelder-Mead polish ──")
result_nm = minimize(
    min_distance_sum,
    result_de.x,
    method='Nelder-Mead',
    options={'maxiter': 50000, 'xatol': 1e-9, 'fatol': 1e-9, 'disp': True}
)
best = result_nm.x if result_nm.fun < result_de.fun else result_de.x
best_val = min(result_nm.fun, result_de.fun)

theta_best, M_best, X_best = best
print(f"\n── FINAL RESULTS ──────────────────────────────────────")
print(f"  theta = {np.degrees(theta_best):.6f} deg  ({theta_best:.8f} rad)")
print(f"  M     = {M_best:.8f}")
print(f"  X     = {X_best:.6f}")
print(f"  Total L1 loss = {best_val:.6f}")
print(f"  Average L1 per point = {best_val/len(df):.6f}")

# ── Verification: generate LaTeX / Desmos equation ───────────────────────────
theta_deg = np.degrees(theta_best)
print(f"\n── LaTeX / Desmos String ──────────────────────────────")
latex = (
    r"\left(t\cdot\cos(" + f"{theta_best:.4f}" + r")-e^{" + f"{M_best:.4f}" +
    r"\left|t\right|}\cdot\sin(0.3t)\cdot\sin(" + f"{theta_best:.4f}" +
    r")+" + f"{X_best:.4f}" +
    r",42+t\cdot\sin(" + f"{theta_best:.4f}" +
    r")+e^{" + f"{M_best:.4f}" +
    r"\left|t\right|}\cdot\sin(0.3t)\cdot\cos(" + f"{theta_best:.4f}" + r")\right)"
)
print(latex)

# ── Compute per-point residuals for reporting ────────────────────────────────
xc, yc = curve_xy(T_GRID, theta_best, M_best, X_best)
residuals = []
for xi, yi in zip(x_obs, y_obs):
    dist = np.abs(xc - xi) + np.abs(yc - yi)
    residuals.append(dist.min())
residuals = np.array(residuals)
print(f"\n── Residual Statistics ──────────────────────────────── ")
print(f"  Mean L1:   {residuals.mean():.6f}")
print(f"  Median L1: {np.median(residuals):.6f}")
print(f"  Max L1:    {residuals.max():.6f}")
print(f"  Std L1:    {residuals.std():.6f}")

# ── Save results ─────────────────────────────────────────────────────────────
results = {
    'theta_deg': np.degrees(theta_best),
    'theta_rad': theta_best,
    'M': M_best,
    'X': X_best,
    'total_L1': best_val,
    'mean_L1': residuals.mean(),
}
pd.DataFrame([results]).to_csv(r'd:\FLAM\results.csv', index=False)
print("\nResults saved to d:\\FLAM\\results.csv")
