"""Независимая проверка решения на NumPy (без обращения к объекту солвера)."""
import numpy as np

def verify(res, meta, tol=1e-7):
    I, T = meta["I"], meta["T"]
    P = np.asarray(res.x).reshape(I, T)
    Pmin, Pmax = meta["Pmin"], meta["Pmax"]
    ramp, cost, D = meta["ramp"], meta["cost"], meta["D"]

    lines, ok = [], True

    low  = np.maximum(0.0, (Pmin[:, None] - P).max())
    high = np.maximum(0.0, (P - Pmax[:, None]).max())
    lines.append(f"[bounds]  Pmin нарушено на {low:.3e} МВт;  "
                 f"Pmax нарушено на {high:.3e} МВт")
    ok &= max(low, high) <= tol

    bal = P.sum(axis=0) - D
    lines.append(f"[balance] max |Σ_i p_it − D_t| = {np.abs(bal).max():.3e} МВт")
    ok &= np.abs(bal).max() <= tol

    dp  = np.diff(P, axis=1)
    rup = (dp - ramp[:, None]).max()
    rdn = (-dp - ramp[:, None]).max()
    lines.append(f"[ramp ↑]  max превышение {max(0.0, rup):.3e} МВт")
    lines.append(f"[ramp ↓]  max превышение {max(0.0, rdn):.3e} МВт")
    ok &= max(rup, rdn) <= tol

    obj_np = float((cost[:, None] * P).sum())
    lines.append(f"[obj]     NumPy = {obj_np:.2f} ₽ | solver = {res.fun:.2f} ₽ | "
                 f"|Δ| = {abs(obj_np - res.fun):.3e} ₽")
    ok &= abs(obj_np - res.fun) <= 1e-3 * max(1.0, abs(res.fun))

    lines.append(f"[result]  {'ДОПУСТИМО' if ok else 'НЕДОПУСТИМО'}")
    return ok, obj_np, lines