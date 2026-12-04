"""Построение и решение ЛП-модели выработки электроэнергии."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import linprog

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"

def load_data():
    st = pd.read_csv(DATA / "stations.csv")
    dm = pd.read_csv(DATA / "demand.csv")
    return st, dm

def build_model(st, dm, pmax_mult=None, demand_mult=1.0):
    """Возвращает (c, A_eq, b_eq, A_ub, b_ub, bounds, meta)."""
    I, T = len(st), len(dm)
    Pmin = st["Pmin"].to_numpy(float)
    Pmax = st["Pmax"].to_numpy(float).copy()
    if pmax_mult is not None:
        Pmax *= np.asarray(pmax_mult, float)
    ramp = st["ramp"].to_numpy(float)
    cost = st["cost"].to_numpy(float)
    D    = dm["demand_mw"].to_numpy(float) * demand_mult

    n = I * T
    def idx(i, t): return i * T + t

    c = np.repeat(cost, T)  # шаг 1 ч => множитель 1

    # Баланс по часам
    A_eq = np.zeros((T, n))
    for t in range(T):
        for i in range(I):
            A_eq[t, idx(i, t)] = 1.0
    b_eq = D

    # Рампа: p[i,t+1]-p[i,t] <= R_i  и  p[i,t]-p[i,t+1] <= R_i
    rows, rhs = [], []
    for i in range(I):
        for t in range(T - 1):
            r1 = np.zeros(n); r1[idx(i, t+1)] = 1;  r1[idx(i, t)] = -1
            rows.append(r1); rhs.append(ramp[i])
            r2 = np.zeros(n); r2[idx(i, t)]   = 1;  r2[idx(i, t+1)] = -1
            rows.append(r2); rhs.append(ramp[i])
    A_ub = np.vstack(rows) if rows else None
    b_ub = np.array(rhs) if rhs else None

    bounds = [(Pmin[i], Pmax[i]) for i in range(I) for _ in range(T)]

    meta = dict(I=I, T=T, Pmin=Pmin, Pmax=Pmax, ramp=ramp,
                cost=cost, D=D, n=n)
    return c, A_eq, b_eq, A_ub, b_ub, bounds, meta

def solve(c, A_eq, b_eq, A_ub, b_ub, bounds):
    return linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                   bounds=bounds, method="highs")