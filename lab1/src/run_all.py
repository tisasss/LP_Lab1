"""Один запуск: базовый + 2 сценария, независимая проверка, графики, отчёт."""
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model  import load_data, build_model, solve
from verify import verify

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT  = BASE / "out"; OUT.mkdir(exist_ok=True)

def scenario(st, dm, name, pmax_mult=None, demand_mult=1.0):
    c, A_eq, b_eq, A_ub, b_ub, bounds, meta = build_model(
        st, dm, pmax_mult, demand_mult)
    res = solve(c, A_eq, b_eq, A_ub, b_ub, bounds)

    log = [f"=== Сценарий: {name} ===",
           f"status = {res.status} ({res.message})"]
    if res.success:
        ok, obj_np, vlines = verify(res, meta)
        log.append(f"#var={meta['n']}, #eq={len(b_eq)}, "
                   f"#ineq={0 if A_ub is None else A_ub.shape[0]}")
        log.append(f"obj(solver) = {res.fun:.2f} ₽")
        log.append(f"verify_ok   = {ok}, obj(NumPy) = {obj_np:.2f} ₽")
        log.extend(vlines)
    else:
        log.append("Решение не получено — см. статус. "
                   "Проверьте конфликтующие ограничения.")
        ok, obj_np = False, None

    (OUT / f"log_{name}.txt").write_text("\n".join(log), encoding="utf-8")
    return res, meta, ok, obj_np

def main():
    # Автогенерация данных, если их нет (требование «запуск одной командой»)
    if not (DATA / "stations.csv").exists():
        import subprocess, sys
        print("Data not found — generating with seed 10027 ...")
        subprocess.run(
            [sys.executable, str(BASE / "src" / "generate_data.py")],
            check=True,
        )
    st, dm = load_data()

    # ---------- Базовый ----------
    res_b, meta_b, ok_b, obj_b = scenario(st, dm, "base")
    I, T = meta_b["I"], meta_b["T"]
    P = np.asarray(res_b.x).reshape(I, T)

    pd.DataFrame(P, index=st["id"],
                 columns=[f"h{t}" for t in range(1, T + 1)]
                 ).to_csv(OUT / "solution_base.csv")

    hourly = pd.DataFrame({
        "hour":          np.arange(1, T + 1),
        "demand_mw":     meta_b["D"],
        "generation_mw": P.sum(axis=0),
        "cost_rub":      (meta_b["cost"][:, None] * P).sum(axis=0),
        "dual_balance":  res_b.eqlin.marginals,   # ₽/МВт·ч
    })
    hourly.to_csv(OUT / "hourly_base.csv", index=False)

    # теневые цены активных верхних границ
    tol = 1e-5
    sp_rows = []
    for i in range(I):
        for t in range(T):
            if P[i, t] >= meta_b["Pmax"][i] - tol:
                sp_rows.append({
                    "station": st.loc[i, "id"],
                    "hour":    t + 1,
                    "kind":    "Pmax-active",
                    "dual_upper_₽_per_MWh": float(res_b.upper.marginals[i*T+t]),
                })
    pd.DataFrame(sp_rows).to_csv(OUT / "shadow_prices.csv", index=False)

    # ---------- Сценарии ----------
    # Дефицит: Pmax ГЭС-4 (S4) −20% (водный дефицит)
    pm_def = np.ones(I); pm_def[3] = 0.80
    res_d, meta_d, ok_d, obj_d = scenario(st, dm, "deficit", pm_def, 1.0)

    # Стресс: Pmax ГЭС −20% И спрос +20% — ожидается infeasible
    res_s, meta_s, ok_s, obj_s = scenario(st, dm, "stress", pm_def, 1.20)

    # ---------- Сводная таблица ----------
    summ = pd.DataFrame([
        {"scenario": "base",    "status": res_b.message, "objective_₽": obj_b,
         "verify_ok": ok_b},
        {"scenario": "deficit", "status": res_d.message, "objective_₽": obj_d,
         "verify_ok": ok_d},
        {"scenario": "stress",  "status": res_s.message, "objective_₽": obj_s,
         "verify_ok": ok_s},
    ])
    summ.to_csv(OUT / "scenarios_summary.csv", index=False)

    # ---------- Графики ----------
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, I))
    ax.stackplot(range(1, T + 1), P, labels=st["name"], colors=colors, alpha=0.85)
    ax.plot(range(1, T + 1), meta_b["D"], "k--", lw=2, label="Спрос")
    ax.set_xlabel("Час"); ax.set_ylabel("МВт")
    ax.set_title("Базовый сценарий: план выработки по станциям")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "plot_stack_base.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(1, T + 1), res_b.eqlin.marginals, color="tab:orange",
           edgecolor="k")
    ax.set_xlabel("Час"); ax.set_ylabel("₽/МВт·ч")
    ax.set_title("Двойственная цена баланса (теневая цена 1 МВт)")
    plt.tight_layout()
    plt.savefig(OUT / "plot_dual_price.png", dpi=150); plt.close()

    print("Готово. Результаты в:", OUT)
    print(summ.to_string(index=False))

if __name__ == "__main__":
    main()