"""Генерация данных варианта 6 (гр. 507, N=27, seed=10027)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 10027
VARIANT = 6
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
DATA.mkdir(exist_ok=True)

rng = np.random.default_rng(SEED)

stations = pd.DataFrame({
    "id":   ["S1", "S2", "S3", "S4", "S5"],
    "name": ["КЭС-1 (пылеугольная)", "КЭС-2 (парогазовая)",
             "ТЭЦ-3 (теплофикационная)", "ГЭС-4", "ГТУ-5 (пиковая)"],
    "Pmin": [100.0, 50.0, 40.0, 0.0, 0.0],
    "Pmax": [400.0, 300.0, 250.0, 150.0, 100.0],
    "ramp": [60.0,  50.0, 40.0, 100.0, 40.0],
    "cost": [1400.0, 1800.0, 2200.0, 500.0, 5000.0],
})

hours = np.arange(1, 25, dtype=int)
# Типичный суточный профиль: ночной минимум, утренний подъём, вечерний пик
demand_base = np.array(
    [640, 620, 610, 600, 610, 640, 700, 780, 850, 890,
     910, 920, 915, 900, 890, 900, 940, 990, 1030, 1050,
     1020, 940, 820, 700], dtype=float)
noise = rng.normal(0.0, 3.0, size=24)   # детерминированный шум по seed
demand = np.round(demand_base + noise, 1)

stations.to_csv(DATA / "stations.csv", index=False)
pd.DataFrame({"hour": hours, "demand_mw": demand}).to_csv(
    DATA / "demand.csv", index=False)

meta = {
    "variant": VARIANT, "group": 507, "N": 27, "Q": 0, "Y": 26, "seed": SEED,
    "horizon_h": 24, "n_stations": int(len(stations)),
    "description": "План выработки электроэнергии станциями: минимум "
                   "затрат, 5 станций, 24 ч",
    "units": {
        "Pmin,Pmax,ramp,demand_mw": "МВт",
        "cost": "₽/МВт·ч",
        "objective": "₽ за сутки",
        "shadow_price_balance": "₽/МВт·ч",
    },
}
(DATA / "meta.json").write_text(
    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"OK, данные записаны в {DATA}")