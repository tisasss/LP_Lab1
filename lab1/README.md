# ЛР № 1 — ЛП-модель распределения ресурсов (вариант 6)

План выработки электроэнергии 5 станциями на 24 часа, минимум затрат.
Решатель: **HiGHS** (через `scipy.optimize.linprog`). Язык — Python 3.11+.

## Установка
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt