"""Run this to reproduce the results table (100 unseen days)."""
import numpy as np
import ev_sim
from forecaster import Forecaster
from fuzzy_controller import make_fuzzy_controller, HAND, GA_BEST

f = Forecaster()
print(f"60-min forecast error: network {f.mae:.1f} kW, same-as-now {f.naive_mae:.1f} kW")
cases = {
    "Equal sharing": lambda: ev_sim.equal_share,
    "Fuzzy hand-set": lambda: make_fuzzy_controller(HAND),
    "Fuzzy + GA": lambda: make_fuzzy_controller(GA_BEST),
    "Fuzzy + GA + ANN": lambda: make_fuzzy_controller(GA_BEST, f),
}
print(f"{'Controller':18}{'finished':>9}{'unmet':>8}{'away':>7}{'maxT':>7}{'kWh':>8}")
for name, make in cases.items():
    rows = []
    for seed in range(2000, 2100):
        L = ev_sim.run(make(), seed)
        rows.append([L["finished"], L["unmet"], L["turned_away"],
                     max(L["max_temp"]), L["energy_kwh"]])
    a = np.mean(rows, axis=0)
    print(f"{name:18}{a[0]:9.2f}{a[1]:8.2f}{a[2]:7.2f}{a[3]:7.1f}{a[4]:8.1f}")
