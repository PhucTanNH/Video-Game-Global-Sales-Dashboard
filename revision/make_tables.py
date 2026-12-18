"""Generate LaTeX table bodies for Tables 3, 4, 5, 6 from results/*.json."""
import json
from pathlib import Path
R = str(Path(__file__).resolve().parent / 'results') + '/'
t3, t4, t5, t6 = (json.load(open(R + f)) for f in ('table3.json', 'table4.json', 'table5.json', 'table6.json'))
tun = json.load(open(R + 'tuning.json'))
f3 = lambda v: f"{v:.3f}"
neg = lambda v: f"${v:.3f}$" if v < 0 else f"{v:.3f}"
def pm(v, bold=False):
    m = f"\\textbf{{{v[0]:.3f}}}" if bold else f"{v[0]:.3f}"
    return f"{m} $\\pm$ {v[1]:.3f}"
# ---- Table 3
order = [("Linear (baseline)", "Linear Regression"), ("Ridge", "Ridge"), ("Median (baseline)", "Median (baseline)"),
         ("kNN", "kNN"), ("LightGBM (tuned)", "LightGBM (tuned)"), ("CatBoost", "CatBoost"),
         ("Stacking", "Stacking (XGB + LGBM + CatBoost + RF)"), ("Random Forest", "Random Forest"),
         ("XGBoost (tuned)", "XGBoost (tuned)")]
best_row = min(t3["row_cv"], key=lambda k: t3["row_cv"][k][0]); best_year = min(t3["year_cv"], key=lambda k: t3["year_cv"][k][0])
H = t3["holdout"]; br = min(H, key=lambda k: H[k]["RMSE"]); bm = min(H, key=lambda k: H[k]["MAE"]); b2 = max(H, key=lambda k: H[k]["R2"])
rows = []
for lab, k in order:
    h = H[k]
    r = [lab, pm(t3["row_cv"][k], k == best_row), pm(t3["year_cv"][k], k == best_year),
         (f"\\textbf{{{h['RMSE']:.3f}}}" if k == br else f3(h['RMSE'])),
         (f"\\textbf{{{h['MAE']:.3f}}}" if k == bm else f3(h['MAE'])),
         (f"\\textbf{{{h['R2']:.3f}}}" if k == b2 else neg(h['R2']))]
    rows.append(" & ".join(r) + "\\\\")
T3 = "\n".join(rows)
# ---- Table 4
h4 = t4["holdout"]; ro = t4["rolling"]
lab4 = [("Original 27 inputs", "original"), ("Strict-13 inputs (rebuilt)", "strict13"), ("Rebuilt, gap $G=0$", "g0"),
        ("Rebuilt, $G=1$", "g1"), ("Rebuilt, $G=2$", "g2"), ("Rebuilt, $G=3$", "g3"),
        ("Median baseline", "median"), ("Publisher--genre median", "pubgenre")]
rows = []
for lab, k in lab4:
    ci = h4[k]["RF_CI"]
    gb = f3(h4[k]["GB"]) if "GB" in h4[k] else "--"
    rows.append(f"{lab} & {h4[k]['RF']:.3f} [{ci[0]:.2f}, {ci[1]:.2f}] & {gb} & {ro[k][0]:.3f} $\\pm$ {ro[k][1]:.3f}\\\\")
T4 = "\n".join(rows)
# ---- Table 5
def dcell(k):
    if k == "median":
        return "--"
    c = t5["paired"][f"{k} - median"]; p = t5["diff_point"][f"{k} - median"]
    s = lambda v: f"${v:.3f}$" if v < 0 else f"$+{v:.3f}$"
    return f"{s(p)} [{s(c[0])}, {s(c[1])}]"
lab5 = [("Median baseline", "median"), ("Publisher--genre median", "pubgenre"),
        ("Random Forest, original 27 inputs", "rf_original"), ("Gradient boosting, original 27 inputs", "gb_original"),
        ("XGBoost (tuned), original", "XGBoost|original"), ("LightGBM (tuned), original", "LightGBM|original"),
        ("CatBoost (tuned), original", "CatBoost|original"),
        ("Random Forest, rebuilt ($G=2$)", "rf_g2"), ("Gradient boosting, rebuilt ($G=2$)", "gb_g2"),
        ("XGBoost (tuned), rebuilt ($G=2$)", "XGBoost|rebuilt_g2"), ("LightGBM (tuned), rebuilt ($G=2$)", "LightGBM|rebuilt_g2"),
        ("CatBoost (tuned), rebuilt ($G=2$)", "CatBoost|rebuilt_g2")]
rows = []
for i, (lab, k) in enumerate(lab5):
    ci = t5["ci"][k]
    if i in (2, 7):
        rows.append("\\hline")
    rows.append(f"{lab} & {t5['rmse'][k]:.3f} & [{ci[0]:.2f}, {ci[1]:.2f}] & {dcell(k)}\\\\")
T5 = "\n".join(rows)
# ---- Table 6
def cell(period, key):
    return f"{t6[period]['ungrouped'][key]:.3f} $\\to$ {t6[period]['grouped'][key]:.3f}"
rows = [f"Test records & {t6['holdout']['n_test']['ungrouped']:,} $\\to$ {t6['holdout']['n_test']['grouped']:,} & (same) & "
        f"{t6['final']['n_test']['ungrouped']:,} $\\to$ {t6['final']['n_test']['grouped']:,} & (same)\\\\".replace(",", "{,}")]
rows.append("\\hline")
for lab, m in (("Median baseline", "median"), ("Random Forest", "RF"), ("Gradient boosting", "GB"),
               ("XGBoost (tuned)", "XGBoost"), ("LightGBM (tuned)", "LightGBM"), ("CatBoost (tuned)", "CatBoost")):
    cs = []
    for period in ("holdout", "final"):
        for inp in ("original", "rebuilt_g2"):
            cs.append(cell(period, "median" if m == "median" else f"{m}|{inp}"))
    rows.append(lab + " & " + " & ".join(cs) + "\\\\")
T6 = "\n".join(rows)
json.dump({"T3": T3, "T4": T4, "T5": T5, "T6": T6}, open(R + 'latex_tables.json', 'w'), indent=1)
print(T3, T4, T5, T6, sep="\n\n")
