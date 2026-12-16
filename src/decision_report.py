"""Summary table and figure of maintenance costs, built from runs/decision_all.csv."""
import pandas as pd

from plot_decision import plot

NAMES = {"point_tcn": "Point TCN", "gaussian_tcn": "Gaussian TCN", "quantile_tcn": "Quantile TCN",
         "gaussian_ensemble3": "Ensemble ($M=3$)", "gaussian_ensemble": "Ensemble ($M=5$)"}
POLICIES = ["point_threshold", "lower_quantile_threshold", "probability_rule"]

df = pd.read_csv("runs/decision_all.csv")
cost = df.groupby(["model", "policy"])["cost"].mean()
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Mean maintenance cost per engine in units of $C_s$, averaged over subsets, seeds and "
         r"cost ratios ($h=30$). Lower is better.}", r"\label{tab:decision}",
         r"\begin{tabular}{lccc}", r"\hline", r"Model & Point & Lower bound & Probability \\", r"\hline"]
for suffix, note in (("", ""), ("_conformal", ", conformal")):
    for model, name in NAMES.items():
        key = model + suffix
        if key in cost.index.get_level_values(0):
            cells = [f"{cost[(key, p)]:.3f}" if (key, p) in cost.index else "--" for p in POLICIES]
            lines.append(f"{name}{note} & " + " & ".join(cells) + r" \\")
ref = df[df.model == "point_tcn"].groupby("policy")["cost"].mean()
lines += [r"\hline", r"\end{tabular}",
          rf"\par\smallskip Always service: {ref['always_service']:.3f}. Never service: "
          rf"{ref['never_service']:.3f}. Oracle: {ref['oracle']:.3f}.", r"\end{table}"]
with open("report/tables/decision.tex", "w") as f:
    f.write("\n".join(lines) + "\n")
plot(df[df.model == "gaussian_tcn"], "report/figures/decision_cost.png",
     "Gaussian TCN, mean over four subsets and five seeds (h = 30)")
