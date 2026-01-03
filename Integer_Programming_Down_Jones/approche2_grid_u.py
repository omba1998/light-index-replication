# -*- coding: utf-8 -*-
"""
Created on Sat Oct  4 12:16:44 2025

@author: Omba Loseke & Turcot, Frederick

"""

# -*- coding: utf-8 -*-
"""
Approche 2 — Balayage de u (grille) + comparaison des pondérations
-------------------------------------------------------------------
• Sélection des représentants via scores C_j pour un u constant
• Deux schémas de pondération :
    (A) Book rule (poids = masse du cluster assigné)
    (B) Equal-Weight (EW) entre les représentants sélectionnés
• Évaluation in-sample 2021 (corrélation avec ^DJI, TE, etc.)
• Sélection du meilleur u (max corr 2021) pour chaque schéma
• Sauvegardes :
    - figures/grid_u_corr_2021.png
    - grid_u_results.csv
    - approach2_best_price_weights_2021.csv
    - approach2_best_ew_weights_2021.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------
# Paramètres
# --------------------------
EXCEL_PATH = "données_2015_2025.xlsx"
SHEET_PRIX = "Prix titres"
SHEET_RETS = "Rendements titres"
SHEET_DJI  = "Rendement dji"

# Grille de u constants à tester (ex: 0.00, 0.05, ..., 1.00)
U_GRID = np.linspace(0.0, 1.0, 21)

OUT_FIG = Path("figures")
OUT_FIG.mkdir(parents=True, exist_ok=True)

# --------------------------
# Chargement des données
# --------------------------
prix = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_PRIX, index_col='Date', usecols="A:AE")
rets = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_RETS, index_col='Date', usecols="A:AE")
dji  = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_DJI,  index_col='Date', usecols=["Date", "^DJI"])

dji.index = pd.to_datetime(dji.index, errors="coerce")
dji = dji[dji.index.notna()].sort_index()

rets_2021 = rets.loc["2021-01-01":"2021-12-31"]
rets_2022 = rets.loc["2022-01-01":"2022-12-31"]  # au besoin si tu veux tester OOS ensuite
dji_2021  = dji.loc["2021-01-01":"2021-12-31"]["^DJI"]
# dji_2022 = dji.loc["2022-01-01":"2022-12-31"]["^DJI"]  # pour OOS si nécessaire

rho_2021 = rets_2021.corr()
tickers  = list(rho_2021.columns)
n = len(tickers)
q = int(np.floor(n/4))

# Proxy de valeur V_i (book rule) : prix du 31/12/2021
prix_2021_row = prix.loc["2021-12-31"].astype(float)

# --------------------------
# Fonctions de l’approche 2
# --------------------------
def select_reps_by_u(rho: pd.DataFrame, u_const: float, q: int) -> list[str]:
    """Calcule C_j(u) et renvoie les q meilleurs tickers."""
    idx = list(rho.index)
    u_vec = {t: u_const for t in idx}
    C = {}
    for j in idx:
        s = 0.0
        for i in idx:
            diff = rho.loc[i, j] - u_vec[i]
            if diff > 0:
                s += diff
        C[j] = s
    return sorted(C, key=C.get, reverse=True)[:q]

def assign_to_best_rep(rho: pd.DataFrame, reps: list[str]) -> pd.DataFrame:
    """Pour chaque i, assigne au rep j∈reps avec corr la plus élevée."""
    X = pd.DataFrame(0, index=rho.index, columns=rho.columns, dtype=int)
    rho_S = rho[reps]
    best_idx = rho_S.values.argmax(axis=1)
    for i_idx, i_name in enumerate(rho.index):
        j_name = reps[int(best_idx[i_idx])]
        X.loc[i_name, j_name] = 1
    return X

def weights_book_rule(X: pd.DataFrame, reps: list[str], V: pd.Series) -> pd.Series:
    """Poids = somme des V_i pour les i assignés à chaque rep; puis normalisation."""
    X_sel = X[reps]
    w_raw = (X_sel.mul(V, axis=0)).sum(axis=0)
    if w_raw.sum() <= 0:
        return pd.Series(1.0/len(reps), index=reps, name="weight")
    return (w_raw / w_raw.sum()).rename("weight")

def weights_equal(reps: list[str]) -> pd.Series:
    """Equal-Weight sur les représentants sélectionnés."""
    return pd.Series(1.0/len(reps), index=reps, name="weight")

def renorm_on_overlap(weights: pd.Series, ret_df: pd.DataFrame) -> pd.Series:
    """Renormalise les poids sur l’intersection rep/colonnes, utile si colonnes manquent."""
    common = weights.index.intersection(ret_df.columns)
    w = weights.reindex(common).dropna()
    s = w.sum()
    return (w / s) if s > 0 else pd.Series(0.0, index=common)

def port_returns(ret_df: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Rendement quotidien d’un portefeuille buy&hold (pas de rééquilibrage)."""
    w = renorm_on_overlap(weights, ret_df)
    if w.empty:
        return pd.Series(dtype=float)
    return ret_df[w.index].mul(w, axis=1).sum(axis=1)

def metrics_corr_te(port: pd.Series, idx: pd.Series) -> dict:
    """Mesures simples pour le sweep (corrélation, TE annualisée)."""
    df = pd.concat([port.rename("p"), idx.rename("m")], axis=1).dropna()
    if df.empty:
        return {"corr": np.nan, "te_ann": np.nan}
    diff = df["p"] - df["m"]
    te_daily = diff.std(ddof=1)
    return {"corr": df["p"].corr(df["m"]), "te_ann": te_daily * np.sqrt(252)}

# --------------------------
# Balayage de u et évaluation
# --------------------------
rows = []
for u in U_GRID:
    reps = select_reps_by_u(rho_2021, u_const=u, q=q)
    X    = assign_to_best_rep(rho_2021, reps)

    # (A) Book rule
    w_price = weights_book_rule(X, reps, prix_2021_row)
    p_ret_price_2021 = port_returns(rets_2021, w_price)
    m_price = metrics_corr_te(p_ret_price_2021, dji_2021)

    # (B) Equal-Weight
    w_ew = weights_equal(reps)
    p_ret_ew_2021 = port_returns(rets_2021, w_ew)
    m_ew = metrics_corr_te(p_ret_ew_2021, dji_2021)

    rows.append({
        "u": u,
        "corr_2021_price": m_price["corr"],
        "te_ann_2021_price": m_price["te_ann"],
        "corr_2021_ew": m_ew["corr"],
        "te_ann_2021_ew": m_ew["te_ann"],
        "n_reps": len(reps)
    })

res = pd.DataFrame(rows)
res.to_csv("grid_u_results.csv", index=False, float_format="%.8f")
print("[OUT] grid_u_results.csv écrit")

# --------------------------
# Choix du meilleur u
# --------------------------
u_best_price = res.loc[res["corr_2021_price"].idxmax(), "u"]
u_best_ew    = res.loc[res["corr_2021_ew"].idxmax(), "u"]
print(f"[BEST] u (book rule) = {u_best_price:.4f} | u (EW) = {u_best_ew:.4f}")

# --------------------------
# Graphique corrélation vs u
# --------------------------
plt.figure(figsize=(8,5))
plt.plot(res["u"], res["corr_2021_price"], marker="o", label="Book rule (cluster)")
plt.plot(res["u"], res["corr_2021_ew"], marker="o", linestyle="--", label="Equal-Weight (reps)")
plt.title("Corrélation portefeuille vs ^DJI (2021) — selon u constant")
plt.xlabel("Valeur de u (constante)")
plt.ylabel("Corrélation avec ^DJI (2021)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_FIG / "grid_u_corr_2021.png", dpi=200, bbox_inches="tight")
plt.close()
print("[OUT] figures/grid_u_corr_2021.png écrit")

# --------------------------
# Sauvegarde des poids “meilleurs u” (pour réutiliser en OOS)
# --------------------------
# (A) Book rule @ u_best_price
reps_price = select_reps_by_u(rho_2021, u_const=u_best_price, q=q)
X_price    = assign_to_best_rep(rho_2021, reps_price)
w_price    = weights_book_rule(X_price, reps_price, prix_2021_row)
w_price.to_csv("approach2_best_price_weights_2021.csv")
pd.Series(reps_price, name="rep").to_csv("approach2_best_price_reps_2021.csv", index=False)

# (B) EW @ u_best_ew
reps_ew = select_reps_by_u(rho_2021, u_const=u_best_ew, q=q)
w_ew    = weights_equal(reps_ew)
w_ew.to_csv("approach2_best_ew_weights_2021.csv")
pd.Series(reps_ew, name="rep").to_csv("approach2_best_ew_reps_2021.csv", index=False)

print("[OUT] Poids et représentants sauvegardés pour OOS :")
print("  - approach2_best_price_weights_2021.csv / ..._reps_2021.csv")
print("  - approach2_best_ew_weights_2021.csv    / ..._reps_2021.csv")
