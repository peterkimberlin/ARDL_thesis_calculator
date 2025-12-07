
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.ardl import ARDL, ardl_select_order

# === SETTINGS ===
DATA_PATH = "ardl_nardl_dataset.xlsx"  # change path if needed
COUNTRY = "Bangladesh"                 # choose one country at a time
DEP_VAR = "ln_AP"                      # 'ln_AP' or 'ln_AF'

# === LOAD DATA ===
df = pd.read_excel(DATA_PATH)
df = df.sort_values(["Country", "Year"])
sub = df[df["Country"] == COUNTRY].copy()

# Drop rows with missing key variables
sub = sub.dropna(subset=["ln_AP","ln_AF","ln_Y","ln_P","ln_Q","P_pos","P_neg","Q_pos","Q_neg"])

# Choose dependent and explanatory variables
if DEP_VAR == "ln_AP":
    y = sub["ln_AP"]
elif DEP_VAR == "ln_AF":
    y = sub["ln_AF"]
else:
    raise ValueError("DEP_VAR must be 'ln_AP' or 'ln_AF'.")

# Explanatory variables for linear ARDL
X_lin = sub[["ln_Y","ln_P","ln_Q"]]

# Explanatory variables for NARDL (positive/negative oil & FX)
X_nl = sub[["ln_Y","P_pos","P_neg","Q_pos","Q_neg"]]

print("\n=== BASIC INFO ===")
print("Country:", COUNTRY)
print("Dependent variable:", DEP_VAR)
print("Sample size:", len(sub))

# === 1. LINEAR ARDL MODEL ===
print("\n=== 1. LINEAR ARDL MODEL ===")
# Automatically select lag orders
try:
    sel_lin = ardl_select_order(endog=y, exog=X_lin, maxlag=3, maxorder=3, ic="aic")
    print(f"Selected ARDL order (linear): {sel_lin.ar_lags}, {sel_lin.dl_lags}")
    ardl_lin = sel_lin.model.fit()
except Exception as e:
    # Fallback: manually specify lags
    print(f"Using manual lag specification (lags=3, order=3). Error: {e}")
    ardl_lin = ARDL(y, lags=3, exog=X_lin, order=3).fit()
    print("Model fitted with lags=3, order=3")

print(ardl_lin.summary())

# === 2. NARDL MODEL (ASYMMETRIC OIL & EXCHANGE RATE EFFECTS) ===
print("\n=== 2. NARDL MODEL (NARDL) ===")
try:
    # Try with smaller lags first due to limited sample size
    sel_nl = ardl_select_order(endog=y, exog=X_nl, maxlag=2, maxorder=2, ic="aic")
    print(f"Selected ARDL order (NARDL): {sel_nl.ar_lags}, {sel_nl.dl_lags}")
    ardl_nl = sel_nl.model.fit()
except Exception as e:
    # Fallback: manually specify smaller lags
    print(f"Using manual lag specification (lags=2, order=2). Error: {e}")
    try:
        ardl_nl = ARDL(y, lags=2, exog=X_nl, order=2).fit()
        print("Model fitted with lags=2, order=2")
    except Exception as e2:
        # Last resort: use lags=1
        print(f"Trying lags=1, order=1. Error: {e2}")
        ardl_nl = ARDL(y, lags=1, exog=X_nl, order=1).fit()
        print("Model fitted with lags=1, order=1")

print(ardl_nl.summary())

# === 3. SIMPLE GRAPHS ===
import os
os.makedirs("ardl_nardl_results", exist_ok=True)

# 3.1 Level time series: dependent vs oil price and exchange rate
plt.figure(figsize=(10, 6))
plt.plot(sub["Year"], y, label=DEP_VAR, marker='o', linewidth=2)
plt.plot(sub["Year"], sub["ln_P"], label="ln_P (Oil)", marker='s', linewidth=2)
plt.plot(sub["Year"], sub["ln_Q"], label="ln_Q (FX)", marker='^', linewidth=2)
plt.xlabel("Year")
plt.ylabel("Log values")
plt.title(f"Time Series: {DEP_VAR}, ln_P, ln_Q — {COUNTRY}")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"ardl_nardl_results/{COUNTRY}_{DEP_VAR}_timeseries.png", dpi=300, bbox_inches='tight')
plt.close()

# 3.2 Scatter plots: dependent vs oil and FX
plt.figure(figsize=(8, 6))
plt.scatter(sub["ln_P"], y, alpha=0.6, s=50)
plt.xlabel("ln_P (Oil price)")
plt.ylabel(DEP_VAR)
plt.title(f"{DEP_VAR} vs ln_P — {COUNTRY}")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"ardl_nardl_results/{COUNTRY}_{DEP_VAR}_vs_oil.png", dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(8, 6))
plt.scatter(sub["ln_Q"], y, alpha=0.6, s=50)
plt.xlabel("ln_Q (Exchange rate)")
plt.ylabel(DEP_VAR)
plt.title(f"{DEP_VAR} vs ln_Q — {COUNTRY}")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"ardl_nardl_results/{COUNTRY}_{DEP_VAR}_vs_fx.png", dpi=300, bbox_inches='tight')
plt.close()

# 3.3 Fitted vs actual (linear ARDL)
fitted_lin = ardl_lin.fittedvalues
# Align fitted values with years (accounting for lags)
years_lin = sub["Year"].iloc[len(sub) - len(fitted_lin):].values
y_lin = y.iloc[len(y) - len(fitted_lin):].values

plt.figure(figsize=(10, 6))
plt.plot(years_lin, y_lin, label="Actual", marker='o', linewidth=2)
plt.plot(years_lin, fitted_lin, label="Fitted (ARDL)", marker='s', linewidth=2, linestyle='--')
plt.xlabel("Year")
plt.ylabel(DEP_VAR)
plt.title(f"Actual vs Fitted ({DEP_VAR}) — Linear ARDL — {COUNTRY}")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"ardl_nardl_results/{COUNTRY}_{DEP_VAR}_ardl_fitted.png", dpi=300, bbox_inches='tight')
plt.close()

# 3.4 Fitted vs actual (NARDL)
fitted_nl = ardl_nl.fittedvalues
# Align fitted values with years (accounting for lags)
years_nl = sub["Year"].iloc[len(sub) - len(fitted_nl):].values
y_nl = y.iloc[len(y) - len(fitted_nl):].values

plt.figure(figsize=(10, 6))
plt.plot(years_nl, y_nl, label="Actual", marker='o', linewidth=2)
plt.plot(years_nl, fitted_nl, label="Fitted (NARDL)", marker='s', linewidth=2, linestyle='--')
plt.xlabel("Year")
plt.ylabel(DEP_VAR)
plt.title(f"Actual vs Fitted ({DEP_VAR}) — NARDL — {COUNTRY}")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"ardl_nardl_results/{COUNTRY}_{DEP_VAR}_nardl_fitted.png", dpi=300, bbox_inches='tight')
plt.close()

print(f"\n그래프가 저장되었습니다: ardl_nardl_results/ 디렉토리")

# === 4. BASIC INTERPRETATION TEMPLATE ===

def interpret_model(res, model_name):
    print("\n==============================")
    print(f"INTERPRETATION NOTES — {model_name}")
    print("==============================")
    print("1. Check long-run coefficients on ln_P and ln_Q.")
    print("   • Negative and significant ln_P => higher oil prices reduce air demand.")
    print("   • Positive and significant ln_Y => higher income increases air demand.")
    print("   • Significant ln_Q => exchange rate movements affect aviation (via tourism/trade).")
    print("2. Check short-run dynamics via lagged differenced terms.")
    print("3. Look at the error-correction term (if present);")
    print("   • It should be negative and significant, indicating adjustment to long-run equilibrium.")
    print("4. Use AIC, R², and diagnostic tests (not shown here) to compare models.")

interpret_model(ardl_lin, "Linear ARDL")
interpret_model(ardl_nl, "NARDL (Asymmetric)")

print("\nDone. Review graphs and ARDL/NARDL summaries for full empirical interpretation.")
