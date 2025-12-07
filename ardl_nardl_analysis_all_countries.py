import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.ardl import ARDL, ardl_select_order
import os
from scipy import stats

# === SETTINGS ===
DATA_PATH = "ardl_nardl_dataset.xlsx"
DEP_VAR = "ln_AP"  # 'ln_AP' or 'ln_AF'

# === LOAD DATA ===
df = pd.read_excel(DATA_PATH)
df = df.sort_values(["Country", "Year"])

# Get all countries
countries = df["Country"].unique().tolist()
print(f"\n{'='*70}")
print(f"ARDL/NARDL Analysis for All Countries")
print(f"Dependent Variable: {DEP_VAR}")
print(f"Total Countries: {len(countries)}")
print(f"{'='*70}\n")

# Create output directories
os.makedirs("ardl_nardl_results", exist_ok=True)
os.makedirs("ardl_nardl_results/all_countries", exist_ok=True)

# Store all results
all_results = []

def analyze_country(country, dep_var):
    """Analyze a single country"""
    print(f"\n{'='*70}")
    print(f"Analyzing: {country}")
    print(f"{'='*70}")
    
    sub = df[df["Country"] == country].copy()
    
    # Drop rows with missing key variables
    sub = sub.dropna(subset=["ln_AP","ln_AF","ln_Y","ln_P","ln_Q","P_pos","P_neg","Q_pos","Q_neg"])
    
    if len(sub) < 6:
        print(f"⚠️  Skipping {country}: Insufficient data ({len(sub)} observations)")
        return None
    
    # Choose dependent variable
    if dep_var == "ln_AP":
        y = sub["ln_AP"]
    elif dep_var == "ln_AF":
        y = sub["ln_AF"]
    else:
        raise ValueError("DEP_VAR must be 'ln_AP' or 'ln_AF'.")
    
    # Explanatory variables
    X_lin = sub[["ln_Y","ln_P","ln_Q"]]
    X_nl = sub[["ln_Y","P_pos","P_neg","Q_pos","Q_neg"]]
    
    print(f"Sample size: {len(sub)}")
    
    result = {
        'Country': country,
        'Sample_Size': len(sub),
        'ARDL_Model': None,
        'NARDL_Model': None,
        'ARDL_AIC': np.nan,
        'ARDL_BIC': np.nan,
        'ARDL_R2': np.nan,
        'NARDL_AIC': np.nan,
        'NARDL_BIC': np.nan,
        'NARDL_R2': np.nan,
        'ARDL_Order': None,
        'NARDL_Order': None,
        'Error': None
    }
    
    try:
        # === 1. LINEAR ARDL MODEL ===
        print(f"\n[1] Linear ARDL Model")
        try:
            sel_lin = ardl_select_order(endog=y, exog=X_lin, maxlag=3, maxorder=3, ic="aic")
            print(f"   Selected order: AR{sel_lin.ar_lags}, DL{sel_lin.dl_lags}")
            ardl_lin = sel_lin.model.fit()
            result['ARDL_Order'] = f"AR{sel_lin.ar_lags}, DL{sel_lin.dl_lags}"
        except Exception as e:
            print(f"   Using manual specification (lags=3, order=3)")
            ardl_lin = ARDL(y, lags=3, exog=X_lin, order=3).fit()
            result['ARDL_Order'] = "AR3, DL3"
        
        result['ARDL_Model'] = ardl_lin
        result['ARDL_AIC'] = ardl_lin.aic
        result['ARDL_BIC'] = ardl_lin.bic
        # Calculate R² manually if not available
        try:
            result['ARDL_R2'] = ardl_lin.rsquared
        except AttributeError:
            try:
                result['ARDL_R2'] = ardl_lin.rsquared_adj
            except AttributeError:
                # Calculate R² manually
                y_pred = ardl_lin.fittedvalues
                y_actual = y.iloc[len(y) - len(y_pred):].values
                ss_res = np.sum((y_actual - y_pred)**2)
                ss_tot = np.sum((y_actual - np.mean(y_actual))**2)
                result['ARDL_R2'] = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
        
        print(f"   AIC: {ardl_lin.aic:.3f}, BIC: {ardl_lin.bic:.3f}, R²: {result['ARDL_R2']:.3f}")
        
        # === 2. NARDL MODEL ===
        print(f"\n[2] NARDL Model")
        try:
            sel_nl = ardl_select_order(endog=y, exog=X_nl, maxlag=2, maxorder=2, ic="aic")
            print(f"   Selected order: AR{sel_nl.ar_lags}, DL{sel_nl.dl_lags}")
            ardl_nl = sel_nl.model.fit()
            result['NARDL_Order'] = f"AR{sel_nl.ar_lags}, DL{sel_nl.dl_lags}"
        except Exception as e:
            try:
                print(f"   Trying lags=2, order=2")
                ardl_nl = ARDL(y, lags=2, exog=X_nl, order=2).fit()
                result['NARDL_Order'] = "AR2, DL2"
            except Exception as e2:
                print(f"   Trying lags=1, order=1")
                ardl_nl = ARDL(y, lags=1, exog=X_nl, order=1).fit()
                result['NARDL_Order'] = "AR1, DL1"
        
        result['NARDL_Model'] = ardl_nl
        result['NARDL_AIC'] = ardl_nl.aic
        result['NARDL_BIC'] = ardl_nl.bic
        # Calculate R² manually if not available
        try:
            result['NARDL_R2'] = ardl_nl.rsquared
        except AttributeError:
            try:
                result['NARDL_R2'] = ardl_nl.rsquared_adj
            except AttributeError:
                # Calculate R² manually
                y_pred = ardl_nl.fittedvalues
                y_actual = y.iloc[len(y) - len(y_pred):].values
                ss_res = np.sum((y_actual - y_pred)**2)
                ss_tot = np.sum((y_actual - np.mean(y_actual))**2)
                result['NARDL_R2'] = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
        
        print(f"   AIC: {ardl_nl.aic:.3f}, BIC: {ardl_nl.bic:.3f}, R²: {result['NARDL_R2']:.3f}")
        
        # === 3. CREATE GRAPHS ===
        print(f"\n[3] Creating graphs...")
        
        # 3.1 Time series
        plt.figure(figsize=(10, 6))
        plt.plot(sub["Year"], y, label=dep_var, marker='o', linewidth=2)
        plt.plot(sub["Year"], sub["ln_P"], label="ln_P (Oil)", marker='s', linewidth=2)
        plt.plot(sub["Year"], sub["ln_Q"], label="ln_Q (FX)", marker='^', linewidth=2)
        plt.xlabel("Year")
        plt.ylabel("Log values")
        plt.title(f"Time Series: {dep_var}, ln_P, ln_Q — {country}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"ardl_nardl_results/all_countries/{country}_{dep_var}_timeseries.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3.2 Scatter plots
        plt.figure(figsize=(8, 6))
        plt.scatter(sub["ln_P"], y, alpha=0.6, s=50)
        plt.xlabel("ln_P (Oil price)")
        plt.ylabel(dep_var)
        plt.title(f"{dep_var} vs ln_P — {country}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"ardl_nardl_results/all_countries/{country}_{dep_var}_vs_oil.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        plt.figure(figsize=(8, 6))
        plt.scatter(sub["ln_Q"], y, alpha=0.6, s=50)
        plt.xlabel("ln_Q (Exchange rate)")
        plt.ylabel(dep_var)
        plt.title(f"{dep_var} vs ln_Q — {country}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"ardl_nardl_results/all_countries/{country}_{dep_var}_vs_fx.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3.3 ARDL fitted vs actual
        fitted_lin = ardl_lin.fittedvalues
        years_lin = sub["Year"].iloc[len(sub) - len(fitted_lin):].values
        y_lin = y.iloc[len(y) - len(fitted_lin):].values
        
        plt.figure(figsize=(10, 6))
        plt.plot(years_lin, y_lin, label="Actual", marker='o', linewidth=2)
        plt.plot(years_lin, fitted_lin, label="Fitted (ARDL)", marker='s', linewidth=2, linestyle='--')
        plt.xlabel("Year")
        plt.ylabel(dep_var)
        plt.title(f"Actual vs Fitted ({dep_var}) — Linear ARDL — {country}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"ardl_nardl_results/all_countries/{country}_{dep_var}_ardl_fitted.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3.4 NARDL fitted vs actual
        fitted_nl = ardl_nl.fittedvalues
        years_nl = sub["Year"].iloc[len(sub) - len(fitted_nl):].values
        y_nl = y.iloc[len(y) - len(fitted_nl):].values
        
        plt.figure(figsize=(10, 6))
        plt.plot(years_nl, y_nl, label="Actual", marker='o', linewidth=2)
        plt.plot(years_nl, fitted_nl, label="Fitted (NARDL)", marker='s', linewidth=2, linestyle='--')
        plt.xlabel("Year")
        plt.ylabel(dep_var)
        plt.title(f"Actual vs Fitted ({dep_var}) — NARDL — {country}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"ardl_nardl_results/all_countries/{country}_{dep_var}_nardl_fitted.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✓ Graphs saved")
        print(f"   ✓ {country} analysis completed successfully")
        
    except Exception as e:
        print(f"   ✗ Error: {str(e)}")
        result['Error'] = str(e)
    
    return result

# Analyze all countries
for country in countries:
    result = analyze_country(country, DEP_VAR)
    if result:
        all_results.append(result)

# === CREATE SUMMARY EXCEL FILE ===
print(f"\n{'='*70}")
print("Creating Summary Excel File")
print(f"{'='*70}")

summary_data = []
detailed_results = []

for res in all_results:
    if res['Error'] is None:
        # Summary row
        summary_row = {
            'Country': res['Country'],
            'Sample_Size': res['Sample_Size'],
            'ARDL_Order': res['ARDL_Order'],
            'ARDL_AIC': res['ARDL_AIC'],
            'ARDL_BIC': res['ARDL_BIC'],
            'ARDL_R2': res['ARDL_R2'],
            'NARDL_Order': res['NARDL_Order'],
            'NARDL_AIC': res['NARDL_AIC'],
            'NARDL_BIC': res['NARDL_BIC'],
            'NARDL_R2': res['NARDL_R2'],
            'AIC_Diff': res['NARDL_AIC'] - res['ARDL_AIC'],
            'Better_Model': 'NARDL' if res['NARDL_AIC'] < res['ARDL_AIC'] else 'ARDL'
        }
        summary_data.append(summary_row)
        
        # Detailed ARDL coefficients
        if res['ARDL_Model'] is not None:
            ardl_params = res['ARDL_Model'].params
            ardl_bse = res['ARDL_Model'].bse
            for param_name in ardl_params.index:
                detailed_results.append({
                    'Country': res['Country'],
                    'Model': 'ARDL',
                    'Parameter': param_name,
                    'Coefficient': ardl_params[param_name],
                    'Std_Error': ardl_bse[param_name],
                    't_stat': ardl_params[param_name] / ardl_bse[param_name] if ardl_bse[param_name] != 0 else np.nan,
                    'P_value': 2 * (1 - stats.norm.cdf(abs(ardl_params[param_name] / ardl_bse[param_name]))) if ardl_bse[param_name] != 0 else np.nan
                })
        
        # Detailed NARDL coefficients
        if res['NARDL_Model'] is not None:
            nardl_params = res['NARDL_Model'].params
            nardl_bse = res['NARDL_Model'].bse
            for param_name in nardl_params.index:
                detailed_results.append({
                    'Country': res['Country'],
                    'Model': 'NARDL',
                    'Parameter': param_name,
                    'Coefficient': nardl_params[param_name],
                    'Std_Error': nardl_bse[param_name],
                    't_stat': nardl_params[param_name] / nardl_bse[param_name] if nardl_bse[param_name] != 0 else np.nan,
                    'P_value': 2 * (1 - stats.norm.cdf(abs(nardl_params[param_name] / nardl_bse[param_name]))) if nardl_bse[param_name] != 0 else np.nan
                })

# Save to Excel
output_file = f"ardl_nardl_results/ARDL_NARDL_Results_All_Countries_{DEP_VAR}.xlsx"
with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    # Summary sheet
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name='Summary', index=False)
    
    # Detailed coefficients
    detailed_df = pd.DataFrame(detailed_results)
    detailed_df.to_excel(writer, sheet_name='Detailed Coefficients', index=False)
    
    # Model comparison
    comparison_data = []
    for res in all_results:
        if res['Error'] is None:
            comparison_data.append({
                'Country': res['Country'],
                'Model': 'ARDL',
                'AIC': res['ARDL_AIC'],
                'BIC': res['ARDL_BIC'],
                'R2': res['ARDL_R2']
            })
            comparison_data.append({
                'Country': res['Country'],
                'Model': 'NARDL',
                'AIC': res['NARDL_AIC'],
                'BIC': res['NARDL_BIC'],
                'R2': res['NARDL_R2']
            })
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_excel(writer, sheet_name='Model Comparison', index=False)

print(f"\n✓ Summary Excel file saved: {output_file}")
print(f"\n{'='*70}")
print("Analysis Complete!")
print(f"{'='*70}")
print(f"Total countries analyzed: {len([r for r in all_results if r['Error'] is None])}")
print(f"Graphs saved in: ardl_nardl_results/all_countries/")
print(f"Results saved in: {output_file}")
print(f"\nSummary Statistics:")
if summary_data:
    summary_df = pd.DataFrame(summary_data)
    print(f"  - Average ARDL AIC: {summary_df['ARDL_AIC'].mean():.3f}")
    print(f"  - Average NARDL AIC: {summary_df['NARDL_AIC'].mean():.3f}")
    print(f"  - Countries where NARDL is better: {(summary_df['Better_Model'] == 'NARDL').sum()}")
    print(f"  - Countries where ARDL is better: {(summary_df['Better_Model'] == 'ARDL').sum()}")

