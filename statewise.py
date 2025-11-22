# Detailed panel results + explicit decision + full hypothesis text (PART 2)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS

# ---- data (same as before) ----
states_data = {
    'State': ['Tamil Nadu']*5 + ['Maharashtra']*5 + ['West Bengal']*5 + ['Uttar Pradesh']*5 + ['Bihar']*5 + ['Meghalaya']*5,
    'Year': [2018,2019,2020,2021,2022]*6,
    'GSDP_Per_Capita': [
        193964,206165,212174,241131,273288,
        176102,189889,183704,215233,242247,
        103916,113163,106510,124798,141373,
        62356,66823,61374,70792,79083,
        38631,41974,43605,49470,54111,
        85590,92014,84638,90638,98572
    ],
    'Edu_Exp_Percent': [
        2.5,2.4,2.6,2.5,2.6,
        2.7,2.8,2.9,2.8,2.9,
        3.1,3.2,3.4,3.3,3.2,
        13.0,12.8,13.5,13.1,12.9,
        17.9,18.1,17.5,17.8,18.0,
        15.6,15.4,15.8,15.5,15.7
    ]
}
df = pd.DataFrame(states_data)

# ---- feature engineering ----
df['Edu_Per_Capita'] = df['GSDP_Per_Capita'] * (df['Edu_Exp_Percent'] / 100.0)
df['Ln_GSDP_PC'] = np.log(df['GSDP_Per_Capita'])
df['Ln_Edu_PC'] = np.log(df['Edu_Per_Capita'])
df = df.set_index(['State', 'Year'])

# ---- fit fixed effects panel ----
exog = df[['Ln_Edu_PC']]
mod = PanelOLS(df['Ln_GSDP_PC'], exog, entity_effects=True)
res = mod.fit(cov_type='robust')

# ---- extract stats (safe access with fallbacks) ----
params = res.params
try:
    std_err = res.std_errors
except Exception:
    std_err = res.std_err if hasattr(res, 'std_err') else (params * 0.0 + np.nan)

try:
    tstats = res.tstats
except Exception:
    tstats = params / std_err

try:
    pvalues = res.pvalues
except Exception:
    # approximate p from t using large-sample normal
    from scipy.stats import norm
    pvalues = 2 * (1 - norm.cdf(np.abs(tstats)))

try:
    conf = res.conf_int()
except Exception:
    conf = None

# other model metrics
nobs = int(res.nobs) if hasattr(res, 'nobs') else len(df)
r2_within = getattr(res, 'rsquared', np.nan)
df_resid = getattr(res, 'df_resid', np.nan)
df_model = getattr(res, 'df_model', np.nan)

# try to get F-statistic if available
f_stat = None
f_pval = None
if hasattr(res, 'f_statistic') and res.f_statistic is not None:
    try:
        f_stat = res.f_statistic.stat
        f_pval = res.f_statistic.pval
    except Exception:
        try:
            f_stat = float(res.f_statistic)
        except Exception:
            f_stat = None

# ---- print detailed table for the key regressor Ln_Edu_PC ----
key = 'Ln_Edu_PC'
print("\n=== PANEL RESULTS (Fixed Effects) — DETAILED ===\n")
print(f"Observations (N): {nobs}")
print(f"Within R-squared: {r2_within:.4f}")
print(f"Degrees of freedom (resid): {df_resid}")
print(f"Degrees of freedom (model): {df_model}")
if f_stat is not None:
    print(f"F-statistic: {f_stat:.4f}   (p = {f_pval})")
print("\nParameter estimates for key regressor (Ln_Edu_Per_Capita):\n")
print(f"  Coefficient (beta) : {params.get(key):.4f}")
print(f"  Std. Error          : {std_err.get(key):.4f}")
print(f"  t-statistic         : {tstats.get(key):.4f}")
print(f"  P-value             : {pvalues.get(key):.6f}")
if conf is not None and key in conf.index:
    ci_low, ci_high = conf.loc[key]
    print(f"  95% CI             : [{ci_low:.4f}, {ci_high:.4f}]")
else:
    print("  95% CI             : (not available)")

# ---- Decision logic and full hypothesis text ----
alpha = 0.05
print("\n=== HYPOTHESIS (STATE-WISE) ===")
print("H02 (Null Hypothesis): State-wise differences in educational spending have NO significant")
print("                      correlation with differences in state-level GDP in India.")
print("H12 (Alternate Hypothesis): States with higher PER-CAPITA educational spending show")
print("                           stronger GDP growth than states with lower spending in India.\n")

print("=== DECISION CRITERIA ===")
print(f"Significance level (alpha) = {alpha}")
print("We reject H02 if: (1) p-value < alpha AND (2) coefficient (beta) > 0 (positive association).")
print("\n=== DECISION ===")
beta = params.get(key)
pval = pvalues.get(key)
if (pval is not None) and (pval < alpha) and (beta > 0):
    print("Decision: REJECT H02. ACCEPT H12.")
    print("\nFull hypothesis accepted (word-for-word):")
    print("H12 (Alternate Hypothesis): States with higher per capita educational spending")
    print("                        show stronger GDP growth than states with lower spending in India.")
else:
    print("Decision: FAIL TO REJECT H02.")
    print("\nFull hypothesis accepted (word-for-word):")
    print("H02 (Null Hypothesis): State-wise differences in educational spending have NO significant")
    print("                      correlation with differences in state-level GDP in India.")

# ---- short justification referencing the stats ----
print("\n=== JUSTIFICATION (short) ===")
if (pval is not None) and (pval < alpha) and (beta > 0):
    print(f"- The estimated coefficient on Ln(Edu_per_capita) is {beta:.4f} (StdErr = {std_err.get(key):.4f}).")
    print(f"- t-stat = {tstats.get(key):.4f}, p-value = {pval:.6f} < {alpha}.")
    if conf is not None and key in conf.index:
        print(f"- The 95% CI [{ci_low:.4f}, {ci_high:.4f}] does not include zero, supporting statistical significance.")
    print("- Therefore we have statistical evidence of a positive association and reject H02.")
else:
    print(f"- The coefficient on Ln(Edu_per_capita) is {beta:.4f} (StdErr = {std_err.get(key):.4f}).")
    print(f"- t-stat = {tstats.get(key):.4f}, p-value = {pval:.6f}.")
    print("- This does not meet our decision rule (p < alpha and positive beta). We therefore fail to reject H02.")

# ---- optional plot (same as before) ----
df_plot = df.reset_index()
plt.figure(figsize=(9,6))
for st, grp in df_plot.groupby('State'):
    plt.scatter(grp['Edu_Per_Capita'], grp['GSDP_Per_Capita'], label=st, s=60, alpha=0.8)
plt.xlabel('Education Spending per Capita (₹)')
plt.ylabel('GSDP per Capita (₹)')
plt.title('State-level: Education Spending per Capita vs GSDP per Capita (2018-2022)')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
plt.tight_layout()
plt.show()
