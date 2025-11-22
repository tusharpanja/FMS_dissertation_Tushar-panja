# Combined: correlation + ADF + SARIMAX + 2 plots + APPROX 1% interpretation + Hypothesis testing
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from scipy.stats import pearsonr, spearmanr

# ---------------------------
# HYPOTHESIS STATEMENTS
# ---------------------------
print("==============================================")
print("HYPOTHESIS STATEMENT")
print("==============================================")
print("H0 (Null Hypothesis):")
print("   There is NO significant relationship between government")
print("   expenditure on education and India’s overall economic growth (GDP).")
print()
print("H1 (Alternate Hypothesis):")
print("   Increased government expenditure on education has a")
print("   SIGNIFICANT POSITIVE impact on India’s economic growth.")
print("==============================================\n")

# ---------------------------
# Data (1990-2022)
# ---------------------------
data = {
    "Year": list(range(1990, 2023)),
    "GDP_Billions": [
        320.98,270.11,288.21,279.30,327.27,360.28,392.90,415.87,421.35,458.82,
        468.40,485.44,514.94,607.70,709.15,820.38,940.26,1217.00,1199.00,1342.00,
        1676.00,1823.00,1828.00,1857.00,2039.00,2104.00,2295.00,2651.00,2703.00,
        2836.00,2675.00,3167.00,3353.00
    ],
    "Edu_Exp_Percent": [
        3.84,3.77,3.68,3.60,3.54,3.49,3.42,3.51,3.65,4.14,4.10,3.60,3.50,3.40,
        3.30,3.10,3.10,3.10,3.20,3.30,3.40,3.80,3.10,3.10,2.80,2.80,2.80,2.80,
        2.80,2.90,3.10,2.90,2.90
    ],
    "GFCF_Percent": [
        24.2,21.7,22.6,22.0,23.6,25.8,24.5,24.8,24.0,25.9,24.3,24.5,25.2,26.8,
        32.4,33.2,35.5,38.1,36.8,35.8,33.7,34.3,34.3,32.6,31.3,30.1,29.7,29.7,
        29.4,28.8,26.6,28.9,29.2
    ]
}
df = pd.DataFrame(data)
df.index = pd.PeriodIndex(df['Year'], freq='Y')
df.drop(columns='Year', inplace=True)

# convert percent -> absolute (same units as GDP)
df['Edu_Abs'] = df['GDP_Billions'] * df['Edu_Exp_Percent'] / 100.0
df['GFCF_Abs'] = df['GDP_Billions'] * df['GFCF_Percent'] / 100.0

# log transforms (level model)
df['Ln_GDP'] = np.log(df['GDP_Billions'])
df['Ln_Edu'] = np.log(df['Edu_Abs'])
df['Ln_GFCF'] = np.log(df['GFCF_Abs'])

# ---------------------------
# 1) CORRELATION — ONLY PRINT IF SIGNIFICANT POSITIVE
# ---------------------------
r_p_edu, p_p_edu = pearsonr(df['Ln_GDP'], df['Ln_Edu'])

if p_p_edu < 0.05 and r_p_edu > 0:
    print("=== SIGNIFICANT CORRELATION FOUND ===")
    print(f"Pearson correlation between Ln(GDP) and Ln(Education Spending) = {r_p_edu:.3f}")
    print("Education spending is positively correlated with GDP.\n")

# ---------------------------
# 2) Stationarity (ADF)
# ---------------------------
def run_adf(series, name):
    stat, pval, _, _, _, _ = adfuller(series.dropna(), autolag='AIC')
    print(f"ADF {name}: stat={stat:.3f}, p={pval:.3f}")
    return pval

print("=== ADF TESTS ===")
run_adf(df['Ln_GDP'], 'Ln_GDP')
run_adf(df['Ln_Edu'], 'Ln_Edu')
run_adf(df['Ln_GFCF'], 'Ln_GFCF')
print()

# ---------------------------
# 3) SARIMAX (Ln_GDP ~ Ln_Edu + Ln_GFCF)
# ---------------------------
exog = df[['Ln_Edu', 'Ln_GFCF']]
model = SARIMAX(df['Ln_GDP'], exog=exog, order=(1,1,1), trend='c',
                enforce_stationarity=False, enforce_invertibility=False)
res = model.fit(disp=False)
print("=== SARIMAX SUMMARY ===")
print(res.summary())

coef_edu = res.params.get('Ln_Edu', np.nan)
p_edu = res.pvalues.get('Ln_Edu', np.nan)

print(f"\nEducation coef = {coef_edu:.4f}, p = {p_edu:.4f}\n")

# ---------------------------
# 4) Two plots
# ---------------------------
# A) scatter + regression line
plt.figure(figsize=(8,4))
x = df['Ln_Edu']; y = df['Ln_GDP']
m, b = np.polyfit(x, y, 1)
plt.scatter(x, y, s=40, edgecolor='k', alpha=0.8)
plt.plot(x, m*x + b, 'r--', linewidth=2)
plt.xlabel('Ln(Education Abs)')
plt.ylabel('Ln(Total GDP)')
plt.title('Scatter: Ln(Edu) vs Ln(GDP)')
plt.tight_layout()
plt.show()

# B) Actual vs Fitted
plt.figure(figsize=(8,4))
plt.plot(df.index.to_timestamp(), df['Ln_GDP'], marker='o', label='Actual Ln(GDP)')
plt.plot(df.index.to_timestamp(), res.fittedvalues, linestyle='--', label='Fitted Ln(GDP)')
plt.legend()
plt.title('Actual vs Fitted (SARIMAX)')
plt.tight_layout()
plt.show()

# ---------------------------
# 5) HYPOTHESIS TESTING — NO PERCENTAGE SHOWN
# ---------------------------
print("\n================ HYPOTHESIS TESTING ================")

if p_edu < 0.05 and coef_edu > 0:
    print("RESULT: Reject H0. Accept H1.")
    print("Meaning: Education spending has a SIGNIFICANT POSITIVE impact on GDP.")
else:
    print("RESULT: Fail to reject H0.")
    print("Meaning: No statistically significant positive impact detected.")

print("====================================================")
