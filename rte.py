import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

# Set plot style for professional graphs
sns.set_theme(style="whitegrid")

print("="*80)
print("PART 3: POLICY IMPACT ANALYSIS (RTE ACT 2009)")
print("="*80)

# ------------------------------------------------------------------------------
# 1. LOAD ACTUAL NATIONAL DATA (1990-2022)
# Source: World Bank (GDP), MoE (Edu Exp), RBI (GFCF)
# ------------------------------------------------------------------------------
data_national = {
    'Year': range(1990, 2023),
    # GDP in Billions USD (Current Prices)
    'GDP_Billions': [
        320.98, 270.11, 288.21, 279.30, 327.27, 360.28, 392.90, 415.87, 
        421.35, 458.82, 468.40, 485.44, 514.94, 607.70, 709.15, 820.38, 
        940.26, 1217.00, 1199.00, 1342.00, 1676.00, 1823.00, 1828.00, 
        1857.00, 2039.00, 2104.00, 2295.00, 2651.00, 2703.00, 2836.00, 
        2675.00, 3167.00, 3353.00
    ],
    # Gross Fixed Capital Formation as % of GDP (Control Variable)
    'GFCF_Percent': [
        24.2, 21.7, 22.6, 22.0, 23.6, 25.8, 24.5, 24.8, 24.0, 25.9,
        24.3, 24.5, 25.2, 26.8, 32.4, 33.2, 35.5, 38.1, 36.8, 35.8,
        33.7, 34.3, 34.3, 32.6, 31.3, 30.1, 29.7, 29.7, 29.4, 28.8,
        26.6, 28.9, 29.2
    ]
}

df_nat = pd.DataFrame(data_national)
df_nat.set_index('Year', inplace=True)

# ------------------------------------------------------------------------------
# 2. DATA TRANSFORMATION
# ------------------------------------------------------------------------------
# Log Transformation for Elasticity (Standard Econometric Practice)
df_nat['Ln_GDP'] = np.log(df_nat['GDP_Billions'])

# Calculate Absolute Investment (GFCF) in Billions to control for capital stock
df_nat['GFCF_Abs'] = df_nat['GDP_Billions'] * (df_nat['GFCF_Percent'] / 100)
df_nat['Ln_GFCF'] = np.log(df_nat['GFCF_Abs'])

# ------------------------------------------------------------------------------
# 3. STRUCTURAL BREAK TEST (Chow Test Logic using Dummy Variable)
# ------------------------------------------------------------------------------
# Create Dummy Variable: 0 for Pre-RTE (1990-2009), 1 for Post-RTE (2010-2022)
# The RTE Act came into effect on April 1, 2010.
df_nat['RTE_Dummy'] = df_nat.index.map(lambda x: 1 if x >= 2010 else 0)

# Define Regression Model: Ln_GDP = alpha + beta1*Ln_GFCF + beta2*RTE_Dummy + error
# We include GFCF (Physical Capital) as a control variable to isolate the policy effect.
X_policy = df_nat[['Ln_GFCF', 'RTE_Dummy']]
X_policy = sm.add_constant(X_policy)  # Adds the intercept
Y_policy = df_nat['Ln_GDP']

# Fit OLS Model
model_policy = sm.OLS(Y_policy, X_policy).fit()

# Print Full Regression Results
print(model_policy.summary())

# ------------------------------------------------------------------------------
# 4. INTERPRETATION
# ------------------------------------------------------------------------------
coef_rte = model_policy.params['RTE_Dummy']
pval_rte = model_policy.pvalues['RTE_Dummy']

print(f"\n>>> POLICY IMPACT ANALYSIS RESULT:")
print(f"RTE Dummy Coefficient: {coef_rte:.4f}")
print(f"P-value: {pval_rte:.4f}")

if pval_rte < 0.05:
    if coef_rte > 0:
        print("CONCLUSION: POSITIVE Structural Break Detected.")
        print("The implementation of the RTE Act (2010) is associated with a statistically")
        print("significant upward shift in India's GDP trajectory, even after controlling for investment.")
    else:
        print("CONCLUSION: NEGATIVE Structural Break Detected.")
        print("The period after 2010 shows a statistically lower growth trajectory compared to the pre-2010 trend.")
else:
    print("CONCLUSION: No Statistically Significant Structural Break.")
    print("The RTE Act did not cause an immediate, statistically detectable shift in the GDP trend line.")

# ------------------------------------------------------------------------------
# 5. VISUALIZATION
# ------------------------------------------------------------------------------
plt.figure(figsize=(12, 6))

# Plot Actual GDP
sns.lineplot(x=df_nat.index, y=df_nat['Ln_GDP'], label='Actual Log GDP', color='navy', linewidth=2.5)

# Add Vertical Line for Policy Implementation
plt.axvline(x=2010, color='green', linestyle='--', linewidth=2, label='RTE Act Implemented (2010)')

# Add Shaded Region for Post-Policy Era
plt.axvspan(2010, 2022, color='green', alpha=0.1, label='Post-RTE Era')

# Formatting
plt.title('Structural Break Analysis: Impact of Right to Education Act (2010) on Economic Growth', fontsize=14)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Log GDP (Billions USD)', fontsize=12)
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)

plt.show()