import pandas as pd
import numpy as np
import os
import config as cfg
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
from sklearn.linear_model import RANSACRegressor, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

# 1. Load and preprocess data
df = pd.read_csv(os.path.join(cfg.OUTPUT,"data_shift.csv"))
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(by='date')

features = ['vol', 'momentum', 'amihud', 'ROE', 'DAR', 'DY', 'EP', 'turnover']
# features = ['vol', 'momentum', 'amihud', 'DY', 'turnover']
target = 'return_next'

scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

# 2. Divide the training set and testing set (first 70% training, last 30% testing)
cutoff = int(len(df) * 0.7)
train_df = df.iloc[:cutoff]
test_df = df.iloc[cutoff:]

X_train, y_train = train_df[features], train_df[target]
X_test, y_test = test_df[features], test_df[target]

# 3. Fit RANSAC regression model
base_model = LinearRegression()
ransac = RANSACRegressor(base_model, random_state=42)
ransac.fit(X_train, y_train)
y_pred = ransac.predict(X_test)

# Use OLS model to view feature saliency (fit on training set)
X_train_ols = sm.add_constant(X_train)
ols_model = sm.OLS(y_train, X_train_ols).fit()

# Output the t-value and p-value of each factor
print("Feature Significance Analysis (OLS Regression):")
summary_df = pd.DataFrame({
    'Feature': ['const'] + features,
    'Coefficient': ols_model.params.values,
    'T-Statistic': ols_model.tvalues.values,
    'P-Value': ols_model.pvalues.values
})
summary_df[['Coefficient', 'T-Statistic', 'P-Value']] = summary_df[['Coefficient', 'T-Statistic', 'P-Value']].round(6)

print(summary_df)

# 4. Model evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("MSE:", mse)
print("R^2:", r2)

# 5. Scatter plot of predicted value vs actual value
test_df = test_df.copy()
test_df['predicted'] = y_pred
test_df['actual'] = y_test.values
plt.figure(figsize=(10, 6))
scatter = plt.scatter(test_df['predicted'], test_df['actual'], c=test_df['date'].map(mdates.date2num),
                      cmap='coolwarm', alpha=0.7)
plt.xlabel("Predicted return_next")
plt.ylabel("Actual return_next")
plt.title("Predicted vs Actual Values (Colored by Date)")
plt.colorbar(scatter, label='Date')
plt.grid(True)
plt.tight_layout()
plt.show()

# 6. Building a long short portfolio
initial_capital = 100_000
transaction_cost = 0.0003
portfolio_df = test_df[['date', 'ticker', 'predicted', 'actual']].copy()
portfolio_df['date'] = pd.to_datetime(portfolio_df['date'])

monthly_returns = []
for date, group in portfolio_df.groupby('date'):
    long_leg = group.nlargest(10, 'predicted')
    short_leg = group.nsmallest(10, 'predicted')

    long_return = (long_leg['actual'] * long_leg['predicted']).sum() / abs(long_leg['predicted']).sum()
    short_return = (short_leg['actual'] * short_leg['predicted']).sum() / abs(short_leg['predicted']).sum()

    gross_return = long_return - short_return
    net_return = gross_return - 2 * transaction_cost
    monthly_returns.append({'date': date, 'gross_return': gross_return, 'net_return': net_return})

returns_df = pd.DataFrame(monthly_returns)
returns_df.set_index('date', inplace=True)

mean_monthly_return = returns_df['net_return'].mean()
annualized_return = (1 + mean_monthly_return) ** 12 - 1
returns_df['capital'] = initial_capital * (1 + returns_df['net_return']).cumprod()

# 7. Net asset value curve of investment portfolio
plt.figure(figsize=(10, 5))
plt.plot(returns_df.index, returns_df['capital'], label='Portfolio Value')
plt.title("Long-Short Portfolio Performance")
plt.xlabel("Date")
plt.ylabel("Portfolio Value ($)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

print("Average monthly return:", mean_monthly_return)
print("Average annualized return:", annualized_return)

# 8. Monte Carlo+EWMA VaR and maximum drawdown
ewma_lambda = 0.94
returns = returns_df['net_return'].fillna(0)
ewma_vol = []
prev_var = returns.var()
for ret in returns:
    prev_var = ewma_lambda * prev_var + (1 - ewma_lambda) * ret ** 2
    ewma_vol.append(np.sqrt(prev_var))
returns_df['ewma_vol'] = ewma_vol

latest_vol = ewma_vol[-1]
simulations = np.random.normal(loc=0, scale=latest_vol, size=10000)
VaR_95 = -np.percentile(simulations, 5) * initial_capital
print("VaR (95% confidence):", VaR_95)

cum_returns = (1 + returns).cumprod()
peak = cum_returns.cummax()
drawdown = (cum_returns - peak) / peak
max_drawdown = drawdown.min()
print("Maximum Drawdown:", max_drawdown)
