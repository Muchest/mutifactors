import pandas as pd
import numpy as np
import os
import config as cfg
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate

# 1. Load and preprocess data
df = pd.read_csv(os.path.join(cfg.OUTPUT, "data_shift.csv"))
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(by='date')

features = ['vol', 'momentum', 'amihud', 'ROE', 'DAR', 'DY', 'EP', 'turnover']
target = 'return_next'

scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

# 2. Divide training and testing datasets by time
cutoff = int(len(df) * 0.7)
train_df = df.iloc[:cutoff]
test_df = df.iloc[cutoff:]

print(f"Train observations: {len(train_df)}，Starting and ending time: {train_df['date'].min().date()} - {train_df['date'].max().date()}")
print(f"Test observations: {len(test_df)}，Starting and ending time: {test_df['date'].min().date()} - {test_df['date'].max().date()}")

# 3. Feature correlation heatmap
corr = df[features].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", center=0)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig(os.path.join(cfg.OUTPUT, "feature_correlation_heatmap.png"))
plt.show()
plt.close()

# 4. Model training
X_train, y_train = train_df[features], train_df[target]
X_test, y_test = test_df[features], test_df[target]

model = GradientBoostingRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    random_state=0
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"MSE: {mse:.6f}")
print(f"R^2: {r2:.4f}")

# 5. Feature Importance Map (with numerical values)
feature_importance = model.feature_importances_
plt.figure(figsize=(8, 5))
sns.barplot(x=feature_importance, y=features, orient='h')
for i, v in enumerate(feature_importance):
    plt.text(v + 0.001, i, f"{v:.3f}", color='black', va='center')
plt.title('Feature Importance (Gradient Boosting)')
plt.tight_layout()
plt.savefig(os.path.join(cfg.OUTPUT, "feature_importance_annotated.png"))
plt.show()
plt.close()

# 6. Save prediction results
pred_df = test_df.copy()
pred_df['predicted'] = y_pred
pred_df.to_csv(os.path.join(cfg.OUTPUT, "predicted_return.csv"), index=False)

# 7. Time distribution chart
fig, ax = plt.subplots(figsize=(12, 6))
ax.scatter(pred_df['date'], pred_df['return_next'], color='blue', alpha=0.5, label='Actual')
ax.scatter(pred_df['date'], pred_df['predicted'], color='red', alpha=0.5, label='Predicted')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.set_title('Predicted vs Actual return over Time')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(cfg.OUTPUT, "predicted_return_vs_actual.png"))
plt.show()
plt.close()

# 8. Build a long short investment portfolio (including dynamic stop loss and cooling down period)
initial_capital = 100000
transaction_cost_rate = 0.0003
stop_loss_dd = 0.15  # Maximum drawdown stop loss threshold (15%)
cooldown_months = 1  # Cooling down period month

pred_df['year_month'] = pred_df['date'].dt.to_period('M')

# Calculate the monthly net income without risk control (for ease of use in the risk control process)
raw_months = []
raw_month_ret = []

for period, group in pred_df.groupby('year_month'):
    long_group = group.nlargest(10, 'predicted')
    short_group = group.nsmallest(10, 'predicted')

    # Weight: If the denominator is 0, it degenerates into equal weight
    def safe_weights(vals):
        s = vals.sum()
        n = len(vals)
        if n == 0:
            return np.array([])
        if s == 0 or np.isnan(s):
            return np.full(n, 1.0/n)
        return vals / s

    lw = safe_weights(long_group['predicted'].values)
    sw = safe_weights(short_group['predicted'].values)

    # If there is no target on one side, the return is set to 0 (extreme fault tolerance)
    long_ret = 0.0 if lw.size == 0 else float(np.dot(long_group['return_next'].values, lw))
    short_ret = 0.0 if sw.size == 0 else float(np.dot(short_group['return_next'].values, sw))

    gross_ret = long_ret - short_ret
    net_ret = gross_ret - 2 * transaction_cost_rate

    raw_months.append(period)
    raw_month_ret.append(net_ret)

raw_months = pd.PeriodIndex(raw_months, freq='M')
raw_month_ret = pd.Series(raw_month_ret, index=raw_months).sort_index()

# === Risk control execution: dynamic stop loss+cooling down period ===
adj_month_ret = []            # Monthly earnings after risk control
month_dates = []              # Monthly time index for drawing (taken from the first day of each month)
equity = 1.0                  # Based on 1
peak_equity = 1.0
cooldown_left = 0             # Remaining months of cooling down period
stop_hits = []                # Record whether stop loss is triggered every month (for diagnosis, may not be output)

for period in raw_month_ret.index:
    month_date = period.to_timestamp(how='start')
    month_dates.append(month_date)

    if cooldown_left > 0:
        # Cooling down period: Holding all cash with zero return
        r = 0.0
        cooldown_left -= 1
        equity = equity * (1.0 + r)
        # The cooling down period does not update the peak (but if holding cash leads to a new high, it will not occur)
        stop_hits.append(False)
        adj_month_ret.append(r)
        continue

    # Normal transactions
    r = float(raw_month_ret.loc[period])
    tentative_equity = equity * (1.0 + r)

    # If the drawdown after the close of this month exceeds the threshold,
    # the stop loss for this month will hit the threshold and trigger a cooling down period for the following month
    threshold_equity = peak_equity * (1.0 - stop_loss_dd)
    if tentative_equity < threshold_equity:
        # Adjust the monthly income: make the equity at the end of this month exactly equal to the threshold
        r_adj = (threshold_equity / equity) - 1.0
        equity = equity * (1.0 + r_adj)
        cooldown_left = cooldown_months
        stop_hits.append(True)
        adj_month_ret.append(r_adj)
    else:
        # No stop loss triggered
        equity = tentative_equity
        stop_hits.append(False)
        adj_month_ret.append(r)

    # Update historical highest equity
    if equity > peak_equity:
        peak_equity = equity

# Convert to Series with Date Index
monthly_returns = pd.Series(adj_month_ret, index=pd.to_datetime(month_dates))
monthly_returns.name = 'return'

# 9. VaR (Monte Carlo + EWMA) —— Monthly earnings based on risk control
lambda_ = 0.94
# Avoid empty sequences
if len(monthly_returns) >= 2:
    ewma_variance = [monthly_returns.var()]
    for r in monthly_returns[1:]:
        ewma_var = lambda_ * ewma_variance[-1] + (1 - lambda_) * r ** 2
        ewma_variance.append(ewma_var)
    ewma_vol = np.sqrt(ewma_variance)
    VaR_95 = -1.65 * pd.Series(ewma_vol, index=monthly_returns.index) * initial_capital
    var95_print = VaR_95.mean()
else:
    VaR_95 = pd.Series(dtype=float)
    var95_print = np.nan

# 10. Maximum drawdown (based on the combination after risk control)
cumulative_returns = (1 + monthly_returns).cumprod()
rolling_max = cumulative_returns.cummax()
drawdown = cumulative_returns / rolling_max - 1
max_drawdown = float(drawdown.min()) if len(drawdown) > 0 else np.nan

# 10a. Average annualized volatility (based on monthly returns after risk control)
if len(monthly_returns) > 1 and monthly_returns.std(ddof=1) == monthly_returns.std(ddof=1):  # 非NaN
    annualized_vol = monthly_returns.std(ddof=1) * np.sqrt(12)
else:
    annualized_vol = np.nan

print(f" Summary of backtesting results (with risk control)：")
print(f"Average monthly return rate (after deducting transaction costs): {monthly_returns.mean():.4%}" if len(monthly_returns) > 0 else "Average monthly return: n/a")
ann_ret = (1 + monthly_returns.mean()) ** 12 - 1 if len(monthly_returns) > 0 else np.nan
print(f"Annualized return: {ann_ret:.4%}" if not np.isnan(ann_ret) else "Annualized return: n/a")
print(f"Average annualized volatility: {annualized_vol:.4%}" if not np.isnan(annualized_vol) else "Average annualized volatility: n/a")
print(f"95% VaR (EWMA + Monte Carlo): ${var95_print:.2f}" if not np.isnan(var95_print) else "95% VaR: n/a")
print(f"Maximum Drawdown: {max_drawdown:.2%}" if not np.isnan(max_drawdown) else "Maximum Drawdown: n/a")

# 11. Annual return, volatility, and Sharpe ratio (based on monthly returns after risk control)
monthly_returns_df = monthly_returns.to_frame(name='return')
monthly_returns_df['year'] = monthly_returns_df.index.year

if len(monthly_returns_df) > 0:
    yearly_stats = monthly_returns_df.groupby('year').agg(
        annual_return=('return', lambda x: (1 + x).prod() - 1),
        std_dev=('return', 'std'),
        sharpe_ratio=('return', lambda x: (x.mean() / x.std() * np.sqrt(12)) if x.std() != 0 else 0)
    ).reset_index()

    yearly_stats[['annual_return', 'std_dev', 'sharpe_ratio']] = yearly_stats[['annual_return', 'std_dev', 'sharpe_ratio']].astype(float)

    formatted_stats = yearly_stats.copy()
    formatted_stats['year'] = formatted_stats['year'].astype(int)
    formatted_stats['annual_return'] = formatted_stats['annual_return'].map('{:.4f}'.format)
    formatted_stats['std_dev'] = formatted_stats['std_dev'].map('{:.4f}'.format)
    formatted_stats['sharpe_ratio'] = formatted_stats['sharpe_ratio'].map('{:.4f}'.format)

    print('Yearly stats (based on long-short portfolio with risk control):')
    print(tabulate(formatted_stats, headers='keys', tablefmt='pretty'))
else:
    yearly_stats = pd.DataFrame(columns=['year', 'annual_return', 'std_dev', 'sharpe_ratio'])
    print('Yearly stats: n/a')

# 12. Annual Sharpe Ratio Chart (Based on Risk Controlled Long Short Combination)
if len(yearly_stats) > 0:
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=yearly_stats, x='year', y='sharpe_ratio', marker='o')
    plt.title('Annual Sharpe Ratio (Long-Short Portfolio, With Risk Control)')
    plt.ylabel('Sharpe Ratio')
    plt.xlabel('Year')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.OUTPUT, "annual_sharpe_ratio.png"))
    plt.show()
    plt.close()

# 13. Cumulative return curve chart (based on risk controlled long short portfolio)
plt.figure(figsize=(10, 5))
plt.plot(monthly_returns.index, cumulative_returns, label='Cumulative Return')
plt.title('Cumulative Return Curve (Long-Short Portfolio, With Risk Control)')
plt.ylabel('Cumulative Return')
plt.xlabel('Date')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(cfg.OUTPUT, "cumulative_return_curve.png"))
plt.show()
plt.close()

# 14. Drawdown Curve
plt.figure(figsize=(10, 5))
plt.plot(drawdown.index, drawdown, label='Drawdown')
plt.title('Maximum Drawdown Curve (With Risk Control)')
plt.ylabel('Drawdown')
plt.xlabel('Date')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(cfg.OUTPUT, "max_drawdown_curve.png"))
plt.show()
plt.close()
