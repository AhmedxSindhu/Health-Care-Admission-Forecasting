"""Importing the necessary libraries"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from pmdarima import auto_arima
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

"""Reading the dataset"""
df = pd.read_csv(r"C:\Users\HP\Documents\Patient Forecasting Project\healthcare_dataset.csv")

"""Removing any null value in Date of Admission series."""
df.dropna(subset=['Date of Admission'], inplace=True)

"""Removing any duplicate values from our data."""
df.drop_duplicates(inplace=True)

"""Converting Date of Admission series into Date Time Series"""
df['Date of Admission'] = pd.to_datetime(df['Date of Admission'])

"""Setting Date of Admission as our Index Column"""
df.set_index('Date of Admission', inplace=True)

"""Calculating number of Patients Per Month"""
monthly_counts = df.resample('ME').size()

def plot_monthly_counts(counts):    
    plt.figure(figsize=(12, 6))
    plt.plot(counts.index, counts.values, marker='o', linestyle='-', color='skyblue', label="Original")
    plt.title('Monthly Patient Intake')
    plt.xlabel('Date')
    plt.ylabel('Number of Patients')
    plt.legend()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    
def Box_Plot(counts):
    plt.figure(figsize=(8, 6))
    sns.boxplot(y=counts, color='lightgreen')
    plt.title('Box Plot of Monthly Patient Intake')
    plt.ylabel('Number of Patients')
    plt.show()

"""Plotting number of Patients Per Month"""
plot_monthly_counts(monthly_counts)

"""Plotting Box Plot to check whether outliners exist or not."""
Box_Plot(monthly_counts)

"""Handling all the outliners."""
Q1 = monthly_counts.quantile(0.25)
Q3 = monthly_counts.quantile(0.75)
IQR = Q3 - Q1
Lower  = Q1 - 1.5 * IQR
Upper  = Q3 + 1.5 * IQR

"""We find all values smaller than Lower Limir or greater than Upper Limit."""
outliers = monthly_counts[(monthly_counts < Lower  ) | (monthly_counts > Upper)]
    
""" Calculating median and Replacing all outliners with the median of values other than outliners."""
median_val = monthly_counts[(monthly_counts >= Lower ) & (monthly_counts <= Upper )].median()
monthly_counts.loc[outliers.index] = median_val
monthly_counts_clean = monthly_counts

"""Plotting number of patients per month after removing outliners."""
plot_monthly_counts(monthly_counts_clean)

"""Applying auto arima to find best SARIMA parameters."""
print("\nFinding best SARIMA order using auto_arima...")

stepwise_fit = auto_arima(
    monthly_counts_clean,
    seasonal=True,
    m=12,                # monthly seasonality
    trace=True,
    error_action="ignore",
    suppress_warnings=True,
    stepwise=True
)
"""Printing best values of p,q,d,P,Q,D,m found."""
print("\nBest order:", stepwise_fit.order)
print("Best seasonal order:", stepwise_fit.seasonal_order)

"""Fitting Sarimax Model on our data as I found out best parametres."""
sarimax_model = sm.tsa.statespace.SARIMAX(
    monthly_counts_clean,
    order=stepwise_fit.order,
    seasonal_order=stepwise_fit.seasonal_order,
    trend='c',
    enforce_stationarity=False,
    enforce_invertibility=False
)
sarimax_results = sarimax_model.fit(disp=False)
print(sarimax_results.summary())

"""Forecasting results"""
forecast_steps = 4
forecast = sarimax_results.get_forecast(steps=forecast_steps)
forecast_ci = forecast.conf_int()
forecast_values = forecast.predicted_mean

print("\nPredicted Patient Intake for the next 4 months:")
for date, value in forecast_values.items():
    print(f"  {date.strftime('%Y-%m-%d')}: {int(round(value))} patients")

"""Plotting the forecast results"""
plt.style.use('seaborn-v0_8-whitegrid')
plt.figure(figsize=(14, 8))
plt.figure(figsize=(14, 8))
plt.plot(monthly_counts_clean.index, monthly_counts_clean.values,
label="Historical Data", color="#004C99", marker="o")
plt.plot(forecast_values.index, forecast_values,
label="Forecasted Patient Intake", color="#FF6347", linestyle="--", marker="o")
combined_data = pd.concat([monthly_counts_clean, forecast_values])
plt.plot(combined_data.index, combined_data.values,
color="#004C99", linestyle="-", alpha=0.5)
plt.fill_between(
    forecast_ci.index,
    forecast_ci.iloc[:, 0],
    forecast_ci.iloc[:, 1],
    color="lightcoral",
    alpha=0.4,
    label="95% Confidence Interval"
)
plt.title(f"Monthly Patient Intake with {forecast_steps}-Month Forecast")
plt.xlabel("Date")
plt.ylabel("Number of Patients")
plt.xticks(rotation=45, ha="right")
plt.legend()
plt.tight_layout()
plt.show()

"""Calculating our Residuals"""
residuals = sarimax_results.resid

"""Plotting our Residuals"""
plt.figure(figsize=(12,4))
plt.plot(residuals)
plt.title("Residuals over Time")
plt.show()

"""Plotting ACF and PCF of Residuals"""
plt.figure(figsize=(12,4))
plot_acf(residuals, lags=24)
plt.title("ACF of Residuals")
plt.show()
plt.figure(figsize=(12,4))
plot_pacf(residuals, lags=24, method='ywm')
plt.title("PACF of Residuals")
plt.show()

"""Ljung-Box test"""
lb_test = acorr_ljungbox(residuals, lags=[12], return_df=True)
print("\nLjung-Box test for residual autocorrelation:")
print(lb_test)

"""Printing the residuals"""
print("\nMean of residuals:", residuals.mean())

