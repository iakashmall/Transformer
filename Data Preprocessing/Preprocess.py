import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Loading data
df = pd.read_csv('PowerLoad_Dataset.csv')
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)

print(f"Original shape: {df.shape}")
print(f"Date range: {df['Timestamp'].min()} → {df['Timestamp'].max()}")

# Setting timestamp as index
df = df.set_index('Timestamp')

# Reindexing to complete hourly grid 
full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq='1h'
)
df_hourly = df.reindex(full_index)
print(f"\nAfter reindex to hourly grid: {df_hourly.shape}")
print(f"Missing values introduced: {df_hourly.isnull().sum().sum()}")

#Filling the gaps 
#For Power load kw using time based interpolation (bet for load data)
# For Power_Load_kW — use time-based interpolation (best for load data)
df_hourly['Power_Load_kW'] = df_hourly['Power_Load_kW'].interpolate(
    method='time', limit=6   # don't fill gaps > 6 hours (too unreliable)
)

# For weather features — forward fill is fine (weather changes slowly)
weather_cols = ['Temperature_C', 'Humidity_%', 'WindSpeed_mps', 'Precipitation_mm']
df_hourly[weather_cols] = df_hourly[weather_cols].ffill(limit=6)

# For categorical/pre-computed features — forward fill
df_hourly['DayOfWeek'] = df_hourly.index.dayofweek + 1  # recompute from index
df_hourly['HolidayFlag'] = df_hourly['HolidayFlag'].fillna(0)
df_hourly['Daily_PostDispatch_Load'] = df_hourly['Daily_PostDispatch_Load'].ffill()
df_hourly['Weekly_PreDispatch_Projection'] = df_hourly['Weekly_PreDispatch_Projection'].ffill()

# Drop any remaining NaN rows (large gaps we refused to fill)
df_hourly = df_hourly.dropna()
print(f"\nFinal shape after filling: {df_hourly.shape}")
print(f"Remaining nulls: {df_hourly.isnull().sum().sum()}")

#Adding time based features 
df_hourly = df_hourly.reset_index().rename(columns={'index': 'Timestamp'})

# These help both models understand periodicity
df_hourly['Hour']        = df_hourly['Timestamp'].dt.hour
df_hourly['DayOfWeek']   = df_hourly['Timestamp'].dt.dayofweek + 1
df_hourly['Month']       = df_hourly['Timestamp'].dt.month
df_hourly['IsWeekend']   = (df_hourly['DayOfWeek'] >= 6).astype(int)

# Cyclical encoding — tells model that hour 23 and hour 0 are close
df_hourly['Hour_sin']  = np.sin(2 * np.pi * df_hourly['Hour'] / 24)
df_hourly['Hour_cos']  = np.cos(2 * np.pi * df_hourly['Hour'] / 24)
df_hourly['DOW_sin']   = np.sin(2 * np.pi * df_hourly['DayOfWeek'] / 7)
df_hourly['DOW_cos']   = np.cos(2 * np.pi * df_hourly['DayOfWeek'] / 7)
df_hourly['Month_sin'] = np.sin(2 * np.pi * df_hourly['Month'] / 12)
df_hourly['Month_cos'] = np.cos(2 * np.pi * df_hourly['Month'] / 12)

# Save the cleaned file
df_hourly.to_csv('PowerLoad_clean.csv', index=False)
print("Saved: PowerLoad_clean.csv")
print(df_hourly.shape)
print(df_hourly.head(3))