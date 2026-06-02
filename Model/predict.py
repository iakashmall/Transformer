import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from transformer import train_transformer

# ====================================================
# LOAD PREPROCESSED DATA
# ====================================================

df_clean = pd.read_csv("PowerLoad_clean.csv")

print("Dataset Loaded")
print(df_clean.shape)

# ====================================================
# TRAIN MODEL
# ====================================================

model, scaler_load, preds_kw, trues_kw = train_transformer(df_clean)

# ====================================================
# SHOW PREDICTIONS
# ====================================================

print("\nFirst 24 Predicted Values:")

print(preds_kw[0])

print("\nFirst 24 Actual Values:")

print(trues_kw[0])

# ====================================================
# SAVE FORECASTS
# ====================================================

forecast_df = pd.DataFrame({
    "Actual": trues_kw.flatten(),
    "Predicted": preds_kw.flatten()
})

forecast_df.to_csv(
    "transformer_predictions.csv",
    index=False
)

print("\nSaved predictions → transformer_predictions.csv")

# ====================================================
# PLOT
# ====================================================
N = 200
plt.figure(figsize=(15,6))
plt.plot(
    trues_kw.flatten()[:N],
    label="Actual"
)
plt.plot(
    preds_kw.flatten()[:N],
    label="Predicted"
)
plt.title(
    "L'Heureux Transformer Forecast"
)
plt.xlabel("Hour")
plt.ylabel("Power Load (kW)")
plt.legend()
plt.grid(True)
plt.show()