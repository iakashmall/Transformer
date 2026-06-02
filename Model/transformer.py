import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

# ── Config ────────────────────────────────────────────────
INPUT_LEN  = 168   # 7 days of hourly history (1 full week)
PRED_LEN   = 24    # predict next 24 hours
STRIDE     = 1     # sliding window step
MODEL_DIM  = 64    # N-space dimension (θ from the paper)
N_HEADS    = 4
N_LAYERS   = 2
D_FF       = 256
DROPOUT    = 0.2
 
 
BATCH_SIZE = 64
LR         = 0.001
EPOCHS     = 50

# Feature columns (contextual — known for future steps)
CONTEXT_COLS = [
    'Temperature_C', 'Humidity_%', 'WindSpeed_mps', 'Precipitation_mm',
    'HolidayFlag', 'Hour_sin', 'Hour_cos', 'DOW_sin', 'DOW_cos',
    'Month_sin', 'Month_cos',
    'Daily_PostDispatch_Load', 'Weekly_PreDispatch_Projection'
]
TARGET_COL = 'Power_Load_kW'
N_FEATURES = 1 + len(CONTEXT_COLS)  # load + contextual = 14

# ── Dataset ───────────────────────────────────────────────
class LoadDataset(Dataset):
    def __init__(self, data, input_len, pred_len, stride=1):
        self.X, self.y, self.ctx_future = [], [], []
        load   = data[TARGET_COL].values
        ctx    = data[CONTEXT_COLS].values

        for i in range(0, len(data) - input_len - pred_len + 1, stride):
            # Encoder input: [load + context] for past input_len steps
            load_in  = load[i : i + input_len].reshape(-1, 1)
            ctx_in   = ctx[i  : i + input_len]
            enc_input = np.concatenate([load_in, ctx_in], axis=1)  # (input_len, 14)

            # Decoder input: context for future pred_len steps (load is unknown)
            ctx_fut  = ctx[i + input_len : i + input_len + pred_len]  # (pred_len, 13)

            # Target: future load values
            target   = load[i + input_len : i + input_len + pred_len]

            self.X.append(enc_input)
            self.ctx_future.append(ctx_fut)
            self.y.append(target)

        self.X           = torch.FloatTensor(np.array(self.X))
        self.ctx_future  = torch.FloatTensor(np.array(self.ctx_future))
        self.y           = torch.FloatTensor(np.array(self.y))

    def __len__(self):  return len(self.X)
    def __getitem__(self, i): return self.X[i], self.ctx_future[i], self.y[i]


# ── N-Space Transformation (core paper innovation) ────────
class NSpaceTransform(nn.Module):
    def __init__(self, input_dim, model_dim):
        super().__init__()
        self.proj = nn.Linear(input_dim, model_dim)

    def forward(self, x):
        return self.proj(x)   # (B, seq, input_dim) → (B, seq, model_dim)


# ── Full Transformer Model ─────────────────────────────────
class LoadForecasterTransformer(nn.Module):
    def __init__(self, n_features, n_context, model_dim, n_heads,
                 n_layers, d_ff, pred_len, dropout):
        super().__init__()

        # N-Space transformation for encoder (load + context)
        self.enc_nspace = NSpaceTransform(n_features, model_dim)

        # N-Space transformation for decoder (context only for future)
        self.dec_nspace = NSpaceTransform(n_context, model_dim)

        # Positional encoding
        self.pos_enc = nn.Parameter(torch.zeros(1, 512, model_dim))

        # Transformer
        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            batch_first=True, activation='relu'
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=model_dim, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            batch_first=True, activation='relu'
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)

        # Output head: project back to load values
        self.output_head = nn.Linear(model_dim, 1)
        self.pred_len    = pred_len

    def forward(self, src, ctx_future):
        # src:        (B, input_len, n_features)
        # ctx_future: (B, pred_len,  n_context)

        # Encode past
        enc_in = self.enc_nspace(src)
        enc_in = enc_in + self.pos_enc[:, :enc_in.size(1), :]
        memory = self.encoder(enc_in)

        # Decode future using known contextual features
        dec_in = self.dec_nspace(ctx_future)
        dec_in = dec_in + self.pos_enc[:, :dec_in.size(1), :]
        out    = self.decoder(dec_in, memory)

        # Project to load prediction
        pred   = self.output_head(out).squeeze(-1)  # (B, pred_len)
        return pred


# ── Training Pipeline ─────────────────────────────────────
def train_transformer(df_clean):
    # Normalize
    scaler_load = StandardScaler()
    scaler_ctx  = StandardScaler()

    df_clean[TARGET_COL]    = scaler_load.fit_transform(df_clean[[TARGET_COL]])
    df_clean[CONTEXT_COLS]  = scaler_ctx.fit_transform(df_clean[CONTEXT_COLS])

    # Train / Val / Test split (70/10/20)
    n = len(df_clean)
    train_df = df_clean.iloc[:int(n * 0.7)]
    val_df   = df_clean.iloc[int(n * 0.7) : int(n * 0.8)]
    test_df  = df_clean.iloc[int(n * 0.8):]

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    train_ds = LoadDataset(train_df, INPUT_LEN, PRED_LEN)
    val_ds   = LoadDataset(val_df,   INPUT_LEN, PRED_LEN)
    test_ds  = LoadDataset(test_df,  INPUT_LEN, PRED_LEN)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    # Model
    model = LoadForecasterTransformer(
        n_features=N_FEATURES,
        n_context=len(CONTEXT_COLS),
        model_dim=MODEL_DIM,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        pred_len=PRED_LEN,
        dropout=DROPOUT
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=LR,
                                  betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, #verbose=True
    )
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(EPOCHS):
        # ── Train ──
        model.train()
        train_loss = 0
        for xb, ctx_b, yb in train_dl:
            pred = model(xb, ctx_b)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        # ── Validate ──
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for xb, ctx_b, yb in val_dl:
                pred = model(xb, ctx_b)
                val_loss += criterion(pred, yb).item()

        train_loss /= len(train_dl)
        val_loss   /= len(val_dl)
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_transformer.pt')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print("Early stopping.")
                break

    # ── Test ──
    model.load_state_dict(torch.load('best_transformer.pt'))
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, ctx_b, yb in test_dl:
            pred = model(xb, ctx_b)
            all_preds.append(pred.numpy())
            all_true.append(yb.numpy())

    preds = np.concatenate(all_preds)
    trues = np.concatenate(all_true)

    # Inverse transform
    preds_kw = scaler_load.inverse_transform(preds.reshape(-1, 1)).reshape(preds.shape)
    trues_kw = scaler_load.inverse_transform(trues.reshape(-1, 1)).reshape(trues.shape)

    # Metrics
    mae  = np.mean(np.abs(trues_kw - preds_kw))
    rmse = np.sqrt(np.mean((trues_kw - preds_kw) ** 2))
    mape = np.mean(np.abs((trues_kw - preds_kw) / trues_kw)) * 100

    print(f"\n{'='*40}")
    print(f"TEST RESULTS — L'Heureux Transformer")
    print(f"  MAE : {mae:.2f} kW")
    print(f"  RMSE: {rmse:.2f} kW")
    print(f"  MAPE: {mape:.2f}%")
    print(f"{'='*40}")

    return model, scaler_load, preds_kw, trues_kw

