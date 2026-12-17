"""Train a CPU LSTM on real, five-minute AWS CloudWatch measurements from NAB."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
LOOKBACK = 12
SOURCE = "https://github.com/numenta/NAB/blob/master/data/realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv"

class CPUForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 16, batch_first=True)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        states, _ = self.lstm(x)
        return self.head(states[:, -1, :]).squeeze(-1)

def load_series():
    df = pd.read_csv(ROOT / "ec2_cpu_utilization_24ae8d.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    df["value"] = pd.to_numeric(df["value"], errors="raise")
    df = df.sort_values("timestamp").reset_index(drop=True)
    if df["timestamp"].duplicated().any() or not df["timestamp"].diff().dropna().eq(pd.Timedelta(minutes=5)).all():
        raise ValueError("Expected a complete, unique five-minute series.")
    if not np.isfinite(df.value).all() or not df.value.between(0, 100).all():
        raise ValueError("Invalid CPU utilization measurements")
    return df

def windows(values, mean, std):
    x = np.array([(values[i-LOOKBACK:i] - mean)/std for i in range(LOOKBACK, len(values))], dtype=np.float32)
    y = np.array((values[LOOKBACK:]-mean)/std, dtype=np.float32)
    return torch.from_numpy(x[..., None]), torch.from_numpy(y)

def score(y, p):
    return {"mae":float(mean_absolute_error(y,p)), "rmse":float(np.sqrt(mean_squared_error(y,p)))}

def train():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    df = load_series()
    values = df.value.to_numpy()
    tr_end, val_end = int(.70*len(values)), int(.85*len(values))
    mean = float(values[:tr_end].mean())
    std = max(float(values[:tr_end].std()), 1e-6)
    X, y = windows(values, mean, std)
    indices = np.arange(LOOKBACK, len(values))
    tr = indices < tr_end
    val = (indices >= tr_end) & (indices < val_end)
    test = indices >= val_end
    m = CPUForecaster()
    optimizer = torch.optim.Adam(m.parameters(), lr=.003)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(X[tr], y[tr]), batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(42))
    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(30):
        m.train()
        for a,b in loader:
            optimizer.zero_grad()
            loss = loss_fn(m(a), b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            optimizer.step()
        m.eval()
        with torch.no_grad():
            vl = loss_fn(m(X[val]), y[val]).item()
        if vl < best_loss - 1e-6:
            best_loss = vl
            best_state = {k:v.detach().clone() for k,v in m.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale == 5: break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        p = np.clip(m(X[test]).numpy()*std+mean, 0, 100)
    actual = values[indices[test]]
    persistence = values[indices[test]-1]
    result = {"source":SOURCE,"rows":len(df),"lookback":LOOKBACK,"cadence_minutes":5,
              "train_targets":int(tr.sum()),"validation_targets":int(val.sum()),"test_targets":int(test.sum()),
              "lstm":score(actual,p),"persistence_baseline":score(actual,persistence),
              "note":"One-step forecasting on one historical CPU trace, not failure prediction. Rolling test inputs use observed preceding values."}
    OUT.mkdir(exist_ok=True)
    torch.save({"state":best_state,"mean":mean,"std":std}, OUT/"cpu_lstm.pt")
    (OUT/"real_metrics.json").write_text(json.dumps(result,indent=2))
    np.save(OUT/"cpu_reference.npy",values[:tr_end])
    print(json.dumps(result,indent=2))
    return result

def predict_cpu(history):
    checkpoint = torch.load(OUT/"cpu_lstm.pt", map_location="cpu", weights_only=True)
    net = CPUForecaster()
    net.load_state_dict(checkpoint["state"])
    net.eval()
    x = (np.asarray(history,dtype=np.float32)-checkpoint["mean"])/checkpoint["std"]
    with torch.no_grad():
        y = net(torch.from_numpy(x.reshape(1,LOOKBACK,1))).item()
    return float(np.clip(y*checkpoint["std"]+checkpoint["mean"],0,100))

if __name__ == "__main__":
    train()
