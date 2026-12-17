"""Train, evaluate and persist models with a chronological holdout."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dataset import FEATURES, LAGS, generate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"

def train():
    OUT.mkdir(exist_ok=True)
    df = generate()
    split = int(len(df)*0.75)
    tr, te = df.iloc[:split], df.iloc[split:]
    xtr, xte = tr[FEATURES].to_numpy(), te[FEATURES].to_numpy()
    ytr, yte = tr.synthetic_anomaly.to_numpy(), te.synthetic_anomaly.to_numpy()
    iso = IsolationForest(n_estimators=120, contamination=0.03, random_state=42, n_jobs=1)
    iso.fit(xtr[ytr == 0])
    rf = RandomForestClassifier(n_estimators=120, max_depth=8, class_weight="balanced", random_state=42, n_jobs=1)
    rf.fit(xtr, ytr)
    iso_pred = (iso.predict(xte) == -1).astype(int)
    rf_pred = rf.predict(xte)
    # Predict next CPU sample from six preceding CPU samples; target time defines split.
    cpu = df.cpu_pct.to_numpy()
    X = np.array([cpu[i-LAGS:i] for i in range(LAGS,len(cpu))])
    y = cpu[LAGS:]
    train_mask = np.arange(LAGS,len(cpu)) < split
    forecast = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,16), max_iter=500, random_state=42, early_stopping=False)), transformer=StandardScaler())
    forecast.fit(X[train_mask], y[train_mask])
    pred = np.clip(forecast.predict(X[~train_mask]),0,100)
    baseline = X[~train_mask,-1]
    def scores(actual,predicted):
        return {"mae":float(mean_absolute_error(actual,predicted)), "rmse":float(np.sqrt(mean_squared_error(actual,predicted)))}
    results = {
        "data_source":"Reproducible synthetic telemetry; not validated on real infrastructure incidents.",
        "rows":len(df),"train_rows":len(tr),"test_rows":len(te),"split":"Chronological 75/25",
        "isolation_forest":classification_report(yte,iso_pred,output_dict=True,zero_division=0),
        "random_forest":classification_report(yte,rf_pred,output_dict=True,zero_division=0),
        "random_forest_roc_auc":float(roc_auc_score(yte,rf.predict_proba(xte)[:,1])),
        "cpu_forecast_mlp":scores(y[~train_mask],pred),
        "persistence_baseline":scores(y[~train_mask],baseline),
    }
    joblib.dump({"isolation_forest":iso,"random_forest":rf,"forecast":forecast,"features":FEATURES},OUT/"models.joblib")
    df.to_csv(OUT/"telemetry.csv",index=False)
    (OUT/"metrics.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
    return results

if __name__=="__main__":
    train()
