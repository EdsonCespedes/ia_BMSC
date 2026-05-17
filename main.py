
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle
import numpy as np
from typing import Dict, Optional

app = FastAPI(title="bmsc ai risk engine")

needed_columns = [
    'client_id',
    'edad',
    'dias_mora',
    'score',
    'monto_original',
    'saldo_actual',
    'tipo_credito',
    'profesion',
    'ciudad',
    'estado',
    'fraude_flag'
]

df = pd.read_csv(
    'bmsc_clients_data.csv'
)[needed_columns]

df['edad'] = df['edad'].astype('int16')
df['dias_mora'] = df['dias_mora'].astype('int16')
df['score'] = df['score'].astype('int16')
df['fraude_flag'] = df['fraude_flag'].astype('int8')

with open('bmsc_xgboost_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('ordinal_encoder.pkl', 'rb') as f:
    encoder = pickle.load(f)

with open('feature_columns.pkl', 'rb') as f:
    features = pickle.load(f)

cat_cols = [
    'tipo_credito',
    'profesion',
    'ciudad',
    'estado'
]

class ProjectionRequest(BaseModel):
    filters: Optional[Dict] = None
    min_score: Optional[int] = None
    days_ahead: int = 30

@app.get("/health")
def health():
    return {
        "status": "ok",
        "clients": int(len(df))
    }

@app.post("/projections")
def project_portfolio(req: ProjectionRequest):

    data = df

    if req.filters:
        for k, v in req.filters.items():
            if k in data.columns:
                data = data[data[k] == v]

    if req.min_score is not None:
        data = data[data["score"] >= req.min_score]

    if len(data) == 0:
        return {
            "error": "no data after filters"
        }

    if len(data) > 2000:
        data = data.sample(2000, random_state=42)

    X = data[features].copy()

    X[cat_cols] = encoder.transform(X[cat_cols])

    preds = model.predict(X)

    pred_prob = float(np.mean(preds))

    projected_recovery = float(
        (
            data["saldo_actual"] *
            preds *
            (req.days_ahead / 30)
        ).sum()
    )

    total_debt = float(data["saldo_actual"].sum())

    recovery_rate = (
        projected_recovery / total_debt * 100
    ) if total_debt > 0 else 0

    return {
        "total_clients": int(len(data)),
        "total_debt": round(total_debt, 2),
        "avg_pred_prob": round(pred_prob, 4),
        "projected_recovery": round(projected_recovery, 2),
        "recovery_rate": round(recovery_rate, 2)
    }

@app.get("/client/{client_id}")
def get_client(client_id: str):

    client = df[df["client_id"] == client_id]

    if len(client) == 0:
        return {
            "error": "client not found"
        }

    client_data = client.iloc[0]

    X = client_data[features].to_frame().T

    X[cat_cols] = encoder.transform(X[cat_cols])

    pred = float(model.predict(X)[0])

    if pred >= 0.8:
        risk = "low"
    elif pred >= 0.6:
        risk = "medium"
    elif pred >= 0.3:
        risk = "high"
    else:
        risk = "critical"

    return {
        "client_id": client_data["client_id"],
        "score": int(client_data["score"]),
        "dias_mora": int(client_data["dias_mora"]),
        "pred_prob": round(pred, 4),
        "risk": risk,
        "recommendations": [
            "contactar en 24h",
            "evaluar refinanciamiento",
            "monitorear riesgo"
        ]
    }
