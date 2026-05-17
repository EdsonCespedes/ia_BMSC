
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle
import numpy as np
from typing import Dict, Optional

app = FastAPI(title="bmsc ai risk engine")

df = pd.read_pickle('bmsc_clients_data.pkl')

model = pickle.load(open('bmsc_xgboost_model.pkl', 'rb'))
encoder = pickle.load(open('ordinal_encoder.pkl', 'rb'))
features = pickle.load(open('feature_columns.pkl', 'rb'))


# request schema
class ProjectionRequest(BaseModel):
    filters: Optional[Dict] = None
    min_score: Optional[int] = None
    days_ahead: int = 30


# health check
@app.get("/health")
def health():
    return {
        "status": "ok",
        "clients": len(df)
    }


# projection endpoint
@app.post("/projections")
def project_portfolio(req: ProjectionRequest):

    data = df.copy()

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

    X = data[features].copy()

    cat_cols = ['tipo_credito', 'profesion', 'ciudad', 'estado']

    X[cat_cols] = encoder.transform(X[cat_cols])

    preds = model.predict(X)

    data["pred_prob"] = preds

    data["projected_recovery"] = (
        data["saldo_actual"] * data["pred_prob"] * (req.days_ahead / 30)
    )

    total_debt = float(data["saldo_actual"].sum())
    projected = float(data["projected_recovery"].sum())

    return {
        "total_clients": int(len(data)),
        "total_debt": round(total_debt, 2),
        "avg_pred_prob": round(float(np.mean(preds)), 4),
        "projected_recovery": round(projected, 2),
        "recovery_rate": round((projected / total_debt) * 100, 2)
    }


# client endpoint
@app.get("/client/{client_id}")
def get_client(client_id: str):

    client = df[df["client_id"] == client_id]

    if len(client) == 0:
        return {"error": "client not found"}

    client = client.iloc[0].to_dict()

    return {
        "client": client,
        "recommendations": [
            "contactar en 24h",
            "ofrecer refinanciamiento",
            "alto riesgo si no paga"
        ]
    }