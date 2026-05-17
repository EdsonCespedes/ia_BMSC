from fastapi import FastAPI, Body
from pydantic import BaseModel
import pandas as pd
import pickle
import numpy as np
from typing import List, Dict, Optional

app = FastAPI(title="BMSC Escudo Financiero - AI Projections")

# Cargar todo
df = pd.read_pickle('bmsc_clients_data.pkl')
with open('bmsc_xgboost_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('label_encoders.pkl', 'rb') as f:
    le_dict = pickle.load(f)

class ProjectionRequest(BaseModel):
    filters: Optional[Dict] = None
    days_ahead: int = 30
    min_score: Optional[int] = None
    target_collection: Optional[float] = None

@app.get("/health")
def health():
    return {"status": "ok", "total_clients": len(df)}

@app.post("/projections")
def project_portfolio(req: ProjectionRequest):
    filtered = df.copy()
    
    if req.filters:
        for k, v in req.filters.items():
            if k in filtered.columns:
                filtered = filtered[filtered[k] == v]
    
    if req.min_score:
        filtered = filtered[filtered['score'] >= req.min_score]
    
    # Predicción con modelo real
    X_pred = filtered[['edad', 'dias_mora', 'score', 'monto_original', 'saldo_actual',
                       'tipo_credito', 'profesion', 'ciudad', 'estado', 'fraude_flag']].copy()
    
    for col, le in le_dict.items():
        if col in X_pred.columns:
            X_pred[col] = le.transform(X_pred[col].astype(str))
    
    filtered['pred_prob'] = model.predict(X_pred)
    filtered['projected_recovery'] = filtered['saldo_actual'] * filtered['pred_prob'] * (req.days_ahead / 30)
    
    return {
        "total_clients": len(filtered),
        "total_debt": round(float(filtered['saldo_actual'].sum()), 2),
        "avg_pred_prob": round(float(filtered['pred_prob'].mean()), 4),
        "projected_recovery": round(float(filtered['projected_recovery'].sum()), 2),
        "recovery_rate": round(float(filtered['projected_recovery'].sum() / filtered['saldo_actual'].sum() * 100), 2)
    }

@app.get("/client/{client_id}")
def get_client(client_id: str, days_ahead: int = 30):
    client = df[df['client_id'] == client_id].iloc[0].to_dict()
    return {"client": client, "recommendations": ["Sugerencia IA 1", "Sugerencia IA 2"]}
