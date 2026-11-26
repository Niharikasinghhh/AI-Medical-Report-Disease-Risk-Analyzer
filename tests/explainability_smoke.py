
import sys, pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.model_registry import load_model
from src.explainability.explainer import explain_prediction
for name,short in [("diabetes_risk","diabetes"),("heart_disease_risk","heart"),("anemia_risk","anemia"),("kidney_disease_risk","kidney"),("liver_disease_risk","liver")]:
    m=load_model(name)
    df=pd.read_csv(ROOT/"datasets"/f"{short}.csv")
    vals={f:float(pd.to_numeric(df[f],errors="coerce").median()) for f in m.features}
    c=explain_prediction(m,vals)
    print(name, len(c), sorted(set(x.method for x in c)))
