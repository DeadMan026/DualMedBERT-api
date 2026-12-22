import traceback
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from xgboost import XGBClassifier

REPO = "souvik-nlp/DualMedBert"
TEMP = 0.9096  # from temperature_scaler.json
torch.set_num_threads(1)

app = FastAPI(title="DualMedBERT API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # later: put your website's address here instead of "*"
    allow_methods=["*"],
    allow_headers=["*"],
)

# loading everything once at startup
tokenizer = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForSequenceClassification.from_pretrained(REPO, trust_remote_code=True).eval()
PRETTY = {"ibromyalgia": "Fibromyalgia", "gerd": "GERD", "hiv infection": "HIV Infection"}

def pretty(label: str) -> str:
    return PRETTY.get(label.lower(), label.title())

id2label = {int(k): pretty(v) for k, v in model.config.id2label.items()}
cal = XGBClassifier()
cal.load_model(hf_hub_download(REPO, "xgb_calibrator.json"))


def engineer_features(probs, logits):
    probs = np.atleast_2d(probs).astype(np.float32)
    logits = np.atleast_2d(logits).astype(np.float32)
    C = probs.shape[1]
    sp = np.sort(probs, axis=1)[:, ::-1]
    max_prob = sp[:, 0]
    ent = -(probs * np.log(np.clip(probs, 1e-9, 1.0))).sum(axis=1)
    ent_n = ent / np.log(C)
    gap = sp[:, 0] - sp[:, 1]
    top3 = sp[:, :3].sum(axis=1)
    t2 = np.partition(logits, -2, axis=1)[:, -2:]
    margin = t2.max(axis=1) - t2.min(axis=1)
    return np.column_stack([probs, max_prob, ent, ent_n, gap, top3, margin,
                            max_prob * (1 - ent_n), margin * (1 - ent_n), max_prob ** 2])


class Query(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify")
def classify(q: Query):
    text = q.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="empty text")
    if len(text) > 4000:
        raise HTTPException(status_code=400, detail="text too long (max 4000 characters)")
    try:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        enc.pop("token_type_ids", None)
        with torch.no_grad():
            raw = model(**enc).logits.float()
        probs = F.softmax(raw / TEMP, dim=-1)
        top_p, top_i = torch.topk(probs[0], 3)
        top = [{"label": id2label[int(i)], "prob": round(float(p), 4)} for p, i in zip(top_p, top_i)]
        trust = None
        try:  # calibrator was trained on tempered probs + RAW logits
            trust = round(float(cal.predict_proba(engineer_features(probs.numpy(), raw.numpy()))[0, 1]), 3)
        except Exception:
            traceback.print_exc()
        return {"top": top, "trust": trust}
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="model error")
