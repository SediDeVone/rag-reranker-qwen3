from fastapi import FastAPI, HTTPException, Request, Query
from typing import List, Any
#  fastapi run .\app\main.py --port 6062

# Optional Torch/Transformers fallback for reranking when GGUF cannot be loaded
try:
    import torch  # type: ignore
    from transformers import AutoTokenizer, AutoModelForSequenceClassification  # type: ignore
except Exception:
    torch = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    AutoModelForSequenceClassification = None  # type: ignore

app = FastAPI()

from config import settings

# Torch reranker settings are centralized in config.py


class TorchCrossEncoder:
    def __init__(self, model_id: str, device: str = "cpu", return_prob: bool = True, pos_class: int = 1):
        if AutoTokenizer is None or AutoModelForSequenceClassification is None or (torch is None):
            raise RuntimeError("Torch/transformers not available for fallback reranker.")
        # Use default HF cache locations; avoid OS-specific hardcodes
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.eval()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.return_prob = return_prob
        self.pos_class = pos_class

    def score(self, pairs: list[tuple[str, str]]):
        if torch is None:
            raise RuntimeError("Torch not available")
        qs = [q for q, _ in pairs]
        ps = [p for _, p in pairs]
        max_len = getattr(self.tokenizer, "model_max_length", None)
        with torch.no_grad():
            enc = self.tokenizer(
                qs, ps,
                padding=True,
                truncation=True,
                max_length=max_len if (isinstance(max_len, int) and max_len < 10_000) else 1024,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**enc)
            logits = outputs.logits
            # Handle (B,1) and (B,>=2) consistently; optional normalization
            if logits.dim() == 2 and logits.size(1) == 1:
                scores = logits.squeeze(1)
                if self.return_prob:
                    scores = torch.sigmoid(scores)
            elif logits.dim() == 2 and logits.size(1) >= 2:
                if self.return_prob:
                    probs = torch.softmax(logits, dim=1)
                    scores = probs[:, self.pos_class]
                else:
                    scores = logits[:, self.pos_class]
            else:
                scores = logits.view(-1)
            return scores.detach().float().cpu().tolist()


# Load model at startup (Torch only)
try:
    model = TorchCrossEncoder(settings.TORCH_RERANKER_MODEL_ID, settings.TORCH_DEVICE)
    model_load_error = ""
except Exception as e:
    model = None
    model_load_error = f"Torch reranker load failed: {e}"

# Optional API Key
API_KEY = settings.RERANK_API_KEY


@app.get("/health")
async def health():
    return {
        "status": "ok" if model is not None else "error",
        "model_loaded": model is not None,
        "error": model_load_error if model is None else None,
    }


@app.post("/rerank")
async def rerank(req: Request, top_k: int | None = Query(default=None, gt=0), return_indices: bool = Query(default=True)):
    # Validate API key
    if API_KEY:
        header_key = req.headers.get("X-API-Key")
        if header_key != API_KEY:
            raise HTTPException(status_code=403, detail="Unauthorized")

    if model is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded: {model_load_error}")

    try:
        data = await req.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    query = data.get("query")
    passages = data.get("passages", [])

    if not isinstance(query, str) or not query.strip():
        raise HTTPException(status_code=400, detail="Field 'query' must be a non-empty string")
    if not isinstance(passages, list) or not passages or not all(isinstance(p, str) for p in passages):
        raise HTTPException(status_code=400, detail="Field 'passages' must be a non-empty list of strings")

    pairs = [(query, p) for p in passages]

    # Score using available method on the model
    try:
        if hasattr(model, "score"):
            scores: Any = model.score(pairs)  # type: ignore[attr-defined]
        elif hasattr(model, "predict"):
            scores = model.predict(pairs)  # type: ignore[attr-defined]
        elif callable(model):
            scores = model(pairs)  # last resort; may not work
        else:
            raise HTTPException(status_code=501, detail="Loaded model does not support reranking (no score/predict)")

        # Normalize to a list of Python floats
        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        if isinstance(scores, dict) and "scores" in scores:
            scores = scores["scores"]
        if isinstance(scores, list) and scores and isinstance(scores[0], dict) and "score" in scores[0]:
            scores = [d.get("score") for d in scores]
        if not isinstance(scores, list):
            raise ValueError("Unexpected scores type returned by model")
        scores = [float(s) for s in scores]

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {e}")

    # Rank while preserving original indices
    ranked = sorted(list(enumerate(passages)), key=lambda t: scores[t[0]], reverse=True)
    if top_k is not None:
        ranked = ranked[:top_k]

    results = []
    for idx, p in ranked:
        item = {"text": p, "score": float(scores[idx])}
        if return_indices:
            item["index"] = idx
        results.append(item)

    return {"results": results}