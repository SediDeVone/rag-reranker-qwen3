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

        # Ensure padding is defined for batched inputs
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            if getattr(self.tokenizer, "eos_token_id", None) is not None:
                # Prefer EOS as pad for decoder-only models
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
                self.model.config.pad_token_id = self.tokenizer.eos_token_id
            elif getattr(self.tokenizer, "sep_token_id", None) is not None:
                # Fallback to SEP for encoder-style models
                self.tokenizer.pad_token = self.tokenizer.sep_token
                self.tokenizer.pad_token_id = self.tokenizer.sep_token_id
                self.model.config.pad_token_id = self.tokenizer.sep_token_id
            else:
                # Last resort: add a new [PAD] token and resize embeddings
                self.tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                self.model.resize_token_embeddings(len(self.tokenizer))
                # After adding, tokenizer.pad_token_id is set; mirror to model config
                self.model.config.pad_token_id = self.tokenizer.pad_token_id

        # Right-padding is typical for decoder-only models
        self.tokenizer.padding_side = "right"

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

        def _scores_from_logits(logits: "torch.Tensor"):
            if logits.dim() == 2 and logits.size(1) == 1:
                s = logits.squeeze(1)
                if self.return_prob:
                    s = torch.sigmoid(s)
            elif logits.dim() == 2 and logits.size(1) >= 2:
                if self.return_prob:
                    probs = torch.softmax(logits, dim=1)
                    s = probs[:, self.pos_class]
                else:
                    s = logits[:, self.pos_class]
            else:
                s = logits.view(-1)
            return s

        with torch.no_grad():
            # If tokenizer still has no pad token id, avoid batching to prevent padding errors
            if getattr(self.tokenizer, "pad_token_id", None) is None:
                scores_list = []
                for q, p in pairs:
                    enc = self.tokenizer(
                        [q], [p],
                        padding=False,
                        truncation=True,
                        max_length=max_len if (isinstance(max_len, int) and max_len < 10_000) else 1024,
                        return_tensors="pt",
                    ).to(self.device)
                    out = self.model(**enc)
                    s = _scores_from_logits(out.logits)
                    scores_list.append(float(s.detach().float().cpu().view(-1)[0]))
                return scores_list

            # Normal batched path with explicit longest padding; if this still fails due to tokenizer quirks,
            # fall back to safe unbatched scoring to guarantee progress.
            try:
                enc = self.tokenizer(
                    qs, ps,
                    padding="longest",
                    truncation=True,
                    max_length=max_len if (isinstance(max_len, int) and max_len < 10_000) else 1024,
                    return_tensors="pt",
                ).to(self.device)
                outputs = self.model(**enc)
                scores = _scores_from_logits(outputs.logits)
                return scores.detach().float().cpu().tolist()
            except Exception as e:
                msg = str(e).lower()
                # Fallback for any padding-related failure or unexpected tokenizer errors
                if ("no padding token" in msg) or ("cannot handle batch sizes" in msg) or ("padding" in msg):
                    scores_list = []
                    for q, p in pairs:
                        enc = self.tokenizer(
                            [q], [p],
                            padding=False,
                            truncation=True,
                            max_length=max_len if (isinstance(max_len, int) and max_len < 10_000) else 1024,
                            return_tensors="pt",
                        ).to(self.device)
                        out = self.model(**enc)
                        s = _scores_from_logits(out.logits)
                        scores_list.append(float(s.detach().float().cpu().view(-1)[0]))
                    return scores_list
                raise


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
    tok = getattr(model, "tokenizer", None) if model is not None else None
    return {
        "status": "ok" if model is not None else "error",
        "model_loaded": model is not None,
        "error": model_load_error if model is None else None,
        "model_id": getattr(settings, "TORCH_RERANKER_MODEL_ID", None),
        "device": getattr(settings, "TORCH_DEVICE", None),
        "tokenizer": {
            "has_pad_token": (getattr(tok, "pad_token_id", None) is not None) if tok else None,
            "pad_token": getattr(tok, "pad_token", None) if tok else None,
            "pad_token_id": getattr(tok, "pad_token_id", None) if tok else None,
            "eos_token_id": getattr(tok, "eos_token_id", None) if tok else None,
            "sep_token_id": getattr(tok, "sep_token_id", None) if tok else None,
            "padding_side": getattr(tok, "padding_side", None) if tok else None,
        },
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