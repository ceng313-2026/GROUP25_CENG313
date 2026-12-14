"""Models (baselines + fine-tuned transformer) and their training / evaluation.

Every model follows a tiny common interface:

    model.fit(df, y)            # df: DataFrame with prompt/response_a/response_b
    model.predict_proba(df)     # -> P(winner == model_b), shape (n,)
    model.predict(df)           # -> 0 (model_a) / 1 (model_b)
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import HandcraftedFeatureExtractor, encode_pairs, hashed_char_counts, swap_ab


class BaseModel:
    name = "base"

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= 0.5).astype(int)


class MajorityClassBaseline(BaseModel):
    """Always predicts the most frequent class of the training set."""

    name = "Majority class"

    def fit(self, df, y):
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, df):
        return np.full(len(df), self.p_)


class LengthHeuristicBaseline(BaseModel):
    """Rule: the longer response wins (exploits verbosity bias). No learning."""

    name = "Longer response wins"

    def fit(self, df, y):
        return self

    def predict_proba(self, df):
        la = df["response_a"].str.len().to_numpy()
        lb = df["response_b"].str.len().to_numpy()
        return np.where(lb > la, 1.0, np.where(lb < la, 0.0, 0.5))


class FeatureModelBaseline(BaseModel):
    """Handcrafted features + a tabular model (``logreg`` or ``lgbm``).

    ``precomputed``: optional feature DataFrame (from :class:`HandcraftedFeatureExtractor`)
    indexed by the competition ``id``; avoids recomputing features in every CV fold.
    """

    def __init__(
        self,
        model: str = "lgbm",
        params: Optional[dict] = None,
        random_state: int = 42,
        precomputed: Optional[pd.DataFrame] = None,
    ):
        self.model = model
        self.params = params or {}
        self.random_state = random_state
        self.precomputed = precomputed
        self.extractor = HandcraftedFeatureExtractor()
        self.name = {"lgbm": "Handcrafted + LightGBM", "logreg": "Handcrafted + LogReg"}[model]

    def _build(self):
        if self.model == "logreg":
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(C=self.params.get("C", 1.0), max_iter=2000),
            )
        import lightgbm as lgb

        default = dict(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=self.random_state,
            verbose=-1,
        )
        default.update(self.params)
        return lgb.LGBMClassifier(**default)

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Reuse features computed once for the whole training set (saves time in CV).
        # ``precomputed`` is indexed by the competition ``id`` (never by row position,
        # otherwise test rows 0,1,2 would silently get train rows' features).
        if self.precomputed is not None:
            ids = pd.Index(df["id"].astype(str))
            if ids.isin(self.precomputed.index).all():
                return self.precomputed.loc[ids]
        return self.extractor.transform(df)

    def fit(self, df, y):
        X = self.features(df)
        self.clf_ = self._build()
        self.clf_.fit(X, y)
        self.feature_names_ = list(X.columns)
        return self

    def predict_proba(self, df):
        return self.clf_.predict_proba(self.features(df))[:, 1]

    def feature_importance(self) -> pd.Series:
        if self.model == "lgbm":
            imp = self.clf_.booster_.feature_importance(importance_type="gain")
        else:
            imp = np.abs(self.clf_[-1].coef_[0])
        return pd.Series(imp, index=self.feature_names_).sort_values(ascending=False)


class TfidfDiffBaseline(BaseModel):
    """Character n-gram TF-IDF (language agnostic) + Logistic Regression.

    Responses are turned into hashed char n-gram counts, re-weighted with TF-IDF
    (IDF fitted on the training fold only) and the model sees ``tfidf(A) - tfidf(B)``,
    i.e. which content makes a response *more* preferable than the other one.
    Training uses A/B swap augmentation ((A-B, y) and (B-A, 1-y)) so the model is symmetric.

    ``precomputed`` can be ``(counts_a, counts_b, ids)`` from :func:`hashed_char_counts`
    for the full training set; rows are then looked up by the ``id`` column (fast CV).
    """

    name = "Char TF-IDF diff + LogReg"

    def __init__(self, C: float = 1.0, ngram_range=(2, 4), max_chars: int = 2000, precomputed=None):
        self.C = C
        self.ngram_range = ngram_range
        self.max_chars = max_chars
        self.precomputed = precomputed

    def _counts(self, df):
        if self.precomputed is not None:
            ca, cb, ids = self.precomputed
            pos = pd.Index(pd.Series(ids).astype(str)).get_indexer(df["id"].astype(str))
            if (pos >= 0).all():
                return ca[pos], cb[pos]
        kw = dict(ngram_range=self.ngram_range, max_chars=self.max_chars)
        return hashed_char_counts(df["response_a"], **kw), hashed_char_counts(df["response_b"], **kw)

    def _matrix(self, df):
        ca, cb = self._counts(df)
        return (self.tfidf_.transform(ca) - self.tfidf_.transform(cb)).tocsr()

    def fit(self, df, y):
        ca, cb = self._counts(df)
        self.tfidf_ = TfidfTransformer(sublinear_tf=True).fit(sp.vstack([ca, cb]))
        X = (self.tfidf_.transform(ca) - self.tfidf_.transform(cb)).tocsr()
        X_aug = sp.vstack([X, -X]).tocsr()
        y_aug = np.concatenate([y, 1 - y])
        self.clf_ = LogisticRegression(C=self.C, max_iter=1000, solver="lbfgs")
        self.clf_.fit(X_aug, y_aug)
        return self

    def predict_proba(self, df):
        return self.clf_.predict_proba(self._matrix(df))[:, 1]


# ----------------------------------------------------------------------------
# Fine-tuned transformer (Assignment 2)
# ----------------------------------------------------------------------------

class TransformerClassifier(BaseModel):
    """Cross-encoder: ``[prompt, response_a, response_b]`` -> P(model_b wins).

    * any Hugging Face model with a sequence-classification head (mDeBERTa, Qwen, ...)
    * optional LoRA adapters (``lora_r > 0``) so that ~1-2B parameter LLMs fit on a 12 GB GPU
    * A/B swap augmentation: every training battle is also used with A and B exchanged
      (and the label flipped) -> the model cannot learn a position bias
    * test-time augmentation: ``p = (p(A,B) + 1 - p(B,A)) / 2``

    torch / transformers / peft are imported lazily, so the baselines work without them.
    """

    def __init__(
        self,
        model_name: str = "microsoft/mdeberta-v3-base",
        max_length: int = 1024,
        prompt_max: int = 256,
        lr: float = 2e-5,
        epochs: float = 1.0,
        batch_size: int = 4,
        grad_accum: int = 4,
        warmup: float = 0.05,
        weight_decay: float = 0.01,
        lora_r: int = 0,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        swap_aug: bool = True,
        tta: bool = True,
        grad_checkpointing: bool = False,
        eval_batch_size: int = 16,
        seed: int = 42,
        verbose: bool = True,
        name: Optional[str] = None,
    ):
        self.model_name = model_name
        self.max_length, self.prompt_max = max_length, prompt_max
        self.lr, self.epochs, self.batch_size, self.grad_accum = lr, epochs, batch_size, grad_accum
        self.warmup, self.weight_decay = warmup, weight_decay
        self.lora_r, self.lora_alpha, self.lora_dropout = lora_r, lora_alpha, lora_dropout
        self.swap_aug, self.tta, self.grad_checkpointing = swap_aug, tta, grad_checkpointing
        self.eval_batch_size, self.seed, self.verbose = eval_batch_size, seed, verbose
        self.name = name or model_name.split("/")[-1] + (" + LoRA" if lora_r else "")
        self.history_: List[Dict] = []

    # -- helpers ------------------------------------------------------------
    def _device(self):
        import torch
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _half_dtype(self):
        """bf16 on Ampere+ GPUs (e.g. RTX 4080); fp16 on older ones (Kaggle T4 has no bf16)."""
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            return torch.bfloat16
        return torch.float16

    def _build(self, path: Optional[str] = None):
        """Create the model (``path=None``) or load a saved one (``save()`` output)."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        # LoRA does not change the tokenizer -> take it from the base model (works with any
        # transformers version, e.g. the older one on Kaggle)
        self.tokenizer_ = AutoTokenizer.from_pretrained(self.model_name if self.lora_r else (path or self.model_name))
        if self.tokenizer_.pad_token is None:
            self.tokenizer_.pad_token = self.tokenizer_.eos_token
        import transformers
        from packaging.version import Version

        dtype = self._half_dtype() if self.lora_r else torch.float32
        # LoRA: the base weights always come from model_name, the adapter from path
        base = self.model_name if self.lora_r else (path or self.model_name)
        if Version(transformers.__version__) >= Version("4.56"):
            # use_kernels=False: no optional hub kernels (they need triton, which is missing on Windows)
            kw = dict(dtype=dtype, use_kernels=False)
        else:                                      # older transformers (e.g. on Kaggle)
            kw = dict(torch_dtype=dtype)
        model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=2, **kw)
        model.config.pad_token_id = self.tokenizer_.pad_token_id
        if self.lora_r:
            from peft import LoraConfig, PeftModel, get_peft_model
            if path:
                model = PeftModel.from_pretrained(model, path)
            else:
                cfg = LoraConfig(task_type="SEQ_CLS", r=self.lora_r, lora_alpha=self.lora_alpha,
                                 lora_dropout=self.lora_dropout,
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                 "gate_proj", "up_proj", "down_proj"])
                model = get_peft_model(model, cfg)
        if self.grad_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if self.lora_r:
                model.enable_input_require_grads()
        self.model_ = model.to(self._device())

    def _batches(self, ids: List[List[int]], order: np.ndarray, bs: int):
        """Yield (row indices, input_ids, attention_mask), right-padded to the batch maximum.

        Encoders classify from the first token ([CLS]); decoder-only LLMs from the last non-pad token.
        """
        import torch
        pad = self.tokenizer_.pad_token_id
        for i in range(0, len(order), bs):
            idx = order[i : i + bs]
            # round up to a multiple of 64: fewer distinct shapes -> the CUDA cache can reuse its blocks
            L = -(-max(len(ids[j]) for j in idx) // 64) * 64
            x = torch.full((len(idx), L), pad, dtype=torch.long)
            m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                x[r, : len(ids[j])] = torch.tensor(ids[j])
                m[r, : len(ids[j])] = 1
            yield idx, x, m

    def _encode(self, df: pd.DataFrame, swap: bool = False) -> List[List[int]]:
        return encode_pairs(self.tokenizer_, df, swap=swap,
                            max_length=self.max_length, prompt_max=self.prompt_max)

    # -- training -----------------------------------------------------------
    def fit(self, df: pd.DataFrame, y: np.ndarray, valid: Optional[tuple] = None, eval_every: int = 0):
        """Train. ``valid=(valid_df, y_valid)`` + ``eval_every`` (optimizer steps) logs validation accuracy."""
        import torch
        from transformers import get_cosine_schedule_with_warmup

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self._build()
        ids = self._encode(df)
        labels = np.asarray(y, dtype=np.int64)
        if self.swap_aug:
            ids = ids + self._encode(df, swap=True)
            labels = np.concatenate([labels, 1 - labels])
        n_steps = max(1, int(len(ids) * self.epochs) // (self.batch_size * self.grad_accum))
        n_batches = n_steps * self.grad_accum
        order = np.concatenate([rng.permutation(len(ids))
                                for _ in range(int(np.ceil(self.epochs)))])[: n_batches * self.batch_size]
        params = [p for p in self.model_.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = get_cosine_schedule_with_warmup(opt, int(self.warmup * n_steps), n_steps)
        dev = self._device()
        use_amp = dev.type == "cuda" and not self.lora_r   # the LoRA model is already in half precision
        self.model_.train()
        t0, step, run_loss = time.time(), 0, []
        for b, (idx, x, m) in enumerate(self._batches(ids, order, self.batch_size)):
            with torch.autocast(dev.type, dtype=self._half_dtype(), enabled=use_amp):
                out = self.model_(input_ids=x.to(dev), attention_mask=m.to(dev),
                                  labels=torch.tensor(labels[idx]).to(dev))
            (out.loss / self.grad_accum).backward()
            run_loss.append(out.loss.item())
            if (b + 1) % self.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if self.verbose and (step % 50 == 0 or step == n_steps):
                print(f"step {step}/{n_steps} loss={np.mean(run_loss[-200:]):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if valid is not None and eval_every and (step % eval_every == 0 or step == n_steps):
                p = self.predict_proba(valid[0])
                acc = float(accuracy_score(valid[1], (p >= 0.5).astype(int)))
                self.history_.append({"step": step, "loss": float(np.mean(run_loss[-200:])), "valid_acc": acc})
                if self.verbose:
                    print(f"  valid acc @ step {step}: {acc:.4f}", flush=True)
                self.model_.train()
        return self

    # -- inference ----------------------------------------------------------
    def _proba(self, ids: List[List[int]]) -> np.ndarray:
        import torch
        dev = self._device()
        self.model_.eval()
        # similar lengths together -> less padding; longest first, otherwise every batch needs a bit
        # more memory than the cached blocks, the cache grows past the 12 GB of VRAM and Windows
        # silently falls back to (~10x slower) system memory
        order = np.argsort([-len(x) for x in ids], kind="stable")
        out = np.zeros(len(ids))
        with torch.no_grad(), torch.autocast(dev.type, dtype=self._half_dtype(), enabled=dev.type == "cuda"):
            for idx, x, m in self._batches(ids, order, self.eval_batch_size):
                logits = self.model_(input_ids=x.to(dev), attention_mask=m.to(dev)).logits.float()
                out[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return out

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = self._proba(self._encode(df))
        if self.tta:
            p = (p + 1.0 - self._proba(self._encode(df, swap=True))) / 2.0
        return p

    # -- persistence (the Kaggle notebook loads the trained weights offline) --
    def save(self, path: str):
        self.model_.save_pretrained(path)
        self.tokenizer_.save_pretrained(path)

    def load(self, path: str):
        self._build(path)
        return self


# ----------------------------------------------------------------------------
# Stacking (Assignment 2)
# ----------------------------------------------------------------------------

def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class StackingModel(BaseModel):
    """Level-2 LightGBM: handcrafted features + probabilities of base models.

    The base-model probabilities P(model_b wins) are given as columns of ``df`` (e.g. ``p_qwen``),
    so the model fits the usual ``fit(df, y)`` / ``cross_validate`` interface. They must be
    *out-of-sample* predictions (the transformer never saw these rows during training).

    Why: the transformer understands the content but only sees the first/last tokens of long
    answers; the handcrafted features see the full length and structure (verbosity / formatting bias).

    ``swap_aug``: train also on the swapped battles (features of B<->A, p -> 1-p, label flipped)
    and average both orders at prediction time, as for the other models.
    ``precomputed``: optional pair ``(X, X_swapped)`` of handcrafted features indexed by ``id``.
    """

    def __init__(
        self,
        base_cols=("p_qwen",),
        params: Optional[dict] = None,
        swap_aug: bool = True,
        random_state: int = 42,
        precomputed: Optional[tuple] = None,
        name: str = "Stacking (LightGBM)",
    ):
        self.base_cols = list(base_cols)
        self.params = params or {}
        self.swap_aug = swap_aug
        self.random_state = random_state
        self.precomputed = precomputed
        self.extractor = HandcraftedFeatureExtractor()
        self.name = name

    def _build(self):
        import lightgbm as lgb

        default = dict(
            n_estimators=400,
            learning_rate=0.02,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=self.random_state,
            verbose=-1,
        )
        default.update(self.params)
        return lgb.LGBMClassifier(**default)

    def _handcrafted(self, df: pd.DataFrame, swapped: bool) -> pd.DataFrame:
        if self.precomputed is not None:
            X = self.precomputed[int(swapped)]
            ids = pd.Index(df["id"].astype(str))
            if ids.isin(X.index).all():
                return X.loc[ids].reset_index(drop=True)
        d = swap_ab(df) if swapped else df
        return self.extractor.transform(d).reset_index(drop=True)

    def features(self, df: pd.DataFrame, swapped: bool = False) -> pd.DataFrame:
        X = self._handcrafted(df, swapped)
        for c in self.base_cols:
            p = df[c].to_numpy(dtype=np.float64)
            X[c] = _logit(1.0 - p if swapped else p)
        return X

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        X, y = self.features(df), np.asarray(y)
        if self.swap_aug:
            X = pd.concat([X, self.features(df, swapped=True)], ignore_index=True)
            y = np.concatenate([y, 1 - y])
        self.clf_ = self._build()
        self.clf_.fit(X, y)
        self.feature_names_ = list(X.columns)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = self.clf_.predict_proba(self.features(df))[:, 1]
        if self.swap_aug:
            p = (p + 1.0 - self.clf_.predict_proba(self.features(df, swapped=True))[:, 1]) / 2.0
        return p

    def feature_importance(self) -> pd.Series:
        imp = self.clf_.booster_.feature_importance(importance_type="gain")
        return pd.Series(imp, index=self.feature_names_).sort_values(ascending=False)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------

def holdout_evaluate(model, train_df: pd.DataFrame, y_train: np.ndarray, valid_df: pd.DataFrame, y_valid: np.ndarray) -> Dict:
    """Fit on the training part, report accuracy (competition metric) on the validation part."""
    t0 = time.time()
    model.fit(train_df, y_train)
    p = model.predict_proba(valid_df)
    return {
        "model": getattr(model, "name", type(model).__name__),
        "valid_accuracy": float(accuracy_score(y_valid, (p >= 0.5).astype(int))),
        "proba": p,
        "fitted": model,
        "time_s": time.time() - t0,
    }


def cross_validate(
    model_factory: Callable[[], object],
    df: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
    verbose: bool = True,
) -> Dict:
    """Stratified K-fold CV. Returns fold scores and out-of-fold probabilities.

    ``model_factory`` must return a *fresh* model each call, e.g. ``lambda: TfidfDiffBaseline()``.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(df), dtype=np.float64)
    accs: List[float] = []
    name = None
    t0 = time.time()
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, y)):
        model = model_factory()
        name = getattr(model, "name", type(model).__name__)
        tr, va = df.iloc[tr_idx], df.iloc[va_idx]
        model.fit(tr, y[tr_idx])
        p = model.predict_proba(va)
        oof[va_idx] = p
        acc = accuracy_score(y[va_idx], (p >= 0.5).astype(int))
        accs.append(acc)
        if verbose:
            print(f"[{name}] fold {fold + 1}/{n_splits}: acc={acc:.4f}")
    res = {
        "model": name,
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "fold_acc": accs,
        "oof": oof,
        "time_s": time.time() - t0,
    }
    pc = np.clip(oof, 1e-6, 1 - 1e-6)
    res["logloss"] = float(log_loss(y, pc)) if len(np.unique(oof)) > 1 else float("nan")
    res["auc"] = float(roc_auc_score(y, oof)) if len(np.unique(oof)) > 1 else 0.5
    if verbose:
        print(f"[{name}] CV acc = {res['acc_mean']:.4f} ± {res['acc_std']:.4f}  ({res['time_s']:.0f}s)")
    return res


def summarize_results(results: List[Dict]) -> pd.DataFrame:
    rows = [
        {
            "model": r["model"],
            "cv_accuracy": r["acc_mean"],
            "cv_std": r["acc_std"],
            "auc": r["auc"],
            "logloss": r["logloss"],
            "time_s": r["time_s"],
        }
        for r in results
    ]
    return pd.DataFrame(rows).sort_values("cv_accuracy", ascending=False).reset_index(drop=True)


def accuracy_by_group(y: np.ndarray, proba: np.ndarray, groups: pd.Series, min_count: int = 200) -> pd.DataFrame:
    """Accuracy per group (e.g. per language) for error analysis."""
    d = pd.DataFrame({"y": y, "pred": (proba >= 0.5).astype(int), "g": groups.values})
    out = d.groupby("g").apply(lambda x: pd.Series({"n": len(x), "accuracy": (x.y == x.pred).mean()}))
    return out[out.n >= min_count].sort_values("n", ascending=False)
