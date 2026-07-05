from __future__ import annotations

import math
import random
import re
import statistics as st
from collections import Counter
from typing import Iterable


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def normalize_answer(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[\s\u3000]+", " ", s)
    s = re.sub(r"[.,!?;:'\"`~()\[\]{}<>/\\|\-_=+*^%$#@]", "", s)
    return s.strip()


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_or_alias_match(prediction: str, aliases: Iterable[str]) -> bool:
    norm_pred = normalize_answer(prediction)
    for alias in aliases:
        a = normalize_answer(alias)
        if not a:
            continue
        if norm_pred == a or a in norm_pred:
            if re.search(r"\b(not|아니|아니다|틀리|incorrect)\b", norm_pred):
                continue
            return True
    return False


def mean(values: list[float]) -> float | None:
    return st.mean(values) if values else None


def brier_score(y_true: list[int], y_prob: list[float]) -> float | None:
    if not y_true:
        return None
    return sum((clamp01(p) - int(y)) ** 2 for y, p in zip(y_true, y_prob)) / len(y_true)


def roc_auc(y_true: list[int], y_score: list[float]) -> float | None:
    pos = [(s, i) for i, (y, s) in enumerate(zip(y_true, y_score)) if y == 1]
    neg = [(s, i) for i, (y, s) in enumerate(zip(y_true, y_score)) if y == 0]
    if not pos or not neg:
        return None
    wins = ties = 0.0
    for ps, _ in pos:
        for ns, _ in neg:
            if ps > ns:
                wins += 1
            elif ps == ns:
                ties += 1
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def pr_points(y_true: list[int], y_score: list[float]) -> list[dict]:
    thresholds = sorted(set(clamp01(s) for s in y_score), reverse=True)
    out = []
    for t in thresholds:
        pred = [1 if s >= t else 0 for s in y_score]
        tp = sum(1 for y, p in zip(y_true, pred) if y == 1 and p == 1)
        fp = sum(1 for y, p in zip(y_true, pred) if y == 0 and p == 1)
        fn = sum(1 for y, p in zip(y_true, pred) if y == 1 and p == 0)
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.append({"threshold": t, "precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn})
    return out


def average_precision(y_true: list[int], y_score: list[float]) -> float | None:
    if not y_true or sum(y_true) == 0:
        return None
    points = sorted(zip(y_score, y_true), reverse=True)
    tp = fp = 0
    precisions = []
    for _, y in points:
        if y == 1:
            tp += 1
            precisions.append(tp / (tp + fp))
        else:
            fp += 1
    return sum(precisions) / sum(y_true)


def expected_calibration_error(y_true: list[int], y_prob: list[float], n_bins: int = 10) -> dict:
    bins = []
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return {"ece": None, "bins": []}
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        idx = [j for j, p in enumerate(y_prob) if (lo <= clamp01(p) < hi) or (i == n_bins - 1 and clamp01(p) == 1.0)]
        if not idx:
            bins.append({"lo": lo, "hi": hi, "n": 0, "accuracy": None, "confidence": None, "gap": None})
            continue
        acc = sum(y_true[j] for j in idx) / len(idx)
        conf = sum(clamp01(y_prob[j]) for j in idx) / len(idx)
        gap = abs(acc - conf)
        ece += (len(idx) / n) * gap
        bins.append({"lo": lo, "hi": hi, "n": len(idx), "accuracy": acc, "confidence": conf, "gap": gap})
    return {"ece": ece, "bins": bins}


def bootstrap_mean_ci(values: list[float], seed: int = 42, n_boot: int = 1000, alpha: float = 0.05) -> dict:
    if not values:
        return {"mean": None, "lo": None, "hi": None}
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [rng.choice(values) for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo_idx = max(0, int((alpha / 2) * n_boot) - 1)
    hi_idx = min(n_boot - 1, int((1 - alpha / 2) * n_boot) - 1)
    return {"mean": sum(values) / len(values), "lo": means[lo_idx], "hi": means[hi_idx]}


def safe_float(x, default: float = 0.5) -> float:
    try:
        if isinstance(x, str):
            x = x.strip().replace("%", "")
            if float(x) > 1.0:
                return clamp01(float(x) / 100.0)
        return clamp01(float(x))
    except Exception:
        return default


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (denx * deny) if denx and deny else None
