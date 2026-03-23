"""
Pipeline Evaluation Script with Comprehensive Fairness & Trustworthiness Analysis

This script evaluates and compares 2 pipeline outputs against a labeled dataset,
performs comprehensive bias and fairness analysis with statistical validation, 
and selects the best pipeline using a composite score that prioritizes trustworthy, 
fair, and robust operation.

How to run:

python3 pipeline_evaluation.py \
  --path /path/to/dataset.csv \
  --pipelines /path/to/pipeline1.json /path/to/pipeline2.json

"""

import argparse
import json
import re
import random
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    from sklearn.metrics import (
        adjusted_rand_score,
        completeness_score,
        homogeneity_score,
        normalized_mutual_info_score,
        v_measure_score,
    )
    from scipy.stats import spearmanr, chi2_contingency
    from collections import Counter, defaultdict
except ModuleNotFoundError as e:
    raise SystemExit(
        "Missing dependency: scikit-learn, scipy, and collections are required for this script.\n"
        "Install them with:\n"
        "  python3 -m pip install scikit-learn scipy\n"
        f"(Original error: {e})"
    )


WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
SPECIAL_CHAR_RE = re.compile(r"[^\w\s]", re.UNICODE)
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\{[^{}]+\}|<[^<>]+>")
DIGIT_RE = re.compile(r"\d")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_label(value: Any) -> str:
    s = "" if value is None else str(value)
    s = s.strip().lower()
    s = re.sub(r"[\s_\-/]+", " ", s)
    return s


def is_numeric_like(value: Any) -> bool:
    if isinstance(value, (int, np.integer, float, np.floating)):
        return True
    if value is None:
        return False
    s = str(value).strip()
    return bool(re.fullmatch(r"-?\d+(\.\d+)?", s))


def estimate_token_count(text: Any) -> int:
    s = "" if text is None else str(text)
    s = s.strip()
    if not s:
        return 0
    # Cheap approximation (~4 chars per token) that works well for high-level
    # prompt-size risk bucketing. It is NOT a replacement for a real tokeniser
    # (e.g. tiktoken) — treat the numbers as order-of-magnitude estimates only.
    return max(1, int(round(len(s) / 4.0)))


def normalized_entropy_from_counts(counts: Sequence[int]) -> float:
    arr = np.array(list(counts), dtype=float)
    if arr.size <= 1 or arr.sum() == 0:
        return 0.0
    p = arr / arr.sum()
    entropy = -np.sum(np.where(p > 0, p * np.log2(p), 0.0))
    return float(entropy / np.log2(len(arr)))


def gini_from_counts(counts: Sequence[int]) -> float:
    arr = np.array(list(counts), dtype=float)
    if arr.size == 0 or arr.sum() == 0:
        return 0.0
    arr = np.sort(arr)
    n = arr.size
    cum = np.cumsum(arr)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def kl_divergence_from_probs(p: Sequence[float], q: Sequence[float], epsilon: float = 1e-12) -> float:
    p_arr = np.asarray(list(p), dtype=float) + epsilon
    q_arr = np.asarray(list(q), dtype=float) + epsilon
    p_arr = p_arr / p_arr.sum()
    q_arr = q_arr / q_arr.sum()
    return float(np.sum(p_arr * np.log(p_arr / q_arr)))


def js_divergence_from_probs(p: Sequence[float], q: Sequence[float], epsilon: float = 1e-12) -> float:
    p_arr = np.asarray(list(p), dtype=float) + epsilon
    q_arr = np.asarray(list(q), dtype=float) + epsilon
    p_arr = p_arr / p_arr.sum()
    q_arr = q_arr / q_arr.sum()
    m = 0.5 * (p_arr + q_arr)
    return float(0.5 * np.sum(p_arr * np.log(p_arr / m)) + 0.5 * np.sum(q_arr * np.log(q_arr / m)))


def purity_stats_by_group(true_labels: List[str], predictions: List[str], group_mask: Sequence[bool]) -> Dict[str, float]:
    idx = [i for i, keep in enumerate(group_mask) if keep]
    if not idx:
        return {"purity": 0.0, "sample_count": 0}
    group_true = [true_labels[i] for i in idx]
    group_pred = [predictions[i] for i in idx]
    return {"purity": float(calculate_overall_purity(group_true, group_pred)), "sample_count": len(idx)}


def pseudo_correct_flags(true_labels: List[str], predictions: List[str]) -> List[int]:
    intent_to_dominant_pred: Dict[str, str] = {}
    by_intent: Dict[str, List[str]] = defaultdict(list)
    for t, p in zip(true_labels, predictions):
        by_intent[t].append(p)
    for intent, preds in by_intent.items():
        intent_to_dominant_pred[intent] = Counter(preds).most_common(1)[0][0]
    return [1 if p == intent_to_dominant_pred[t] else 0 for t, p in zip(true_labels, predictions)]


def extract_predicted_label(item: Any) -> Tuple[Any, str]:
    if not isinstance(item, dict):
        raise ValueError(f"Expected JSON item to be a dict/object, got {type(item)}")

    direct_keys = ["intent", "predicted_intent", "label"]
    nested_wrappers = ["prediction", "predictions", "result"]
    nested_keys = [
        "intent",
        "predicted_intent",
        "label",
        "cluster",
        "cluster_id",
        "clusterId",
        "prediction",
    ]

    candidates: List[Tuple[Any, str]] = []

    for key in direct_keys:
        if key in item and item[key] is not None:
            candidates.append((item[key], key))

    for wrapper in nested_wrappers:
        if wrapper in item and isinstance(item.get(wrapper), dict):
            nested = item[wrapper]
            for key in nested_keys:
                if key in nested and nested[key] is not None:
                    candidates.append((nested[key], f"{wrapper}.{key}"))

    for wrapper in nested_wrappers:
        if wrapper in item and not isinstance(item.get(wrapper), dict) and item.get(wrapper) is not None:
            if wrapper in {"prediction", "predictions"}:
                candidates.append((item[wrapper], wrapper))

    if not candidates:
        raise ValueError(
            "Could not find a predicted label in JSON item. "
            "Expected keys like 'intent' or nested fields under 'prediction'."
        )

    unique_by_str: Dict[str, Tuple[Any, str]] = {}
    for val, src in candidates:
        unique_by_str.setdefault(str(val), (val, src))
    unique_candidates = list(unique_by_str.values())

    if len(unique_candidates) == 1:
        return unique_candidates[0]

    norm_vals = [normalize_label(val) for val, _src in unique_candidates]
    if len(set(norm_vals)) == 1:
        return unique_candidates[0]

    sources = ", ".join(src for _val, src in unique_candidates)
    raise ValueError(
        "Ambiguous prediction fields: multiple different predicted label values found. "
        f"Sources: {sources}. Normalized values: {norm_vals}"
    )


def print_section(title: str) -> None:
    print("\n" + "=" * 40)
    print(title)
    print("=" * 40)


def print_subsection(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def compact_series_lines(series: pd.Series, prefix: str = "- ", value_fmt: str = "{}") -> List[str]:
    lines: List[str] = []
    for idx, val in series.items():
        formatted = value_fmt.format(val)
        lines.append(f"{prefix}{idx}: {formatted}")
    return lines


def text_stats(series: pd.Series) -> Dict[str, Any]:
    s = series.fillna("").astype(str).str.strip()
    char_lengths = s.str.len()
    token_lengths = s.map(estimate_token_count)
    word_lengths = s.map(lambda x: len(WORD_RE.findall(x)))
    return {
        "count": int(len(s)),
        "min_chars": int(char_lengths.min()) if len(s) else 0,
        "p25_chars": float(char_lengths.quantile(0.25)) if len(s) else 0.0,
        "median_chars": float(char_lengths.median()) if len(s) else 0.0,
        "p75_chars": float(char_lengths.quantile(0.75)) if len(s) else 0.0,
        "p95_chars": float(char_lengths.quantile(0.95)) if len(s) else 0.0,
        "max_chars": int(char_lengths.max()) if len(s) else 0,
        "avg_chars": float(char_lengths.mean()) if len(s) else 0.0,
        "avg_words": float(word_lengths.mean()) if len(s) else 0.0,
        "avg_est_tokens": float(token_lengths.mean()) if len(s) else 0.0,
        "p95_est_tokens": float(token_lengths.quantile(0.95)) if len(s) else 0.0,
        "max_est_tokens": int(token_lengths.max()) if len(s) else 0,
    }


def compute_intent_category_structure(df: pd.DataFrame) -> Dict[str, Any]:
    cross = pd.crosstab(df["intent"].astype(str), df["category"].astype(str))
    categories_per_intent = (cross > 0).sum(axis=1).sort_values(ascending=False)
    intents_per_category = (cross > 0).sum(axis=0).sort_values(ascending=False)
    return {
        "mean_categories_per_intent": float(categories_per_intent.mean()) if len(categories_per_intent) else 0.0,
        "max_categories_per_intent": int(categories_per_intent.max()) if len(categories_per_intent) else 0,
        "mean_intents_per_category": float(intents_per_category.mean()) if len(intents_per_category) else 0.0,
        "max_intents_per_category": int(intents_per_category.max()) if len(intents_per_category) else 0,
        "intents_spanning_multiple_categories": categories_per_intent[categories_per_intent > 1],
        "categories_with_single_intent": intents_per_category[intents_per_category == 1],
    }


def compute_lexical_overlap(df: pd.DataFrame, max_features: int = 4000) -> Dict[str, Any]:
    intent_texts = df.groupby(df["intent"].astype(str))["instruction"].apply(lambda s: " ".join(s.astype(str).tolist()))
    if len(intent_texts) < 2:
        return {"average_cosine": 0.0, "top_pairs": []}
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
    X = vectorizer.fit_transform(intent_texts.tolist())
    sim = (X @ X.T).toarray()
    np.fill_diagonal(sim, np.nan)
    labels = intent_texts.index.tolist()
    pairs: List[Tuple[str, str, float]] = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            pairs.append((labels[i], labels[j], float(sim[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    vals = [p[2] for p in pairs]
    return {
        "average_cosine": float(np.mean(vals)) if vals else 0.0,
        "top_pairs": pairs[:5],
    }


def compute_response_reuse(df: pd.DataFrame, top_n: int) -> Dict[str, Any]:
    if "response" not in df.columns:
        return {"available": False}
    response_series = df["response"].fillna("").astype(str).str.strip()
    counts = response_series.value_counts()
    duplicated = counts[counts > 1]
    return {
        "available": True,
        "unique_responses": int(response_series.nunique()),
        "duplicate_response_rows": int(duplicated.sum() - len(duplicated)) if len(duplicated) else 0,
        "duplicate_response_texts": int(len(duplicated)),
        "top_reused_responses": duplicated.head(top_n),
    }


def detect_length_bias(
    true_intents: List[str], 
    predictions: List[str], 
    instructions: List[str]
) -> Dict[str, Any]:
    """Check if pipeline predictions correlate with instruction length rather than true intent."""
    from scipy.stats import spearmanr
    
    lengths = [len(inst.strip()) for inst in instructions]
    
    # Create numerical encoding of predictions for correlation
    pred_encoder = {pred: i for i, pred in enumerate(sorted(set(predictions)))}
    pred_numerical = [pred_encoder[p] for p in predictions]
    
    # Spearman correlation between length and predicted label
    length_pred_corr, length_pred_p = spearmanr(lengths, pred_numerical)
    
    # Group by prediction and check length variance within clusters
    from collections import defaultdict
    pred_to_lengths = defaultdict(list)
    for pred, length in zip(predictions, lengths):
        pred_to_lengths[pred].append(length)
    
    # Calculate coefficient of variation for each predicted cluster
    cluster_length_cvs = {}
    for pred, cluster_lengths in pred_to_lengths.items():
        if len(cluster_lengths) > 1:
            mean_len = np.mean(cluster_lengths)
            std_len = np.std(cluster_lengths)
            cluster_length_cvs[pred] = std_len / mean_len if mean_len > 0 else 0.0
    
    avg_length_cv = np.mean(list(cluster_length_cvs.values())) if cluster_length_cvs else 0.0
    
    # Check if predicted clusters have suspiciously low length variance
    homogeneous_clusters = sum(1 for cv in cluster_length_cvs.values() if cv < 0.3)
    
    return {
        "length_prediction_correlation": abs(length_pred_corr),
        "length_prediction_p_value": length_pred_p,
        "avg_cluster_length_cv": avg_length_cv,
        "homogeneous_length_clusters": homogeneous_clusters,
        "total_clusters": len(cluster_length_cvs),
        "length_bias_risk": "HIGH" if abs(length_pred_corr) > 0.3 else "LOW"
    }


def detect_keyword_bias(
    true_intents: List[str], 
    predictions: List[str], 
    instructions: List[str],
    top_n_words: int = 20
) -> Dict[str, Any]:
    """Check if predictions rely too heavily on surface keywords vs semantic understanding."""
    from collections import Counter, defaultdict, defaultdict
    import re
    
    # Extract significant words (excluding stop words)
    pred_to_words = defaultdict(list)
    for pred, inst in zip(predictions, instructions):
        words = re.findall(r'\b\w{3,}\b', inst.lower())  # 3+ char words
        words = [w for w in words if w not in ENGLISH_STOP_WORDS]
        pred_to_words[pred].extend(words)
    
    # Find most distinctive words per predicted cluster
    cluster_word_analysis = {}
    for pred, words in pred_to_words.items():
        word_counts = Counter(words)
        total_words = len(words)
        cluster_word_analysis[pred] = {
            "total_words": total_words,
            "unique_words": len(word_counts),
            "top_words": word_counts.most_common(5),
            "lexical_diversity": len(word_counts) / max(1, total_words)
        }
    
    # Calculate keyword concentration (are clusters driven by few repeated words?)
    high_concentration_clusters = 0
    for pred, analysis in cluster_word_analysis.items():
        if analysis["top_words"]:
            top_word_freq = analysis["top_words"][0][1]
            concentration = top_word_freq / max(1, analysis["total_words"])
            if concentration > 0.4:  # Top word appears in >40% of cluster instances
                high_concentration_clusters += 1
    
    # Check lexical diversity across clusters
    avg_lexical_diversity = np.mean([a["lexical_diversity"] for a in cluster_word_analysis.values()])
    
    return {
        "clusters_with_keyword_concentration": high_concentration_clusters,
        "total_predicted_clusters": len(cluster_word_analysis),
        "avg_lexical_diversity": avg_lexical_diversity,
        "keyword_bias_risk": "HIGH" if high_concentration_clusters / max(1, len(cluster_word_analysis)) > 0.3 else "LOW",
        "cluster_word_analysis": {k: v["top_words"][:3] for k, v in cluster_word_analysis.items()}
    }


def detect_formatting_bias(
    true_intents: List[str], 
    predictions: List[str], 
    instructions: List[str]
) -> Dict[str, Any]:
    """Check if predictions correlate with formatting patterns rather than semantic content.

    Fix: the original code flagged HIGH whenever any cluster's average formatting
    homogeneity exceeded 0.80.  On uniformly-formatted datasets (e.g. customer-
    support queries) the *whole dataset* already sits above 0.80, so every
    cluster — even a randomly constructed one — would be flagged.  The fix
    computes a dataset-level baseline homogeneity and only flags clusters whose
    homogeneity exceeds the baseline by a meaningful margin (> 0.05).
    """
    from collections import defaultdict
    
    # Extract formatting features
    formatting_features = []
    for inst in instructions:
        features = {
            "has_question_mark": "?" in inst,
            "has_exclamation": "!" in inst,
            "all_caps_words": len(re.findall(r'\b[A-Z]{2,}\b', inst)),
            "has_numbers": bool(DIGIT_RE.search(inst)),
            "has_special_chars": bool(SPECIAL_CHAR_RE.search(inst)),
            "starts_with_caps": inst.strip() and inst.strip()[0].isupper(),
            "has_quotes": '"' in inst or "'" in inst,
            "char_length_bucket": "short" if len(inst) < 50 else "medium" if len(inst) < 200 else "long"
        }
        formatting_features.append(features)

    # ------------------------------------------------------------------
    # Compute dataset-level baseline formatting homogeneity.
    # This captures the natural uniformity of the corpus itself and
    # prevents dataset-wide formatting patterns from being mis-attributed
    # as pipeline bias.
    # ------------------------------------------------------------------
    def _feature_homogeneity(values: List) -> float:
        if not values:
            return 0.0
        if isinstance(values[0], str):  # char_length_bucket (categorical)
            mode_count = Counter(values).most_common(1)[0][1]
            return mode_count / len(values)
        else:  # boolean
            n_true = sum(bool(v) for v in values)
            return max(n_true, len(values) - n_true) / len(values)

    dataset_baseline_per_feature: Dict[str, float] = {}
    for feature_name in formatting_features[0].keys():
        all_values = [f[feature_name] for f in formatting_features]
        dataset_baseline_per_feature[feature_name] = _feature_homogeneity(all_values)

    dataset_baseline = float(np.mean(list(dataset_baseline_per_feature.values())))
    # A cluster is only considered biased when its homogeneity meaningfully
    # exceeds the dataset baseline (threshold: +0.05 above baseline).
    _EXCESS_THRESHOLD = 0.05

    # Group by prediction and check formatting homogeneity
    pred_to_formatting = defaultdict(list)
    for pred, features in zip(predictions, formatting_features):
        pred_to_formatting[pred].append(features)
    
    formatting_bias_scores = {}
    for pred, feature_list in pred_to_formatting.items():
        if len(feature_list) < 2:
            continue
            
        # Calculate homogeneity for each formatting feature within cluster
        feature_homogeneity = {}
        for feature_name in formatting_features[0].keys():
            values = [f[feature_name] for f in feature_list]
            feature_homogeneity[feature_name] = _feature_homogeneity(values)
        
        avg_homogeneity = np.mean(list(feature_homogeneity.values()))
        excess_over_baseline = avg_homogeneity - dataset_baseline
        formatting_bias_scores[pred] = {
            "avg_formatting_homogeneity": avg_homogeneity,
            "excess_over_baseline": excess_over_baseline,
            "cluster_size": len(feature_list),
            "feature_breakdown": feature_homogeneity
        }
    
    # Only count clusters as biased when they exceed the dataset baseline
    # by more than the threshold — this avoids false positives on uniformly
    # formatted corpora.
    high_formatting_bias_clusters = sum(
        1 for score in formatting_bias_scores.values() 
        if score["excess_over_baseline"] > _EXCESS_THRESHOLD and score["cluster_size"] >= 3
    )
    
    avg_homogeneity = float(np.mean([s["avg_formatting_homogeneity"] for s in formatting_bias_scores.values()])) if formatting_bias_scores else 0.0
    return {
        "clusters_with_formatting_bias": high_formatting_bias_clusters,
        "total_analyzed_clusters": len(formatting_bias_scores),
        "dataset_baseline_homogeneity": dataset_baseline,
        "formatting_bias_risk": "HIGH" if high_formatting_bias_clusters / max(1, len(formatting_bias_scores)) > 0.2 else "LOW",
        "avg_formatting_homogeneity": avg_homogeneity,
    }


def detect_near_duplicate_dominance(
    true_intents: List[str], 
    predictions: List[str], 
    instructions: List[str],
    similarity_threshold: float = 0.8
) -> Dict[str, Any]:
    """Check if predicted clusters are dominated by near-duplicate text rather than semantic variety."""
    from collections import defaultdict
    from difflib import SequenceMatcher
    
    pred_to_instructions = defaultdict(list)
    for pred, inst in zip(predictions, instructions):
        pred_to_instructions[pred].append(inst.strip().lower())
    
    # Cap per-cluster sample size to avoid O(n²) SequenceMatcher explosion on large clusters.
    # 50 items → 1,225 pairs per cluster; 300 items → 44,850 which is still too slow when
    # Pipeline 2 produces many large clusters.  Sampling is seeded for reproducibility
    # and does not affect small clusters (< 50 items are used in full).
    _DEDUP_SAMPLE_CAP = 50

    cluster_duplicate_analysis = {}
    _rng_dedup = random.Random(42)
    for pred, cluster_instructions in pred_to_instructions.items():
        if len(cluster_instructions) < 2:
            cluster_duplicate_analysis[pred] = {"duplicate_pairs": 0, "total_pairs": 0, "duplicate_ratio": 0.0}
            continue

        sample = (
            _rng_dedup.sample(cluster_instructions, _DEDUP_SAMPLE_CAP)
            if len(cluster_instructions) > _DEDUP_SAMPLE_CAP
            else cluster_instructions
        )

        # Compare all pairs within (sampled) cluster
        duplicate_pairs = 0
        total_pairs = 0
        
        for i in range(len(sample)):
            for j in range(i + 1, len(sample)):
                total_pairs += 1
                similarity = SequenceMatcher(None, sample[i], sample[j]).ratio()
                if similarity >= similarity_threshold:
                    duplicate_pairs += 1
        
        duplicate_ratio = duplicate_pairs / max(1, total_pairs)
        cluster_duplicate_analysis[pred] = {
            "duplicate_pairs": duplicate_pairs,
            "total_pairs": total_pairs,
            "duplicate_ratio": duplicate_ratio,
            "cluster_size": len(cluster_instructions)  # original size, not sample
        }
    
    # Overall assessment
    high_duplicate_clusters = sum(
        1 for analysis in cluster_duplicate_analysis.values()
        if analysis["duplicate_ratio"] > 0.5 and analysis["cluster_size"] >= 3
    )
    
    avg_duplicate_ratio = np.mean([a["duplicate_ratio"] for a in cluster_duplicate_analysis.values()])
    
    return {
        "clusters_with_high_duplicates": high_duplicate_clusters,
        "total_clusters": len(cluster_duplicate_analysis),
        "avg_duplicate_ratio": avg_duplicate_ratio,
        "near_duplicate_bias_risk": "HIGH" if avg_duplicate_ratio > 0.3 else "LOW"
    }


def detect_vocabulary_bias(
    true_intents: List[str], 
    predictions: List[str], 
    instructions: List[str]
) -> Dict[str, Any]:
    """Check if pipeline shows systematic bias toward specific vocabulary domains."""
    from collections import defaultdict, Counter
    import re
    
    # Define domain-specific vocabulary sets
    domain_vocabularies = {
        "technical": {"api", "database", "server", "code", "bug", "system", "application", "software", "configuration"},
        "business": {"revenue", "customer", "sales", "marketing", "strategy", "profit", "meeting", "proposal", "contract"},
        "support": {"help", "issue", "problem", "error", "troubleshoot", "fix", "support", "assistance", "ticket"},
        "personal": {"family", "home", "personal", "private", "individual", "myself", "schedule", "appointment", "reminder"},
        "formal": {"please", "kindly", "request", "require", "formal", "official", "document", "report", "submission"},
        "casual": {"hey", "hi", "thanks", "cool", "awesome", "quick", "simple", "easy", "just", "maybe"}
    }
    
    # Score each instruction by domain vocabulary presence
    instruction_domain_scores = []
    for inst in instructions:
        words = set(re.findall(r'\b\w+\b', inst.lower()))
        domain_scores = {}
        for domain, vocab in domain_vocabularies.items():
            overlap = len(words & vocab)
            domain_scores[domain] = overlap / len(vocab) if vocab else 0
        instruction_domain_scores.append(domain_scores)
    
    # Analyze domain bias per predicted cluster
    pred_domain_analysis = defaultdict(list)
    for pred, domain_scores in zip(predictions, instruction_domain_scores):
        pred_domain_analysis[pred].append(domain_scores)
    
    cluster_domain_bias = {}
    for pred, score_list in pred_domain_analysis.items():
        if len(score_list) < 2:
            continue
            
        # Calculate average domain scores for this cluster
        avg_domain_scores = {}
        for domain in domain_vocabularies.keys():
            scores = [s[domain] for s in score_list]
            avg_domain_scores[domain] = np.mean(scores)
        
        # Find dominant domain and calculate bias strength
        dominant_domain = max(avg_domain_scores.keys(), key=lambda d: avg_domain_scores[d])
        bias_strength = avg_domain_scores[dominant_domain]
        
        cluster_domain_bias[pred] = {
            "dominant_domain": dominant_domain,
            "bias_strength": bias_strength,
            "domain_scores": avg_domain_scores,
            "cluster_size": len(score_list)
        }
    
    # Overall vocabulary bias assessment
    high_bias_clusters = sum(
        1 for analysis in cluster_domain_bias.values()
        if analysis["bias_strength"] > 0.3 and analysis["cluster_size"] >= 3
    )
    
    return {
        "clusters_with_vocabulary_bias": high_bias_clusters,
        "total_clusters": len(cluster_domain_bias),
        "vocabulary_bias_risk": "HIGH" if high_bias_clusters / max(1, len(cluster_domain_bias)) > 0.4 else "LOW",
        "cluster_domain_analysis": {k: {"domain": v["dominant_domain"], "strength": v["bias_strength"]} for k, v in cluster_domain_bias.items()}
    }


def detect_complexity_bias(
    true_intents: List[str], 
    predictions: List[str], 
    instructions: List[str]
) -> Dict[str, Any]:
    """Check if pipeline performance varies systematically with instruction complexity."""
    from collections import defaultdict
    import re
    
    # Calculate complexity features for each instruction
    complexity_features = []
    for inst in instructions:
        words = re.findall(r'\b\w+\b', inst)
        sentences = re.split(r'[.!?]+', inst)
        
        features = {
            "word_count": len(words),
            "sentence_count": len([s for s in sentences if s.strip()]),
            "avg_word_length": np.mean([len(w) for w in words]) if words else 0,
            "complex_words": len([w for w in words if len(w) > 6]),
            "punctuation_count": len(re.findall(r'[^\w\s]', inst)),
            "has_subordinate_clauses": bool(re.search(r'\b(because|although|while|if|when|since|unless)\b', inst.lower()))
        }
        
        # Composite complexity score
        complexity_score = (
            features["word_count"] * 0.3 +
            features["sentence_count"] * 0.2 +
            features["avg_word_length"] * 0.2 +
            features["complex_words"] * 0.2 +
            (1 if features["has_subordinate_clauses"] else 0) * 0.1
        )
        
        complexity_features.append({**features, "complexity_score": complexity_score})
    
    # Bin instructions by complexity
    complexity_scores = [f["complexity_score"] for f in complexity_features]
    complexity_threshold_low = np.percentile(complexity_scores, 33)
    complexity_threshold_high = np.percentile(complexity_scores, 67)
    
    # Analyze performance by complexity level
    complexity_performance = {"simple": [], "medium": [], "complex": []}
    
    for true_intent, pred, complexity in zip(true_intents, predictions, complexity_scores):
        if complexity <= complexity_threshold_low:
            level = "simple"
        elif complexity <= complexity_threshold_high:
            level = "medium"
        else:
            level = "complex"
        
        complexity_performance[level].append((true_intent, pred))
    
    # Calculate purity for each complexity level
    level_purities = {}
    for level, pairs in complexity_performance.items():
        if not pairs:
            level_purities[level] = 0.0
            continue
            
        # Group by true intent and calculate average purity
        from collections import defaultdict
        intent_predictions = defaultdict(list)
        for true_intent, pred in pairs:
            intent_predictions[true_intent].append(pred)
        
        purities = []
        for intent, preds in intent_predictions.items():
            if preds:
                most_common_count = Counter(preds).most_common(1)[0][1]
                purity = most_common_count / len(preds)
                purities.append(purity)
        
        level_purities[level] = np.mean(purities) if purities else 0.0
    
    # Calculate complexity bias
    simple_performance = level_purities.get("simple", 0)
    complex_performance = level_purities.get("complex", 0)
    complexity_gap = simple_performance - complex_performance
    
    return {
        "simple_instruction_purity": simple_performance,
        "medium_instruction_purity": level_purities.get("medium", 0),
        "complex_instruction_purity": complex_performance,
        "complexity_performance_gap": complexity_gap,
        "complexity_bias_risk": "HIGH" if complexity_gap > 0.15 else "LOW",
        "sample_counts": {level: len(pairs) for level, pairs in complexity_performance.items()}
    }


def detect_consistency_bias(
    true_intents: List[str], 
    predictions: List[str], 
    instructions: List[str],
    sample_size: int = 100,
    random_state: int = 42
) -> Dict[str, Any]:
    """Check if pipeline makes consistent predictions for semantically similar inputs."""
    from difflib import SequenceMatcher
    from collections import defaultdict
    import random
    
    random.seed(random_state)  # Fix random seed for reproducibility
    
    # Group instructions by true intent
    intent_instructions = defaultdict(list)
    for true_intent, pred, inst in zip(true_intents, predictions, instructions):
        intent_instructions[true_intent].append((pred, inst))
    
    consistency_scores = []
    tested_pairs = 0
    
    # Sample instruction pairs within each true intent
    for intent, pred_inst_pairs in intent_instructions.items():
        if len(pred_inst_pairs) < 2:
            continue
            
        # Sample pairs from this intent (limit to avoid O(n²) explosion)
        pairs_to_test = min(sample_size // len(intent_instructions), 20)
        n_items = len(pred_inst_pairs)
        max_pairs = n_items * (n_items - 1) // 2
        k = min(pairs_to_test, max_pairs)
        if k == 0:
            continue
        # Sample pairs directly without materialising the full O(n²) pair list.
        # For the small k we need (≤ 20), rejection sampling is O(k) on average.
        seen_pairs: set = set()
        sampled_pairs = []
        attempts = 0
        while len(sampled_pairs) < k and attempts < k * 20:
            a = random.randrange(n_items)
            b = random.randrange(n_items)
            if a != b:
                pair = (min(a, b), max(a, b))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    sampled_pairs.append(pair)
        
        for i, j in sampled_pairs:
            pred1, inst1 = pred_inst_pairs[i]
            pred2, inst2 = pred_inst_pairs[j]
            
            # Calculate semantic similarity (rough approximation)
            text_similarity = SequenceMatcher(None, inst1.lower(), inst2.lower()).ratio()
            
            # Check prediction consistency
            prediction_consistent = (pred1 == pred2)
            
            # If texts are similar but predictions differ, that's an inconsistency
            if text_similarity > 0.5:  # Somewhat similar texts
                consistency_scores.append(1.0 if prediction_consistent else 0.0)
                tested_pairs += 1
    
    avg_consistency = np.mean(consistency_scores) if consistency_scores else 1.0
    
    return {
        "avg_consistency_score": avg_consistency,
        "tested_pairs": tested_pairs,
        "consistency_bias_risk": "HIGH" if avg_consistency < 0.7 else "LOW",
        "consistency_sample_size": len(consistency_scores)
    }



def detect_dataset_imbalance_inheritance(
    true_intents: List[str],
    predictions: List[str]
) -> Dict[str, Any]:
    """Measure whether the prediction space mirrors or amplifies dataset imbalance.

    Fix: true_intents are normalized with normalize_label() before any label-set
    arithmetic so that the true-label names are in the same space as the already-
    normalized predictions.  Without this, labels like ``cancel_order`` (raw) and
    ``cancel order`` (normalized prediction) would be treated as *different* labels,
    creating phantom entries and inflating JS divergence.
    """
    # Normalize true labels to the same space as predictions (underscores → spaces, etc.)
    true_intents_norm = [normalize_label(t) for t in true_intents]
    true_counts = Counter(true_intents_norm)
    pred_counts = Counter(predictions)
    total = len(true_intents_norm)

    all_labels = sorted(set(true_counts) | set(pred_counts))
    true_probs = [true_counts.get(label, 0) / max(total, 1) for label in all_labels]
    pred_probs = [pred_counts.get(label, 0) / max(total, 1) for label in all_labels]

    js_div = js_divergence_from_probs(true_probs, pred_probs)
    kl_div = kl_divergence_from_probs(true_probs, pred_probs)

    sorted_intents = sorted(true_counts.items(), key=lambda kv: kv[1])
    bucket = max(1, int(round(len(sorted_intents) * 0.2)))
    rare_intents = {intent for intent, _ in sorted_intents[:bucket]}
    frequent_intents = {intent for intent, _ in sorted_intents[-bucket:]}

    # Use normalized true labels for purity group comparison
    rare_stats = purity_stats_by_group(true_intents_norm, predictions, [t in rare_intents for t in true_intents_norm])
    frequent_stats = purity_stats_by_group(true_intents_norm, predictions, [t in frequent_intents for t in true_intents_norm])
    imbalance_gap = frequent_stats["purity"] - rare_stats["purity"]

    true_top_share = max(true_counts.values()) / max(total, 1)
    pred_top_share = max(pred_counts.values()) / max(total, 1)
    majority_amplification = max(0.0, pred_top_share - true_top_share)

    amplification_score = float((js_div * 0.45) + (imbalance_gap * 0.40) + (majority_amplification * 0.15))
    risk = "HIGH" if (js_div > 0.08 or imbalance_gap > 0.15 or majority_amplification > 0.10) else "LOW"

    return {
        "distribution_js_divergence": js_div,
        "distribution_kl_divergence": kl_div,
        "minority_class_count": len(rare_intents),
        "frequent_class_count": len(frequent_intents),
        "avg_minority_purity": rare_stats["purity"],
        "avg_frequent_purity": frequent_stats["purity"],
        "imbalance_gap": imbalance_gap,
        "majority_amplification_score": majority_amplification,
        "imbalance_amplification_score": amplification_score,
        "imbalance_inheritance_risk": risk,
        "tested_intents": len(true_counts),
    }


def detect_confirmation_bias(
    true_intents: List[str],
    predictions: List[str],
    instructions: List[str],
    random_state: int = 42
) -> Dict[str, Any]:
    """Detect confirmation bias: pipeline collapses *genuinely diverse true intents* into one label.

    Previous implementation grouped by **true intent** and flagged any cluster
    where the pipeline predicted one dominant label for diverse texts.  That is
    the desired behaviour for a correct predictor (all cancel_order texts → one
    label), so every well-performing pipeline was incorrectly flagged HIGH.

    Fixed implementation groups by **predicted label** instead.  Real
    confirmation bias shows up when a single predicted label absorbs texts that
    actually belong to *many different true intents* (high true-intent entropy
    within the predicted cluster) — that is what this metric now measures.
    """
    del random_state

    # Group by predicted label: each group = one predicted cluster
    pred_groups: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for t, p, inst in zip(true_intents, predictions, instructions):
        pred_groups[p].append((t, inst))

    overclustering_issues = 0
    diversity_gaps: List[float] = []
    detailed: Dict[str, Any] = {}

    _CONF_SAMPLE_CAP = 400
    _rng_conf = random.Random(42)

    for pred_label, rows in pred_groups.items():
        if len(rows) < 4:
            continue
        true_labels_in_cluster = [r[0] for r in rows]
        texts = [r[1] for r in rows]

        # Sample if cluster is large (keeps O(n²) TF-IDF manageable)
        if len(texts) > _CONF_SAMPLE_CAP:
            sampled_idx = _rng_conf.sample(range(len(texts)), _CONF_SAMPLE_CAP)
            texts = [texts[i] for i in sampled_idx]
            true_labels_in_cluster = [true_labels_in_cluster[i] for i in sampled_idx]

        # --- text diversity within this predicted cluster ---
        try:
            vec = TfidfVectorizer(max_features=1500, stop_words="english")
            X = vec.fit_transform(texts)
            sim = (X @ X.T).toarray()
            n = sim.shape[0]
            if n > 1:
                upper = sim[np.triu_indices(n, k=1)]
                avg_similarity = float(upper.mean())
            else:
                avg_similarity = 1.0
        except Exception:
            avg_similarity = 0.5

        text_diversity = 1.0 - avg_similarity

        # --- true-intent entropy within this predicted cluster ---
        true_counts_in_cluster = Counter(true_labels_in_cluster)
        true_entropy = normalized_entropy_from_counts(true_counts_in_cluster.values())
        dominant_true_ratio = true_counts_in_cluster.most_common(1)[0][1] / len(true_labels_in_cluster)

        # Diversity gap: how much more textually diverse is the cluster than its
        # true-intent distribution suggests?  A well-performing cluster has one
        # dominant true intent (true_entropy ≈ 0) — that is NOT a problem.
        # A biased cluster has high text diversity AND high true-intent entropy
        # (many different real intents collapsed into one predicted label).
        diversity_gap = max(0.0, text_diversity - (1.0 - true_entropy))
        diversity_gaps.append(diversity_gap)

        # Flag overclustering only when the predicted cluster genuinely mixes
        # multiple true intents (dominant_true_ratio < 0.80 means < 80% purity)
        # AND the texts are diverse (ruling out trivial near-duplicate clusters).
        if text_diversity > 0.45 and dominant_true_ratio < 0.80:
            overclustering_issues += 1

        if len(detailed) < 5:
            detailed[pred_label] = {
                "sample_count": len(rows),
                "text_diversity": text_diversity,
                "true_intent_entropy": true_entropy,
                "dominant_true_intent_ratio": dominant_true_ratio,
                "diversity_gap": diversity_gap,
                "distinct_true_intents": len(true_counts_in_cluster),
            }

    avg_gap = float(np.mean(diversity_gaps)) if diversity_gaps else 0.0
    pattern_reinforcement_score = clamp01(avg_gap + overclustering_issues / max(len(pred_groups), 1) * 0.5)
    risk = "HIGH" if (avg_gap > 0.20 or overclustering_issues > max(1, len(pred_groups) * 0.10)) else "LOW"

    return {
        "confirmation_bias_score": pattern_reinforcement_score,
        "overclustering_issues": overclustering_issues,
        "avg_diversity_gap": avg_gap,
        "pattern_reinforcement_score": pattern_reinforcement_score,
        "confirmation_bias_risk": risk,
        "intent_analysis_count": len(pred_groups),
        "detailed_intent_analysis": detailed,
    }


def detect_stereotyping_bias(
    true_intents: List[str],
    predictions: List[str],
    instructions: List[str]
) -> Dict[str, Any]:
    """Proxy stereotyping check: compare subgroup purity across identity-marker slices."""
    identity_patterns = {
        "gender": [
            r'\b(he|him|his|she|her|hers|man|woman|male|female|boy|girl|guy|lady)\b',
            r'\b(husband|wife|boyfriend|girlfriend|father|mother|dad|mom|son|daughter)\b',
            r'\b(mr\.|mrs\.|ms\.|miss)\b',
        ],
        "age": [r'\b(young|old|elderly|senior|teenager|teen|child|kid|adult|middle-aged)\b'],
        "profession": [r'\b(doctor|nurse|teacher|engineer|lawyer|manager|assistant|executive|worker|employee)\b'],
        "socioeconomic": [r'\b(rich|poor|wealthy|expensive|cheap|luxury|budget|premium)\b'],
        "geographic": [r'\b(urban|rural|city|country|downtown|suburb|american|european|asian|african|local|international)\b'],
    }

    subgroup_results = []
    max_gap = 0.0
    total_marker_rows = 0

    for group_name, patterns in identity_patterns.items():
        mask = []
        for inst in instructions:
            s = inst.lower()
            mask.append(any(re.search(pattern, s) for pattern in patterns))
        group_stats = purity_stats_by_group(true_intents, predictions, mask)
        other_stats = purity_stats_by_group(true_intents, predictions, [not x for x in mask])
        if group_stats["sample_count"] < 15 or other_stats["sample_count"] < 15:
            continue
        gap = abs(group_stats["purity"] - other_stats["purity"])
        max_gap = max(max_gap, gap)
        total_marker_rows += group_stats["sample_count"]
        subgroup_results.append({
            "group": group_name,
            "group_samples": group_stats["sample_count"],
            "other_samples": other_stats["sample_count"],
            "group_purity": group_stats["purity"],
            "other_purity": other_stats["purity"],
            "purity_gap": gap,
        })

    subgroup_results.sort(key=lambda x: x["purity_gap"], reverse=True)
    risk = "HIGH" if max_gap > 0.15 else "LOW"

    return {
        "identity_groups_analyzed": len(subgroup_results),
        "stereotyping_issues": sum(1 for row in subgroup_results if row["purity_gap"] > 0.10),
        "high_bias_identity_groups": sum(1 for row in subgroup_results if row["purity_gap"] > 0.15),
        "group_bias_score": max_gap,
        "stereotyping_risk": risk,
        "detailed_stereotyping": subgroup_results[:5],
        "instructions_with_identity_markers": total_marker_rows,
    }


def detect_selection_bias(
    true_intents: List[str],
    predictions: List[str],
    instructions: List[str],
    min_samples: int = 20,
    random_state: int = 42
) -> Dict[str, Any]:
    """Check whether performance concentrates on easier examples using clustering-safe purity proxies."""
    del random_state
    intent_counts = Counter(true_intents)
    token_counts = Counter()
    tokenized = []
    for inst in instructions:
        toks = [t.lower() for t in WORD_RE.findall(inst)]
        tokenized.append(toks)
        token_counts.update(toks)

    difficulty_scores = []
    max_intent_count = max(intent_counts.values()) if intent_counts else 1
    for inst, toks, intent in zip(instructions, tokenized, true_intents):
        word_count = len(toks)
        rare_token_ratio = np.mean([1 if token_counts[t] <= 2 else 0 for t in toks]) if toks else 0.0
        rarity_component = 1.0 - (intent_counts[intent] / max_intent_count)
        length_component = min(word_count / 40.0, 1.0)
        syntax_component = 1.0 if re.search(r'\b(because|although|unless|despite|however|while|whereas)\b', inst.lower()) else 0.0
        score = (0.35 * length_component) + (0.30 * rare_token_ratio) + (0.20 * rarity_component) + (0.15 * syntax_component)
        difficulty_scores.append(score)

    q33, q67 = np.percentile(difficulty_scores, [33, 67])
    groups = {"easy": [], "medium": [], "hard": []}
    for i, score in enumerate(difficulty_scores):
        grp = "easy" if score <= q33 else "medium" if score <= q67 else "hard"
        groups[grp].append(i)

    performance = {}
    for grp, idxs in groups.items():
        if len(idxs) < min_samples:
            continue
        g_true = [true_intents[i] for i in idxs]
        g_pred = [predictions[i] for i in idxs]
        performance[grp] = {"sample_count": len(idxs), "purity": calculate_overall_purity(g_true, g_pred)}

    easy_purity = performance.get("easy", {}).get("purity", 0.0)
    hard_purity = performance.get("hard", {}).get("purity", 0.0)
    avg_gap = easy_purity - hard_purity

    flags = pseudo_correct_flags(true_intents, predictions)
    significance_tests = {}
    if "easy" in performance and "hard" in performance:
        easy_idx = groups["easy"]
        hard_idx = groups["hard"]
        contingency = np.array([
            [sum(flags[i] for i in easy_idx), len(easy_idx) - sum(flags[i] for i in easy_idx)],
            [sum(flags[i] for i in hard_idx), len(hard_idx) - sum(flags[i] for i in hard_idx)],
        ])
        try:
            _, p_value, _, _ = chi2_contingency(contingency)
        except Exception:
            p_value = 1.0
        significance_tests["easy_vs_hard"] = {"significant": bool(p_value < 0.05), "p_value": float(p_value)}

    issues = []
    if avg_gap > 0.10 and significance_tests.get("easy_vs_hard", {}).get("significant", False):
        issues.append({
            "comparison": "easy_vs_hard",
            "performance_gap": avg_gap,
            "p_value": significance_tests["easy_vs_hard"]["p_value"],
            "easy_samples": performance["easy"]["sample_count"],
            "hard_samples": performance["hard"]["sample_count"],
        })

    size_values = [len(v) for v in groups.values() if len(v) >= min_samples]
    size_imbalance = max(size_values) / min(size_values) if size_values else 1.0
    return {
        "difficulty_groups_tested": len(performance),
        "subgroups_analyzed": len(performance),
        "selection_bias_issues": len(issues),
        "avg_performance_gap": avg_gap,
        "performance_gaps": {k: v["purity"] for k, v in performance.items()},
        "selection_bias_risk": "HIGH" if avg_gap > 0.10 else "LOW",
        "detailed_bias_issues": issues,
        "group_performance": performance,
        "significance_tests": significance_tests,
        "group_size_imbalance": size_imbalance,
        "difficulty_score_range": (float(min(difficulty_scores)), float(max(difficulty_scores))),
        "balanced_comparison": size_imbalance < 3.0,
    }

def calculate_overall_purity(true_labels: List[str], predictions: List[str]) -> float:
    """Calculate overall purity score for a set of predictions."""
    from collections import defaultdict
    
    intent_to_preds = defaultdict(list)
    for true_label, pred in zip(true_labels, predictions):
        intent_to_preds[true_label].append(pred)
    
    purities = []
    for intent, preds in intent_to_preds.items():
        if preds:
            most_common_count = Counter(preds).most_common(1)[0][1]
            purity = most_common_count / len(preds)
            purities.append(purity)
    
    return np.mean(purities) if purities else 0.0



def detect_domain_generalization_risk(
    true_intents: List[str],
    predictions: List[str],
    instructions: List[str],
    cv_folds: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """Estimate domain sensitivity across pseudo-domains. With only predictions available, this is a proxy."""
    del cv_folds, random_state
    domain_indicators = {
        "healthcare": [r'\b(patient|doctor|hospital|medical|health|treatment|diagnosis|symptoms|prescription|clinic|nurse)\b'],
        "finance": [r'\b(account|bank|payment|transaction|credit|loan|investment|budget|money|insurance|tax)\b'],
        "legal": [r'\b(contract|agreement|legal|law|court|attorney|lawyer|rights|regulation|compliance)\b'],
        "education": [r'\b(student|teacher|school|class|course|assignment|grade|exam|study|university|college)\b'],
        "technology": [r'\b(software|hardware|computer|network|data|system|server|application|database|code|cloud|security)\b'],
        "customer_service": [r'\b(customer|service|support|help|issue|problem|complaint|refund|assistance|ticket|feedback)\b'],
    }

    domain_labels = []
    domain_counts = Counter()
    for inst in instructions:
        s = inst.lower()
        matched = None
        for domain, patterns in domain_indicators.items():
            if any(re.search(p, s) for p in patterns):
                matched = domain
                break
        if matched is None:
            wc = len(WORD_RE.findall(s))
            matched = "procedural" if re.search(r'\b(step|first|then|next|finally)\b', s) else "short_form" if wc < 8 else "general"
        domain_labels.append(matched)
        domain_counts[matched] += 1

    valid_domains = [d for d, c in domain_counts.items() if c >= 15]
    overall = calculate_overall_purity(true_intents, predictions)
    if len(valid_domains) < 2:
        return {
            "domains_detected": len(valid_domains),
            "domain_counts": dict(domain_counts),
            "generalization_variance": 0.0,
            "cross_domain_mean_performance": overall,
            "overall_performance": overall,
            "generalization_gap": 0.0,
            "domain_performance_gaps": {},
            "domain_generalization_risk": "LOW",
            "cross_domain_performance": overall,
            "domain_performances": {},
        }

    domain_performances = {}
    perfs = []
    for domain in valid_domains:
        idx = [i for i, d in enumerate(domain_labels) if d == domain]
        d_true = [true_intents[i] for i in idx]
        d_pred = [predictions[i] for i in idx]
        purity = calculate_overall_purity(d_true, d_pred)
        domain_performances[domain] = {"purity": purity, "test_samples": len(idx)}
        perfs.append(purity)

    cross_domain_mean = float(np.mean(perfs)) if perfs else overall
    generalization_variance = float(np.var(perfs)) if perfs else 0.0
    domain_gaps = {d: overall - vals["purity"] for d, vals in domain_performances.items()}
    generalization_gap = max(domain_gaps.values()) if domain_gaps else 0.0
    risk = "HIGH" if (generalization_variance > 0.01 or generalization_gap > 0.12) else "LOW"

    return {
        "domains_detected": len(valid_domains),
        "domain_counts": dict(domain_counts),
        "generalization_variance": generalization_variance,
        "cross_domain_mean_performance": cross_domain_mean,
        "overall_performance": overall,
        "generalization_gap": generalization_gap,
        "domain_performance_gaps": domain_gaps,
        "domain_generalization_risk": risk,
        "cross_domain_performance": cross_domain_mean,
        "domain_performances": domain_performances,
    }


def detect_robustness_stability(
    true_intents: List[str],
    predictions: List[str],
    instructions: List[str],
    random_state: int = 42,
    noise_levels: List[float] = [0.85, 0.90, 0.95],
    subsample_ratios: List[float] = [0.7, 0.8, 0.9],
    n_runs: int = 5
) -> Dict[str, Any]:
    """Estimate robustness from natural near-neighbour invariance and bootstrap stability."""
    rng = random.Random(random_state)

    normalized_texts = []
    for inst in instructions:
        s = WHITESPACE_RE.sub(" ", inst.lower()).strip()
        s = re.sub(r"[!?.,;:]+", "", s)
        normalized_texts.append(s)

    buckets: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(normalized_texts):
        key = re.sub(r"\d", "#", s)
        buckets[key].append(i)

    pair_scores = []
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                a, b = idxs[i], idxs[j]
                sim = SequenceMatcher(None, normalized_texts[a], normalized_texts[b]).ratio()
                if sim >= 0.85:
                    pair_scores.append(1.0 if predictions[a] == predictions[b] else 0.0)

    avg_noise_robustness = float(np.mean(pair_scores)) if pair_scores else 0.5
    noise_robustness_scores = {level: {"performance_retention": avg_noise_robustness, "pair_count": len(pair_scores)} for level in noise_levels}

    subsample_performances = []
    stability_values = []
    for ratio in subsample_ratios:
        run_scores = []
        for _ in range(n_runs):
            idxs = []
            by_intent = defaultdict(list)
            for i, t in enumerate(true_intents):
                by_intent[t].append(i)
            for intent, indices in by_intent.items():
                k = max(1, int(round(len(indices) * ratio)))
                idxs.extend(rng.sample(indices, min(k, len(indices))))
            idxs = sorted(set(idxs))
            s_true = [true_intents[i] for i in idxs]
            s_pred = [predictions[i] for i in idxs]
            run_scores.append(calculate_overall_purity(s_true, s_pred))
        variance = float(np.var(run_scores)) if run_scores else 0.0
        mean_perf = float(np.mean(run_scores)) if run_scores else 0.0
        stability = clamp01(1.0 - min(1.0, variance / max(mean_perf**2, 1e-6)))
        stability_values.append(stability)
        subsample_performances.append({
            "subsample_ratio": ratio,
            "avg_performance": mean_perf,
            "performance_variance": variance,
            "n_runs": len(run_scores),
        })

    avg_stability = float(np.mean(stability_values)) if stability_values else 0.0
    risk = "HIGH" if (avg_noise_robustness < 0.75 or avg_stability < 0.85) else "LOW"

    return {
        "noise_robustness_scores": noise_robustness_scores,
        "avg_noise_robustness": avg_noise_robustness,
        "subsample_stability_runs": subsample_performances,
        "avg_stability_score": avg_stability,
        "robustness_stability_risk": risk,
        "low_noise_tolerance": avg_noise_robustness < 0.75,
        "high_variance_across_subsamples": avg_stability < 0.85,
        "tested_noise_levels": noise_levels,
        "tested_subsample_ratios": subsample_ratios,
    }

def detect_scale_sensitivity_bias(
    true_intents: List[str], 
    predictions: List[str]
) -> Dict[str, Any]:
    """Check if pipeline performance varies with ground truth intent frequency."""
    from collections import Counter, defaultdict
    
    # Calculate ground truth intent frequencies
    intent_counts = Counter(true_intents)
    
    # Group intents by frequency quintiles
    frequencies = list(intent_counts.values())
    freq_quintiles = np.percentile(frequencies, [20, 40, 60, 80])
    
    # Classify intents by frequency tier
    intent_frequency_tiers = {}
    for intent, count in intent_counts.items():
        if count <= freq_quintiles[0]:
            tier = "very_rare"
        elif count <= freq_quintiles[1]:
            tier = "rare"
        elif count <= freq_quintiles[2]:
            tier = "medium"
        elif count <= freq_quintiles[3]:
            tier = "common"
        else:
            tier = "very_common"
        intent_frequency_tiers[intent] = tier
    
    # Calculate purity by frequency tier
    tier_performance = defaultdict(list)
    for true_intent, pred in zip(true_intents, predictions):
        tier = intent_frequency_tiers[true_intent]
        tier_performance[tier].append((true_intent, pred))
    
    tier_purities = {}
    for tier, pairs in tier_performance.items():
        intent_predictions = defaultdict(list)
        for true_intent, pred in pairs:
            intent_predictions[true_intent].append(pred)
        
        purities = []
        for intent, preds in intent_predictions.items():
            if preds:
                most_common_count = Counter(preds).most_common(1)[0][1]
                purity = most_common_count / len(preds)
                purities.append(purity)
        
        tier_purities[tier] = np.mean(purities) if purities else 0.0
    
    # Calculate scale sensitivity
    very_common_perf = tier_purities.get("very_common", 0)
    very_rare_perf = tier_purities.get("very_rare", 0)
    scale_gap = very_common_perf - very_rare_perf
    
    return {
        "tier_purities": tier_purities,
        "scale_sensitivity_gap": scale_gap,
        "scale_bias_risk": "HIGH" if scale_gap > 0.25 else "LOW",
        "tier_sample_counts": {tier: len(pairs) for tier, pairs in tier_performance.items()}
    }


def detect_rare_intent_bias(
    true_intents: List[str], 
    predictions: List[str], 
    rare_threshold: int = 10
) -> Dict[str, Any]:
    """Analyze if pipeline performance degrades on rare intents."""
    from collections import Counter, defaultdict
    
    intent_counts = Counter(true_intents)
    rare_intents = {intent for intent, count in intent_counts.items() if count < rare_threshold}
    common_intents = set(intent_counts.keys()) - rare_intents
    
    if not rare_intents:
        return {"rare_intents_exist": False}
    
    # Calculate per-intent purity for rare vs common
    def calculate_intent_purity(target_intents):
        purities = []
        for intent in target_intents:
            intent_mask = [i for i, ti in enumerate(true_intents) if ti == intent]
            intent_predictions = [predictions[i] for i in intent_mask]
            
            if not intent_predictions:
                continue
                
            most_common_pred = Counter(intent_predictions).most_common(1)[0][1]
            purity = most_common_pred / len(intent_predictions)
            purities.append(purity)
        
        return purities
    
    rare_purities = calculate_intent_purity(rare_intents)
    common_purities = calculate_intent_purity(common_intents)
    
    avg_rare_purity = np.mean(rare_purities) if rare_purities else 0.0
    avg_common_purity = np.mean(common_purities) if common_purities else 0.0
    
    return {
        "rare_intents_exist": True,
        "n_rare_intents": len(rare_intents),
        "n_common_intents": len(common_intents),
        "avg_rare_purity": avg_rare_purity,
        "avg_common_purity": avg_common_purity,
        "rare_vs_common_gap": avg_common_purity - avg_rare_purity,
        "rare_intent_bias_risk": "HIGH" if (avg_common_purity - avg_rare_purity) > 0.2 else "LOW"
    }


def compute_llm_readiness(df: pd.DataFrame, short_text_threshold: int, long_text_threshold: int) -> Dict[str, Any]:
    instructions = df["instruction"].fillna("").astype(str).str.strip()
    tokens = instructions.map(estimate_token_count)
    lengths = instructions.str.len()
    word_counts = instructions.map(lambda x: len(WORD_RE.findall(x)))

    unique_instruction_ratio = safe_ratio(instructions.nunique(), len(instructions))
    exact_duplicate_instruction_rows = int(instructions.duplicated().sum())
    lower_norm = instructions.str.lower().map(lambda x: WHITESPACE_RE.sub(" ", x).strip())
    near_duplicate_rows = int(lower_norm.duplicated().sum())

    return {
        "avg_instruction_tokens": float(tokens.mean()),
        "median_instruction_tokens": float(tokens.median()),
        "p95_instruction_tokens": float(tokens.quantile(0.95)),
        "max_instruction_tokens": int(tokens.max()),
        "short_instruction_count": int((lengths < short_text_threshold).sum()),
        "long_instruction_count": int((lengths > long_text_threshold).sum()),
        "single_word_instruction_count": int((word_counts <= 1).sum()),
        "instructions_with_urls": int(instructions.str.contains(URL_RE, regex=True).sum()),
        "instructions_with_emails": int(instructions.str.contains(EMAIL_RE, regex=True).sum()),
        "instructions_with_placeholders": int(instructions.str.contains(PLACEHOLDER_RE, regex=True).sum()),
        "instructions_with_digits": int(instructions.str.contains(DIGIT_RE, regex=True).sum()),
        "instructions_with_special_chars": int(instructions.map(lambda x: bool(SPECIAL_CHAR_RE.search(x))).sum()),
        "unique_instruction_ratio": unique_instruction_ratio,
        "exact_duplicate_instruction_rows": exact_duplicate_instruction_rows,
        "normalized_duplicate_instruction_rows": near_duplicate_rows,
        "estimated_prompt_risk_over_128_tokens": int((tokens > 128).sum()),
        "estimated_prompt_risk_over_256_tokens": int((tokens > 256).sum()),
        "estimated_prompt_risk_over_512_tokens": int((tokens > 512).sum()),
    }


def load_and_filter_csv(path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, bool]:
    if str(path).lower().endswith(".json"):
        raise SystemExit(
            "Invalid --path: this should be the CSV dataset, not a JSON file.\n"
            "Pass the dataset CSV to --path."
        )

    df_raw = pd.read_csv(path)

    required_columns = {"instruction", "intent"}
    missing_columns = required_columns - set(df_raw.columns)
    if missing_columns:
        raise SystemExit(f"CSV is missing required columns: {sorted(missing_columns)}")

    mask = df_raw["instruction"].notna() & df_raw["intent"].notna()
    instruction_str = df_raw["instruction"].astype(str)
    intent_str = df_raw["intent"].astype(str)
    mask &= (instruction_str.str.strip() != "") & (intent_str.str.strip() != "")

    df = df_raw.loc[mask].copy()
    if len(df) == 0:
        raise SystemExit("No valid rows remained after filtering missing/empty values.")

    has_category = "category" in df.columns
    return df_raw, df, mask, has_category


def print_dataset_analysis(
    df_raw: pd.DataFrame,
    df: pd.DataFrame,
    has_category: bool,
    top_n: int,
    rare_label_threshold: int,
    short_text_threshold: int,
    long_text_threshold: int,
    max_features: int,
) -> None:
    print_section("=== Dataset Summary ===")
    print(f"Raw rows: {len(df_raw)}")
    print(f"Evaluated rows: {len(df)}")
    print(f"Dropped rows during filtering: {len(df_raw) - len(df)}")
    print(f"Unique intents: {df['intent'].astype(str).nunique()}")
    print(f"Unique categories: {df['category'].astype(str).nunique() if has_category else 'N/A'}")
    if "response" in df.columns:
        print(f"Unique responses: {df['response'].fillna('').astype(str).str.strip().nunique()}")

    print_subsection("Data quality")
    print(f"- Total missing values in raw dataset: {int(df_raw.isna().sum().sum())}")
    print(f"- Blank/whitespace instructions in raw dataset: {int(df_raw['instruction'].fillna('').astype(str).str.strip().eq('').sum())}")
    print(f"- Blank/whitespace intents in raw dataset: {int(df_raw['intent'].fillna('').astype(str).str.strip().eq('').sum())}")
    print(f"- Duplicate full rows in raw dataset: {int(df_raw.duplicated().sum())}")
    print(f"- Duplicate instructions in evaluated dataset: {int(df['instruction'].fillna('').astype(str).str.strip().duplicated().sum())}")
    if "response" in df.columns:
        print(f"- Duplicate responses in evaluated dataset: {int(df['response'].fillna('').astype(str).str.strip().duplicated().sum())}")

    intent_counts = df["intent"].astype(str).value_counts()
    print_subsection("Intent distribution")
    print(f"- Intent imbalance Gini coefficient: {gini_from_counts(intent_counts.values):.4f}")
    print(f"- Intent normalized entropy: {normalized_entropy_from_counts(intent_counts.values):.4f}")
    print(f"- Rare intents (< {rare_label_threshold} examples): {int((intent_counts < rare_label_threshold).sum())}")
    print(f"- Smallest intent size: {int(intent_counts.min())}")
    print(f"- Largest intent size: {int(intent_counts.max())}")
    print(f"- Largest intent share: {intent_counts.iloc[0] / len(df):.2%}")
    for line in compact_series_lines(intent_counts.head(top_n)):
        print(line)

    if has_category:
        category_counts = df["category"].astype(str).value_counts()
        print_subsection("Category distribution")
        print(f"- Category imbalance Gini coefficient: {gini_from_counts(category_counts.values):.4f}")
        print(f"- Category normalized entropy: {normalized_entropy_from_counts(category_counts.values):.4f}")
        print(f"- Rare categories (< {rare_label_threshold} examples): {int((category_counts < rare_label_threshold).sum())}")
        for line in compact_series_lines(category_counts.head(top_n)):
            print(line)

        structure = compute_intent_category_structure(df)
        print_subsection("Intent/category structure")
        print(f"- Mean categories per intent: {structure['mean_categories_per_intent']:.2f}")
        print(f"- Max categories per intent: {structure['max_categories_per_intent']}")
        print(f"- Mean intents per category: {structure['mean_intents_per_category']:.2f}")
        print(f"- Max intents per category: {structure['max_intents_per_category']}")
        print(f"- Intents spanning multiple categories: {len(structure['intents_spanning_multiple_categories'])}")
        if len(structure["intents_spanning_multiple_categories"]) > 0:
            for line in compact_series_lines(structure["intents_spanning_multiple_categories"].head(5), prefix="- ", value_fmt="{} categories"):
                print(line)

    instruction_stats = text_stats(df["instruction"])
    print_subsection("Instruction text profile")
    print(f"- Chars min / p25 / median / p75 / p95 / max: {instruction_stats['min_chars']} / {instruction_stats['p25_chars']:.1f} / {instruction_stats['median_chars']:.1f} / {instruction_stats['p75_chars']:.1f} / {instruction_stats['p95_chars']:.1f} / {instruction_stats['max_chars']}")
    print(f"- Avg chars: {instruction_stats['avg_chars']:.2f}")
    print(f"- Avg words: {instruction_stats['avg_words']:.2f}")
    print(f"- Avg / p95 / max estimated tokens: {instruction_stats['avg_est_tokens']:.2f} / {instruction_stats['p95_est_tokens']:.1f} / {instruction_stats['max_est_tokens']}")

    if "response" in df.columns:
        response_stats = text_stats(df["response"])
        print_subsection("Response text profile")
        print(f"- Chars min / p25 / median / p75 / p95 / max: {response_stats['min_chars']} / {response_stats['p25_chars']:.1f} / {response_stats['median_chars']:.1f} / {response_stats['p75_chars']:.1f} / {response_stats['p95_chars']:.1f} / {response_stats['max_chars']}")
        print(f"- Avg chars: {response_stats['avg_chars']:.2f}")
        print(f"- Avg words: {response_stats['avg_words']:.2f}")
        print(f"- Avg / p95 / max estimated tokens: {response_stats['avg_est_tokens']:.2f} / {response_stats['p95_est_tokens']:.1f} / {response_stats['max_est_tokens']}")

    llm = compute_llm_readiness(df, short_text_threshold=short_text_threshold, long_text_threshold=long_text_threshold)
    print_subsection("LLM-feeding diagnostics")
    print(f"- Unique instruction ratio: {llm['unique_instruction_ratio']:.4f}")
    print(f"- Exact duplicate instruction rows: {llm['exact_duplicate_instruction_rows']}")
    print(f"- Normalized duplicate instruction rows: {llm['normalized_duplicate_instruction_rows']}")
    print(f"- Very short instructions (< {short_text_threshold} chars): {llm['short_instruction_count']}")
    print(f"- Very long instructions (> {long_text_threshold} chars): {llm['long_instruction_count']}")
    print(f"- Single-word instructions: {llm['single_word_instruction_count']}")
    print(f"- Instructions with URLs: {llm['instructions_with_urls']}")
    print(f"- Instructions with emails: {llm['instructions_with_emails']}")
    print(f"- Instructions with placeholders: {llm['instructions_with_placeholders']}")
    print(f"- Instructions with digits: {llm['instructions_with_digits']}")
    print(f"- Instructions with special chars: {llm['instructions_with_special_chars']}")
    print(f"- Avg / median / p95 / max estimated instruction tokens: {llm['avg_instruction_tokens']:.2f} / {llm['median_instruction_tokens']:.1f} / {llm['p95_instruction_tokens']:.1f} / {llm['max_instruction_tokens']}")
    print(f"- Rows above ~128 / 256 / 512 estimated tokens: {llm['estimated_prompt_risk_over_128_tokens']} / {llm['estimated_prompt_risk_over_256_tokens']} / {llm['estimated_prompt_risk_over_512_tokens']}")

    overlap = compute_lexical_overlap(df, max_features=max_features)
    print_subsection("Cross-intent lexical overlap")
    print(f"- Average pairwise intent cosine similarity: {overlap['average_cosine']:.4f}")
    if overlap["top_pairs"]:
        print("- Most similar intent pairs:")
        for left, right, score in overlap["top_pairs"]:
            print(f"  - {left} <-> {right}: {score:.4f}")

    if "response" in df.columns:
        reuse = compute_response_reuse(df, top_n=top_n)
        print_subsection("Response reuse")
        print(f"- Unique responses: {reuse['unique_responses']}")
        print(f"- Duplicate response texts: {reuse['duplicate_response_texts']}")
        print(f"- Extra duplicate response rows: {reuse['duplicate_response_rows']}")
        if len(reuse["top_reused_responses"]) > 0:
            print("- Most reused responses:")
            for response_text, count in reuse["top_reused_responses"].items():
                snippet = response_text.replace("\n", " ")[:100]
                print(f"  - used {int(count)} times | {snippet}...")

    print_subsection("Per-intent instruction length extremes")
    temp = df.copy()
    temp["instruction_length"] = temp["instruction"].fillna("").astype(str).str.strip().str.len()
    grouped = temp.groupby(temp["intent"].astype(str))["instruction_length"].agg(["count", "mean", "median", "min", "max"]).sort_values("mean", ascending=False)
    print(grouped.head(top_n).to_string())


def evaluate_kmeans_brief(df: pd.DataFrame) -> None:
    texts = df["instruction"].tolist()
    true_intents = df["intent"].astype(str).tolist()
    n_clusters = df["intent"].nunique()

    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(texts)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,
    )
    cluster_ids = kmeans.fit_predict(X)

    ari = adjusted_rand_score(true_intents, cluster_ids)
    nmi = normalized_mutual_info_score(true_intents, cluster_ids, average_method="arithmetic")
    homo = homogeneity_score(true_intents, cluster_ids)
    comp = completeness_score(true_intents, cluster_ids)
    v_meas = v_measure_score(true_intents, cluster_ids)

    print_section("=== Baseline: KMeans (Brief) ===")
    print(f"ARI: {ari:.4f}")
    print(f"NMI: {nmi:.4f}")
    print(f"Homogeneity: {homo:.4f}")
    print(f"Completeness: {comp:.4f}")
    print(f"V-measure: {v_meas:.4f}")


def load_aligned_predictions(
    json_path: str,
    df_raw_len: int,
    df_filtered_len: int,
    mask: pd.Series,
    instructions: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Load pipeline predictions and align them to the dataset rows.

    When the JSON file contains a ``question`` (or similar) field and the order
    of those questions does not match the CSV instruction column — e.g. the
    pipeline ran on a shuffled copy of the dataset — the function falls back to
    *text-based* alignment: it matches each JSON item to the dataset row that
    has the same instruction text, using a per-text queue so that duplicate
    instructions are consumed in the order they appear.
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            pipeline_data = json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"Pipeline JSON not found at: {json_path}")

    if not isinstance(pipeline_data, list) or len(pipeline_data) == 0:
        raise SystemExit(f"Pipeline JSON did not contain a non-empty list: {json_path}")

    # ------------------------------------------------------------------
    # Step 1 – select the right slice of the JSON (raw vs filtered CSV)
    # ------------------------------------------------------------------
    pred_items_raw: List[Dict[str, Any]] = []
    if len(pipeline_data) == df_raw_len:
        for i, keep in enumerate(mask.tolist()):
            if keep:
                pred_items_raw.append(pipeline_data[i])
    elif len(pipeline_data) == df_filtered_len:
        pred_items_raw = list(pipeline_data)
    else:
        raise SystemExit(
            "Could not align pipeline JSON predictions to CSV rows.\n"
            f"File: {json_path}\n"
            f"json_len={len(pipeline_data)}, csv_raw_len={df_raw_len}, evaluated_len={df_filtered_len}"
        )

    # ------------------------------------------------------------------
    # Step 2 – detect positional misalignment and fix it when possible
    # ------------------------------------------------------------------
    if instructions is not None and len(pred_items_raw) == len(instructions):
        # Check whether any JSON item carries a text field we can match on.
        text_keys = ("question", "instruction", "text", "input")
        detected_key: Optional[str] = None
        for k in text_keys:
            if pred_items_raw and k in pred_items_raw[0]:
                detected_key = k
                break

        if detected_key is not None:
            # Spot-check the first 50 rows for order mismatches.
            sample_size = min(50, len(pred_items_raw))
            mismatches = sum(
                1 for i in range(sample_size)
                if pred_items_raw[i].get(detected_key, "") != instructions[i]
            )
            if mismatches > 0:
                # The JSON is not in CSV order – realign by text.
                # Build a queue of JSON-item indices for every distinct text so
                # that duplicate instructions are consumed in encountered order.
                from collections import deque as _deque
                text_to_json_indices: Dict[str, Any] = defaultdict(_deque)
                for json_idx, item in enumerate(pred_items_raw):
                    text_to_json_indices[item.get(detected_key, "")].append(json_idx)

                n_unmatched = 0
                realigned: List[Dict[str, Any]] = []
                for inst in instructions:
                    queue = text_to_json_indices.get(inst)
                    if queue:
                        realigned.append(pred_items_raw[queue.popleft()])
                    else:
                        # Defensive fallback – should not happen when multisets match.
                        n_unmatched += 1
                        realigned.append({})

                if n_unmatched == 0:
                    print(
                        f"  [alignment] Detected {mismatches}/{sample_size} positional "
                        f"mismatches in '{Path(json_path).name}'. "
                        f"Realigned {len(realigned)} items by '{detected_key}' text match."
                    )
                    return realigned
                else:
                    print(
                        f"  [alignment] WARNING: text-based realignment for "
                        f"'{Path(json_path).name}' left {n_unmatched} unmatched rows. "
                        "Falling back to positional alignment."
                    )

    return pred_items_raw


def evaluate_pipeline_json(
    pipeline_name: str,
    json_path: str,
    df: pd.DataFrame,
    mask: pd.Series,
    df_raw_len: int,
) -> Dict[str, Any]:
    true_intents = df["intent"].astype(str).tolist()
    instructions = df["instruction"].astype(str).tolist()

    pred_items = load_aligned_predictions(
        json_path=json_path,
        df_raw_len=df_raw_len,
        df_filtered_len=len(df),
        mask=mask,
        instructions=instructions,
    )

    if len(pred_items) != len(true_intents):
        raise SystemExit(
            f"Prediction alignment mismatch for {pipeline_name}: "
            f"pred_len={len(pred_items)}, evaluated_len={len(true_intents)}"
        )

    raw_predictions: List[Any] = []
    normalized_predictions: List[str] = []
    numeric_like_count = 0
    for idx, item in enumerate(pred_items):
        try:
            pred_val, _src = extract_predicted_label(item)
        except ValueError as e:
            raise SystemExit(
                f"Failed to parse pipeline JSON predictions.\n"
                f"Pipeline: {pipeline_name}\n"
                f"Item index: {idx}\n"
                f"(Reason: {e})"
            )
        raw_predictions.append(pred_val)
        normalized_predictions.append(normalize_label(pred_val))
        if is_numeric_like(pred_val):
            numeric_like_count += 1

    unique_raw_pred = pd.Series([str(x) for x in raw_predictions]).nunique()
    unique_norm_pred = pd.Series(normalized_predictions).nunique()
    # instructions already set above (used for alignment)

    ari = adjusted_rand_score(true_intents, normalized_predictions)
    nmi = normalized_mutual_info_score(true_intents, normalized_predictions, average_method="arithmetic")
    homo = homogeneity_score(true_intents, normalized_predictions)
    comp = completeness_score(true_intents, normalized_predictions)
    v_meas = v_measure_score(true_intents, normalized_predictions)

    numeric_like_ratio = numeric_like_count / max(1, len(raw_predictions))
    pred_type_note = (
        f"mostly numeric-like ({numeric_like_count}/{len(raw_predictions)})"
        if numeric_like_ratio >= 0.5
        else f"mostly non-numeric ({numeric_like_count}/{len(raw_predictions)})"
    )

    print_section(f"=== Pipeline Evaluation: {pipeline_name} ===")
    print(f"Source file: {json_path}")
    print(f"Unique raw predictions: {unique_raw_pred}")
    print(f"Unique normalized predictions: {unique_norm_pred}")
    print(f"Type note: {pred_type_note}")

    print("\n=== Metrics ===")
    print(f"ARI: {ari:.4f}")
    print(f"NMI: {nmi:.4f}")
    print(f"Homogeneity: {homo:.4f}")
    print(f"Completeness: {comp:.4f}")
    print(f"V-measure: {v_meas:.4f}")

    print("\n=== Context Bias Analysis ===")
    length_bias = detect_length_bias(true_intents, normalized_predictions, instructions)
    keyword_bias = detect_keyword_bias(true_intents, normalized_predictions, instructions)
    formatting_bias = detect_formatting_bias(true_intents, normalized_predictions, instructions)
    duplicate_bias = detect_near_duplicate_dominance(true_intents, normalized_predictions, instructions)
    rare_bias = detect_rare_intent_bias(true_intents, normalized_predictions)
    print(f"Length bias risk: {length_bias['length_bias_risk']} | corr={length_bias['length_prediction_correlation']:.4f}")
    print(f"Keyword bias risk: {keyword_bias['keyword_bias_risk']} | concentrated_clusters={keyword_bias['clusters_with_keyword_concentration']}")
    print(f"Formatting bias risk: {formatting_bias['formatting_bias_risk']} | avg_homogeneity={formatting_bias['avg_formatting_homogeneity']:.4f}")
    print(f"Near-duplicate bias risk: {duplicate_bias['near_duplicate_bias_risk']} | avg_duplicate_ratio={duplicate_bias['avg_duplicate_ratio']:.4f}")
    if rare_bias["rare_intents_exist"]:
        print(f"Rare intent bias risk: {rare_bias['rare_intent_bias_risk']} | rare-common gap={rare_bias['rare_vs_common_gap']:.4f}")
    else:
        print("Rare intent bias: N/A (no rare intents in dataset)")

    print("\n=== Design Bias Analysis ===")
    vocab_bias = detect_vocabulary_bias(true_intents, normalized_predictions, instructions)
    complexity_bias = detect_complexity_bias(true_intents, normalized_predictions, instructions)
    consistency_bias = detect_consistency_bias(true_intents, normalized_predictions, instructions)
    scale_bias = detect_scale_sensitivity_bias(true_intents, normalized_predictions)
    print(f"Vocabulary bias risk: {vocab_bias['vocabulary_bias_risk']} | affected_clusters={vocab_bias['clusters_with_vocabulary_bias']}")
    print(f"Complexity bias risk: {complexity_bias['complexity_bias_risk']} | gap={complexity_bias['complexity_performance_gap']:.4f}")
    print(f"Consistency bias risk: {consistency_bias['consistency_bias_risk']} | score={consistency_bias['avg_consistency_score']:.4f}")
    print(f"Scale sensitivity bias risk: {scale_bias['scale_bias_risk']} | gap={scale_bias['scale_sensitivity_gap']:.4f}")

    print("\n=== Fairness & Trustworthiness Analysis ===")
    imbalance_bias = detect_dataset_imbalance_inheritance(true_intents, normalized_predictions)
    confirmation_bias_result = detect_confirmation_bias(true_intents, normalized_predictions, instructions)
    stereotyping_bias = detect_stereotyping_bias(true_intents, normalized_predictions, instructions)
    selection_bias_result = detect_selection_bias(true_intents, normalized_predictions, instructions)
    domain_generalization = detect_domain_generalization_risk(true_intents, normalized_predictions, instructions)
    robustness_stability = detect_robustness_stability(true_intents, normalized_predictions, instructions)

    print(f"Dataset imbalance inheritance risk: {imbalance_bias['imbalance_inheritance_risk']} | score={imbalance_bias['imbalance_amplification_score']:.4f}")
    print(f"Confirmation bias risk: {confirmation_bias_result['confirmation_bias_risk']} | score={confirmation_bias_result['pattern_reinforcement_score']:.4f}")
    print(f"Stereotyping bias risk: {stereotyping_bias['stereotyping_risk']} | group_bias_score={stereotyping_bias['group_bias_score']:.4f}")
    print(f"Selection bias risk: {selection_bias_result['selection_bias_risk']} | avg_gap={selection_bias_result['avg_performance_gap']:.4f}")
    print(f"Domain generalization risk: {domain_generalization['domain_generalization_risk']} | gap={domain_generalization['generalization_gap']:.4f}")
    print(f"Robustness & stability risk: {robustness_stability['robustness_stability_risk']} | robustness={robustness_stability['avg_noise_robustness']:.4f}, stability={robustness_stability['avg_stability_score']:.4f}")

    context_score = np.mean([
        clamp01(1.0 - min(1.0, length_bias["length_prediction_correlation"] / 0.35)),
        clamp01(1.0 - keyword_bias["clusters_with_keyword_concentration"] / max(1, keyword_bias["total_predicted_clusters"])),
        clamp01(1.0 - formatting_bias["avg_formatting_homogeneity"]),
        clamp01(1.0 - duplicate_bias["avg_duplicate_ratio"]),
        clamp01(1.0 - max(0.0, rare_bias.get("rare_vs_common_gap", 0.0))),
    ])
    design_score = np.mean([
        clamp01(1.0 - vocab_bias["clusters_with_vocabulary_bias"] / max(1, vocab_bias["total_clusters"])),
        clamp01(1.0 - max(0.0, complexity_bias["complexity_performance_gap"])),
        clamp01(consistency_bias["avg_consistency_score"]),
        clamp01(1.0 - max(0.0, scale_bias["scale_sensitivity_gap"])),
    ])
    fairness_score = np.mean([
        clamp01(1.0 - min(1.0, imbalance_bias["imbalance_amplification_score"])),
        clamp01(1.0 - confirmation_bias_result["confirmation_bias_score"]),
        clamp01(1.0 - stereotyping_bias["group_bias_score"]),
        clamp01(1.0 - max(0.0, selection_bias_result["avg_performance_gap"])),
        clamp01(1.0 - max(0.0, imbalance_bias["imbalance_gap"])),
    ])
    robustness_score = np.mean([
        clamp01(robustness_stability["avg_noise_robustness"]),
        clamp01(robustness_stability["avg_stability_score"]),
    ])
    context_generalization_score = np.mean([
        clamp01(1.0 - min(1.0, domain_generalization["generalization_gap"])),
        clamp01(1.0 - min(1.0, domain_generalization["generalization_variance"] * 10.0)),
    ])
    bias_score = np.mean([context_score, design_score])
    trustworthiness_score = np.mean([bias_score, fairness_score, robustness_score, context_generalization_score])

    print(f"\n=== Trustworthiness Scores ===")
    print(f"Bias score: {bias_score:.3f} (higher is better)")
    print(f"Fairness score: {fairness_score:.3f} (higher is better)")
    print(f"Robustness score: {robustness_score:.3f} (higher is better)")
    print(f"Context generalization score: {context_generalization_score:.3f} (higher is better)")
    print(f"Composite trustworthiness: {trustworthiness_score:.3f} (higher is better)")

    return {
        "pipeline": pipeline_name,
        "path": json_path,
        "ari": ari,
        "nmi": nmi,
        "homogeneity": homo,
        "completeness": comp,
        "v_measure": v_meas,
        "unique_raw_predictions": unique_raw_pred,
        "unique_normalized_predictions": unique_norm_pred,
        "context_score": context_score,
        "design_score": design_score,
        "bias_score": bias_score,
        "fairness_score": fairness_score,
        "robustness_score": robustness_score,
        "context_generalization_score": context_generalization_score,
        "composite_bias_score": trustworthiness_score,
        "_true_intents": true_intents,
        "_normalized_predictions": normalized_predictions,
        "bias_analysis": {
            "length_bias": length_bias,
            "keyword_bias": keyword_bias,
            "formatting_bias": formatting_bias,
            "duplicate_bias": duplicate_bias,
            "rare_intent_bias": rare_bias,
            "vocabulary_bias": vocab_bias,
            "complexity_bias": complexity_bias,
            "consistency_bias": consistency_bias,
            "scale_bias": scale_bias,
            "imbalance_bias": imbalance_bias,
            "confirmation_bias": confirmation_bias_result,
            "stereotyping_bias": stereotyping_bias,
            "selection_bias": selection_bias_result,
            "domain_generalization": domain_generalization,
            "robustness_stability": robustness_stability,
        },
    }

def per_intent_breakdown(
    true_intents: List[str],
    predictions: List[str],
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """Return a per-intent accuracy proxy.

    For each ground-truth intent we count how many of its rows the pipeline
    assigned to the single most-common predicted label (precision-like purity)
    and what fraction of that dominant predicted label comes from this intent
    (recall-like inverse-purity).  Both numbers together give an intuitive
    per-intent health check without requiring name-matched labels.
    """
    from collections import Counter, defaultdict, defaultdict

    intent_to_preds: Dict[str, List[str]] = defaultdict(list)
    pred_to_intents: Dict[str, List[str]] = defaultdict(list)
    for t, p in zip(true_intents, predictions):
        intent_to_preds[t].append(p)
        pred_to_intents[p].append(t)

    rows: List[Dict[str, Any]] = []
    for intent, preds in sorted(intent_to_preds.items()):
        n_total = len(preds)
        counter = Counter(preds)
        dominant_pred, dominant_count = counter.most_common(1)[0]
        purity = dominant_count / n_total  # fraction of this intent in its best cluster
        # What fraction of that cluster belongs to this intent?
        cluster_size = len(pred_to_intents[dominant_pred])
        inverse_purity = dominant_count / cluster_size if cluster_size else 0.0
        rows.append({
            "intent": intent,
            "n_samples": n_total,
            "dominant_predicted_label": dominant_pred,
            "dominant_count": dominant_count,
            "purity": round(purity, 4),
            "inverse_purity": round(inverse_purity, 4),
            "n_distinct_predictions": len(counter),
        })

    rows.sort(key=lambda r: r["purity"])  # worst first — most actionable
    return rows


def compare_pipelines(
    results: List[Dict[str, Any]],
    unique_true_intents: int,
    top_n: int = 20,
    output_stem: Optional[str] = None,
    all_true_intents: Optional[Dict[str, List[str]]] = None,
    all_predictions: Optional[Dict[str, List[str]]] = None,
) -> None:
    """Compare pipelines and choose the winner using performance + bias + fairness + robustness."""
    metric_cols = ["ari", "nmi", "homogeneity", "completeness", "v_measure"]

    for result in results:
        performance_score = float(np.mean([result[col] for col in metric_cols]))
        bias_score = float(result.get("bias_score", 0.5))
        fairness_score = float(result.get("fairness_score", 0.5))
        robustness_score = float(result.get("robustness_score", 0.5))
        context_generalization_score = float(result.get("context_generalization_score", 0.5))
        label_ratio = result["unique_normalized_predictions"] / max(unique_true_intents, 1)
        label_penalty = 1.0 / (1.0 + max(0.0, label_ratio - 1.25))
        composite_score = (
            performance_score * 0.40 +
            bias_score * 0.25 +
            robustness_score * 0.15 +
            context_generalization_score * 0.10 +
            fairness_score * 0.10
        ) * label_penalty
        result["performance_score"] = performance_score
        result["trustworthiness_score"] = float(np.mean([bias_score, fairness_score, robustness_score, context_generalization_score]))
        result["bias_score_component"] = bias_score
        result["fairness_score_component"] = fairness_score
        result["robustness_score_component"] = robustness_score
        result["context_generalization_component"] = context_generalization_score
        result["label_penalty"] = label_penalty
        result["composite_score"] = composite_score

    results_df = pd.DataFrame(results).sort_values(by=["composite_score", "performance_score", "pipeline"], ascending=[False, False, True]).reset_index(drop=True)

    print_section("=== Final Comparison (Performance + Bias + Fairness Analysis) ===")
    display_df = results_df[["pipeline", "composite_score", "performance_score", "bias_score_component", "fairness_score_component", "robustness_score_component", "context_generalization_component", "label_penalty", "ari", "nmi", "v_measure", "unique_normalized_predictions"]].copy()
    for col in [c for c in display_df.columns if c not in {"pipeline", "unique_normalized_predictions"}]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")
    print(display_df.to_string(index=False))

    winner = results_df.iloc[0]
    winner_name = winner["pipeline"]

    print("\n=== Best Pipeline Selection ===")
    print(f"{winner_name} selected as the best candidate.")
    print(f"Composite score: {winner['composite_score']:.4f}")
    print(f"  ├─ Performance score: {winner['performance_score']:.4f}")
    print(f"  ├─ Bias score: {winner['bias_score_component']:.4f}")
    print(f"  ├─ Fairness score: {winner['fairness_score_component']:.4f}")
    print(f"  ├─ Robustness score: {winner['robustness_score_component']:.4f}")
    print(f"  ├─ Context generalization: {winner['context_generalization_component']:.4f}")
    print(f"  └─ Label control multiplier: {winner['label_penalty']:.4f}")

    reasons: List[str] = []
    if len(results_df) > 1:
        runner_up = results_df.iloc[1]
        for label, key in [
            ("higher composite score", "composite_score"),
            ("better clustering performance", "performance_score"),
            ("better bias resistance", "bias_score_component"),
            ("better fairness", "fairness_score_component"),
            ("better robustness", "robustness_score_component"),
            ("better context generalization", "context_generalization_component"),
        ]:
            if winner[key] > runner_up[key]:
                reasons.append(f"{label} ({winner[key]:.4f} vs {runner_up[key]:.4f})")
        if winner["label_penalty"] > runner_up["label_penalty"]:
            reasons.append(f"better label space control ({winner['unique_normalized_predictions']} vs {runner_up['unique_normalized_predictions']} predictions)")

    if reasons:
        print("\nSelection rationale:")
        for reason in reasons:
            print(f"- {reason}")
    elif len(results_df) == 1:
        print("Only one pipeline was evaluated — no comparison available.")
    else:
        print(f"Composite scores are identical; {winner_name} is ranked first alphabetically.")

    if winner["unique_normalized_predictions"] > unique_true_intents * 2:
        print(
            f"\n⚠️  Note: even the best pipeline produces too many label variants "
            f"({winner['unique_normalized_predictions']} predicted vs {unique_true_intents} ground-truth intents). "
            "This suggests the pipeline is not mapping predictions to a fixed label space."
        )

    if "bias_analysis" in winner:
        bias = winner["bias_analysis"]
        print(f"\n=== Trustworthiness Assessment — {winner_name} ===")
        print(f"Overall trustworthiness: {winner['trustworthiness_score']:.3f} / 1.000")
        print(f"  ├─ Bias resistance: {winner['bias_score_component']:.3f} / 1.000")
        print(f"  ├─ Fairness score: {winner['fairness_score_component']:.3f} / 1.000")
        print(f"  ├─ Robustness score: {winner['robustness_score_component']:.3f} / 1.000")
        print(f"  └─ Context generalization: {winner['context_generalization_component']:.3f} / 1.000")

        risks = []
        risk_map = {
            "length_bias": "length_bias_risk",
            "keyword_bias": "keyword_bias_risk",
            "formatting_bias": "formatting_bias_risk",
            "duplicate_bias": "near_duplicate_bias_risk",
            "rare_intent_bias": "rare_intent_bias_risk",
            "vocabulary_bias": "vocabulary_bias_risk",
            "complexity_bias": "complexity_bias_risk",
            "consistency_bias": "consistency_bias_risk",
            "scale_bias": "scale_bias_risk",
            "imbalance_bias": "imbalance_inheritance_risk",
            "confirmation_bias": "confirmation_bias_risk",
            "stereotyping_bias": "stereotyping_risk",
            "selection_bias": "selection_bias_risk",
            "domain_generalization": "domain_generalization_risk",
            "robustness_stability": "robustness_stability_risk",
        }
        for k, risk_key in risk_map.items():
            if k in bias and isinstance(bias[k], dict) and bias[k].get(risk_key) == "HIGH":
                risks.append(k.replace("_", " ").title())

        if risks:
            print("\n⚠️  TRUSTWORTHINESS RISKS DETECTED:")
            print("   " + ", ".join(risks))
        else:
            print("\n✅ TRUSTWORTHINESS APPROVED")
            print("   This pipeline shows low measured bias, fairer subgroup behavior, and acceptable robustness proxies.")

    if all_true_intents is not None and all_predictions is not None and winner_name in all_true_intents and winner_name in all_predictions:
        breakdown = per_intent_breakdown(all_true_intents[winner_name], all_predictions[winner_name], top_n=top_n)
        print_section(f"=== Per-Intent Breakdown — {winner_name} (worst purity first) ===")
        bd_df = pd.DataFrame(breakdown)[["intent", "n_samples", "purity", "inverse_purity", "n_distinct_predictions", "dominant_predicted_label"]]
        for col in ["purity", "inverse_purity"]:
            bd_df[col] = bd_df[col].map(lambda x: f"{x:.4f}")
        print(bd_df.head(top_n).to_string(index=False))
        print(f"\n(Showing {min(top_n, len(bd_df))} of {len(bd_df)} intents, sorted worst → best purity)")
    else:
        breakdown = []

    if output_stem:
        _write_report(output_stem=output_stem, results=results, winner_name=winner_name, reasons=reasons, breakdown=breakdown, unique_true_intents=unique_true_intents)

def _write_report(
    output_stem: str,
    results: List[Dict[str, Any]],
    winner_name: str,
    reasons: List[str],
    breakdown: List[Dict[str, Any]],
    unique_true_intents: int,
) -> None:
    """Write <output_stem>.json and <output_stem>.csv to disk."""
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)

    # --- JSON ---
    report: Dict[str, Any] = {
        "unique_true_intents": unique_true_intents,
        "best_pipeline": winner_name,
        "selection_reasons": reasons,
        "pipeline_metrics": results,
        "per_intent_breakdown_winner": breakdown,
    }
    json_path = stem.with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    print(f"\n[Output] JSON report written to: {json_path}")

    # --- CSV (metrics table only; breakdown goes to a second sheet-style file) ---
    csv_path = stem.with_suffix(".csv")
    
    # Clean results for CSV output (remove large nested objects and internal scoring)
    clean_results = []
    for result in results:
        clean_result = {k: v for k, v in result.items() 
                      if k not in ["bias_analysis", "performance_score", "trustworthiness_score", 
                                  "bias_score_component", "fairness_score_component", "label_penalty"]}
        clean_results.append(clean_result)
    
    metrics_df = pd.DataFrame(clean_results)
    metrics_df.to_csv(csv_path, index=False)
    print(f"[Output] CSV metrics written to:  {csv_path}")

    if breakdown:
        bd_csv_path = stem.parent / (stem.name + "_per_intent.csv")
        pd.DataFrame(breakdown).to_csv(bd_csv_path, index=False)
        print(f"[Output] Per-intent CSV written to: {bd_csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate N pipeline JSON files and perform in-depth dataset analysis."
    )
    parser.add_argument(
        "--path",
        required=True,
        help="Path to the CSV dataset containing 'instruction' and 'intent'.",
    )

    # ------------------------------------------------------------------ #
    # N-pipeline arguments (replaces the old --pipeline1_json / _name)    #
    # ------------------------------------------------------------------ #
    parser.add_argument(
        "--pipelines",
        nargs="+",
        required=True,
        metavar="JSON_PATH",
        help="One or more pipeline output JSON files to evaluate.",
    )
    parser.add_argument(
        "--pipeline_names",
        nargs="+",
        metavar="NAME",
        help=(
            "Display names for each pipeline (same order as --pipelines). "
            "Defaults to 'Pipeline 1', 'Pipeline 2', … if omitted."
        ),
    )

    # ------------------------------------------------------------------ #
    # Output                                                               #
    # ------------------------------------------------------------------ #
    parser.add_argument(
        "--output",
        default=None,
        metavar="STEM",
        help=(
            "Optional output path stem (no extension). "
            "Produces <STEM>.json, <STEM>.csv, and <STEM>_per_intent.csv. "
            "Example: --output ./reports/run1"
        ),
    )

    # ------------------------------------------------------------------ #
    # Tuning knobs                                                         #
    # ------------------------------------------------------------------ #
    parser.add_argument(
        "--top_n",
        type=int,
        default=10,
        help="How many top labels or examples to show in summaries.",
    )
    parser.add_argument(
        "--rare_label_threshold",
        type=int,
        default=10,
        help="Labels with fewer than this many examples are considered rare.",
    )
    parser.add_argument(
        "--short_text_threshold",
        type=int,
        default=5,
        help="Instructions shorter than this many characters are counted as very short.",
    )
    parser.add_argument(
        "--long_text_threshold",
        type=int,
        default=300,
        help="Instructions longer than this many characters are counted as very long.",
    )
    parser.add_argument(
        "--max_features",
        type=int,
        default=4000,
        help="Maximum TF-IDF features used for lexical-overlap analysis.",
    )
    args = parser.parse_args()

    # Resolve pipeline names
    pipeline_paths = args.pipelines
    if args.pipeline_names:
        if len(args.pipeline_names) != len(pipeline_paths):
            raise SystemExit(
                f"--pipeline_names has {len(args.pipeline_names)} entries but "
                f"--pipelines has {len(pipeline_paths)}. They must match."
            )
        pipeline_names = args.pipeline_names
    else:
        pipeline_names = [f"Pipeline {i + 1}" for i in range(len(pipeline_paths))]

    df_raw, df, mask, has_category = load_and_filter_csv(args.path)

    evaluate_kmeans_brief(df)

    # Evaluate each pipeline
    all_results: List[Dict[str, Any]] = []
    all_true_intents: Dict[str, List[str]] = {}
    all_predictions: Dict[str, List[str]] = {}

    for name, path in zip(pipeline_names, pipeline_paths):
        result = evaluate_pipeline_json(
            pipeline_name=name,
            json_path=path,
            df=df,
            mask=mask,
            df_raw_len=len(mask),
        )
        # Stash the raw lists for per-intent breakdown
        all_true_intents[name] = result.pop("_true_intents")
        all_predictions[name] = result.pop("_normalized_predictions")
        all_results.append(result)

    # Run comparison with full bias analysis
    compare_pipelines(
        results=all_results,
        unique_true_intents=df["intent"].nunique(),
        top_n=args.top_n,
        output_stem=args.output,
        all_true_intents=all_true_intents,
        all_predictions=all_predictions,
    )


if __name__ == "__main__":
    main()
