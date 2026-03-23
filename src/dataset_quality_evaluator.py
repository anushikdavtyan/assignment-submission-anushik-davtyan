"""
Usage Instructions:

This script validates a customer-support CSV for:
- data quality
- label distribution
- category and intent coverage
- edge cases relevant to clustering / LLM datasets
- flags / language-tag analysis
- placeholder-aware diversity and repetition
- semantic overlap between intents

How to run:

python3 analyze_csv_pandas_enhanced.py \
  --path /path/to/dataset.csv
  
"""

import argparse
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


SEPARATOR = "=" * 88
PLACEHOLDER_RE = re.compile(r"\{\{.*?\}\}")
PLACEHOLDER_TOKEN_RE = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
FLAG_MEANINGS = {
    "M": "Morphological variation",
    "L": "Semantic / lexical variation",
    "B": "Basic syntactic structure",
    "I": "Interrogative structure",
    "C": "Coordinated syntactic structure",
    "N": "Negation",
    "P": "Politeness variation",
    "Q": "Colloquial variation",
    "W": "Offensive language",
    "K": "Keyword mode",
    "E": "Use of abbreviations",
    "Z": "Errors and typos",
    # Sometimes observed / documented in broader Bitext tagging references.
    "S": "Slang or style variation",
    "V": "Variant wording / phrasing mode",
    "D": "Indirect speech",
    "G": "Regional variation",
    "R": "Respect structures",
    "Y": "Code switching",
}
FORCE_INCLUDE_SKEW_FLAGS = {"K", "S", "V", "N", "W", "E"}
DEFAULT_SKIP_IF_NOT_SKEWED = {"B", "L", "C", "P", "Z"}


def print_header(title: str) -> None:
    print("\n" + SEPARATOR)
    print(title)
    print(SEPARATOR)


def compact_text(value, max_len: int = 140) -> str:
    text = "" if pd.isna(value) else str(value).replace("\n", " ").strip()
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def strip_placeholders(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value)
    text = PLACEHOLDER_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_without_placeholders(value) -> str:
    return normalize_text(strip_placeholders(value))


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def count_blank_strings(series: pd.Series) -> int:
    return int(series.astype("string").fillna("").str.strip().eq("").sum())


def infer_text_columns(df: pd.DataFrame, label_columns: List[str]) -> List[str]:
    preferred_order = [
        "instruction",
        "question",
        "text",
        "utterance",
        "query",
        "prompt",
        "response",
        "answer",
        "target",
        "completion",
        "flags",
    ]
    object_cols = [
        c for c in df.columns if df[c].dtype == "object" or str(df[c].dtype).startswith("string")
    ]
    text_cols = [c for c in object_cols if c not in label_columns]
    ordered = [c for c in preferred_order if c in text_cols]
    ordered += [c for c in text_cols if c not in ordered]
    return ordered


def split_semantic_and_aux_text_columns(text_columns: List[str]) -> Tuple[List[str], List[str]]:
    semantic_candidates = ["instruction", "question", "text", "utterance", "query", "prompt", "response", "answer", "target", "completion"]
    semantic_text_columns = [c for c in text_columns if c in semantic_candidates]
    auxiliary_text_columns = [c for c in text_columns if c not in semantic_text_columns]
    return semantic_text_columns, auxiliary_text_columns


def infer_primary_text_column(text_columns: List[str]) -> Optional[str]:
    for candidate in ["instruction", "question", "text", "utterance", "query", "prompt"]:
        if candidate in text_columns:
            return candidate
    return text_columns[0] if text_columns else None


def label_distribution_table(series: pd.Series, label_name: str) -> pd.DataFrame:
    total = len(series)
    dist = (
        series.fillna("<NA>")
        .astype(str)
        .value_counts(dropna=False)
        .rename_axis(label_name)
        .reset_index(name="count")
    )
    dist["proportion_pct"] = (dist["count"] / total * 100).round(4)
    return dist


def normalized_value_inconsistency(series: pd.Series) -> pd.DataFrame:
    temp = pd.DataFrame({"raw": series.fillna("<NA>").astype(str)})
    temp["normalized"] = temp["raw"].map(normalize_text)
    grouped = temp.groupby("normalized")["raw"].agg(lambda s: sorted(set(s))).reset_index()
    grouped["variant_count"] = grouped["raw"].map(len)
    grouped = grouped[grouped["variant_count"] > 1].copy()
    grouped["variants"] = grouped["raw"].map(lambda vals: " | ".join(vals[:10]))
    return grouped[["normalized", "variant_count", "variants"]].sort_values(
        ["variant_count", "normalized"], ascending=[False, True]
    )


def get_length_stats(series: pd.Series, prefix: str) -> Dict[str, float]:
    text = series.astype("string").fillna("")
    char_len = text.str.len()
    word_len = text.str.split().map(len)
    return {
        f"{prefix}_char_min": int(char_len.min()) if len(char_len) else 0,
        f"{prefix}_char_p50": float(char_len.median()) if len(char_len) else 0.0,
        f"{prefix}_char_p95": float(char_len.quantile(0.95)) if len(char_len) else 0.0,
        f"{prefix}_char_max": int(char_len.max()) if len(char_len) else 0,
        f"{prefix}_word_min": int(word_len.min()) if len(word_len) else 0,
        f"{prefix}_word_p50": float(word_len.median()) if len(word_len) else 0.0,
        f"{prefix}_word_p95": float(word_len.quantile(0.95)) if len(word_len) else 0.0,
        f"{prefix}_word_max": int(word_len.max()) if len(word_len) else 0,
    }


def top_examples(df: pd.DataFrame, cols: List[str], n: int) -> str:
    if df.empty:
        return "None"
    preview = df.loc[:, [c for c in cols if c in df.columns]].head(n).copy()
    for col in preview.columns:
        preview[col] = preview[col].map(lambda x: compact_text(x, 100))
    return preview.to_string(index=False)


def print_df(df: pd.DataFrame, verbose: bool, default_rows: int = 10, index: bool = False) -> None:
    if df.empty:
        print("None")
        return
    to_show = df if verbose else df.head(default_rows)
    print(to_show.to_string(index=index))
    if not verbose and len(df) > len(to_show):
        print(f"... {len(df) - len(to_show)} more rows hidden. Re-run with --verbose to show all.")


def summarize_flag_code(flags_value) -> List[str]:
    if pd.isna(flags_value):
        return []
    raw = str(flags_value).strip().upper()
    return [ch for ch in raw if ch.isalpha()]


def js_divergence_from_baseline(flag_dist: pd.Series, baseline: pd.Series) -> float:
    aligned_index = sorted(set(flag_dist.index) | set(baseline.index))
    p = flag_dist.reindex(aligned_index, fill_value=0.0).astype(float).values
    q = baseline.reindex(aligned_index, fill_value=0.0).astype(float).values
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = (a > 0) & (b > 0)
        if not np.any(mask):
            return 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def build_flags_analysis(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    results = {
        "flag_combo_dist": pd.DataFrame(),
        "flag_letter_dist": pd.DataFrame(),
        "unknown_flag_letters": pd.DataFrame(),
        "flag_by_intent": pd.DataFrame(),
        "flag_by_category": pd.DataFrame(),
        "skewed_flag_summary": pd.DataFrame(),
    }
    if "flags" not in df.columns:
        return results

    temp = df[["flags", "intent", "category"]].copy()
    temp["flags_raw"] = temp["flags"].fillna("<NA>").astype(str).str.strip().str.upper()
    results["flag_combo_dist"] = label_distribution_table(temp["flags_raw"], "flags")

    temp["flag_letters"] = temp["flags_raw"].map(summarize_flag_code)
    exploded = temp.explode("flag_letters")
    exploded = exploded[exploded["flag_letters"].notna() & exploded["flag_letters"].ne("")].copy()
    if exploded.empty:
        return results

    letter_counts = exploded["flag_letters"].value_counts().rename_axis("flag").reset_index(name="count")
    letter_counts["proportion_pct"] = (letter_counts["count"] / len(df) * 100).round(4)
    letter_counts["meaning"] = letter_counts["flag"].map(lambda x: FLAG_MEANINGS.get(x, "Unknown / undocumented"))
    results["flag_letter_dist"] = letter_counts[["flag", "meaning", "count", "proportion_pct"]]
    results["unknown_flag_letters"] = letter_counts[~letter_counts["flag"].isin(FLAG_MEANINGS)].copy()

    by_intent = (
        exploded.groupby(["flag_letters", "intent"]).size().rename("count").reset_index()
        .sort_values(["flag_letters", "count", "intent"], ascending=[True, False, True])
    )
    by_intent["share_within_flag_pct"] = by_intent.groupby("flag_letters")["count"].transform(
        lambda s: (s / s.sum() * 100).round(4)
    )
    by_intent["meaning"] = by_intent["flag_letters"].map(lambda x: FLAG_MEANINGS.get(x, "Unknown / undocumented"))
    results["flag_by_intent"] = by_intent.rename(columns={"flag_letters": "flag"})

    by_category = (
        exploded.groupby(["flag_letters", "category"]).size().rename("count").reset_index()
        .sort_values(["flag_letters", "count", "category"], ascending=[True, False, True])
    )
    by_category["share_within_flag_pct"] = by_category.groupby("flag_letters")["count"].transform(
        lambda s: (s / s.sum() * 100).round(4)
    )
    by_category["meaning"] = by_category["flag_letters"].map(lambda x: FLAG_MEANINGS.get(x, "Unknown / undocumented"))
    results["flag_by_category"] = by_category.rename(columns={"flag_letters": "flag"})

    overall_intent = df["intent"].astype(str).value_counts(normalize=True)
    overall_category = df["category"].astype(str).value_counts(normalize=True)

    summary_rows = []
    for flag in sorted(exploded["flag_letters"].dropna().unique()):
        flag_rows = exploded[exploded["flag_letters"] == flag]
        intent_dist = flag_rows["intent"].astype(str).value_counts(normalize=True)
        category_dist = flag_rows["category"].astype(str).value_counts(normalize=True)

        intent_js = js_divergence_from_baseline(intent_dist, overall_intent)
        category_js = js_divergence_from_baseline(category_dist, overall_category)
        top_intent = intent_dist.idxmax()
        top_intent_pct = float(intent_dist.max() * 100)
        top_category = category_dist.idxmax()
        top_category_pct = float(category_dist.max() * 100)

        include_flag = (
            flag in FORCE_INCLUDE_SKEW_FLAGS
            or intent_js >= 0.02
            or category_js >= 0.02
            or (flag not in DEFAULT_SKIP_IF_NOT_SKEWED and (intent_js >= 0.01 or category_js >= 0.01))
        )

        if not include_flag:
            continue

        finding = (
            f"{flag} ({FLAG_MEANINGS.get(flag, 'Unknown / undocumented')}) is concentrated "
            f"{top_category_pct:.1f}% in {top_category} category, dominated by {top_intent} ({top_intent_pct:.1f}%)."
        )
        summary_rows.append(
            {
                "flag": flag,
                "meaning": FLAG_MEANINGS.get(flag, "Unknown / undocumented"),
                "rows_with_flag": int(len(flag_rows)),
                "flag_row_rate_pct": round(len(flag_rows) / len(df) * 100, 4),
                "top_category": top_category,
                "top_category_pct": round(top_category_pct, 4),
                "top_intent": top_intent,
                "top_intent_pct": round(top_intent_pct, 4),
                "intent_js_divergence": round(intent_js, 4),
                "category_js_divergence": round(category_js, 4),
                "finding": finding,
            }
        )

    results["skewed_flag_summary"] = pd.DataFrame(summary_rows).sort_values(
        ["category_js_divergence", "intent_js_divergence", "rows_with_flag"],
        ascending=[False, False, False],
    ) if summary_rows else pd.DataFrame()

    return results


def build_placeholder_and_dedup_analysis(df: pd.DataFrame, primary_text_col: Optional[str]) -> Dict[str, object]:
    result = {
        "overall": {},
        "per_intent": pd.DataFrame(),
        "placeholder_top_tokens": pd.DataFrame(),
    }
    if primary_text_col is None:
        return result

    temp = df[[primary_text_col, "intent", "category"]].copy()
    temp["raw_text"] = temp[primary_text_col].astype("string").fillna("")
    temp["norm_text"] = temp["raw_text"].map(normalize_text)
    temp["stripped_text"] = temp["raw_text"].map(strip_placeholders)
    temp["stripped_norm_text"] = temp["raw_text"].map(normalize_without_placeholders)
    temp["has_placeholder"] = temp["raw_text"].str.contains(PLACEHOLDER_RE)
    temp["placeholder_count"] = temp["raw_text"].str.count(PLACEHOLDER_RE)

    raw_unique = int(temp["norm_text"].nunique())
    stripped_unique = int(temp["stripped_norm_text"].nunique())
    total_rows = len(temp)
    placeholder_rows = int(temp["has_placeholder"].sum())
    total_placeholder_tokens = int(temp["placeholder_count"].sum())

    result["overall"] = {
        "rows": total_rows,
        "raw_unique_texts": raw_unique,
        "raw_dedup_ratio_pct": round((1 - safe_div(raw_unique, total_rows)) * 100, 4),
        "placeholder_stripped_unique_texts": stripped_unique,
        "placeholder_aware_dedup_ratio_pct": round((1 - safe_div(stripped_unique, total_rows)) * 100, 4),
        "placeholder_row_rate_pct": round(safe_div(placeholder_rows, total_rows) * 100, 4),
        "total_placeholder_tokens": total_placeholder_tokens,
        "avg_placeholder_tokens_per_placeholder_row": round(
            safe_div(total_placeholder_tokens, placeholder_rows), 4
        ),
    }

    per_intent_rows = []
    for intent_value, group in temp.groupby("intent", dropna=False):
        row_count = len(group)
        raw_u = int(group["norm_text"].nunique())
        stripped_u = int(group["stripped_norm_text"].nunique())
        placeholder_rows_intent = int(group["has_placeholder"].sum())
        per_intent_rows.append(
            {
                "intent": str(intent_value),
                "rows": row_count,
                "raw_unique_texts": raw_u,
                "raw_dedup_ratio_pct": round((1 - safe_div(raw_u, row_count)) * 100, 4),
                "placeholder_stripped_unique_texts": stripped_u,
                "placeholder_aware_dedup_ratio_pct": round((1 - safe_div(stripped_u, row_count)) * 100, 4),
                "placeholder_row_rate_pct": round(safe_div(placeholder_rows_intent, row_count) * 100, 4),
            }
        )
    result["per_intent"] = pd.DataFrame(per_intent_rows).sort_values(
        ["placeholder_aware_dedup_ratio_pct", "rows", "intent"],
        ascending=[False, False, True],
    )

    token_counter: Dict[str, int] = {}
    for raw_text in temp["raw_text"]:
        for token in PLACEHOLDER_TOKEN_RE.findall(str(raw_text)):
            token_norm = normalize_text(token)
            if token_norm:
                token_counter[token_norm] = token_counter.get(token_norm, 0) + 1
    if token_counter:
        tokens_df = (
            pd.DataFrame(
                [{"placeholder_token": k, "count": v} for k, v in token_counter.items()]
            )
            .sort_values(["count", "placeholder_token"], ascending=[False, True])
            .reset_index(drop=True)
        )
        tokens_df["proportion_of_placeholder_tokens_pct"] = (
            tokens_df["count"] / tokens_df["count"].sum() * 100
        ).round(4)
        result["placeholder_top_tokens"] = tokens_df

    return result


def build_semantic_overlap_analysis(df: pd.DataFrame, primary_text_col: Optional[str]) -> pd.DataFrame:
    if primary_text_col is None or not SKLEARN_AVAILABLE:
        return pd.DataFrame()

    temp = df[[primary_text_col, "intent"]].copy()
    temp["analysis_text"] = temp[primary_text_col].map(normalize_without_placeholders)
    intent_docs = (
        temp.groupby("intent")["analysis_text"]
        .agg(lambda s: " ".join([x for x in s if x]))
        .reset_index()
    )
    intent_docs = intent_docs[intent_docs["analysis_text"].str.strip() != ""].copy()
    if len(intent_docs) < 2:
        return pd.DataFrame()

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(intent_docs["analysis_text"])
    sims = cosine_similarity(matrix)

    rows = []
    intents = intent_docs["intent"].tolist()
    for i in range(len(intents)):
        for j in range(i + 1, len(intents)):
            rows.append(
                {
                    "intent_a": intents[i],
                    "intent_b": intents[j],
                    "cosine_similarity": round(float(sims[i, j]), 6),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["cosine_similarity", "intent_a", "intent_b"], ascending=[False, True, True]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhanced dataset analyzer")
    parser.add_argument("--path", required=True, help="Path to CSV file")
    parser.add_argument("--sample_rows", type=int, default=10, help="Example rows to print for edge-case sections")
    parser.add_argument("--top_k_similarity", type=int, default=15, help="Number of most-similar intent pairs to print")
    parser.add_argument("--verbose", action="store_true", help="Show full supporting tables instead of concise summaries")
    args = parser.parse_args()

    df = pd.read_csv(args.path)

    required_columns = ["category", "intent"]
    missing_required = [c for c in required_columns if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    total_rows = len(df)
    total_columns = len(df.columns)
    unique_categories = int(df["category"].nunique(dropna=True))
    unique_intents = int(df["intent"].nunique(dropna=True))
    text_columns = infer_text_columns(df, label_columns=required_columns)
    semantic_text_columns, auxiliary_text_columns = split_semantic_and_aux_text_columns(text_columns)
    primary_text_col = infer_primary_text_column(semantic_text_columns)

    # Data quality
    missing_per_column = df.isna().sum()
    missing_values_total = int(missing_per_column.sum())
    blank_per_object_column = pd.Series(dtype="int64")
    if semantic_text_columns:
        blank_per_object_column = pd.Series(
            {col: count_blank_strings(df[col]) for col in semantic_text_columns}, dtype="int64"
        ).sort_values(ascending=False)
    blank_values_total = int(blank_per_object_column.sum()) if len(blank_per_object_column) else 0
    exact_duplicate_rows = int(df.duplicated().sum())
    raw_dup_by_col = {}
    normalized_dup_by_col = {}
    for col in semantic_text_columns:
        raw_dup_by_col[col] = int(df[col].duplicated().sum())
        normalized_dup_by_col[col] = int(df[col].map(normalize_text).duplicated().sum())
    auxiliary_dup_by_col = {}
    for col in auxiliary_text_columns:
        auxiliary_dup_by_col[col] = int(df[col].map(normalize_text).duplicated().sum())

    # Label distribution
    intent_dist = label_distribution_table(df["intent"], "intent")
    category_dist = label_distribution_table(df["category"], "category")
    intent_counts = intent_dist["count"].to_numpy(dtype=float)
    intent_cov = float(np.std(intent_counts) / np.mean(intent_counts)) if len(intent_counts) and np.mean(intent_counts) else 0.0
    proportions = intent_counts / intent_counts.sum() if len(intent_counts) else np.array([])
    entropy = float(-(proportions * np.log2(proportions + 1e-12)).sum()) if len(proportions) else 0.0
    normalized_entropy = float(entropy / math.log2(len(intent_counts))) if len(intent_counts) > 1 else 1.0
    imbalance_ratio = float(intent_counts.max() / intent_counts.min()) if len(intent_counts) and intent_counts.min() else 0.0
    rare_intents_1 = intent_dist[intent_dist["count"] == 1].copy()
    rare_intents_le_5 = intent_dist[intent_dist["count"] <= 5].copy()
    rare_categories_le_3 = category_dist[category_dist["count"] <= 3].copy()

    # Coverage
    category_intent_crosstab = pd.crosstab(df["category"], df["intent"])
    total_cells = category_intent_crosstab.shape[0] * category_intent_crosstab.shape[1]
    non_zero_cells = int((category_intent_crosstab > 0).sum().sum())
    category_intent_density = safe_div(non_zero_cells, total_cells)
    category_to_unique_intents = (
        df.groupby("category")["intent"].nunique(dropna=True).reset_index(name="unique_intents")
        .sort_values(["unique_intents", "category"], ascending=[False, True])
    )
    intent_to_unique_categories = (
        df.groupby("intent")["category"].nunique(dropna=True).reset_index(name="unique_categories")
        .sort_values(["unique_categories", "intent"], ascending=[False, True])
    )
    multi_category_intents = intent_to_unique_categories[intent_to_unique_categories["unique_categories"] > 1].copy()

    category_internal_skew_rows = []
    for category_value, group in df.groupby("category", dropna=False):
        vc = group["intent"].value_counts(dropna=False)
        dominant_count = int(vc.iloc[0]) if len(vc) else 0
        category_internal_skew_rows.append(
            {
                "category": category_value,
                "rows": len(group),
                "unique_intents": int(group["intent"].nunique(dropna=True)),
                "dominant_intent_share_pct": round(safe_div(dominant_count, len(group)) * 100, 4),
            }
        )
    category_internal_skew_df = pd.DataFrame(category_internal_skew_rows).sort_values(
        ["dominant_intent_share_pct", "rows"], ascending=[False, False]
    )

    # Text quality / edge cases
    conflicting_label_examples = pd.DataFrame()
    conflicting_intent_examples = pd.DataFrame()
    response_reuse = pd.DataFrame()
    primary_outliers = pd.DataFrame()
    primary_tiny_texts = pd.DataFrame()

    if primary_text_col is not None:
        df_work = df.copy()
        df_work["_normalized_primary_text"] = df_work[primary_text_col].map(normalize_text)
        grouped_primary = (
            df_work.groupby("_normalized_primary_text")
            .agg(
                row_count=(primary_text_col, "size"),
                unique_categories=("category", lambda s: int(s.nunique(dropna=True))),
                unique_intents=("intent", lambda s: int(s.nunique(dropna=True))),
                example_text=(primary_text_col, "first"),
            )
            .reset_index()
        )
        conflicting_label_examples = grouped_primary[
            (grouped_primary["_normalized_primary_text"] != "")
            & ((grouped_primary["unique_categories"] > 1) | (grouped_primary["unique_intents"] > 1))
        ].sort_values(["unique_intents", "unique_categories", "row_count"], ascending=[False, False, False])
        conflicting_intent_examples = grouped_primary[
            (grouped_primary["_normalized_primary_text"] != "")
            & (grouped_primary["unique_intents"] > 1)
        ].sort_values(["unique_intents", "row_count"], ascending=[False, False])

        text_series = df_work[primary_text_col].astype("string").fillna("")
        char_len = text_series.str.len()
        word_len = text_series.str.split().map(len)
        char_p99 = float(char_len.quantile(0.99)) if len(char_len) else 0.0
        word_p99 = float(word_len.quantile(0.99)) if len(word_len) else 0.0
        primary_outliers = df_work[(char_len >= char_p99) | (word_len >= word_p99)].copy()
        primary_outliers["char_len"] = char_len.loc[primary_outliers.index]
        primary_outliers["word_len"] = word_len.loc[primary_outliers.index]
        primary_outliers = primary_outliers.sort_values(["word_len", "char_len"], ascending=False)
        primary_tiny_texts = df_work[(text_series.str.strip() != "") & (word_len <= 2)].copy()
        primary_tiny_texts["char_len"] = char_len.loc[primary_tiny_texts.index]
        primary_tiny_texts["word_len"] = word_len.loc[primary_tiny_texts.index]
        primary_tiny_texts = primary_tiny_texts.sort_values(["word_len", "char_len"], ascending=[True, True])

    if "response" in df.columns:
        response_grouped = (
            df.assign(_normalized_response=df["response"].map(normalize_text))
            .groupby("_normalized_response")
            .agg(
                row_count=("response", "size"),
                unique_categories=("category", lambda s: int(s.nunique(dropna=True))),
                unique_intents=("intent", lambda s: int(s.nunique(dropna=True))),
                example_response=("response", "first"),
            )
            .reset_index()
        )
        response_reuse = response_grouped[
            (response_grouped["_normalized_response"] != "") & (response_grouped["row_count"] > 1)
        ].sort_values(["row_count", "unique_intents"], ascending=[False, False])

    label_case_issues = {
        "category": normalized_value_inconsistency(df["category"]),
        "intent": normalized_value_inconsistency(df["intent"]),
    }

    text_length_stats: Dict[str, float] = {}
    for col in semantic_text_columns:
        text_length_stats.update(get_length_stats(df[col], col))

    # Scores
    structural_quality = 1.0 - safe_div(missing_values_total + blank_values_total + exact_duplicate_rows, total_rows)
    structural_quality = max(0.0, structural_quality)
    label_consistency_penalty = (
        len(multi_category_intents)
        + len(conflicting_intent_examples)
        + sum(len(v) for v in label_case_issues.values())
    )
    label_consistency_score = max(0.0, 1.0 - safe_div(label_consistency_penalty, max(total_rows, 1)))
    balance_score = 0.5 * (1.0 - min(intent_cov, 1.0)) + 0.5 * normalized_entropy

    # Advanced sections
    flags_analysis = build_flags_analysis(df)
    placeholder_analysis = build_placeholder_and_dedup_analysis(df, primary_text_col)
    semantic_overlap = build_semantic_overlap_analysis(df, primary_text_col)

    # Output
    print_header("📋 DATASET VALIDATION SCORECARD")
    print(f"Rows: {total_rows}")
    print(f"Columns: {total_columns}")
    print(f"Unique categories: {unique_categories}")
    print(f"Unique intents: {unique_intents}")
    print(f"Primary text column used for edge-case analysis: {primary_text_col}")
    print(f"Detected text columns: {text_columns if text_columns else 'None'}")
    print(f"Semantic text columns: {semantic_text_columns if semantic_text_columns else 'None'}")
    print(f"Auxiliary text columns: {auxiliary_text_columns if auxiliary_text_columns else 'None'}")
    print(f"Verbose mode: {args.verbose}")
    print()
    print(f"Structural quality score: {structural_quality:.4f}")
    print(f"Label balance score: {balance_score:.4f}")
    print(f"Label consistency score: {label_consistency_score:.4f}")
    print("Notes:")
    print("- Scores are heuristic indicators designed for relative dataset assessment, not standardized benchmarks.")
    print("- Structural quality reflects dataset cleanliness (missing values, blanks, duplicates).")
    print("- Label balance reflects distribution uniformity using CV and entropy.")
    print("- Label consistency is an approximate signal and does not evaluate true semantic correctness.")
    print("- Duplicate counts may include normalized values, which account for minor text variations (e.g., casing, spacing).")
    print("- Auxiliary fields (e.g., flags) are excluded from semantic quality evaluation.")

    print_header("1) 🧱 SCHEMA VALIDATION")
    print(f"Required columns present: {required_columns}")
    print(f"Actual columns: {list(df.columns)}")
    if primary_text_col is None:
        print("Warning: no obvious primary semantic text column was detected. Edge-case checks are more limited.")

    print_header("2) 🧹 DATA QUALITY")
    print(f"Total missing values: {missing_values_total}")
    print(f"Total blank / whitespace-only values in text-like columns: {blank_values_total}")
    print(f"Exact duplicate rows: {exact_duplicate_rows}")
    if normalized_dup_by_col:
        top_dup_cols = sorted(normalized_dup_by_col.keys(), key=lambda c: normalized_dup_by_col[c], reverse=True)
        print("Duplicate counts by semantic text column (raw vs normalized):")
        for col in top_dup_cols:
            print(f"- {col}: raw={raw_dup_by_col[col]} | normalized={normalized_dup_by_col[col]}")
    if auxiliary_dup_by_col:
        top_aux_dups = sorted(auxiliary_dup_by_col.items(), key=lambda x: x[1], reverse=True)
        print("Auxiliary field duplicate counts (normalized, non-semantic):")
        for col, value in top_aux_dups:
            print(f"- {col}: {value}")
    if args.verbose:
        print("\nMissing values per column:")
        print(missing_per_column.to_string())
        if len(blank_per_object_column):
            print("\nBlank / whitespace-only values per checked semantic text column:")
            print(blank_per_object_column.to_string())

    print_header("3) 🏷️ LABEL DISTRIBUTION")
    print(f"Intent count CV: {intent_cov:.4f}")
    print(f"Intent entropy (base 2): {entropy:.4f}")
    print(f"Normalized intent entropy: {normalized_entropy:.4f}")
    print(f"Intent imbalance ratio (max/min): {imbalance_ratio:.4f}")
    print(f"Singleton intents (count == 1): {len(rare_intents_1)}")
    print(f"Rare intents (count <= 5): {len(rare_intents_le_5)}")
    print(f"Rare categories (count <= 3): {len(rare_categories_le_3)}")
    if args.verbose:
        print("\nIntent distribution:")
        print_df(intent_dist, verbose=True, index=False)
        print("\nCategory distribution:")
        print_df(category_dist, verbose=True, index=False)
    else:
        print("\nTop intents by count:")
        print_df(intent_dist, verbose=False, default_rows=10, index=False)
        print("\nCategory distribution:")
        print_df(category_dist, verbose=False, default_rows=10, index=False)

    print_header("4) 🗂️ CATEGORY AND INTENT COVERAGE")
    print(f"Category-intent matrix shape: {category_intent_crosstab.shape[0]} categories x {category_intent_crosstab.shape[1]} intents")
    print(f"Category-intent density: {category_intent_density:.4f}")
    print("\nCategory -> number of unique intents:")
    print_df(category_to_unique_intents, verbose=args.verbose, default_rows=10, index=False)
    print("\nIntent -> number of unique categories:")
    print_df(intent_to_unique_categories, verbose=args.verbose, default_rows=10, index=False)
    if not multi_category_intents.empty:
        print("\nIntents appearing in more than one category:")
        print_df(multi_category_intents, verbose=args.verbose, default_rows=10, index=False)
    else:
        print("\nNo intents appear in more than one category.")
    print("\nHighest internal category skew:")
    print_df(category_internal_skew_df, verbose=args.verbose, default_rows=10, index=False)

    print_header("5) 📝 TEXT QUALITY AND LLM / CLUSTERING READINESS")
    if text_length_stats:
        length_df = pd.DataFrame(
            [{"metric": k, "value": round(v, 2) if isinstance(v, float) else v} for k, v in text_length_stats.items()]
        )
        print_df(length_df, verbose=args.verbose, default_rows=20, index=False)
    else:
        print("No semantic text columns detected for text-length analysis.")

    if primary_text_col is not None:
        print(f"\nVery short {primary_text_col} examples (<= 2 words): {len(primary_tiny_texts)}")
        print(top_examples(primary_tiny_texts, [primary_text_col, "category", "intent", "word_len", "char_len"], args.sample_rows))
        print(f"\nLong-text outlier examples from {primary_text_col} (top ~1% by chars or words): {len(primary_outliers)}")
        print(top_examples(primary_outliers, [primary_text_col, "category", "intent", "word_len", "char_len"], args.sample_rows))

    print_header("6) ⚠️ EDGE CASES")
    if primary_text_col is not None:
        print(f"Conflicting duplicated {primary_text_col} texts (same normalized text, different labels): {len(conflicting_label_examples)}")
        print(top_examples(conflicting_label_examples, ["example_text", "row_count", "unique_categories", "unique_intents"], args.sample_rows))
        print(f"\nConflicting duplicated {primary_text_col} texts with different intents: {len(conflicting_intent_examples)}")
        print(top_examples(conflicting_intent_examples, ["example_text", "row_count", "unique_intents"], args.sample_rows))
    if not response_reuse.empty:
        print(f"\nReused normalized responses (>1 occurrence): {len(response_reuse)}")
        print(top_examples(response_reuse, ["example_response", "row_count", "unique_categories", "unique_intents"], args.sample_rows))
    else:
        print("\nNo repeated normalized responses found or no response column available.")
    print(f"\nSingleton intent examples: {len(rare_intents_1)}")
    print(top_examples(rare_intents_1, ["intent", "count", "proportion_pct"], args.sample_rows))
    print(f"\nRare intent examples (count <= 5): {len(rare_intents_le_5)}")
    print(top_examples(rare_intents_le_5, ["intent", "count", "proportion_pct"], args.sample_rows))

    print_header("7) 🔎 LABEL FORMAT INCONSISTENCIES")
    for label_name, issues in label_case_issues.items():
        print(f"{label_name} formatting inconsistencies (same normalized label, multiple raw variants): {len(issues)}")
        if issues.empty:
            print("None")
        else:
            print_df(issues, verbose=args.verbose, default_rows=10, index=False)
        print()

    print_header("8) 🚩 FLAGS ANALYSIS")
    if "flags" not in df.columns:
        print("No flags column available.")
    else:
        if args.verbose:
            print("Full flag combination distribution:")
            print_df(flags_analysis["flag_combo_dist"], verbose=True, index=False)
            print()
        print("Decoded individual flag letters:")
        print_df(flags_analysis["flag_letter_dist"], verbose=True if args.verbose else False, default_rows=20, index=False)
        if not flags_analysis["unknown_flag_letters"].empty:
            print("\nUnknown / undocumented flag letters:")
            print_df(flags_analysis["unknown_flag_letters"], verbose=args.verbose, default_rows=20, index=False)
        skewed_flags = flags_analysis["skewed_flag_summary"]
        if skewed_flags.empty:
            print("\nNo notably skewed flag distributions detected relative to dataset baseline.")
        else:
            print("\nSkewed flag summary relative to dataset baseline:")
            print_df(
                skewed_flags[[
                    "flag", "meaning", "rows_with_flag", "flag_row_rate_pct", "top_category",
                    "top_category_pct", "top_intent", "top_intent_pct",
                    "intent_js_divergence", "category_js_divergence"
                ]],
                verbose=args.verbose,
                default_rows=20,
                index=False,
            )
            print("\nPlain-English findings:")
            for _, row in skewed_flags.iterrows():
                print(f"- {row['finding']}")
            if args.verbose:
                for flag in skewed_flags["flag"].tolist():
                    print(f"\nFlag {flag} -> intent distribution:")
                    subset_i = flags_analysis["flag_by_intent"][flags_analysis["flag_by_intent"]["flag"] == flag]
                    print_df(subset_i[["flag", "meaning", "intent", "count", "share_within_flag_pct"]], verbose=True, index=False)
                    print(f"\nFlag {flag} -> category distribution:")
                    subset_c = flags_analysis["flag_by_category"][flags_analysis["flag_by_category"]["flag"] == flag]
                    print_df(subset_c[["flag", "meaning", "category", "count", "share_within_flag_pct"]], verbose=True, index=False)

    print_header("9) 🧩 PLACEHOLDER-AWARE DIVERSITY")
    if not placeholder_analysis["overall"]:
        print("No primary text column available for placeholder-aware diversity analysis.")
    else:
        overall = placeholder_analysis["overall"]
        print(f"Rows: {overall['rows']}")
        print(f"Raw unique texts: {overall['raw_unique_texts']}")
        print(f"Raw dedup ratio: {overall['raw_dedup_ratio_pct']:.4f}%")
        print(f"Placeholder-stripped unique texts: {overall['placeholder_stripped_unique_texts']}")
        print(f"Placeholder-aware dedup ratio: {overall['placeholder_aware_dedup_ratio_pct']:.4f}%")
        print(f"Placeholder row rate: {overall['placeholder_row_rate_pct']:.4f}%")
        print(f"Total placeholder tokens: {overall['total_placeholder_tokens']}")
        print(f"Average placeholder tokens per placeholder row: {overall['avg_placeholder_tokens_per_placeholder_row']:.4f}")

        per_intent = placeholder_analysis["per_intent"]
        print("\nMost repetitive intents by placeholder-aware dedup ratio:")
        print_df(per_intent, verbose=args.verbose, default_rows=5, index=False)

        top_tokens = placeholder_analysis["placeholder_top_tokens"]
        print("\nMost common placeholder tokens:")
        print_df(top_tokens, verbose=args.verbose, default_rows=15, index=False)

    print_header("10) 🧠 SEMANTIC INTENT OVERLAP")
    if primary_text_col is None:
        print("No primary text column available for semantic overlap analysis.")
    elif not SKLEARN_AVAILABLE:
        print("scikit-learn is not available, so TF-IDF semantic overlap could not be computed.")
    elif semantic_overlap.empty:
        print("Not enough intent documents to compute semantic overlap.")
    else:
        print(f"Top {min(args.top_k_similarity, len(semantic_overlap))} most similar intent pairs by TF-IDF cosine similarity:")
        print_df(semantic_overlap.head(args.top_k_similarity), verbose=True, index=False)


if __name__ == "__main__":
    main()
