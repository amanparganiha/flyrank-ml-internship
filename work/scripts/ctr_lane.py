"""Shared, frozen pieces of my CTR-lane pipeline (ML-04 contract, ML-07 rule, ML-08 model).
Same code as work/notebooks/capstone.ipynb, factored out so ML-09/ML-10 reuse it unchanged.
The HF token is read from the HF_TOKEN environment variable only and never printed."""
import os

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

SEED = 42
REL = "hf://datasets/FlyRank/internship-warehouse"
LOADED_COLS = ["report_date", "client_hash_id", "content_hash_id", "gsc_data_available",
               "gsc_impressions", "gsc_clicks", "gsc_sum_position"]
TIER_BINS = [0, 3, 10, 20, 50, np.inf]
TIER_NAMES = ["top_3", "page_1", "striking", "page_3_5", "deep"]
RULE_INPUTS = ["impressions_h1", "clicks_h1", "avg_position_h1"]
MODEL_FEATURES = ["impressions_h1", "ctr_h1", "avg_position_h1"]
WINDOWS = {"2026-03": ("2026-03-15", "2026-03-16"), "2026-06": ("2026-06-15", "2026-06-16")}


def connect():
    token = os.environ.get("HF_TOKEN")
    assert token, "Set the HF_TOKEN environment variable to a Hugging Face READ token."
    con = duckdb.connect()
    try:
        con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{token}')")
    except Exception as e:
        raise RuntimeError(f"Could not register the Hugging Face token ({type(e).__name__})") from None
    return con


def build_frame(con, month):
    """ML-04 contract for one month: features days 1-15, label day 16+, one row per page."""
    feat_end, label_start = WINDOWS[month]
    table = "m_" + month.replace("-", "_")
    con.execute(f"""CREATE OR REPLACE TABLE {table} AS SELECT {", ".join(LOADED_COLS)}
                    FROM read_parquet('{REL}/fact_content_daily_performance/month={month}/*.parquet')""")
    f = con.sql(f"""
        SELECT client_hash_id, content_hash_id,
               SUM(gsc_impressions)  FILTER (WHERE report_date <= DATE '{feat_end}')    AS impressions_h1,
               SUM(gsc_clicks)       FILTER (WHERE report_date <= DATE '{feat_end}')    AS clicks_h1,
               SUM(gsc_sum_position) FILTER (WHERE report_date <= DATE '{feat_end}')    AS sum_position_h1,
               SUM(gsc_impressions)  FILTER (WHERE report_date >= DATE '{label_start}') AS impressions_h2,
               SUM(gsc_clicks)       FILTER (WHERE report_date >= DATE '{label_start}') AS clicks_h2
        FROM {table} WHERE gsc_data_available IS TRUE
        GROUP BY client_hash_id, content_hash_id
        HAVING COALESCE(impressions_h1, 0) >= 100 AND COALESCE(impressions_h2, 0) >= 100
           AND COALESCE(clicks_h1, 0) >= 1
    """).df().sort_values("content_hash_id", ignore_index=True)
    f["ctr_h1"] = 100 * f["clicks_h1"] / f["impressions_h1"]
    f["avg_position_h1"] = f["sum_position_h1"] / f["impressions_h1"]
    f["position_tier"] = pd.cut(f["avg_position_h1"], bins=TIER_BINS, labels=TIER_NAMES)
    f["ctr_h2"] = 100 * f["clicks_h2"] / f["impressions_h2"]
    f = f.join(f.groupby("position_tier", observed=True)["ctr_h1"].median().rename("expected_ctr"), on="position_tier")
    f["under_capturing"] = (f["ctr_h2"] < f["expected_ctr"]).astype(int)
    f["shortfall_clicks_h2"] = np.maximum(0, f["expected_ctr"] / 100 * f["impressions_h2"] - f["clicks_h2"])
    f["one_click_flip"] = (f["clicks_h2"] - f["expected_ctr"] / 100 * f["impressions_h2"]).abs() < 1
    return f, table


def baseline_score(df):
    """The frozen ML-07 rule, verbatim: flag CTR below tier median, score = missing clicks."""
    x = df[RULE_INPUTS].copy()
    x["ctr_h1"] = 100 * x["clicks_h1"] / x["impressions_h1"]
    x["position_tier"] = pd.cut(x["avg_position_h1"], bins=TIER_BINS, labels=TIER_NAMES)
    x["tier_median_ctr_h1"] = x.groupby("position_tier", observed=True)["ctr_h1"].transform("median")
    flagged = x["ctr_h1"] / x["tier_median_ctr_h1"] < 1.0
    return np.where(flagged, (x["tier_median_ctr_h1"] - x["ctr_h1"]) / 100 * x["impressions_h1"], 0.0)


def make_model():
    """The frozen ML-08 choice (rf_3)."""
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=50, n_jobs=-1, random_state=SEED)


def precision_at_k(scores, labels, k):
    order = np.argsort(-np.asarray(scores), kind="stable")
    return float(np.asarray(labels)[order[:k]].mean())


def route(df, p_min=0.7):
    """The pre-registered playbook routing (work/outputs/sealed_june_preregistration.json)."""
    flagged = df["rule"] > 0
    near0 = (df["clicks_h1"] <= 2) & (df["impressions_h1"] >= 20_000)
    deep = df["avg_position_h1"] > 10
    return np.select([flagged & near0, flagged & deep, flagged & (df["p"] >= p_min)],
                     ["verify_measurement", "improve_ranking_first", "rewrite_title_meta"], "monitor")
