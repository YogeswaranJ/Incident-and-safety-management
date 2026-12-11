"""XGBoost ML models (Severity, Risk, Root Cause), SHAP explainability, KMeans patterns, and evaluation charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import CHARTS_DIR, DATA_DIR, MODELS_DIR, OUTPUT_DIR, ROOT_CAUSE_CATEGORIES, SEVERITY_LEVELS


class MissingModelError(FileNotFoundError):
    """Raised gracefully when a requested serialized model artifact is missing."""


def _encode_dataframe(df: pd.DataFrame, cat_cols: list[str], encoders: dict[str, LabelEncoder] | None = None, fit: bool = True):
    """Encode categorical columns safely, mapping unseen values to a fallback index."""
    out = df.copy()
    encs = encoders or {}
    for col in cat_cols:
        vals = out[col].fillna("UNKNOWN").astype(str)
        if fit:
            le = LabelEncoder()
            unique_vals = sorted(set(vals.tolist()) | {"UNKNOWN"})
            le.fit(unique_vals)
            encs[col] = le
        else:
            le = encs[col]
            known = set(le.classes_)
            vals = vals.apply(lambda v: v if v in known else "UNKNOWN")
        out[col] = le.transform(vals)
    return out, encs


def train_severity_classifier(save: bool = True) -> dict[str, Any]:
    """Train multi-class XGBoost severity classifier with class weights & SHAP explainer."""
    inc = pd.read_csv(DATA_DIR / "incidents.csv")
    areas = pd.read_csv(DATA_DIR / "areas.csv")[["area_id", "risk_tier"]]
    df = inc.merge(areas, on="area_id", how="left")
    df["risk_tier"] = df["risk_tier"].fillna("Med")
    df["description_length"] = df["description"].fillna("").astype(str).str.len()
    df["body_part"] = df["body_part"].fillna("NONE").replace("", "NONE")

    feature_cols = [
        "type",
        "risk_tier",
        "employee_tenure_years",
        "shift_id",
        "time_of_day",
        "body_part",
        "description_length",
        "prior_incidents_employee",
        "prior_incidents_area",
        "is_first_incident",
    ]
    cat_cols = ["type", "risk_tier", "shift_id", "body_part"]

    X_raw = df[feature_cols].copy()
    target_le = LabelEncoder()
    target_le.fit(SEVERITY_LEVELS)
    y = target_le.transform(df["severity"].astype(str))

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, feat_encs = _encode_dataframe(X_train_raw, cat_cols, fit=True)
    X_test, _ = _encode_dataframe(X_test_raw, cat_cols, encoders=feat_encs, fit=False)

    sample_w = compute_sample_weight(class_weight="balanced", y=y_train)
    model = XGBClassifier(
        n_estimators=220,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.88,
        colsample_bytree=0.88,
        objective="multi:softprob",
        num_class=len(SEVERITY_LEVELS),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_w,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False,
    )

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1_per_cls, _ = precision_recall_fscore_support(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    evals_result = model.evals_result()

    # Global SHAP values on a representative sample
    explainer = shap.TreeExplainer(model)
    shap_sample = X_test.iloc[:300]
    shap_vals = explainer.shap_values(shap_sample)
    if isinstance(shap_vals, list):
        mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
    elif shap_vals.ndim == 3:
        mean_abs_shap = np.abs(shap_vals).mean(axis=(0, 2))
    else:
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    global_shap = dict(zip(feature_cols, [round(float(v), 4) for v in mean_abs_shap]))

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "feature_encoders": feat_encs,
        "target_encoder": target_le,
        "global_shap": global_shap,
        "metrics": {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "per_class": {
                cls: {
                    "precision": round(float(prec[i]), 4),
                    "recall": round(float(rec[i]), 4),
                    "f1": round(float(f1_per_cls[i]), 4),
                }
                for i, cls in enumerate(target_le.classes_)
            },
            "confusion_matrix": cm.tolist(),
            "classes": target_le.classes_.tolist(),
            "loss_history": {
                "train": evals_result["validation_0"]["mlogloss"],
                "val": evals_result["validation_1"]["mlogloss"],
            },
        },
        "test_roc": {
            "y_test": y_test.tolist(),
            "y_prob": y_prob.tolist(),
        },
    }
    if save:
        joblib.dump(artifact, MODELS_DIR / "severity_model.joblib")
    return artifact


def train_risk_classifier(save: bool = True) -> dict[str, Any]:
    """Train binary XGBoost near-miss 30-day recordable risk classifier."""
    nm = pd.read_csv(DATA_DIR / "near_misses.csv")
    areas = pd.read_csv(DATA_DIR / "areas.csv")[["area_id", "risk_tier"]]
    df = nm.merge(areas, on="area_id", how="left")
    df["risk_tier"] = df["risk_tier"].fillna("Med")

    feature_cols = [
        "near_miss_type",
        "risk_tier",
        "potential_severity",
        "reporter_tenure_years",
        "days_since_last_incident_area",
        "near_miss_frequency_area_30d",
        "hazards_open_area",
    ]
    cat_cols = ["near_miss_type", "risk_tier", "potential_severity"]

    X_raw = df[feature_cols].copy()
    y = df["led_to_recordable_30d"].astype(int).values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, feat_encs = _encode_dataframe(X_train_raw, cat_cols, fit=True)
    X_test, _ = _encode_dataframe(X_test_raw, cat_cols, encoders=feat_encs, fit=False)

    pos_count = max(1, int((y_train == 1).sum()))
    neg_count = max(1, int((y_train == 0).sum()))
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.07,
        subsample=0.88,
        colsample_bytree=0.88,
        scale_pos_weight=neg_count / pos_count,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_test, y_test)], verbose=False)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_test.iloc[:300])
    global_shap = dict(zip(feature_cols, [round(float(v), 4) for v in np.abs(sv).mean(axis=0)]))

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "feature_encoders": feat_encs,
        "global_shap": global_shap,
        "metrics": {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "fpr": fpr[:: max(1, len(fpr) // 100)].tolist(),
            "tpr": tpr[:: max(1, len(tpr) // 100)].tolist(),
        },
    }
    if save:
        joblib.dump(artifact, MODELS_DIR / "risk_model.joblib")
    return artifact


def train_root_cause_classifier(save: bool = True) -> dict[str, Any]:
    """Train hybrid XGBoost root cause classifier combining structured features + TF-IDF SVD text signals."""
    inc = pd.read_csv(DATA_DIR / "incidents.csv")
    areas = pd.read_csv(DATA_DIR / "areas.csv")[["area_id", "type", "risk_tier"]].rename(columns={"type": "area_type"})
    df = inc.merge(areas, on="area_id", how="left")
    df["area_type"] = df["area_type"].fillna("Production")
    df["risk_tier"] = df["risk_tier"].fillna("Med")

    struct_cols = ["type", "severity", "shift_id", "area_type", "risk_tier", "employee_tenure_years", "time_of_day"]
    cat_cols = ["type", "severity", "shift_id", "area_type", "risk_tier"]

    target_le = LabelEncoder()
    target_le.fit(ROOT_CAUSE_CATEGORIES)
    y = target_le.transform(df["root_cause_category"].astype(str))

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(max_features=350, ngram_range=(1, 2), stop_words="english")
    svd = TruncatedSVD(n_components=15, random_state=42)
    train_txt = svd.fit_transform(tfidf.fit_transform(X_train_df["description"].fillna("")))
    test_txt = svd.transform(tfidf.transform(X_test_df["description"].fillna("")))

    X_train_s, feat_encs = _encode_dataframe(X_train_df[struct_cols], cat_cols, fit=True)
    X_test_s, _ = _encode_dataframe(X_test_df[struct_cols], cat_cols, encoders=feat_encs, fit=False)

    svd_cols = [f"txt_svd_{i}" for i in range(15)]
    X_train = pd.concat([X_train_s.reset_index(drop=True), pd.DataFrame(train_txt, columns=svd_cols)], axis=1)
    X_test = pd.concat([X_test_s.reset_index(drop=True), pd.DataFrame(test_txt, columns=svd_cols)], axis=1)

    model = XGBClassifier(
        n_estimators=180,
        max_depth=5,
        learning_rate=0.08,
        objective="multi:softprob",
        num_class=len(ROOT_CAUSE_CATEGORIES),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, verbose=False)

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))

    artifact = {
        "model": model,
        "struct_cols": struct_cols,
        "cat_cols": cat_cols,
        "svd_cols": svd_cols,
        "feature_encoders": feat_encs,
        "target_encoder": target_le,
        "tfidf": tfidf,
        "svd": svd,
        "metrics": {
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "classes": target_le.classes_.tolist(),
        },
    }
    if save:
        joblib.dump(artifact, MODELS_DIR / "root_cause_model.joblib")
    return artifact


def run_near_miss_pattern_detector(n_clusters: int = 10, save: bool = True) -> pd.DataFrame:
    """Cluster near-miss descriptions using TF-IDF embeddings + KMeans and label emerging patterns."""
    nm = pd.read_csv(DATA_DIR / "near_misses.csv")
    sample = nm.tail(4000).copy().reset_index(drop=True)

    vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words="english")
    X_vec = vec.fit_transform(sample["description"].fillna(""))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    sample["cluster_id"] = km.fit_predict(X_vec)

    sev_weights = {"FirstAid": 1, "Recordable": 2, "LostTime": 3, "Fatality": 4}
    sample["sev_num"] = sample["potential_severity"].map(sev_weights).fillna(2)

    action_map = {
        "Slip": "Deploy immediate absorbent kits, wet-floor barriers, and weekly hydraulic hose inspections.",
        "Guard": "Audit machine interlocks/light curtains pre-shift and add tamper-proof guard sensors.",
        "Forklift": "Enforce 3 mph pedestrian zone speed limit, blue spotters, and horn-at-corners rule.",
        "Load": "Install racking toe-boards, load-securing nets, and overhead drop-zone exclusions.",
        "LOTO": "Mandate two-person LOTO zero-energy verification and bleed valve lockouts.",
        "Chemical": "Enforce 110% secondary containment pallets and legible GHS container relabeling.",
        "Electrical": "Clear 36-inch panel clearance zones and enforce NFPA 70E panel access locks.",
        "PPE": "Increase pre-shift PPE/sling inspection checks and restock dispenser stations.",
        "Exit": "Clear all emergency egress corridors and paint high-visibility no-staging floor zones.",
        "Hot Work": "Enforce 35-ft combustible clearance, welding curtains, and 30-min fire watch.",
    }

    rows = []
    for cid in range(n_clusters):
        grp = sample[sample["cluster_id"] == cid]
        top_type = grp["near_miss_type"].mode().iloc[0] if not grp.empty else f"Pattern-{cid}"
        avg_sev = float(grp["sev_num"].mean())
        est_sev = "Critical / LostTime" if avg_sev >= 2.5 else "High / Recordable" if avg_sev >= 2.0 else "Moderate / FirstAid"
        top_area = grp["area_id"].mode().iloc[0] if not grp.empty else "AREA-001"
        rec_action = next((v for k, v in action_map.items() if k.lower() in str(top_type).lower()), "Conduct targeted area toolbox talk and engineering hazard review.")
        rows.append(
            {
                "cluster_id": cid,
                "pattern_label": f"{top_type} Cluster ({top_area} hotspot)",
                "dominant_type": top_type,
                "count": len(grp),
                "high_risk_30d_rate_pct": round(float(grp["led_to_recordable_30d"].mean()) * 100, 1),
                "estimated_severity": est_sev,
                "top_affected_area": top_area,
                "recommended_action": rec_action,
                "sample_description": str(grp["description"].iloc[0])[:160],
            }
        )

    out_df = pd.DataFrame(rows).sort_values("count", ascending=False).reset_index(drop=True)
    if save:
        out_df.to_csv(OUTPUT_DIR / "patterns.csv", index=False)
        joblib.dump({"vectorizer": vec, "kmeans": km}, MODELS_DIR / "pattern_detector.joblib")
    return out_df


def _load_artifact(filename: str) -> dict[str, Any]:
    """Load a joblib model artifact or raise MissingModelError gracefully."""
    path = MODELS_DIR / filename
    if not path.exists():
        raise MissingModelError(f"Model file '{filename}' is missing at {path}. Please run model training in Admin.")
    return joblib.load(path)


def predict_severity_with_shap(incident_features: dict[str, Any]) -> dict[str, Any]:
    """Predict incident severity and compute per-incident top-5 SHAP drivers."""
    art = _load_artifact("severity_model.joblib")
    model = art["model"]
    fcols = art["feature_cols"]
    row = {
        "type": incident_features.get("type", "Injury"),
        "risk_tier": incident_features.get("risk_tier", "High"),
        "employee_tenure_years": float(incident_features.get("employee_tenure_years", 2.0)),
        "shift_id": incident_features.get("shift_id", "SHF-1"),
        "time_of_day": int(incident_features.get("time_of_day", 10)),
        "body_part": incident_features.get("body_part") or "NONE",
        "description_length": len(str(incident_features.get("description", ""))),
        "prior_incidents_employee": int(incident_features.get("prior_incidents_employee", 0)),
        "prior_incidents_area": int(incident_features.get("prior_incidents_area", 50)),
        "is_first_incident": int(incident_features.get("is_first_incident", 1)),
    }
    df_in = pd.DataFrame([row])[fcols]
    X_enc, _ = _encode_dataframe(df_in, art["cat_cols"], encoders=art["feature_encoders"], fit=False)
    probs = model.predict_proba(X_enc)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = str(art["target_encoder"].inverse_transform([pred_idx])[0])

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_enc)
    if isinstance(sv, list):
        cls_sv = sv[pred_idx][0]
    elif sv.ndim == 3:
        cls_sv = sv[0, :, pred_idx]
    else:
        cls_sv = sv[0]

    drivers = sorted(
        [
            {"feature": fcols[i], "value": str(row[fcols[i]]), "shap_impact": round(float(cls_sv[i]), 4)}
            for i in range(len(fcols))
        ],
        key=lambda x: abs(x["shap_impact"]),
        reverse=True,
    )[:5]

    return {
        "predicted_severity": pred_label,
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {
            str(cls): round(float(probs[i]), 4)
            for i, cls in enumerate(art["target_encoder"].classes_)
        },
        "top_5_shap_drivers": drivers,
    }


def predict_near_miss_risk_with_shap(nm_features: dict[str, Any]) -> dict[str, Any]:
    """Predict 30-day recordable incident probability for a near-miss with top-5 SHAP drivers."""
    art = _load_artifact("risk_model.joblib")
    model = art["model"]
    fcols = art["feature_cols"]
    row = {
        "near_miss_type": nm_features.get("near_miss_type", "Slip/Trip Spill"),
        "risk_tier": nm_features.get("risk_tier", "High"),
        "potential_severity": nm_features.get("potential_severity", "Recordable"),
        "reporter_tenure_years": float(nm_features.get("reporter_tenure_years", 2.0)),
        "days_since_last_incident_area": int(nm_features.get("days_since_last_incident_area", 7)),
        "near_miss_frequency_area_30d": int(nm_features.get("near_miss_frequency_area_30d", 15)),
        "hazards_open_area": int(nm_features.get("hazards_open_area", 10)),
    }
    df_in = pd.DataFrame([row])[fcols]
    X_enc, _ = _encode_dataframe(df_in, art["cat_cols"], encoders=art["feature_encoders"], fit=False)
    prob = float(model.predict_proba(X_enc)[0][1])

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_enc)[0]
    drivers = sorted(
        [
            {"feature": fcols[i], "value": str(row[fcols[i]]), "shap_impact": round(float(sv[i]), 4)}
            for i in range(len(fcols))
        ],
        key=lambda x: abs(x["shap_impact"]),
        reverse=True,
    )[:5]

    risk_band = "Critical" if prob >= 0.75 else "High" if prob >= 0.50 else "Moderate" if prob >= 0.25 else "Low"
    return {
        "risk_probability_30d": round(prob, 4),
        "risk_band": risk_band,
        "top_5_shap_drivers": drivers,
    }


def predict_root_cause_hybrid(features: dict[str, Any]) -> dict[str, Any]:
    """Predict root cause category via XGBoost with keyword/GenAI fallback if confidence is low."""
    art = _load_artifact("root_cause_model.joblib")
    struct_df = pd.DataFrame(
        [
            {
                "type": features.get("type", "Injury"),
                "severity": features.get("severity", "Recordable"),
                "shift_id": features.get("shift_id", "SHF-1"),
                "area_type": features.get("area_type", "Production"),
                "risk_tier": features.get("risk_tier", "High"),
                "employee_tenure_years": float(features.get("employee_tenure_years", 2.0)),
                "time_of_day": int(features.get("time_of_day", 12)),
            }
        ]
    )[art["struct_cols"]]
    X_s, _ = _encode_dataframe(struct_df, art["cat_cols"], encoders=art["feature_encoders"], fit=False)
    txt_vec = art["svd"].transform(art["tfidf"].transform([str(features.get("description", ""))]))
    X_in = pd.concat([X_s.reset_index(drop=True), pd.DataFrame(txt_vec, columns=art["svd_cols"])], axis=1)

    probs = art["model"].predict_proba(X_in)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    pred = str(art["target_encoder"].inverse_transform([idx])[0])
    source = "XGBoost"

    if conf < 0.55 and features.get("description"):
        # GenAI / keyword fallback hook
        from src.genai_service import classify_root_cause_text

        fb = classify_root_cause_text(str(features.get("description")), entity_id=str(features.get("incident_id", "LIVE")))
        if fb.get("category") in ROOT_CAUSE_CATEGORIES:
            pred = fb["category"]
            conf = max(conf, float(fb.get("confidence", 0.78)))
            source = f"GenAI Fallback ({fb.get('provider', 'local')})"

    return {
        "root_cause_category": pred,
        "confidence": round(conf, 4),
        "source": source,
        "probabilities": {
            str(cls): round(float(probs[i]), 4)
            for i, cls in enumerate(art["target_encoder"].classes_)
        },
    }


def generate_evaluation_charts(sev_art: dict[str, Any], risk_art: dict[str, Any], rc_art: dict[str, Any]) -> list[str]:
    """Generate the 6 required ML evaluation charts for Section 14 of the report."""
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    # 1. Accuracy & Macro F1 Comparison Chart
    fig, ax = plt.subplots(figsize=(8, 4.8))
    models = ["Severity\n(XGBoost)", "Near-Miss Risk\n(XGBoost)", "Root Cause\n(Hybrid XGBoost)"]
    accs = [sev_art["metrics"]["accuracy"] * 100, risk_art["metrics"]["accuracy"] * 100, rc_art["metrics"]["accuracy"] * 100]
    f1s = [sev_art["metrics"]["macro_f1"] * 100, risk_art["metrics"]["macro_f1"] * 100, rc_art["metrics"]["macro_f1"] * 100]
    x = np.arange(len(models))
    w = 0.34
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#4f46e5")
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro F1 (%)", color="#0ea5e9")
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Accuracy & Macro F1 Comparison", fontweight="bold")
    ax.axhline(80, color="#10b981", linestyle="--", linewidth=1, label="Target Threshold (80%)")
    ax.legend()
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8.5)
    p1 = CHARTS_DIR / "accuracy_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    saved.append(str(p1))

    # 2. Precision / Recall / F1 Chart (Severity Classifier per class)
    per_cls = sev_art["metrics"]["per_class"]
    classes = list(per_cls.keys())
    prec_v = [per_cls[c]["precision"] * 100 for c in classes]
    rec_v = [per_cls[c]["recall"] * 100 for c in classes]
    f1_v = [per_cls[c]["f1"] * 100 for c in classes]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    xc = np.arange(len(classes))
    w = 0.25
    ax.bar(xc - w, prec_v, w, label="Precision", color="#4f46e5")
    ax.bar(xc, rec_v, w, label="Recall", color="#0284c7")
    ax.bar(xc + w, f1_v, w, label="F1-Score", color="#10b981")
    ax.set_ylim(0, 108)
    ax.set_xticks(xc)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Severity Classifier: Precision, Recall & F1-Score per Class", fontweight="bold")
    ax.legend()
    p2 = CHARTS_DIR / "precision_recall_f1.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    saved.append(str(p2))

    # 3. Confusion Matrix
    cm = np.array(sev_art["metrics"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted Severity")
    ax.set_ylabel("Actual Severity")
    ax.set_title("Severity Classifier Confusion Matrix", fontweight="bold")
    p3 = CHARTS_DIR / "confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    saved.append(str(p3))

    # 4. Training vs Validation Loss Curve
    train_loss = sev_art["metrics"]["loss_history"]["train"]
    val_loss = sev_art["metrics"]["loss_history"]["val"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(range(1, len(train_loss) + 1), train_loss, label="Training LogLoss", color="#4f46e5", linewidth=2)
    ax.plot(range(1, len(val_loss) + 1), val_loss, label="Validation LogLoss", color="#f59e0b", linewidth=2, linestyle="--")
    ax.set_xlabel("Boosting Rounds (Trees)")
    ax.set_ylabel("Multi-Class LogLoss")
    ax.set_title("XGBoost Training vs Validation Loss Curve", fontweight="bold")
    ax.legend()
    p4 = CHARTS_DIR / "training_vs_validation_loss.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    saved.append(str(p4))

    # 5. ROC Curve (Binary Risk Classifier + Severity Macro)
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.plot(
        risk_art["metrics"]["fpr"],
        risk_art["metrics"]["tpr"],
        label=f"30-Day Near-Miss Risk (ROC-AUC = {risk_art['metrics']['roc_auc']:.3f})",
        color="#4f46e5",
        linewidth=2.4,
    )
    y_test_bin = label_binarize(sev_art["test_roc"]["y_test"], classes=list(range(len(classes))))
    y_prob_arr = np.array(sev_art["test_roc"]["y_prob"])
    colors = ["#0284c7", "#10b981", "#f59e0b", "#ef4444"]
    for i, cls in enumerate(classes):
        fpr_c, tpr_c, _ = roc_curve(y_test_bin[:, i], y_prob_arr[:, i])
        auc_c = roc_auc_score(y_test_bin[:, i], y_prob_arr[:, i])
        ax.plot(fpr_c, tpr_c, label=f"Severity: {cls} (AUC = {auc_c:.3f})", color=colors[i % len(colors)], linewidth=1.6, alpha=0.85)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves: Risk Classifier & Severity Multi-Class", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    p5 = CHARTS_DIR / "roc_curve.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=220)
    plt.close(fig)
    saved.append(str(p5))

    # 6. Feature Importance Chart (SHAP Global)
    gshap = sev_art["global_shap"]
    items = sorted(gshap.items(), key=lambda kv: kv[1], reverse=False)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#4f46e5")
    ax.set_xlabel("Mean |SHAP Value| (Global Impact)")
    ax.set_title("SHAP Global Feature Importance (Severity Classifier)", fontweight="bold")
    p6 = CHARTS_DIR / "feature_importance.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=220)
    plt.close(fig)
    saved.append(str(p6))

    return saved


def train_all_models(force: bool = False) -> dict[str, Any]:
    """Train and persist all ML models, near-miss clusters, and evaluation charts."""
    summary_path = MODELS_DIR / "model_metrics.json"
    if (
        not force
        and summary_path.exists()
        and (MODELS_DIR / "severity_model.joblib").exists()
        and (MODELS_DIR / "risk_model.joblib").exists()
        and (MODELS_DIR / "root_cause_model.joblib").exists()
        and (OUTPUT_DIR / "patterns.csv").exists()
    ):
        return json.loads(summary_path.read_text(encoding="utf-8"))

    sev_art = train_severity_classifier(save=True)
    risk_art = train_risk_classifier(save=True)
    rc_art = train_root_cause_classifier(save=True)
    patterns_df = run_near_miss_pattern_detector(n_clusters=10, save=True)
    chart_paths = generate_evaluation_charts(sev_art, risk_art, rc_art)

    summary = {
        "severity": sev_art["metrics"],
        "severity_global_shap": sev_art["global_shap"],
        "risk": {
            "roc_auc": risk_art["metrics"]["roc_auc"],
            "pr_auc": risk_art["metrics"]["pr_auc"],
            "accuracy": risk_art["metrics"]["accuracy"],
            "macro_f1": risk_art["metrics"]["macro_f1"],
        },
        "risk_global_shap": risk_art["global_shap"],
        "root_cause": rc_art["metrics"],
        "near_miss_clusters": len(patterns_df),
        "charts": chart_paths,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

