
import re
import math
import numpy as np
from scipy.stats import spearmanr
from joblib import Parallel, delayed

MODULE_VERSION = "eecs-explainability-1.3"  

_URL_RE = re.compile(r'(?i)\b(?:https?://|www\.)[^\s<>]+')
_EMAIL_RE = re.compile(r'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b')

def clean_email_text(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        value = ''
    text = str(value).lower()
    text = _URL_RE.sub(' URLTOKEN ', text)
    text = _EMAIL_RE.sub(' EMAILTOKEN ', text)
    text = re.sub(r"[^a-z0-9'\s]", ' ', text)
    return re.sub(r'\s+', ' ', text).strip()
POSITIVE_LABEL = 1

def calibrated_base_estimators(model):
    """Return the fitted base estimators inside CalibratedClassifierCV, if present."""
    calibrated = getattr(model, "calibrated_classifiers_", None)
    if calibrated:
        estimators = []
        for item in calibrated:
            est = getattr(item, "estimator", None)
            if est is None:
                est = getattr(item, "base_estimator", None)
            if est is None:
                raise TypeError("Cannot locate fitted base estimator inside calibrated model.")
            estimators.append(est)
        return estimators
    return [model]

def positive_class_index(model, positive_label=POSITIVE_LABEL):
    classes = list(getattr(model, "classes_", []))
    if positive_label not in classes:
        raise ValueError(f"Positive class {positive_label!r} missing from classes_={classes!r}")
    return classes.index(positive_label)

def _as_single_vector(raw, n_features, class_index=None, n_classes=2):
    """Select exactly one sample and one class without unsafe flattening."""
    if hasattr(raw, "values"):
        raw = raw.values
    if isinstance(raw, list):
        if len(raw) == n_classes and class_index is not None:
            raw = raw[class_index]
        elif len(raw) == 1:
            raw = raw[0]
        else:
            raise ValueError(f"Ambiguous SHAP list output: {len(raw)} class arrays.")
    arr = np.asarray(raw, dtype=float)

    if arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[1] == 1 and arr.shape[0] == n_classes:
            arr = arr[:, 0, :]
        else:
            raise ValueError(f"Unsupported 3-D SHAP shape {arr.shape}.")
    if arr.ndim == 2:
        if arr.shape == (n_features, n_classes):
            if class_index is None:
                raise ValueError("Class index is required for multi-output SHAP.")
            arr = arr[:, class_index]
        elif arr.shape == (n_classes, n_features):
            if class_index is None:
                raise ValueError("Class index is required for multi-output SHAP.")
            arr = arr[class_index, :]
        elif arr.shape == (1, n_features):
            arr = arr[0]
        elif arr.shape == (n_features, 1):
            arr = arr[:, 0]
        else:
            raise ValueError(f"Unsupported 2-D SHAP shape {arr.shape}; expected {n_features} features.")
    if arr.ndim != 1 or arr.shape[0] != n_features:
        raise ValueError(f"SHAP vector shape {arr.shape}; expected ({n_features},).")
    if not np.isfinite(arr).all():
        raise ValueError("SHAP vector contains NaN or infinite values.")
    return arr.astype(float, copy=False)

def _expected_scalar(expected_value, class_index=None, n_classes=2):
    ev = np.asarray(expected_value, dtype=float).reshape(-1)
    if ev.size == 1:
        return float(ev[0])
    if class_index is None or ev.size != n_classes:
        raise ValueError(f"Cannot select expected value from shape {ev.shape}.")
    return float(ev[class_index])

def make_shap_explainers(svm_model, rf_model, background_sparse, background_dense, shap_module):
    """Build explainers for every calibrated fold estimator; return shared feature models."""
    svm_estimators = calibrated_base_estimators(svm_model)
    rf_estimators = calibrated_base_estimators(rf_model)

    for est in svm_estimators:
        if not hasattr(est, "coef_") or not hasattr(est, "decision_function"):
            raise TypeError(f"SVM base estimator must be linear and expose coef_/decision_function; got {type(est).__name__}")
        if list(est.classes_) not in ([0, 1], [1, 0]):
            raise ValueError(f"Unexpected SVM estimator classes: {est.classes_}")
    svm_explainers = [
        shap_module.LinearExplainer(est, background_sparse)
        for est in svm_estimators
    ]
  
    rf_explainers = [
        shap_module.TreeExplainer(
            est, data=background_dense,
            feature_perturbation="interventional", model_output="raw",
        )
        for est in rf_estimators
    ]
    return svm_estimators, svm_explainers, rf_estimators, rf_explainers

def explain_one(svm_estimators, svm_explainers, rf_estimators, rf_explainers,
                X_sparse, X_dense, feature_names, atol=1e-4, rtol=1e-3):
    """Return aligned phishing-direction SHAP vectors and strict additivity diagnostics."""
    n_features = len(feature_names)
    if X_sparse.shape[1] != n_features or X_dense.shape[1] != n_features:
        raise ValueError("Input matrix width does not match the ordered feature manifest.")
    if not (len(svm_estimators) == len(svm_explainers) and len(rf_estimators) == len(rf_explainers)):
        raise ValueError("Estimator/explainer counts do not match.")

    svm_vectors, svm_errors = [], []
    for est, explainer in zip(svm_estimators, svm_explainers):
        class_idx = positive_class_index(est)
        raw = explainer.shap_values(X_sparse)
        vec = _as_single_vector(raw, n_features, class_index=None, n_classes=2)
        orientation = 1.0 if list(est.classes_)[1] == POSITIVE_LABEL else -1.0
        vec = vec * orientation
        expected = _expected_scalar(explainer.expected_value) * orientation
        margin = float(np.asarray(est.decision_function(X_sparse)).reshape(-1)[0]) * orientation
        reconstructed = expected + float(vec.sum())
        err = abs(reconstructed - margin)
        if not np.isclose(reconstructed, margin, atol=atol, rtol=rtol):
            raise ValueError(
                f"SVM SHAP additivity check failed: reconstructed={reconstructed:.8g}, "
                f"decision={margin:.8g}, abs_error={err:.3g}"
            )
        svm_vectors.append(vec)
        svm_errors.append(err)
    svm_vec = np.mean(np.vstack(svm_vectors), axis=0)

    rf_vectors, rf_errors = [], []
    for est, explainer in zip(rf_estimators, rf_explainers):
        class_idx = positive_class_index(est)
        try:
            raw = explainer.shap_values(X_dense, check_additivity=False)
        except TypeError:
            raw = explainer.shap_values(X_dense)
        vec = _as_single_vector(raw, n_features, class_index=class_idx, n_classes=len(est.classes_))
        expected = _expected_scalar(explainer.expected_value, class_idx, len(est.classes_))
        base_prob = float(est.predict_proba(X_dense)[0, class_idx])
        reconstructed = expected + float(vec.sum())
        err = abs(reconstructed - base_prob)
        if not np.isclose(reconstructed, base_prob, atol=atol, rtol=rtol):
            raise ValueError(
                f"RF SHAP additivity check failed: reconstructed={reconstructed:.8g}, "
                f"forest_probability={base_prob:.8g}, abs_error={err:.3g}"
            )
        rf_vectors.append(vec)
        rf_errors.append(err)
    rf_vec = np.mean(np.vstack(rf_vectors), axis=0)

    return svm_vec, rf_vec, {
        "svm_additivity_error_max": float(max(svm_errors)),
        "rf_additivity_error_max": float(max(rf_errors)),
        "svm_explained_estimators": int(len(svm_estimators)),
        "rf_explained_estimators": int(len(rf_estimators)),
        "shap_feature_count": int(n_features),
        "svm_shap_max_abs": float(np.max(np.abs(svm_vec))),
        "rf_shap_max_abs": float(np.max(np.abs(rf_vec))),
    }

def _slice_shap_row(raw, i):
    """Reduce a batch-shaped SHAP output to the single-row shape explain_one's
    _as_single_vector already knows how to parse, without otherwise touching it."""
    if isinstance(raw, list):
        return [np.asarray(a)[i] for a in raw]
    return np.asarray(raw)[i]

def explain_batch(svm_estimators, svm_explainers, rf_estimators, rf_explainers,
                   X_sparse_batch, X_dense_batch, feature_names, atol=1e-4, rtol=1e-3):
    """Batched version of explain_one: calls shap_values ONCE per fold for the
    whole batch (not once per email), then reuses the exact same per-row
    additivity checks and vector selection as explain_one, row by row.
    This is the main runtime fix for full-dataset extraction -- the SHAP
    computation itself dominates multi-hour runtimes, and computing it
    per-row throws away all of LinearExplainer/TreeExplainer's batching.
    Returns a list of (svm_vec, rf_vec, shap_diag) tuples, one per input row,
    in the same format explain_one returns for a single row.
    """
    n_features = len(feature_names)
    n_samples = X_sparse_batch.shape[0]
    if X_sparse_batch.shape[1] != n_features or X_dense_batch.shape[1] != n_features:
        raise ValueError("Input matrix width does not match the ordered feature manifest.")
    if X_dense_batch.shape[0] != n_samples:
        raise ValueError("Sparse and dense batches must have the same number of rows.")
    if not (len(svm_estimators) == len(svm_explainers) and len(rf_estimators) == len(rf_explainers)):
        raise ValueError("Estimator/explainer counts do not match.")

    def _svm_fold(est, explainer):
        raw = explainer.shap_values(X_sparse_batch)
        orientation = 1.0 if list(est.classes_)[1] == POSITIVE_LABEL else -1.0
        margin = np.asarray(est.decision_function(X_sparse_batch)).reshape(-1) * orientation
        expected = _expected_scalar(explainer.expected_value) * orientation
        return raw, orientation, margin, expected

    def _rf_fold(est, explainer):
        class_idx = positive_class_index(est)
        try:
            raw = explainer.shap_values(X_dense_batch, check_additivity=False)
        except TypeError:
            raw = explainer.shap_values(X_dense_batch)
        expected = _expected_scalar(explainer.expected_value, class_idx, len(est.classes_))
        prob = est.predict_proba(X_dense_batch)[:, class_idx]
        return raw, class_idx, expected, prob

    svm_fold_results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_svm_fold)(est, explainer)
        for est, explainer in zip(svm_estimators, svm_explainers)
    )
    svm_raw = [r[0] for r in svm_fold_results]
    svm_orientation = [r[1] for r in svm_fold_results]
    svm_margin = [r[2] for r in svm_fold_results]
    svm_expected = [r[3] for r in svm_fold_results]

    rf_fold_results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_rf_fold)(est, explainer)
        for est, explainer in zip(rf_estimators, rf_explainers)
    )
    rf_raw = [r[0] for r in rf_fold_results]
    rf_class_idx = [r[1] for r in rf_fold_results]
    rf_expected = [r[2] for r in rf_fold_results]
    rf_prob = [r[3] for r in rf_fold_results]

    results = []
    for i in range(n_samples):
        svm_vectors, svm_errors = [], []
        for fold_idx, est in enumerate(svm_estimators):
            raw_i = _slice_shap_row(svm_raw[fold_idx], i)
            vec = _as_single_vector(raw_i, n_features, class_index=None, n_classes=2)
            vec = vec * svm_orientation[fold_idx]
            margin = float(svm_margin[fold_idx][i])
            expected = svm_expected[fold_idx]
            reconstructed = expected + float(vec.sum())
            err = abs(reconstructed - margin)
            if not np.isclose(reconstructed, margin, atol=atol, rtol=rtol):
                raise ValueError(
                    f"SVM SHAP additivity check failed on batch row {i}: "
                    f"reconstructed={reconstructed:.8g}, decision={margin:.8g}, abs_error={err:.3g}"
                )
            svm_vectors.append(vec)
            svm_errors.append(err)
        svm_vec = np.mean(np.vstack(svm_vectors), axis=0)

        rf_vectors, rf_errors = [], []
        for fold_idx, est in enumerate(rf_estimators):
            class_idx = rf_class_idx[fold_idx]
            raw_i = _slice_shap_row(rf_raw[fold_idx], i)
            vec = _as_single_vector(raw_i, n_features, class_index=class_idx, n_classes=len(est.classes_))
            expected = rf_expected[fold_idx]
            base_prob = float(rf_prob[fold_idx][i])
            reconstructed = expected + float(vec.sum())
            err = abs(reconstructed - base_prob)
            if not np.isclose(reconstructed, base_prob, atol=atol, rtol=rtol):
                raise ValueError(
                    f"RF SHAP additivity check failed on batch row {i}: "
                    f"reconstructed={reconstructed:.8g}, forest_probability={base_prob:.8g}, abs_error={err:.3g}"
                )
            rf_vectors.append(vec)
            rf_errors.append(err)
        rf_vec = np.mean(np.vstack(rf_vectors), axis=0)

        results.append((svm_vec, rf_vec, {
            "svm_additivity_error_max": float(max(svm_errors)),
            "rf_additivity_error_max": float(max(rf_errors)),
            "svm_explained_estimators": int(len(svm_estimators)),
            "rf_explained_estimators": int(len(rf_estimators)),
            "shap_feature_count": int(n_features),
            "svm_shap_max_abs": float(np.max(np.abs(svm_vec))),
            "rf_shap_max_abs": float(np.max(np.abs(rf_vec))),
        }))
    return results

def get_top_pairs(shap_vector, feature_names, top_n=50):
    vals = np.asarray(shap_vector, dtype=float).reshape(-1)
    names = list(feature_names)
    if len(vals) != len(names) or not np.isfinite(vals).all():
        raise ValueError("SHAP values and ordered feature names are not aligned or finite.")
    pos = [(names[i], float(vals[i])) for i in np.where(vals > 0)[0]]
    neg = [(names[i], float(vals[i])) for i in np.where(vals < 0)[0]]
    pos.sort(key=lambda x: abs(x[1]), reverse=True)
    neg.sort(key=lambda x: abs(x[1]), reverse=True)
    return pos[:top_n], neg[:top_n]

def _top_abs_indices(v, k):
    a = np.asarray(v, dtype=float)
    return np.argsort(-np.abs(a), kind="stable")[:min(int(k), len(a))]

def _weighted_jaccard_signed(v1, v2, indices):
    w1, w2 = {}, {}
    for i in indices:
        if v1[i] != 0:
            w1[(int(i), 1 if v1[i] > 0 else -1)] = abs(float(v1[i]))
        if v2[i] != 0:
            w2[(int(i), 1 if v2[i] > 0 else -1)] = abs(float(v2[i]))
    s1, s2 = sum(w1.values()), sum(w2.values())
    if s1 == 0 and s2 == 0:
        return np.nan
    if s1:
        w1 = {k: v/s1 for k, v in w1.items()}
    if s2:
        w2 = {k: v/s2 for k, v in w2.items()}
    keys = set(w1) | set(w2)
    den = sum(max(w1.get(k, 0.0), w2.get(k, 0.0)) for k in keys)
    return float(sum(min(w1.get(k, 0.0), w2.get(k, 0.0)) for k in keys) / den) if den else np.nan

def calculate_sx(v1, v2, top_union_n=50, ks=(5, 10, 15, 20, 25, 30)):
    """Four direction-aware metrics, all evaluated on the same top-absolute union."""
    a = np.asarray(v1, dtype=float).reshape(-1)
    b = np.asarray(v2, dtype=float).reshape(-1)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Sx requires finite, identically ordered SHAP vectors of equal length.")
    union = sorted(set(_top_abs_indices(a, top_union_n)) | set(_top_abs_indices(b, top_union_n)))
    if not union:
        raise ValueError("Sx feature union is empty.")
    aa, bb = a[union], b[union]

    wj = _weighted_jaccard_signed(a, b, union)
    rho = float(spearmanr(aa, bb).statistic) if len(union) >= 2 else np.nan
    den = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    cos = float(np.dot(aa, bb) / den) if den > 0 else np.nan

    top_scores = []
    for k in ks:
        ia = [i for i in _top_abs_indices(aa, k) if aa[i] != 0]
        ib = [i for i in _top_abs_indices(bb, k) if bb[i] != 0]
        sa = {(int(i), 1 if aa[i] > 0 else -1) for i in ia}
        sb = {(int(i), 1 if bb[i] > 0 else -1) for i in ib}
        u = sa | sb
        if u:
            top_scores.append(len(sa & sb) / len(u))
    topk = float(np.mean(top_scores)) if top_scores else np.nan

    direction_idx = [i for i in union if a[i] != 0 and b[i] != 0]
    direction = float(np.mean([np.sign(a[i]) == np.sign(b[i]) for i in direction_idx])) if direction_idx else np.nan

    if np.isfinite(cos):
        cos = float(np.clip(cos, -1.0, 1.0))
    if np.isfinite(rho):
        rho = float(np.clip(rho, -1.0, 1.0))
    components = [wj, (rho + 1.0)/2.0 if np.isfinite(rho) else np.nan,
                  (cos + 1.0)/2.0 if np.isfinite(cos) else np.nan, topk]
    sx = float(np.round(np.clip(np.mean(components) * 100.0, 0.0, 100.0), 12)) if np.isfinite(components).all() else np.nan
    return {
        "weighted_jaccard_signed": float(wj) if np.isfinite(wj) else np.nan,
        "rank_correlation_signed": float(rho) if np.isfinite(rho) else np.nan,
        "cosine_similarity_signed": float(cos) if np.isfinite(cos) else np.nan,
        "topk_stability_signed": float(topk) if np.isfinite(topk) else np.nan,
        "direction_agreement_topk": float(direction) if np.isfinite(direction) else np.nan,
        "Sx_corrected_0_100": sx,
        "Sx_valid_submetrics": int(np.isfinite(components).sum()),
        "Sx_feature_union_size": int(len(union)),
    }

def _norm_tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())

def _contains_phrase(feature_tokens, phrase_tokens):
    if not phrase_tokens or len(phrase_tokens) > len(feature_tokens):
        return False
    n = len(phrase_tokens)
    return any(feature_tokens[i:i+n] == phrase_tokens for i in range(len(feature_tokens)-n+1))

def _weighted_jaccard_dict(w1, w2):
    s1, s2 = sum(w1.values()), sum(w2.values())
    if s1:
        w1 = {k: v/s1 for k, v in w1.items()}
    if s2:
        w2 = {k: v/s2 for k, v in w2.items()}
    keys = set(w1) | set(w2)
    if not keys:
        return 0.0
    den = sum(max(w1.get(k, 0.0), w2.get(k, 0.0)) for k in keys)
    return float(sum(min(w1.get(k, 0.0), w2.get(k, 0.0)) for k in keys) / den) if den else 0.0

def _filter_direction(weights, direction):
    return {k: v for k, v in weights.items() if k.startswith(direction + "::")}

def _concept_present_in_body(name_phrases, body_tokens_set, body_text_norm):
    """Item 12 fix: verify a KB concept's phrase literally occurs in the original
    email body, independent of whether SHAP attributed a feature to it. This keeps
    'SHAP attribution evidence' and 'keyword presence in context' as two separate
    signals, per the KB's own matching_policy.body_keyword_matching rule."""
    for phrase in name_phrases:
        if not phrase:
            continue
        if len(phrase) == 1:
            if phrase[0] in body_tokens_set:
                return True
        else:
            if " ".join(phrase) in body_text_norm:
                return True
    return False

def calculate_ac(svm_pos, svm_neg, rf_pos, rf_neg, kb, top_n=20, email_text=None):
    """Weighted Jaccard of model concept-attribution profiles, direction tagged.
    Numerical NLP features are reported separately and never silently folded into Ac.

    email_text (optional): when provided, each single-concept match is additionally
    checked against the literal email body (item 12), and ambiguous (multi-concept)
    SHAP attributions are tracked and reported separately rather than silently
    equal-split and absorbed into the headline score with no trace (item 8).
    """
    concepts = kb.get("concepts", []) or []
    nlp_features = set((kb.get("nlp_feature_mapping_policy", {}) or {}).get("separate_profile_features", []))
    matching_policy = kb.get("_meta", {}).get("matching_policy", {}) or {}
    ambiguous_singletons = set(matching_policy.get("ambiguous_single_tokens", []) or [])
    ambiguous_weight = float(matching_policy.get("ambiguous_singleton_weight", 0.5))
    concept_phrases = {}
    for concept in concepts:
        name = str(concept.get("name", ""))
        phrases = list(concept.get("keywords", []) or []) + list(concept.get("aliases", []) or [])
        phrase_tokens = [t for t in (_norm_tokens(p) for p in phrases) if t]
        concept_phrases[name] = phrase_tokens

    def _matched_phrase_strength(tokens, phrases):
        """Returns (any_match, is_strong_match). A match is 'strong' unless every
        matching phrase is a single ambiguous token (item 6 context-aware weighting)."""
        matched = [p for p in phrases if _contains_phrase(tokens, p)]
        if not matched:
            return False, False
        strong = any(
            not (len(p) == 1 and p[0] in ambiguous_singletons)
            for p in matched
        )
        return True, strong

    body_norm = clean_email_text(email_text) if email_text is not None else None
    body_tokens_set = set(body_norm.split()) if body_norm is not None else set()

    def profile(pos, neg, model_name):
        semantic, nlp, rows, unmapped = {}, {}, [], []
        ambiguous_mag_total, total_mag = 0.0, 0.0
        for direction, pairs in (("phishing", pos[:top_n]), ("legitimate", neg[:top_n])):
            for feature, shap_value in pairs:
                feature = str(feature)
                mag = abs(float(shap_value))
                tokens = _norm_tokens(feature)
                if feature in nlp_features:
                    nlp[f"{direction}::{feature}"] = nlp.get(f"{direction}::{feature}", 0.0) + mag
                    rows.append({"model": model_name, "feature": feature, "shap_value": float(shap_value),
                                 "direction": direction, "kind": "nlp", "mapped_name": feature, "method": "exact_numeric_feature"})
                    continue
                matches = []
                weak_matches = set()
                for name, phrases in concept_phrases.items():
                    matched, strong = _matched_phrase_strength(tokens, phrases)
                    if matched:
                        matches.append(name)
                        if not strong:
                            weak_matches.add(name)
                if matches:
                    total_mag += mag
                    is_ambiguous = len(matches) > 1
                    if is_ambiguous:
                        ambiguous_mag_total += mag
                    share = mag / len(matches)
                    for name in matches:
                        key = f"{direction}::{name}"
                        weighted_share = share * ambiguous_weight if name in weak_matches else share
                        semantic[key] = semantic.get(key, 0.0) + weighted_share
                    body_validated = (
                        _concept_present_in_body(concept_phrases[matches[0]], body_tokens_set, body_norm)
                        if body_norm is not None and len(matches) == 1 else None
                    )
                    rows.append({"model": model_name, "feature": feature, "shap_value": float(shap_value),
                                 "direction": direction, "kind": "concept", "mapped_name": "|".join(matches),
                                 "method": "token_phrase_boundary", "ambiguous": is_ambiguous,
                                 "weak_ambiguous_singleton_match": bool(weak_matches),
                                 "body_validated": body_validated})
                else:
                    unmapped.append(feature)
                    rows.append({"model": model_name, "feature": feature, "shap_value": float(shap_value),
                                 "direction": direction, "kind": None, "mapped_name": None, "method": "unmapped",
                                 "ambiguous": False, "body_validated": None})
        ambiguous_share = (ambiguous_mag_total / total_mag) if total_mag > 0 else 0.0
        return semantic, nlp, rows, unmapped, ambiguous_share

    sw, sn, sr, su, s_amb_share = profile(svm_pos, svm_neg, "SVM")
    rw, rn, rr, ru, r_amb_share = profile(rf_pos, rf_neg, "RF")
    ac_phish = _weighted_jaccard_dict(_filter_direction(sw, "phishing"), _filter_direction(rw, "phishing"))
    ac_legit = _weighted_jaccard_dict(_filter_direction(sw, "legitimate"), _filter_direction(rw, "legitimate"))
    ac_bidir = _weighted_jaccard_dict(sw, rw)
    nlp_agreement = _weighted_jaccard_dict(sn, rn)

    all_rows = sr + rr
    validated_rows = [r for r in all_rows if r.get("body_validated") is not None]
    body_validation_rate = (
        sum(1 for r in validated_rows if r["body_validated"]) / len(validated_rows)
        if validated_rows else None
    )
    return {
        "Ac_phishing_only": 100.0 * ac_phish,
        "Ac_legitimate_only": 100.0 * ac_legit,
        "Ac_bidirectional_concepts": 100.0 * ac_bidir,
        "NLP_feature_agreement": 100.0 * nlp_agreement,
        "svm_ambiguous_attribution_share": 100.0 * s_amb_share,
        "rf_ambiguous_attribution_share": 100.0 * r_amb_share,
        "concept_body_validation_rate": body_validation_rate,
        "svm_phishing_concepts": sorted(k.split("::", 1)[1] for k in sw if k.startswith("phishing::")),
        "rf_phishing_concepts": sorted(k.split("::", 1)[1] for k in rw if k.startswith("phishing::")),
        "svm_legitimate_concepts": sorted(k.split("::", 1)[1] for k in sw if k.startswith("legitimate::")),
        "rf_legitimate_concepts": sorted(k.split("::", 1)[1] for k in rw if k.startswith("legitimate::")),
        "svm_concept_weights": sw, "rf_concept_weights": rw,
        "svm_nlp_weights": sn, "rf_nlp_weights": rn,
        "mapping_rows": all_rows,
        "unmapped_features": sorted(set(su + ru)),
    }
