import sys, os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ═══════════════════════════════════════════
# CLINICAL THRESHOLDS  (from literature)
# ═══════════════════════════════════════════
THRESHOLDS = {
    "arm_normal_lo":  80.0,
    "arm_normal_hi": 160.0,
    "leg_normal_lo":  90.0,
    "leg_normal_hi": 170.0,
    "head_tilt_ok":   15.0,
    "torso_ok":       10.0,
    "sym_ok":         15.0,
    "sym_moderate":   25.0,
    "sym_high":       35.0,
    "arm_spastic_hi": 130.0,
    "arm_diff_hemi":  30.0,
    "leg_diff_dipl":  35.0,
}


def determine_cp_type_from_features(features):
    """
    Clinical rule engine — classifies CP type from 7 biomechanical features.

    features: [left_arm, right_arm, left_leg, right_leg, head_tilt, torso, symmetry_diff]
    Returns: (cp_type_string, risk_level)
    """
    if len(features) < 7:
        return "Insufficient data", "Unknown"

    left_arm, right_arm, left_leg, right_leg, head_tilt, torso, sym_diff = [
        float(f) for f in features[:7]
    ]

    arm_diff = abs(left_arm - right_arm)
    leg_diff = abs(left_leg - right_leg)
    T = THRESHOLDS

    # ── NORMAL ──
    if (sym_diff < T["sym_ok"] and arm_diff < T["sym_ok"]
            and leg_diff < T["sym_ok"]
            and head_tilt < T["head_tilt_ok"]
            and torso < T["torso_ok"]):
        return "Normal Development", "Low"

    # ── SPASTIC HEMIPLEGIA ─ one-sided stiffness ──
    if ((left_arm > T["arm_spastic_hi"] or right_arm > T["arm_spastic_hi"])
            and arm_diff > T["arm_diff_hemi"]):
        return "Spastic CP (Hemiplegia)", "High"

    # ── SPASTIC DIPLEGIA ─ lower limb dominant ──
    if leg_diff > T["leg_diff_dipl"] and arm_diff < T["arm_diff_hemi"]:
        return "Spastic CP (Diplegia)", "High"

    # ── DYSKINETIC ─ high symmetry variance, fluctuating angles ──
    if sym_diff > T["sym_high"]:
        return "Dyskinetic CP", "High"

    # ── ATAXIC ─ wide leg stance, balance issues ──
    if leg_diff > T["leg_diff_dipl"] and head_tilt > T["head_tilt_ok"]:
        return "Ataxic CP", "High"

    # ── MIXED ─ multiple asymmetries ──
    if sym_diff > T["sym_moderate"] and arm_diff > T["arm_diff_hemi"]:
        return "Mixed CP", "High"

    # ── MODERATE RISK ──
    if sym_diff >= T["sym_ok"] or head_tilt > T["head_tilt_ok"] or torso > T["torso_ok"]:
        return "Moderate Risk — Possible CP", "Moderate"

    return "Normal Development (Borderline)", "Low"


def predict_cp(feature_vector):
    """
    Main prediction function.
    Tries LSTM model first; falls back to rule-based engine.

    Returns a descriptive string like:
        "Spastic CP (Hemiplegia) (Confidence: 0.87)"
    """
    features = np.array(feature_vector, dtype=np.float32).flatten()

    # ── Try LSTM ──
    lstm_result = _try_lstm(features)
    if lstm_result:
        lstm_class, lstm_conf = lstm_result
        if lstm_class in ("Normal", "Normal Development") and lstm_conf >= 0.6:
            # Run rules to get specific type even for "normal" cases
            rule_type, _ = determine_cp_type_from_features(features)
            if "Normal" in rule_type:
                return f"Normal Development (Confidence: {lstm_conf:.2f})"
        # CP risk detected by LSTM — use rules for specific type
        rule_type, risk = determine_cp_type_from_features(features)
        if lstm_class == "CP_Risk":
            return f"{rule_type} (Confidence: {lstm_conf:.2f})"
        return f"{rule_type} (Confidence: {lstm_conf:.2f})"

    # ── Rule-only fallback ──
    cp_type, risk = determine_cp_type_from_features(features)
    sym = float(features[6]) if len(features) > 6 else 0
    conf = max(0.55, min(0.95, 1.0 - sym / 200.0))
    return f"{cp_type} (Confidence: {conf:.2f})"


def _try_lstm(features):
    """Attempt to load and run the LSTM model. Returns (class_str, conf) or None."""
    try:
        import tensorflow as tf

        # Pad/trim to 7 features
        if len(features) > 7:
            features = features[:7]
        elif len(features) < 7:
            features = np.pad(features, (0, 7 - len(features)))

        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models", "cp_lstm.h5"
        )
        if not os.path.exists(model_path):
            return None

        labels_path = os.path.join(os.path.dirname(model_path), "label_classes.npy")
        try:
            labels = np.load(labels_path, allow_pickle=True)
        except:
            labels = np.array(["Normal", "CP_Risk"])

        model = tf.keras.models.load_model(model_path)
        x = features.reshape(1, 1, 7)
        probs = model.predict(x, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = str(labels[idx]) if idx < len(labels) else ("Normal" if idx == 0 else "CP_Risk")
        return label, float(probs[idx])

    except Exception as e:
        print(f"LSTM load/predict error: {e}")
        return None
