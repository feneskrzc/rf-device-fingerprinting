"""Score every stored demo record once, without resampling or retraining."""
import numpy as np

from rf_fingerprint_gui import extract_rf_features, load_trained_system


def main():
    system = load_trained_system()
    if system is None:
        raise SystemExit("Train the demo model in Streamlit first.")

    pool = system["demo_pool"]
    pipeline = system["pipeline"]
    features = [extract_rf_features(item["sample"]) for item in pool]
    probabilities = pipeline.predict_proba(features)
    predictions = pipeline.classes_[probabilities.argmax(axis=1)]
    correct = predictions == [item["true_label"] for item in pool]
    low = probabilities.max(axis=1) < system["confidence_threshold"]
    best = system["best"]
    print("Receiver, date, equalized:", best["rx_name"], best["day_name"], best["eq_value"])
    print("Transmitters:", system["selected_tx_names"])
    print(f"Top-1 correct: {correct.sum()}/{len(pool)} ({correct.mean():.2%})")
    print(f"Below threshold ({system['confidence_threshold']}): {low.sum()}/{len(pool)}")
    print(f"Correct at or above threshold: {correct[~low].sum()}/{(~low).sum()}")


if __name__ == "__main__":
    main()
