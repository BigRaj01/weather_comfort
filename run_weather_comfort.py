#!/usr/bin/env python3
# =============================================================
# Model 8: Weather Comfort Index
# File: run_weather_comfort.py
# =============================================================
# What it does:
#   Takes 5 numerical features as input and outputs
#   a score from 0.0 to 1.0.
#   - Score < 0.5 → UNCOMFORTABLE ⛈️
#   - Score ≥ 0.5 → COMFORTABLE ☀️
#
# Input features (features[0..4]):
#   [0] temp_comfort (1-|temp-22|/22)
#   [1] humidity_comfort (1-humidity/100)
#   [2] wind_comfort (1-wind_kmh/50)
#   [3] uv_comfort (1-uv/11)
#   [4] rain_comfort (0=raining,1=clear)
#
# Run:  py run_weather_comfort.py
# Dep:  pip install onnxruntime numpy
# =============================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "weather_comfort.onnx")

# ─── Load the model once at startup ───
print(f"\nLoading weather_comfort.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model loaded successfully!\n")

def predict(features: list) -> dict:
    """
    Run inference on the model.

    Args:
        features: list of 5 float values

    Returns:
        dict with keys: score, label, confidence
    """
    # Shape the input as [1, 5] — one row, 5 columns
    x = np.array([features], dtype=np.float32)

    # Run model inference
    output = session.run(None, {"features": x})
    score = float(output[0][0][0])

    # Interpret the score
    if score >= 0.5:
        label = "COMFORTABLE ☀️"
    else:
        label = "UNCOMFORTABLE ⛈️"

    confidence = score if score >= 0.5 else 1 - score
    bar = "█" * int(confidence * 20) + "░" * (20 - int(confidence * 20))

    return {"score": score, "label": label, "confidence": confidence, "bar": bar}


def display(result: dict, features: list, sample_label: str = ""):
    print("-" * 60)
    if sample_label:
        print(f"  Sample     : {sample_label}")
    print(f"  Features   : {features}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()


def run_demos():
    """Run built-in demo examples."""
    print("=" * 60)
    print(f"  Weather Comfort Index — Demo Examples")
    print("=" * 60)
    samples = [
    {"label": "Perfect spring day", "values": [0.9, 0.7, 0.8, 0.7, 1.0], "expected": "COMFORTABLE"},
    {"label": "Hot humid storm", "values": [0.2, 0.1, 0.3, 0.2, 0.0], "expected": "UNCOMFORTABLE"},
    {"label": "Cool cloudy day", "values": [0.7, 0.6, 0.6, 0.8, 0.8], "expected": "COMFORTABLE"},
    ]
    for s in samples:
        result = predict(s["values"])
        display(result, s["values"], s["label"])


def run_interactive():
    """Interactive mode: type your own feature values."""
    print("\n✏️  Interactive Mode")
    print("   Enter 5 feature values separated by commas.")
    print("   Features: temp_comfort, humidity_comfort, wind_comfort, uv_comfort, rain_comfort\n")
    print("   Type 'quit' to exit.\n")

    while True:
        raw = input("   Features: ").strip()
        if raw.lower() in ("quit", "exit", "q"):
            print("\n👋 Goodbye!")
            break
        if not raw:
            continue
        try:
            values = [float(x.strip()) for x in raw.split(",")]
            if len(values) != 5:
                print(f"   ⚠️  Please enter exactly 5 values.\n")
                continue
            result = predict(values)
            display(result, values)
        except ValueError:
            print("   ⚠️  Please enter only numbers separated by commas.\n")


if __name__ == "__main__":
    run_demos()
    run_interactive()
