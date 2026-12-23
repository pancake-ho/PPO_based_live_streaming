"""Rates are in Mbps, times in seconds."""

from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
DATASETS = {
    "bbb": "bbb_2s_dataset_approx.csv",
    "elephants": "elephants.csv",
    "forest": "forest_men.csv",
    "swiss": "swiss_account_dataset.csv",
    "sintel": "sintel_dataset.csv",
    "tears": "tears_of_steel_dataset.csv",
}
TRAIN_REWARD = dict(W1=1, W2=30, W3=100.0, W_tau=0.5)
EVAL_REWARD = dict(W1=1, W2=300, W3=100.0, W_tau=1.0)
CHUNKS = 300
BUFFER = 4.0
SNR = 35.0
RATES = {
    1: 0.045,
    2: 0.089,
    3: 0.131,
    4: 0.178,
    5: 0.221,
    6: 0.262,
    7: 0.334,
    8: 0.396,
    9: 0.522,
    10: 0.595,
    11: 0.791,
    12: 1.032,
    13: 1.244,
    14: 1.546,
    15: 2.133,
    16: 2.484,
    17: 3.078,
    18: 3.526,
    19: 3.840,
    20: 4.219,
}
