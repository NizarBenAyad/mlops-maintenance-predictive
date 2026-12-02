import numpy as np
import pandas as pd

NUMERIC = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
CATEGORICAL = ["type"]
ENGINEERED = ["temp_diff_k", "power_w", "strain"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_diff_k"] = df["process_temperature_k"] - df["air_temperature_k"]
    df["power_w"] = df["torque_nm"] * df["rotational_speed_rpm"] * 2 * np.pi / 60
    df["strain"] = df["tool_wear_min"] * df["torque_nm"]
    return df
