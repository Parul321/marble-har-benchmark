import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_DIR = "../data/dataset"
OUTPUT_DIR = "../data/processed"
TEST_SIZE = 0.2
RANDOM_SEED = 42

SINGLE_SUBJECT_SCENARIOS = [
    "A1m", "A1a", "A1e", "B1m", "B1a", "B1e",
    "C1m", "C1a", "C1e", "D1m", "D1a", "D1e"
]

EXCLUDE_LABELS = {"TRANSITION"}


def find_subject_folder(instance_path):
    subject_dirs = [d for d in instance_path.iterdir() if d.is_dir() and d.name.startswith("subject")]
    if len(subject_dirs) == 0:
        return None
    return subject_dirs[0]


def build_environmental_sensor_list(all_env_files):
    sensors = set()
    for f in all_env_files:
        try:
            df = pd.read_csv(f)
            sensors.update(df["sensor_id"].unique())
        except Exception:
            continue
    return sorted(sensors)


def extract_features_for_segment(env_df, acc_df, ts_start, ts_end, sensor_list):
    sensor_index = {s: i for i, s in enumerate(sensor_list)}
    n_sensors = len(sensor_list)
    env_counts = np.zeros(n_sensors)

    env_window = env_df[(env_df["ts"] >= ts_start) & (env_df["ts"] <= ts_end)]
    for _, row in env_window.iterrows():
        if str(row["sensor_status"]).upper() == "ON":
            idx = sensor_index.get(row["sensor_id"])
            if idx is not None:
                env_counts[idx] += 1

    acc_window = acc_df[(acc_df["ts"] >= ts_start) & (acc_df["ts"] <= ts_end)]
    if len(acc_window) > 0:
        acc_stats = np.concatenate([
            acc_window[["x", "y", "z"]].mean().values,
            acc_window[["x", "y", "z"]].std().fillna(0).values,
            acc_window[["x", "y", "z"]].min().values,
            acc_window[["x", "y", "z"]].max().values,
        ])
    else:
        acc_stats = np.zeros(12)

    duration = (ts_end - ts_start) / 1000.0
    feature_vector = np.concatenate([env_counts, acc_stats, [duration, len(acc_window)]])
    return feature_vector


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    dataset_path = Path(DATA_DIR)

    print("Scanning scenarios for environmental sensor list...")
    all_env_files = []
    for scenario in SINGLE_SUBJECT_SCENARIOS:
        scenario_path = dataset_path / scenario
        if not scenario_path.exists():
            print(f"  (skipping {scenario}, folder not found)")
            continue
        for instance_path in scenario_path.iterdir():
            env_file = instance_path / "environmental.csv"
            if env_file.exists():
                all_env_files.append(env_file)

    sensor_list = build_environmental_sensor_list(all_env_files)
    print(f"Found {len(sensor_list)} environmental sensors: {sensor_list}")

    X, y, groups = [], [], []

    for scenario in SINGLE_SUBJECT_SCENARIOS:
        scenario_path = dataset_path / scenario
        if not scenario_path.exists():
            continue

        for instance_path in scenario_path.iterdir():
            if not instance_path.is_dir():
                continue

            env_file = instance_path / "environmental.csv"
            subject_dir = find_subject_folder(instance_path)
            if subject_dir is None or not env_file.exists():
                continue

            labels_file = subject_dir / "labels.csv"
            acc_file = subject_dir / "accelerometer.csv"
            if not labels_file.exists() or not acc_file.exists():
                continue

            try:
                env_df = pd.read_csv(env_file)
                acc_df = pd.read_csv(acc_file)
                labels_df = pd.read_csv(labels_file)
            except Exception as e:
                print(f"  Skipping {instance_path} due to read error: {e}")
                continue

            for _, row in labels_df.iterrows():
                activity = row["act"]
                if activity in EXCLUDE_LABELS:
                    continue

                feat = extract_features_for_segment(
                    env_df, acc_df, row["ts_start"], row["ts_end"], sensor_list
                )
                X.append(feat)
                y.append(activity)
                groups.append(f"{scenario}_{instance_path.name}")

    X = np.array(X)
    y_labels = sorted(set(y))
    label_to_idx = {label: i for i, label in enumerate(y_labels)}
    y_encoded = np.array([label_to_idx[label] for label in y])

    print(f"\nBuilt {len(X)} activity segments, feature dim = {X.shape[1]}")
    print(f"Activity classes found: {y_labels}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y_encoded
    )

    np.save(f"{OUTPUT_DIR}/X_train.npy", X_train)
    np.save(f"{OUTPUT_DIR}/X_test.npy", X_test)
    np.save(f"{OUTPUT_DIR}/y_train.npy", y_train)
    np.save(f"{OUTPUT_DIR}/y_test.npy", y_test)

    with open(f"{OUTPUT_DIR}/label_map.txt", "w") as f:
        for label, idx in label_to_idx.items():
            f.write(f"{idx}\t{label}\n")

    print(f"\nSaved processed data to {OUTPUT_DIR}/")
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")


if __name__ == "__main__":
    main()