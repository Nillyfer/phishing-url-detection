"""Load the cleaned data and one of the saved splits.

    from src.load import load_split
    X_train, X_val, X_test, y_train, y_val, y_test = load_split("url", drop_leaky=True, seed=42)
"""
import pandas as pd

from src import config as C


def load_clean() -> pd.DataFrame:
    """Cleaned data with all three split columns attached."""
    if not C.CLEAN_CSV.exists():
        raise FileNotFoundError("Cleaned data not found. Run `python -m src.data_prep` first.")
    df = pd.read_csv(C.CLEAN_CSV, index_col="row_id")
    splits = pd.read_csv(C.SPLIT_CSV, index_col="row_id")
    return df.join(splits)


def load_split(feature_set: str = "all", drop_leaky: bool = False, seed: int = C.RANDOM_STATE):
    """Return X_train, X_val, X_test, y_train, y_val, y_test.

    feature_set: "url", "webpage" or "all"
    drop_leaky:  True removes the suspected leaky features
    seed:        which saved split to use (one of C.SEEDS)
    """
    if seed not in C.SEEDS:
        raise ValueError(f"seed must be one of {C.SEEDS}, got {seed}")

    df = load_clean()
    feats = C.feature_set(feature_set, drop_leaky)
    split = df[f"split_{seed}"]

    X = {s: df.loc[split == s, feats] for s in ("train", "val", "test")}
    y = {s: df.loc[split == s, C.TARGET] for s in ("train", "val", "test")}
    return X["train"], X["val"], X["test"], y["train"], y["val"], y["test"]


def load_groups(seed: int = C.RANDOM_STATE, part: str = "train") -> pd.Series:
    """Domain of every row in one part of a split, in the same order as load_split.

    Used to group cross-validation folds by domain, so a domain never sits in
    both the training and the scoring fold.
    """
    if seed not in C.SEEDS:
        raise ValueError(f"seed must be one of {C.SEEDS}, got {seed}")
    df = load_clean()
    return df.loc[df[f"split_{seed}"] == part, C.GROUP_COL]