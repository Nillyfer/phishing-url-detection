"""Shared settings for the whole project: paths, seed, feature groups."""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

RAW_CSV = RAW_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
CLEAN_CSV = PROCESSED_DIR / "phiusiil_clean.csv"
SPLIT_CSV = PROCESSED_DIR / "split.csv"

# ---------------------------------------------------------------- reproducibility
RANDOM_STATE = 42
SEEDS = [42, 7, 123]          # three different splits; report mean ± std across them
TEST_SIZE = 0.15   # held-out test set, only used at the very end
VAL_SIZE = 0.15    # validation set

# ---------------------------------------------------------------- label
# Raw data: label 1 = legitimate, 0 = phishing.
# We create `is_phishing` (1 = phishing = positive class).
RAW_LABEL = "label"
TARGET = "is_phishing"
EXPECTED_LEGIT = 134_850
EXPECTED_PHISH = 100_945

# ---------------------------------------------------------------- columns
# Identifier / raw-text columns: not used as features.
# Domain is kept only to group the train/test split.
ID_TEXT_COLS = ["FILENAME", "URL", "Domain", "TLD", "Title"]
GROUP_COL = "Domain"

# Features computed from the URL alone (available before visiting the page)
URL_FEATURES = [
    "URLLength", "DomainLength", "IsDomainIP", "URLSimilarityIndex",
    "CharContinuationRate", "TLDLegitimateProb", "URLCharProb", "TLDLength",
    "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
]

# Features that need the webpage to be downloaded
WEBPAGE_FEATURES = [
    "LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
    "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
    "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
    "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
    "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
    "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
    "NoOfEmptyRef", "NoOfExternalRef",
]

ALL_FEATURES = URL_FEATURES + WEBPAGE_FEATURES

# statistics over the whole dataset. Run experiments with and without these.
LEAKY_FEATURES = ["URLSimilarityIndex", "TLDLegitimateProb", "URLCharProb"]

# A single feature with ROC-AUC above this on its own gets flagged
LEAKAGE_AUC_THRESHOLD = 0.98


def feature_set(name: str, drop_leaky: bool = False) -> list:
    """Return the feature list for 'url', 'webpage' or 'all'."""
    sets = {"url": URL_FEATURES, "webpage": WEBPAGE_FEATURES, "all": ALL_FEATURES}
    feats = list(sets[name])
    if drop_leaky:
        feats = [f for f in feats if f not in LEAKY_FEATURES]
    return feats