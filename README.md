# Phishing URL Detection with Machine Learning

**Group:** Nilufer Karaman, Mona Sabeti Hosseinabadi

Classifying URLs as legitimate or phishing with Logistic Regression, Random Forest and SVM, using the PhiUSIIL Phishing URL Dataset.

## Dataset

[PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) (UCI Machine Learning Repository): 235,795 URLs (134,850 legitimate, 100,945 phishing), 54 features covering URL structure and webpage content.

The data is not stored in this repo. To get it:

1. Download the dataset from the UCI page above and unzip it.
2. Put `PhiUSIIL_Phishing_URL_Dataset.csv` in `data/raw/`.

## Setup

```bash
git clone <repo-url>
cd phishing-url-detection
python3 -m venv .venv
source .venv/bin/activate    
pip install -r requirements.txt
```

## Project structure

```
data/raw/          raw dataset (not tracked by git)
data/processed/    cleaned data (not tracked by git)
src/               source code
notebooks/         exploration and experiments
reports/figures/   plots and results
```
