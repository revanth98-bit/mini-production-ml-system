"""Dataset and leakage-free stratified partitioning."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

SEED = 42

def load_data():
    data = load_breast_cancer(as_frame=True)
    X = data.data.copy()
    # scikit-learn target: 0 malignant, 1 benign; invert positive class.
    y = pd.Series((data.target == 0).astype(int), name="malignant")
    return X, y

def split_data():
    X, y = load_data()
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25,
        random_state=SEED, stratify=y_trainval
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
