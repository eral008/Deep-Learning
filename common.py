import os, gc, glob, json, time, random, hashlib, itertools, platform
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, sklearn
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, precision_score,
    recall_score, accuracy_score, confusion_matrix, precision_recall_curve, ConfusionMatrixDisplay)

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
ART = Path("artifacts"); ART.mkdir(exist_ok=True)   # files passed between tasks
OUT = Path("results")
SEED = 42
MLP_SEEDS = [42, 43, 44]
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed(SEED)
torch.use_deterministic_algorithms(True)

def save_table(df, name, index=True):
    df.to_csv(OUT / f"{name}.csv", index=index)
    df.to_latex(OUT / f"{name}.tex", index=index, escape=True, float_format="%.4f")
    t = OUT / f"{name}.tex"
    t.write_text(t.read_text(encoding="utf-8").encode("ascii", "replace").decode().replace("?", "-"), encoding="ascii")
    return df

def start(task):
    """Set the output folder of this task, fix seeds and print the environment."""
    global OUT
    OUT = Path("results") / f"task{task}"
    OUT.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    print(platform.platform(), "| CPU cores:", os.cpu_count())
    print("python", platform.python_version(), "| torch", torch.__version__, "| sklearn", sklearn.__version__,
          "| pandas", pd.__version__, "| numpy", np.__version__)
    return OUT

def need(name, task):
    p = ART / name
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run the Task {task} notebook first.")
    return p

def load_raw():
    files = sorted(glob.glob(str(DATA_DIR / "**" / "*.pcap_ISCX.csv"), recursive=True))
    assert len(files) == 8, f"Expected 8 CSV files under {DATA_DIR}, found {len(files)}"
    parts = []
    for f in files:
        cols = pd.read_csv(f, nrows=0, encoding="utf-8", encoding_errors="replace").columns
        dtypes = {c: "float32" for c in cols if c.strip() != "Label"}
        d = pd.read_csv(f, dtype=dtypes, encoding="utf-8", encoding_errors="replace")
        d.columns = d.columns.str.strip()
        d["day"] = Path(f).name.replace(".pcap_ISCX.csv", "")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    del parts; gc.collect()
    df["day"] = df["day"].astype("category")
    df["Label"] = df["Label"].astype("category")
    FEATURES = [c for c in df.columns if c not in ("Label", "day")]
    print("rows:", len(df), "| features:", len(FEATURES))
    return df, FEATURES

def row_hash(X):
    return pd.util.hash_pandas_object(X, index=False).to_numpy()

def make_prep():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                     ("constant", VarianceThreshold(0.0)),
                     ("scale", StandardScaler())])

def pick_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[np.argmax(f1)])

def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"PR-AUC": average_precision_score(y, p), "F1": f1_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "FPR": fp / (fp + tn), "ROC-AUC": roc_auc_score(y, p), "accuracy": accuracy_score(y, pred)}

def load_splits():
    d = np.load(need("splits.npz", 2))
    return tuple(d[k] for k in ("Xtr", "Xva", "Xte", "ytr", "yva", "yte"))

def train_subsample(ytr, n=200_000):
    if len(ytr) <= n:
        return np.arange(len(ytr))
    return train_test_split(np.arange(len(ytr)), train_size=n, stratify=ytr, random_state=SEED)[0]

