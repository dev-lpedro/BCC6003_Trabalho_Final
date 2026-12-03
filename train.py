from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
import sys

EXTRACTOR = sys.argv[1] 
NUM_CLASSES = 14
SEED = 20

X_train = np.load(f"features/{EXTRACTOR}_train.npy")
y_train = np.load("features/y_train.npy")
X_val = np.load(f"features/{EXTRACTOR}_val.npy")
y_val = np.load("features/y_val.npy")
X_test = np.load(f"features/{EXTRACTOR}_test.npy")
y_test = np.load("features/y_test.npy")

models = {
    "rf": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=4),
    "dt": DecisionTreeClassifier(random_state=SEED),
    "knn": KNeighborsClassifier(n_neighbors=5, n_jobs=4),
    "mlp": MLPClassifier(hidden_layer_sizes=(128,), max_iter=50, early_stopping=True, random_state=SEED),
    "svm": CalibratedClassifierCV(
        LinearSVC(random_state=SEED, dual=False, tol=1e-2, max_iter=500),
        cv=3,
        n_jobs=2,
    ),
}

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
Path("probs").mkdir(exist_ok=True)

Path("results").mkdir(exist_ok=True)
csv_path = Path("results/metrics.csv")

for name, clf in models.items():
    accs, f1s = [], []
    oof_probs = np.zeros((len(y_train), NUM_CLASSES), dtype=np.float32)

    # 10-fold CV no train
    for fold, (tr_idx, te_idx) in enumerate(skf.split(X_train, y_train), 1):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(clf))])
        pipe.fit(X_train[tr_idx], y_train[tr_idx])

        probs = pipe.predict_proba(X_train[te_idx]).astype(np.float32)
        oof_probs[te_idx] = probs
        preds = np.argmax(probs, axis=1)

        accs.append(accuracy_score(y_train[te_idx], preds) * 100)
        f1s.append(f1_score(y_train[te_idx], preds, average="macro") * 100)

        print(f"[{name}] Fold {fold}/10 - Acc: {accs[-1]:.2f}% | F1: {f1s[-1]:.2f}%")

    row = {
        "extractor": EXTRACTOR,
        "model": name,
        "cv_acc_mean": round(float(np.mean(accs)), 2),
        "cv_acc_std": round(float(np.std(accs)), 2),
        "cv_f1_mean": round(float(np.mean(f1s)), 2),
        "cv_f1_std": round(float(np.std(f1s)), 2),
    }

    print(f"\n[{name}] CV 10-fold -> Acc: {np.mean(accs):.2f} +- {np.std(accs):.2f}% | F1: {np.mean(f1s):.2f} +- {np.std(f1s):.2f}%")

    # Treino final no train completo para avaliar val e test
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(clf))])
    pipe.fit(X_train, y_train)

    for split_name, X_s, y_s in [("val", X_val, y_val), ("test", X_test, y_test)]:
        probs = pipe.predict_proba(X_s).astype(np.float32)
        preds = np.argmax(probs, axis=1)
        acc = accuracy_score(y_s, preds) * 100
        f1 = f1_score(y_s, preds, average="macro") * 100

        row[f"{split_name}_acc"] = round(acc, 2)
        row[f"{split_name}_f1"] = round(f1, 2)

        print(f"[{name}] {split_name} -> Acc: {acc:.2f}% | F1: {f1:.2f}%")
        np.save(f"probs/{EXTRACTOR}_{name}_{split_name}.npy", probs)

    np.save(f"probs/{EXTRACTOR}_{name}_oof.npy", oof_probs)

    pd.DataFrame([row]).to_csv(
        csv_path,
        mode="a",
        header=not csv_path.exists(),
        index=False,
    )
