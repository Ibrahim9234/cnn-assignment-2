"""Part IV: pre-registered winner selection and a single, guarded test-set evaluation."""
import os, re, json, time, subprocess
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from .models import BUILDERS
from .ablation_models import build_ablation, build_a4
from .train_utils import make_ds

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SELECTION_RULE = ("Highest best validation accuracy over all successful (status=ok) main/ablation runs in "
                  "results.csv (LR-sanity runs excluded); ties broken by higher validation macro-F1, then fewer "
                  "training minutes. Test data are not used for selection.")


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown (set manually)"


def select_winner(results_csv="results.csv", out="winner.json"):
    """Writes winner.json BEFORE any test evaluation. Refuses to overwrite an existing selection."""
    if os.path.exists(out):
        raise RuntimeError(f"{out} already exists: the winner was already recorded and must not change.")
    df = pd.read_csv(results_csv)
    df = df[(df.status == "ok") & (~df.run_id.str.startswith("lrcheck"))]
    df = df.sort_values(["best_val_acc", "macro_f1", "train_minutes"], ascending=[False, False, True])
    w = df.iloc[0]
    rec = dict(run_id=w.run_id, architecture=w.architecture, input_size=int(w.input_size), seed=int(w.seed),
               best_val_acc=float(w.best_val_acc), macro_f1=float(w.macro_f1), rule=SELECTION_RULE,
               recorded_at=time.strftime("%Y-%m-%d %H:%M:%S"), git_commit=_commit(),
               candidates_considered=int(len(df)))
    json.dump(rec, open(out, "w"), indent=2)
    return rec


def build_for_run(run_id, input_size):
    """Rebuild the architecture of a finished run (weights come from runs/<run_id>.weights.h5)."""
    m = re.match(r"arch_(\w+?)_s\d+$", run_id)
    if m:
        return BUILDERS[m.group(1)]()
    m = re.match(r"abl_(A[0-3][PR]?)_s\d+$", run_id)
    if m:
        return build_ablation(m.group(1), (input_size, input_size, 3))
    if re.match(r"abl_A4(F|T|Fcont)_s\d+$", run_id):
        return build_a4(weights=None, input_shape=(input_size, input_size, 3))   # our checkpoint overwrites all weights
    raise ValueError(f"unknown run_id pattern: {run_id}")


def evaluate_on_test(test, winner_json="winner.json", out="test_result.json", runs_dir="runs", batch=64):
    """Exactly once: refuses to run again if test_result.json exists."""
    if not os.path.exists(winner_json):
        raise RuntimeError("Record the winner (select_winner) before touching the test set.")
    if os.path.exists(out):
        raise RuntimeError(f"{out} exists: the test set has already been evaluated once.")
    w = json.load(open(winner_json))
    xt, yt = test
    model = build_for_run(w["run_id"], w["input_size"])
    model.load_weights(os.path.join(runs_dir, f"{w['run_id']}.weights.h5"))
    pred = model.predict(make_ds(xt, yt, w["input_size"], batch, False), verbose=0).argmax(1)
    res = dict(run_id=w["run_id"], n_test=int(len(yt)), test_accuracy=float(accuracy_score(yt, pred)),
               test_macro_f1=float(f1_score(yt, pred, average="macro")),
               confusion_matrix=confusion_matrix(yt, pred).tolist(), evaluated_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(res, open(out, "w"), indent=2)
    np.save("test_predictions.npy", pred)
    return res, pred


def top_confusions(cm, k=5):
    cm = np.array(cm); pairs = [(CLASSES[i], CLASSES[j], int(cm[i, j])) for i in range(10) for j in range(10) if i != j]
    return sorted(pairs, key=lambda t: -t[2])[:k]
