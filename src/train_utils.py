"""Shared data pipeline + training harness (identical for every run: fair comparison)."""
import os, json, time, random, csv
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

SEED = 42
AUTOTUNE = tf.data.AUTOTUNE
CSV_COLS = ["run_id", "architecture", "input_size", "seed", "trainable_params", "total_params",
            "epochs", "batch_size", "lr", "best_val_acc", "best_epoch", "macro_f1",
            "final_train_acc", "final_val_acc", "gen_gap", "train_minutes",
            "peak_gpu_mem_mb", "status", "caveat"]


def set_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


def load_split(path="split_indices.npz"):
    """Fixed stratified 12,000 train / 3,000 val subsets of the CIFAR-10 *training* partition.
    The 10,000-image test split is returned but must not be used until final model selection."""
    (x, y), (xt, yt) = tf.keras.datasets.cifar10.load_data()
    y, yt = y.ravel(), yt.ravel()
    idx = np.arange(len(x))
    tr, rest = train_test_split(idx, train_size=12000, stratify=y, random_state=SEED)
    va, _ = train_test_split(rest, train_size=3000, stratify=y[rest], random_state=SEED)
    assert len(set(tr) & set(va)) == 0
    np.savez(path, train_idx=tr, val_idx=va)           # submit this file: "data indices"
    return (x[tr], y[tr]), (x[va], y[va]), (xt, yt)


def make_ds(x, y, size, batch, train, seed=SEED):
    """Resize on demand inside tf.data (no stored enlarged copies); scale to [0,1]."""
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if train:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda a, b: (tf.image.resize(tf.cast(a, tf.float32), (size, size)) / 255.0, b),
                num_parallel_calls=AUTOTUNE)
    return ds.batch(batch).prefetch(AUTOTUNE)


def _peak_mb():
    try:
        return tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**20
    except Exception:
        return float("nan")


def _reset_peak():
    try:
        tf.config.experimental.reset_memory_stats("GPU:0")
    except Exception:
        pass


def log_row(row, csv_path="results.csv"):
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        if new: w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_COLS})


def train_one(run_id, name, build_fn, train, val, size=96, batch=32, epochs=5, lr=3e-4,
              seed=SEED, caveat="", csv_path="results.csv", out_dir="runs"):
    """One run. Checkpoint rule (identical everywhere): keep weights of the epoch with the
    highest val accuracy; all reported metrics are from those restored weights."""
    os.makedirs(out_dir, exist_ok=True)
    (xtr, ytr), (xva, yva) = train, val
    tf.keras.backend.clear_session(); set_seed(seed)
    row = dict(run_id=run_id, architecture=name, input_size=size, seed=seed, epochs=epochs,
               batch_size=batch, lr=lr, caveat=caveat)
    try:
        tr_ds, va_ds = make_ds(xtr, ytr, size, batch, True, seed), make_ds(xva, yva, size, batch, False)
        model = build_fn()
        model.compile(tf.keras.optimizers.Adam(lr),
                      loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                      metrics=["accuracy"])
        ck = os.path.join(out_dir, f"{run_id}.weights.h5")
        cb = tf.keras.callbacks.ModelCheckpoint(ck, monitor="val_accuracy", mode="max",
                                                save_best_only=True, save_weights_only=True)
        _reset_peak(); t0 = time.time()
        h = model.fit(tr_ds, validation_data=va_ds, epochs=epochs, callbacks=[cb], verbose=2).history
        minutes = (time.time() - t0) / 60
        peak = _peak_mb()
        model.load_weights(ck)
        pred = model.predict(va_ds, verbose=0).argmax(1)
        f1 = f1_score(yva, pred, average="macro")
        be = int(np.argmax(h["val_accuracy"]))
        row.update(trainable_params=int(sum(np.prod(w.shape) for w in model.trainable_weights)),
                   total_params=model.count_params(), best_val_acc=max(h["val_accuracy"]),
                   best_epoch=be + 1, macro_f1=f1, final_train_acc=h["accuracy"][-1],
                   final_val_acc=h["val_accuracy"][-1],
                   gen_gap=h["accuracy"][-1] - h["val_accuracy"][-1],
                   train_minutes=minutes, peak_gpu_mem_mb=peak, status="ok")
        json.dump({k: [float(v) for v in vs] for k, vs in h.items()},
                  open(os.path.join(out_dir, f"{run_id}_history.json"), "w"))
    except tf.errors.ResourceExhaustedError as e:      # OOM: log truthfully, caller may retry smaller batch
        row.update(status=f"OOM at batch {batch}")
        print(f"[{run_id}] OOM at batch {batch}")
    log_row(row, csv_path)
    return row


def train_with_oom_fallback(run_id, name, build_fn, train, val, batches=(32, 16), **kw):
    for b in batches:
        r = train_one(run_id, name, build_fn, train, val, batch=b, **kw)
        if r["status"] == "ok":
            return r
    return r


def lr_sanity(name, build_fn, train, val, lrs=(1e-3, 3e-4, 1e-4), size=96, batch=32,
              n=3000, csv_path="lr_sanity.csv"):
    """Brief check: 1 epoch on the first n *training* images; validation set is the real val set."""
    (xtr, ytr), (xva, yva) = train, val
    out = []
    for lr in lrs:
        r = train_one(f"lrcheck_{name}_{lr:g}", name, build_fn, (xtr[:n], ytr[:n]), val, size=size,
                      batch=batch, epochs=1, lr=lr, caveat="LR sanity check (1 epoch, 3k imgs)",
                      csv_path=csv_path, out_dir="runs_lrcheck")
        out.append((lr, r.get("best_val_acc"), r["status"]))
    return out
