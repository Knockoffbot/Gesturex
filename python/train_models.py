"""Train the models the web app uses and write an honest evaluation report.

    python train_models.py                                  # uses ../data/*.json
    python train_models.py --letters ../data/asl-kaggle.json my-recordings.json --words ../data/asl-words-dataset.json

Outputs (in ../models/):
    letters_model.json   MLP weights the browser runs (no TensorFlow needed)
    words_model.json     MLP for motion words when there is enough data, otherwise nearest-neighbour templates
    report.json          all metrics
    letters_confusion.png
"""
import argparse, json, os, time
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RNG = np.random.default_rng(0)


def load(paths, key, length):
    X, y = [], []
    for p in paths:
        d = json.load(open(p, encoding="utf-8"))
        if isinstance(d, list):
            d = {"samples": d}
        for s in d.get(key, []):
            if s.get("l") and len(s.get("v", [])) == length:
                X.append(s["v"]); y.append(s["l"].upper())
    return np.array(X, dtype=np.float64), np.array(y)


# ---------- landmark augmentation (operates on one 63-float hand vector) ----------
def renorm(p):
    p = p - p[:, :1]
    s = np.linalg.norm(p, axis=2).max(axis=1, keepdims=True)[..., None]
    return p / np.maximum(s, 1e-6)


def perturb(X, rot=20, mirror=0.5, noise=0.012, stretch=0.08, rng=RNG):
    """Simulate a different camera / person: in-plane rotation, left hand (mirror),
    uneven aspect (distance/perspective) and landmark jitter."""
    p = X.reshape(-1, 21, 3).copy()
    n = len(p)
    a = np.deg2rad(rng.uniform(-rot, rot, n))
    c, s = np.cos(a), np.sin(a)
    x, yy = p[..., 0].copy(), p[..., 1].copy()
    p[..., 0] = c[:, None] * x - s[:, None] * yy
    p[..., 1] = s[:, None] * x + c[:, None] * yy
    p[..., 0] *= np.where(rng.random(n) < mirror, -1, 1)[:, None]
    p[..., :2] *= rng.uniform(1 - stretch, 1 + stretch, (n, 1, 2))
    p += rng.normal(0, noise, p.shape)
    return renorm(p).reshape(n, 63)


def augment(X, y, copies=12):
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xs.append(perturb(X)); ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def old_app_knn(Xtr, ytr, Xq):
    """The previous app: 5 nearest neighbours, 1/(d+.05) votes, also tries the mirrored hand."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=5).fit(Xtr)
    F = Xq.reshape(-1, 21, 3).copy(); F[..., 0] *= -1
    (d1, i1), (d2, i2) = nn.kneighbors(Xq), nn.kneighbors(F.reshape(-1, 63))
    out = []
    for a in range(len(Xq)):
        D, I = np.concatenate([d1[a], d2[a]]), np.concatenate([i1[a], i2[a]]); v = {}
        for j in np.argsort(D)[:5]:
            v[ytr[I[j]]] = v.get(ytr[I[j]], 0) + 1 / (D[j] + .05)
        out.append(max(v, key=v.get))
    return np.array(out)


def mlp(seed=0):
    return MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-4, batch_size=128,
                         learning_rate_init=2e-3, max_iter=300, early_stopping=True, n_iter_no_change=15,
                         random_state=seed)


def fit(X, y, aug=True, seed=0):
    Xa, ya = augment(X, y) if aug else (X, y)
    sc = StandardScaler().fit(Xa)
    m = mlp(seed).fit(sc.transform(Xa), ya)
    return sc, m


def export(sc, m, labels_note, path, metrics, kind):
    json.dump({
        "type": "mlp", "kind": kind, "created": time.strftime("%Y-%m-%d %H:%M"),
        "labels": [str(c) for c in m.classes_], "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
        "layers": [{"W": W.round(6).tolist(), "b": b.round(6).tolist()} for W, b in zip(m.coefs_, m.intercepts_)],
        "note": labels_note, "metrics": metrics,
    }, open(path, "w"))


def forward(model, X):
    """Numpy copy of the browser's inference, used to check the exported file."""
    z = (X - np.array(model["mean"])) / np.array(model["scale"])
    for i, L in enumerate(model["layers"]):
        z = z @ np.array(L["W"]) + np.array(L["b"])
        if i < len(model["layers"]) - 1:
            z = np.maximum(z, 0)
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def train_letters(paths, out):
    X, y = load(paths, "samples", 126)
    X = X[:, :63]                                   # letters are one-handed
    print(f"\nLETTERS: {len(X)} samples, {len(set(y))} classes")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
    Xte_hard = perturb(Xte, rot=25, mirror=0.5, noise=0.015, rng=np.random.default_rng(42))

    sc, m = fit(Xtr, ytr)
    res = {
        "samples": int(len(X)), "classes": sorted(set(y)),
        "holdout_clean": {"old_knn": accuracy_score(yte, old_app_knn(Xtr, ytr, Xte)), "mlp": accuracy_score(yte, m.predict(sc.transform(Xte)))},
        "holdout_perturbed": {"old_knn": accuracy_score(yte, old_app_knn(Xtr, ytr, Xte_hard)), "mlp": accuracy_score(yte, m.predict(sc.transform(Xte_hard)))},
    }
    cv = []
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(X, y)):
        s2, m2 = fit(X[a], y[a], seed=k)
        cv.append(accuracy_score(y[b], m2.predict(s2.transform(perturb(X[b], rot=25, noise=.015, rng=np.random.default_rng(k))))))
    res["cv5_perturbed_mlp"] = {"mean": float(np.mean(cv)), "std": float(np.std(cv))}
    pred = m.predict(sc.transform(Xte_hard))
    res["per_class_perturbed"] = {k: round(v["recall"], 3) for k, v in classification_report(yte, pred, output_dict=True, zero_division=0).items() if len(k) <= 2}

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        labs = sorted(set(y)); cm = confusion_matrix(yte, pred, labels=labs)
        fig, ax = plt.subplots(figsize=(8, 7)); ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labs)), labs); ax.set_yticks(range(len(labs)), labs)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Letters, held-out set with rotation/mirror/noise")
        for i in range(len(labs)):
            for j in range(len(labs)):
                if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout(); fig.savefig(os.path.join(out, "letters_confusion.png"), dpi=110); plt.close(fig)
    except Exception as e:
        print("confusion plot skipped:", e)

    # final model on everything
    sc, m = fit(X, y)
    path = os.path.join(out, "letters_model.json")
    export(sc, m, "Static fingerspelling letters (J and Z need motion). Input: 63-float hand vector.", path, res, "letters")
    mdl = json.load(open(path))
    agree = (np.array(mdl["labels"])[forward(mdl, X).argmax(1)] == m.predict(sc.transform(X))).mean()
    res["export_check_agreement"] = float(agree)
    for k in ("holdout_clean", "holdout_perturbed"):
        print(f"  {k:18s} old k-NN {res[k]['old_knn']:.3f}   new MLP {res[k]['mlp']:.3f}")
    print(f"  5-fold CV (perturbed) MLP {res['cv5_perturbed_mlp']['mean']:.3f} ± {res['cv5_perturbed_mlp']['std']:.3f}")
    print(f"  exported file agrees with sklearn on {agree:.1%} of samples -> {path}")
    return res


def train_words(paths, out):
    X, y = load(paths, "motions", 1040)
    print(f"\nWORDS: {len(X)} motion samples, {len(set(y))} classes")
    path = os.path.join(out, "words_model.json")
    if not len(X):
        print("  no motion data"); return {"samples": 0}
    counts = {c: int((y == c).sum()) for c in sorted(set(y))}
    if min(counts.values()) >= 3 and len(counts) >= 2:
        sc = StandardScaler().fit(X)
        cv = []
        k = min(5, min(counts.values()))
        for a, b in StratifiedKFold(k, shuffle=True, random_state=0).split(X, y):
            s2 = StandardScaler().fit(X[a]); m2 = mlp().set_params(early_stopping=False).fit(s2.transform(X[a]), y[a])
            cv.append(accuracy_score(y[b], m2.predict(s2.transform(X[b]))))
        m = mlp().set_params(early_stopping=False).fit(sc.transform(X), y)
        res = {"samples": int(len(X)), "per_class": counts, "cv_accuracy": {"mean": float(np.mean(cv)), "std": float(np.std(cv)), "folds": k}}
        export(sc, m, "Motion words. Input: 1040-float motion vector.", path, res, "words")
        print(f"  {k}-fold CV accuracy {np.mean(cv):.3f} ± {np.std(cv):.3f} -> {path}")
    else:
        res = {"samples": int(len(X)), "per_class": counts,
               "cv_accuracy": None, "warning": "Fewer than 3 examples per word: a model cannot be trained or tested. "
               "Using nearest-neighbour templates. Run process_wlasl_words.py with more words/videos, or record your own."}
        json.dump({"type": "templates", "kind": "words", "templates": [{"l": l, "v": v.tolist()} for l, v in zip(y, X)],
                   "metrics": res}, open(path, "w"))
        print("  " + res["warning"])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--letters", nargs="*", default=[os.path.join(ROOT, "data", "asl-kaggle.json")])
    ap.add_argument("--words", nargs="*", default=[os.path.join(ROOT, "data", "asl-words-dataset.json")])
    ap.add_argument("--out", default=os.path.join(ROOT, "models"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {"letters": train_letters(a.letters, a.out), "words": train_words(a.words, a.out)}
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1, default=float)
    print("\nreport ->", os.path.join(a.out, "report.json"))
