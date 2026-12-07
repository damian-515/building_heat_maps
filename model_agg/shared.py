"""Everything the three training notebooks must do in the same way: the split, the target, the early-stopping buildings,
the saved files and the plots.

For every fold k (0 to 4) there are three kinds of buildings, and they never overlap:
    train_ids   about 80% of train_for_fold_k: the model is fitted on them
    stop_ids    the other 20%, whole groups: validation curves, early stopping, learning rate and XGBoost settings
    predicted   fold k and the final validation rows: they are only predicted

rows_to_predict() returns no targets, so a training notebook can't score the final validation rows by accident.
"""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "models/aggregation/split"
STOP_FILE = ROOT / "model_agg/early_stopping.json"
KEY = ["bdot_id", "year"]
FOLDS = range(5)
SEED = 42
STRATA = 8                      # strata of the building mean target, for choosing the early-stopping buildings
STOP_SEEDS = 40                 # 5 candidates per seed
STOP_SHARE = (0.18, 0.22)       # allowed share of the buildings
MATCH_Q = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

BLUE, ORANGE, MUTED, GRID = "#2a78d6", "#eb6834", "#52514e", "#e4e3df"
plt.rcParams.update({"axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False})


def text_hash(*texts):
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()


# ---------------------------------------------------------------- split and target

SPLIT_FILES = ["buildings.csv", "combiner_rows.csv", "final_val_rows.csv", "gsv_photos.csv", "config.json"]
SPLIT_HASH = text_hash(*[(SPLIT_DIR / f).read_text(encoding="utf-8") for f in SPLIT_FILES])
SPLIT_CONFIG = json.loads((SPLIT_DIR / "config.json").read_text(encoding="utf-8"))

buildings = pd.read_csv(SPLIT_DIR / "buildings.csv").set_index("bdot_id")
combiner_rows = pd.read_csv(SPLIT_DIR / "combiner_rows.csv")
final_rows = pd.read_csv(SPLIT_DIR / "final_val_rows.csv")
assert buildings.index.is_unique and not combiner_rows.duplicated(KEY).any() and not final_rows.duplicated(KEY).any()


def load_pvgis():
    pv = pd.read_csv(ROOT / "data/pvgis/pvgis_2011_2025.csv")
    pv["days"] = pd.to_datetime(pv[["year", "month"]].assign(day=1)).dt.days_in_month
    pv["hdd"] = np.where(pv["T_mean_C"] < 15, (18 - pv["T_mean_C"]) * pv["days"], 0)
    return pv


def load_targets():
    """-> one row per building and full year: bdot_id, year, target (hdd_year). The same formula as in the older notebooks."""
    df = pd.read_csv(ROOT / "data/dataset.csv", usecols=[*KEY, "month", "heat_efficiency"])
    hdd = load_pvgis().groupby("year")["hdd"].sum().rename("hdd")
    rows = (df.dropna(subset=["heat_efficiency"]).groupby(KEY)
              .agg(actual=("heat_efficiency", "mean"), months=("month", "nunique")))
    rows = rows[rows["months"] == 12].join(hdd, on="year").dropna(subset=["hdd"])
    rows["target"] = rows["actual"] * hdd.mean() / rows["hdd"]
    rows = rows[["target"]].reset_index()
    for split_rows in (combiner_rows, final_rows):
        both = split_rows[[*KEY, "target"]].merge(rows, on=KEY, suffixes=("_split", ""))
        assert len(both) == len(split_rows) and np.allclose(both["target"], both["target_split"]), \
            "the targets differ from the split files: the data changed after the split was made"
    return rows


# ---------------------------------------------------------------- images

def masked_path(folder, files):
    paths = folder + "/masked/" + files.str.replace(r"\.[^.]+$", "", regex=True) + "_masked.jpg"
    unusable = [p for p in paths if not (ROOT / p).is_file() or (ROOT / p).stat().st_size == 0]
    assert not unusable, f"{len(unusable)} masked images are missing or empty, for example {unusable[:3]}"
    return paths


def load_gsv(check_files=True):
    """-> usable street photos with a target. predict = True: the photo may be used to predict its building and year."""
    photos = pd.read_csv(ROOT / "data/gsv/raw/manifest.csv")
    photos = photos[(photos["quality"] >= SPLIT_CONFIG["USABLE_QUALITY_MIN"])
                    & (photos["hidden"] <= SPLIT_CONFIG["USABLE_HIDDEN_MAX"])
                    & ~photos["file"].isin(SPLIT_CONFIG["BAD_PHOTOS"])]
    photos = photos.assign(year=photos["pano_date"].str[:4].astype(int))
    photos = photos[["file", *KEY, "quality", "hidden"]].merge(load_targets(), on=KEY)

    # good rows: only the photos listed in the split; rows with weaker images: all usable photos
    listed = set(pd.read_csv(SPLIT_DIR / "gsv_photos.csv")["file"])
    weaker = pd.MultiIndex.from_frame(final_rows.loc[~final_rows["strict"], KEY])
    photos["predict"] = photos["file"].isin(listed) | pd.MultiIndex.from_frame(photos[KEY]).isin(weaker)
    expected = pd.concat([combiner_rows.set_index(KEY)["good_photos"],
                          final_rows.set_index(KEY)["good_photos"].where(final_rows["strict"].to_numpy(),
                                                                         final_rows.set_index(KEY)["usable_photos"])])
    counts = photos[photos["predict"]].groupby(KEY).size()
    assert listed <= set(photos["file"]) and counts.sort_index().equals(expected.sort_index().rename(None)), \
        "the photos for the predictions don't match the split"
    if check_files:
        photos["path"] = masked_path("data/gsv", photos["file"])
    return photos.reset_index(drop=True)


def load_satellite(check_files=True):
    """-> one satellite image per building and year that shows a building and has a target."""
    images = pd.read_csv(ROOT / "data/satellites/masks.csv")
    images = images[~images["check"].fillna("").str.contains("no building")]
    images = images[["file", *KEY]].merge(load_targets(), on=KEY)
    assert not images.duplicated(KEY).any(), "expected one satellite image per building and year"
    if check_files:
        images["path"] = masked_path("data/satellites", images["file"])
    return images.reset_index(drop=True)


# ---------------------------------------------------------------- early-stopping buildings

def choose_stop_buildings():
    """For each fold: about 20% of the training buildings, as whole groups. It uses only the split and the targets of the
    training buildings, never a model. Of all candidates, it takes the one whose target percentiles are closest to
    those of the other training buildings, averaged over the rows of the three models."""
    sources = {"xgboost": load_targets(),
               "satellite": load_satellite(check_files=False),
               "gsv": load_gsv(check_files=False).drop_duplicates(KEY)}
    building_mean = sources["xgboost"].groupby("bdot_id")["target"].mean()
    chosen = {}
    for k in FOLDS:
        train = buildings[buildings[f"train_for_fold_{k}"]]
        strata = pd.qcut(building_mean.reindex(train.index), STRATA, labels=False)
        assert strata.notna().all(), "a training building has no target"
        tables = [rows[rows["bdot_id"].isin(train.index)] for rows in sources.values()]
        candidates = []
        for seed in range(SEED, SEED + STOP_SEEDS):
            folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for i, (_, stop) in enumerate(folds.split(train, strata, groups=train["group"])):
                if not STOP_SHARE[0] <= len(stop) / len(train) <= STOP_SHARE[1]:
                    continue
                stop_ids, gaps = train.index[stop], []
                for rows in tables:
                    in_stop = rows["bdot_id"].isin(stop_ids)
                    a, b = (rows.loc[part, "target"].quantile(MATCH_Q).to_numpy() for part in (in_stop, ~in_stop))
                    gaps.append(np.abs(a - b).mean() / rows["target"].std())
                candidates.append((float(np.mean(gaps)), seed, i, sorted(stop_ids)))
        assert candidates, f"fold {k}: no candidate has an allowed share of buildings, widen STOP_SHARE"
        gap, seed, i, stop_ids = min(candidates)
        chosen[str(k)] = {"percentile_gap": round(gap, 4), "bdot_ids": stop_ids}
    return {"split_hash": SPLIT_HASH, "folds": chosen}


if not STOP_FILE.exists():
    STOP_FILE.write_text(json.dumps(choose_stop_buildings(), indent=1), encoding="utf-8")
STOP = json.loads(STOP_FILE.read_text(encoding="utf-8"))
assert STOP["split_hash"] == SPLIT_HASH, \
    f"the split changed after {STOP_FILE.name} was made: delete {STOP_FILE}, then train all 3 models again"
# saved with every run. The three models can only be combined if it is the same for all of them
SHARED_HASH = text_hash(SPLIT_HASH, json.dumps(STOP, sort_keys=True))


def fold_buildings(k):
    """-> (train_ids, stop_ids) of fold k, checked for leaks"""
    allowed = buildings[buildings[f"train_for_fold_{k}"]]
    stop_ids = set(STOP["folds"][str(k)]["bdot_ids"])
    train_ids = set(allowed.index) - stop_ids
    predicted = set(rows_to_predict(k)["bdot_id"])

    def groups(ids):
        return set(buildings.loc[list(ids), "group"])

    assert stop_ids and train_ids and stop_ids <= set(allowed.index)
    assert (allowed["set"] == "dev").all() and (allowed["fold"] != k).all()
    assert not groups(train_ids) & groups(stop_ids), "a group is in both training and early stopping"
    assert not groups(train_ids | stop_ids) & groups(predicted), "a group is in both training and prediction"
    return train_ids, stop_ids


def rows_to_predict(k):
    """-> bdot_id and year of the rows that the model of fold k predicts: fold k and the final validation rows"""
    return pd.concat([combiner_rows.loc[combiner_rows["fold"] == k, KEY], final_rows[KEY]], ignore_index=True)


# ---------------------------------------------------------------- saved files

COMBINED_FILES = ["config.json", "oof_predictions.csv", "final_predictions.csv", "history.csv"]


def make_settings(config, data):
    """Everything a saved fold must match to be reused. data: the model's input rows (their names, targets and numbers,
    not the contents of the images)."""
    settings = {**config, "shared_hash": SHARED_HASH, "data_hash": text_hash(data.to_csv(index=False, float_format="%.6g"))}
    return json.loads(json.dumps(settings))


def fold_path(results_dir, k, name):
    return Path(results_dir) / "folds" / f"fold_{k}_{name}"


def is_finished(results_dir, k, settings):
    path = fold_path(results_dir, k, "config.json")
    return path.exists() and json.loads(path.read_text(encoding="utf-8"))["settings"] == settings


def start_fold(results_dir, k):
    """Call before training a fold. Removes the results that would be out of date if the training is interrupted."""
    fold_path(results_dir, k, "config.json").parent.mkdir(parents=True, exist_ok=True)
    fold_path(results_dir, k, "config.json").unlink(missing_ok=True)
    for name in COMBINED_FILES:
        (Path(results_dir) / name).unlink(missing_ok=True)


def save_fold(results_dir, k, settings, info, history, predictions):
    """history: step, train_loss, val_loss and val_mae. predictions: a Series with the index (bdot_id, year)."""
    expected = pd.MultiIndex.from_frame(rows_to_predict(k))
    assert predictions.index.is_unique and set(predictions.index) == set(expected), "missing or extra predictions"
    predictions = predictions.reindex(expected).astype(float)
    assert np.isfinite(predictions).all(), "a prediction is not a number"
    history.to_csv(fold_path(results_dir, k, "history.csv"), index=False)
    predictions.rename("pred").reset_index().to_csv(fold_path(results_dir, k, "predictions.csv"), index=False)
    # written last, so a fold that was interrupted is never reused
    fold_path(results_dir, k, "config.json").write_text(json.dumps({"settings": settings, **info}, indent=2), encoding="utf-8")


def combine_folds(results_dir, settings):
    """Joins the 5 folds, saves the files for the aggregation notebook -> (oof predictions, history, config)"""
    missing = [k for k in FOLDS if not is_finished(results_dir, k, settings)]
    assert not missing, f"these folds are not trained with the current settings and data: {missing}"
    infos, history, oof = {}, [], []
    final = final_rows[[*KEY, "group", "primary", "strict", "target"]]
    for k in FOLDS:
        info = json.loads(fold_path(results_dir, k, "config.json").read_text(encoding="utf-8"))
        infos[str(k)] = {name: value for name, value in info.items() if name != "settings"}
        history.append(pd.read_csv(fold_path(results_dir, k, "history.csv")).assign(fold=k))
        pred = pd.read_csv(fold_path(results_dir, k, "predictions.csv"))
        rows = combiner_rows.loc[combiner_rows["fold"] == k, [*KEY, "group", "fold", "weight", "target"]]
        oof.append(rows.merge(pred, on=KEY, validate="one_to_one"))
        final = final.merge(pred.rename(columns={"pred": f"pred_fold_{k}"}), on=KEY, validate="one_to_one")
    history = pd.concat(history, ignore_index=True)
    oof = pd.concat(oof).sort_values(KEY, ignore_index=True)
    final["pred"] = final[[f"pred_fold_{k}" for k in FOLDS]].mean(axis=1)
    assert len(oof) == len(combiner_rows) and not oof.duplicated(KEY).any() and oof.notna().all().all()
    assert len(final) == len(final_rows) and not final.duplicated(KEY).any() and final.notna().all().all()

    config = {"settings": settings, "folds": infos}
    history.to_csv(Path(results_dir) / "history.csv", index=False)
    oof.to_csv(Path(results_dir) / "oof_predictions.csv", index=False)
    final.to_csv(Path(results_dir) / "final_predictions.csv", index=False)
    (Path(results_dir) / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"saved in {results_dir}: oof_predictions.csv ({len(oof)} rows), final_predictions.csv ({len(final)} rows), "
          f"history.csv, config.json and 5 models")
    return oof, history, config


# ---------------------------------------------------------------- plots

def plot_training(history, config, loss_name, step_name):
    """Top: train and validation loss. Bottom: validation MAE. One column per fold."""
    marker = "." if history.groupby("fold").size().max() <= 60 else None
    fig, axes = plt.subplots(2, len(FOLDS), figsize=(4 * len(FOLDS), 7), sharey="row", squeeze=False)
    for k in FOLDS:
        h, info = history[history["fold"] == k], config["folds"][str(k)]
        top, bottom = axes[:, k]
        top.plot(h["step"], h["train_loss"], marker=marker, lw=2, color=BLUE, label="train loss")
        top.plot(h["step"], h["val_loss"], marker=marker, lw=2, color=ORANGE, label="val loss")
        top.set_title(f"fold {k}: {info['train_buildings']} train and {info['val_buildings']} val buildings", fontsize=10)
        bottom.plot(h["step"], h["val_mae"], marker=marker, lw=2, color=ORANGE, label="val MAE")
        bottom.axhline(info["baseline_mae"], ls="--", color=MUTED, label="baseline (train mean)")
        bottom.set_title(f"best val MAE {info['best_val_mae']:.2f} at {step_name} {info['best_step']}", fontsize=10)
        bottom.set_xlabel(step_name)
        for ax in (top, bottom):
            ax.axvline(info["best_step"], ls=":", color=MUTED, label="best val MAE")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].set_ylabel(loss_name)
    axes[1, 0].set_ylabel("val MAE per building and year")
    for ax in axes[:, -1]:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Training curves (val = the early-stopping buildings)", fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_predictions(oof, config):
    """Out-of-fold predictions: every building is predicted by the model that wasn't trained on it."""
    error = (oof["pred"] - oof["target"]).abs()
    train_mean = oof["fold"].map({k: config["folds"][str(k)]["train_mean"] for k in FOLDS})
    baseline = (train_mean - oof["target"]).abs()
    r2 = 1 - ((oof["pred"] - oof["target"]) ** 2).sum() / ((oof["target"] - oof["target"].mean()) ** 2).sum()
    values = oof[["target", "pred"]]
    lim = (values.min().min() - 0.5, values.max().max() + 0.5)
    fig, ax = plt.subplots(figsize=(6.5, 6.8))
    ax.scatter(oof["target"], oof["pred"], s=18, color=BLUE, alpha=0.5)
    ax.plot(lim, lim, ls="--", color=MUTED, label="perfect prediction")
    ax.set(xlim=lim, ylim=lim, xlabel="actual (hdd_year)", ylabel="predicted")
    ax.set_title(f"Out-of-fold predictions: {len(oof)} rows, {oof['bdot_id'].nunique()} buildings\n"
                 f"MAE {error.mean():.2f} (baseline {baseline.mean():.2f}), R² {r2:.2f}\n"
                 f"same weight for every building: MAE {np.average(error, weights=oof['weight']):.2f} "
                 f"(baseline {np.average(baseline, weights=oof['weight']):.2f})", fontsize=11)
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="upper left")
    plt.tight_layout()
    plt.show()
