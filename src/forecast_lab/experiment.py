"""Обучение на коллекции уравнений, независимая проверка и перенос на The Well."""
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from euler_lab.data import load_well_sample
from .data import FAMILIES, LAWS, make_sample
from .euler_sources import MASS_TERMS, mass_matrix
from .model import baseline_scores, fit_model, predict_proba, save_model


@dataclass
class Observations:
    """Вход прогноза. Эталонные рёбра, параметры и имя семейства здесь недоступны."""
    x: np.ndarray
    y: np.ndarray
    x_do: np.ndarray
    y_do: np.ndarray


def observations(sample, rows):
    return Observations(*(getattr(sample, key)[rows] for key in ("x", "y", "x_do", "y_do")))


def split_sample(sample, seed):
    """Держим пару до/после вместе при резервировании четверти исходных точек."""
    permutation = np.random.default_rng(seed).permutation(len(sample.y))
    support, reserved = np.split(permutation, [3 * len(permutation) // 4])
    inputs = observations(sample, support)
    return replace(sample, **vars(inputs)), observations(sample, reserved)


def collection(start, count):
    batches = {}
    for family_index, family in enumerate(FAMILIES):
        batches[family] = []
        for i in range(count):
            seed = 100_000 * (family_index + 1) + start + i
            sample, reserve = split_sample(make_sample(family, seed), seed + 2_000_000)
            batches[family].append((sample, reserve, seed))
    return batches


def refit(sample, mask):
    """МНК без свободного члена в исходных единицах, только по доступным парам."""
    weights = np.zeros(len(mask))
    if np.any(mask):
        design = np.vstack((sample.x[:, mask], sample.x_do[:, mask]))
        target = np.concatenate((sample.y, sample.y_do))
        scale = np.linalg.norm(design, axis=0)
        scale[scale == 0] = 1.
        weights[mask] = np.linalg.lstsq(design / scale, target, rcond=1e-10)[0] / scale
    return weights


def relative_error(truth, predicted):
    return float(np.linalg.norm(truth - predicted) / max(np.linalg.norm(truth), 1e-12))


def count_edges(mask, truth):
    return np.array([np.sum(mask & truth), np.sum(mask & ~truth), np.sum(~mask & truth)])


def micro_f1(counts):
    tp, fp, fn = counts
    return 2 * tp / max(2 * tp + fp + fn, 1)


def threshold_on_validation(scores, truth):
    """Середина самого широкого отрезка порогов с лучшим валидационным F1."""
    grid = np.arange(1, 100) / 100
    values = np.array([micro_f1(count_edges(scores >= t, truth)) for t in grid])
    best = np.flatnonzero(values == values.max())
    plateaus = np.split(best, np.flatnonzero(np.diff(best) > 1) + 1)
    widest = max(plateaus, key=len)
    return float(grid[widest[(len(widest) - 1) // 2]])


def summarize(records, method):
    counts = np.sum([row[method]["counts"] for row in records], axis=0)
    return dict(n=len(records), counts=counts.tolist(), f1=float(micro_f1(counts)),
                n_exact=sum(row[method]["exact"] for row in records),
                mean_error=float(np.mean([row[method]["error"] for row in records])),
                mean_error_do=float(np.mean([row[method]["error_do"] for row in records])))


def evaluate(model, thresholds, batches):
    records = []
    for family, batch in batches.items():
        for sample, reserve, seed in batch:
            inputs = observations(sample, slice(None))
            record = dict(family=family, topic=LAWS[family].topic, seed=seed,
                          intervention=LAWS[family].terms[sample.intervention],
                          truth=sample.mask.tolist(), true_weights=sample.weights.tolist())
            scores = {"gnn": predict_proba(model, inputs), "ridge": baseline_scores(inputs)}
            for method, p in scores.items():
                mask = p >= thresholds[method]
                w = refit(inputs, mask)
                record[method] = dict(scores=p.tolist(), weights=w.tolist(),
                                      counts=count_edges(mask, sample.mask).tolist(),
                                      exact=bool(np.array_equal(mask, sample.mask)),
                                      error=relative_error(reserve.y, reserve.x @ w),
                                      error_do=relative_error(reserve.y_do, reserve.x_do @ w))
            records.append(record)
    return records


def fit_and_calibrate(train, validation):
    model = fit_model([sample for batch in train.values() for sample, _, _ in batch], seed=7)
    samples = [sample for batch in validation.values() for sample, _, _ in batch]
    inputs = [observations(sample, slice(None)) for sample in samples]
    truth = np.concatenate([s.mask for s in samples])
    thresholds = {
        "gnn": threshold_on_validation(np.concatenate([predict_proba(model, s) for s in inputs]), truth),
        "ridge": threshold_on_validation(np.concatenate([baseline_scores(s) for s in inputs]), truth),
    }
    return model, thresholds


def example_sequence(model, threshold, entry):
    sample, reserve, seed = entry
    full = observations(sample, slice(None))
    stages = []
    for n in (max(4, len(full.y) // 4), len(full.y) // 2, len(full.y)):
        inputs = observations(full, slice(0, n))
        scores = predict_proba(model, inputs)
        mask = scores >= threshold
        w = refit(inputs, mask)
        stages.append({"n": n, "scores": scores.tolist(), "mask": mask.tolist(), "weights": w.tolist()})
    return dict(family=sample.family, terms=list(LAWS[sample.family].terms), seed=seed, truth=sample.mask.tolist(),
                true_weights=sample.weights.tolist(), intervention=int(sample.intervention), stages=stages,
                y=reserve.y.tolist(), y_hat=(reserve.x @ w).tolist(),
                y_do=reserve.y_do.tolist(), y_hat_do=(reserve.x_do @ w).tolist())


def external_euler(model, thresholds, data_dir):
    """Planar mass balance from the full density field, including both flux directions."""
    fields = load_well_sample(data_dir)
    rho, mx, my = np.moveaxis(fields["conserved"][..., :3], -1, 0)
    coords = (fields["x"], fields["y"])
    times = fields["time"]
    zeros = np.zeros_like(rho)

    def gradient(field):
        return np.stack((np.gradient(field, coords[0], axis=1),
                         np.gradient(field, coords[1], axis=2), zeros), axis=-1)

    velocity = np.stack((mx / rho, my / rho, zeros), axis=-1)
    grad_u = np.stack([gradient(velocity[..., k]) for k in range(3)], axis=-2)
    grad_rho, grad_p = gradient(rho), gradient(fields["pressure"])
    lap_rho = sum(np.gradient(grad_rho[..., k], c, axis=k+1) for k, c in enumerate(coords))
    target = np.gradient(rho, times, axis=0)

    def frames(indices):
        cut = (indices, slice(2, -2), slice(2, -2))
        def flatten(field):
            return field[cut].reshape((-1, *field.shape[3:]))
        x = mass_matrix(*(flatten(field) for field in
                          (rho, velocity, grad_rho, grad_u, lap_rho, grad_p)))
        y = flatten(target)
        # No physical intervention was recorded in The Well.
        return Observations(x, y, x, y)

    calibration, later = frames([1, 2]), frames([5])
    reference = np.zeros(len(MASS_TERMS))
    reference[:2] = -1.
    conservative = -(np.gradient(mx[5], coords[0], axis=0)
                     + np.gradient(my[5], coords[1], axis=1))[2:-2, 2:-2].ravel()
    result = dict(terms=list(MASS_TERMS), reference=reference.tolist(), n_support=len(calibration.y),
                  n_late=len(later.y), support_time=times[[1, 2]].tolist(), late_time=float(times[5]),
                  reference_error=relative_error(later.y, later.x @ reference),
                  flux_error=relative_error(later.y, conservative))
    for method, scores in (("gnn", predict_proba(model, calibration)), ("ridge", baseline_scores(calibration))):
        mask = scores >= thresholds[method]
        weights = refit(calibration, mask)
        result[method] = dict(scores=scores.tolist(), mask=mask.tolist(), weights=weights.tolist(),
                              error=relative_error(later.y, later.x @ weights))
    return result


def run(root):
    root = Path(root)
    out = root / "results/lab4"
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = collection(0, 20), collection(1000, 6), collection(2000, 10)
    model, thresholds = fit_and_calibrate(train, val)
    records = evaluate(model, thresholds, test)
    methods = ("gnn", "ridge")
    family_results = {
        family: {m: summarize([r for r in records if r["family"] == family], m) for m in methods}
        for family in FAMILIES
    }
    topics = sorted({law.topic for law in LAWS.values()})
    topic_results = {
        str(topic): {m: summarize([r for r in records if r["topic"] == topic], m) for m in methods}
        for topic in topics
    }
    # Exclude every Euler balance from both fitting and threshold selection.
    transfer_keys = [key for key, law in LAWS.items() if law.topic == 11]
    transfer_model, transfer_threshold = fit_and_calibrate(
        {k: v for k, v in train.items() if k not in transfer_keys},
        {k: v for k, v in val.items() if k not in transfer_keys},
    )
    transfer_records = evaluate(transfer_model, transfer_threshold, {k: test[k] for k in transfer_keys})
    metrics = dict(
        split={"train_per_family": 20, "validation_per_family": 6, "test_per_family": 10,
               "n_laws": len(LAWS), "n_topics": len(topics),
               "rows": len(make_sample("euler", 0).y), "support_rows": len(test["euler"][0][0].y)},
        catalog={k: dict(topic=v.topic, author=v.author, title=v.title, formula=v.formula,
                         source=v.source, notes=v.notes, terms=list(v.terms)) for k, v in LAWS.items()},
        thresholds=thresholds, families=family_results, topics=topic_results,
        overall={m: summarize(records, m) for m in methods},
        transfer=dict(families=transfer_keys, thresholds=transfer_threshold,
                      **{m: summarize(transfer_records, m) for m in methods}),
        example=example_sequence(model, thresholds["gnn"], next(
            entry for entry in test["euler"] if entry[0].mask[entry[0].intervention])),
        well=external_euler(model, thresholds, root / "data/processed"),
    )
    save_model(model, out / "gnn.npz")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    with (out / "predictions.jsonl").open("w") as archive:
        for mode, rows in (("collection", records), ("excluded_euler", transfer_records)):
            for row in rows:
                archive.write(json.dumps({"mode": mode, **row}, allow_nan=False) + "\n")
    return metrics
