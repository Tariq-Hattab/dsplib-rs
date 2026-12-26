"""
###########################################################################
Writes principal component, EOG regression and pseudoinverse results.

The output is ``crates/dsplib/tests/data/pca_regression_reference.json``.
scikit-learn gives ``PCA`` and ``IncrementalPCA`` with every ``n_components``
form and both exact solvers. MNE gives ``EOGRegression`` on raw data and on
epochs, where EOG is the electrooculogram. NumPy gives the ``pinv`` cutoff.
Matrices are row-major.

    python crates/dsplib/scripts/make_reference_pca_regression.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import mne
import numpy as np
import sklearn
from mne.preprocessing import EOGRegression
from sklearn.decomposition import PCA, IncrementalPCA

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def components_of(value):
    if value is None:
        return "all"
    if value == "mle":
        return "mle"
    if isinstance(value, float):
        return {"variance_fraction": value}
    return {"count": value}


def pca_cases(datasets):
    cases = []
    for name, x in datasets.items():
        for n_components in [None, 3, 0.9, 0.5, "mle"]:
            for whiten in [False, True]:
                for solver in ["auto", "full", "covariance_eigh"]:
                    # The centered wide data has rank 5, so its sixth component is arbitrary.
                    if name == "wide" and n_components in (None, "mle"):
                        continue
                    model = PCA(
                        n_components=n_components, whiten=whiten, svd_solver=solver
                    ).fit(x)
                    scores = model.transform(x[:5])
                    cases.append(
                        {
                            "data": name,
                            "options": {
                                "n_components": components_of(n_components),
                                "whiten": whiten,
                                "svd_solver": solver,
                            },
                            "n_components": int(model.n_components_),
                            "mean": model.mean_.tolist(),
                            "components": model.components_.ravel().tolist(),
                            "explained_variance": model.explained_variance_.tolist(),
                            "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
                            "singular_values": model.singular_values_.tolist(),
                            "noise_variance": float(model.noise_variance_),
                            "transform": scores.ravel().tolist(),
                            "inverse_transform": model.inverse_transform(scores)
                            .ravel()
                            .tolist(),
                            "covariance": model.get_covariance().ravel().tolist(),
                            "precision": model.get_precision().ravel().tolist(),
                            "score_samples": model.score_samples(x[:5]).tolist(),
                            "score": float(model.score(x)),
                        }
                    )
    return cases


def incremental_cases(x):
    cases = []
    for n_components, whiten, batch_size in [
        (3, False, None),
        (None, True, 20),
        (4, False, 17),
        (2, True, 9),
    ]:
        model = IncrementalPCA(
            n_components=n_components, whiten=whiten, batch_size=batch_size
        ).fit(x)
        scores = model.transform(x[:5])
        cases.append(
            {
                "n_components": n_components,
                "whiten": whiten,
                "batch_size": batch_size,
                "n_samples_seen": int(model.n_samples_seen_),
                "mean": model.mean_.tolist(),
                "var": model.var_.tolist(),
                "components": model.components_.ravel().tolist(),
                "explained_variance": model.explained_variance_.tolist(),
                "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
                "singular_values": model.singular_values_.tolist(),
                "noise_variance": float(model.noise_variance_),
                "transform": scores.ravel().tolist(),
                "inverse_transform": model.inverse_transform(scores).ravel().tolist(),
            }
        )
    return cases


def regression(rng):
    sfreq, n = 100.0, 600
    eog = rng.standard_normal((2, n)).cumsum(axis=1) * 1e-5
    noise = rng.standard_normal((4, n)) * 1e-6
    eeg = noise + rng.standard_normal((4, 2)) @ eog * 0.3
    data = np.vstack([eeg, eog])
    info = mne.create_info(
        [f"EEG{i}" for i in range(4)] + ["EOG1", "EOG2"],
        sfreq,
        ["eeg"] * 4 + ["eog"] * 2,
    )
    raw = mne.io.RawArray(data, info, verbose=False)
    # An empty reference marks the data as referenced and keeps every sample.
    raw.set_eeg_reference([], verbose=False)
    model = EOGRegression(picks="eeg", picks_artifact="eog", proj=False).fit(raw)
    cleaned = model.apply(raw).get_data(picks="eeg")
    events = np.column_stack([np.arange(0, n, 150), np.zeros(4, int), np.ones(4, int)])
    epochs = mne.Epochs(
        raw,
        events,
        tmin=0.0,
        tmax=149 / sfreq,
        baseline=None,
        preload=True,
        proj=False,
        verbose=False,
    )
    assert epochs.get_data().shape == (4, 6, 150)
    epoch_model = EOGRegression(picks="eeg", picks_artifact="eog", proj=False).fit(
        epochs
    )

    # A duplicated regressor makes the Gram matrix singular.
    refs = np.vstack([eog, eog[0]])
    centered = refs - refs.mean(axis=1, keepdims=True)
    gram = centered @ centered.T
    target = eeg - eeg.mean(axis=1, keepdims=True)
    cutoff = []
    for rcond in [1e-10, 1e-3]:
        cutoff.append(
            {
                "rcond": rcond,
                "coef": ((target @ centered.T) @ np.linalg.pinv(gram, rcond=rcond))
                .ravel()
                .tolist(),
            }
        )
    return {
        "eeg": eeg.ravel().tolist(),
        "eog": eog.ravel().tolist(),
        "frames": n,
        "raw_coef": model.coef_.ravel().tolist(),
        "raw_cleaned": cleaned.ravel().tolist(),
        "epoch_frames": 150,
        "epoch_coef": epoch_model.coef_.ravel().tolist(),
        "cutoff": cutoff,
    }


def main():
    rng = np.random.default_rng(20261115)
    mixing = rng.standard_normal((6, 6)) * np.array([5.0, 3.0, 2.0, 1.0, 0.3, 0.1])
    tall = rng.standard_normal((80, 6)) @ mixing.T + rng.standard_normal(6)
    wide_mixing = rng.standard_normal((8, 8)) * np.array(
        [4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.2, 0.1]
    )
    square = rng.standard_normal((20, 8)) @ wide_mixing.T
    wide = square[:6]
    datasets = {"tall": tall, "square": square, "wide": wide}
    out = {
        "sklearn_version": sklearn.__version__,
        "mne_version": mne.__version__,
        "numpy_version": np.__version__,
        "datasets": {
            name: {"shape": list(x.shape), "values": x.ravel().tolist()}
            for name, x in datasets.items()
        },
        "pca": pca_cases(datasets),
        "incremental": incremental_cases(tall),
        "regression": regression(rng),
    }
    path = write_reference(__file__, "pca_regression_reference.json", out)
    print(path, path.stat().st_size, len(out["pca"]))


if __name__ == "__main__":
    main()
