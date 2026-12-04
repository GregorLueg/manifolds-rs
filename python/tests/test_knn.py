"""The standalone neighbour search."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import reproducible

import manifolds_rs as mf

BACKENDS = [
    "exhaustive",
    "kmknn",
    "balltree",
    "annoy",
    "hnsw",
    "ivf",
    "nndescent",
    "pipnn",
] + (["rinnd"] if mf.rinnd_available() else [])

needs_rinnd = pytest.mark.skipif(
    not mf.rinnd_available(), reason="built without the rinnd feature"
)


@pytest.mark.parametrize("ann", BACKENDS)
def test_every_backend_returns_the_requested_shape(ann: str, X: np.ndarray) -> None:
    ind, dist = mf.knn_graph(X, k=10, ann=ann, seed=7)
    assert ind.shape == dist.shape == (X.shape[0], 10)
    assert ind.dtype == np.int64
    assert dist.dtype == X.dtype


@pytest.mark.parametrize("ann", BACKENDS)
def test_no_point_is_its_own_neighbour(ann: str, X: np.ndarray) -> None:
    """The graph excludes self, which is what the embeddings assume."""
    ind, _ = mf.knn_graph(X, k=10, ann=ann, seed=7)
    assert not (ind == np.arange(X.shape[0])[:, None]).any()


def test_distances_come_back_sorted(X: np.ndarray) -> None:
    _, dist = mf.knn_graph(X, k=10, ann="exhaustive", seed=7)
    assert (np.diff(dist, axis=1) >= 0).all()


def test_exhaustive_is_the_ground_truth(X: np.ndarray) -> None:
    """The exact backend has to agree with a brute-force scan done in numpy.

    Distances are true Euclidean, so the brute-force comparison roots too.
    """
    ind, dist = mf.knn_graph(X, k=5, ann="exhaustive", seed=7)
    gram = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=-1)
    np.fill_diagonal(gram, np.inf)
    expected = np.sqrt(np.sort(gram, axis=1)[:, :5])
    assert np.allclose(dist, expected)
    assert ind.shape == expected.shape


def test_float32_input_gives_float32_distances(X32: np.ndarray) -> None:
    _, dist = mf.knn_graph(X32, k=10, seed=7)
    assert dist.dtype == np.float32


def test_same_seed_gives_the_same_graph(X: np.ndarray) -> None:
    a = mf.knn_graph(X, k=10, ann="annoy", seed=3)
    b = mf.knn_graph(X, k=10, ann="annoy", seed=3)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_backend_knobs_reach_the_search(X: np.ndarray) -> None:
    """A narrow HNSW beam should not recall as well as a wide one."""
    truth, _ = mf.knn_graph(X, k=10, ann="exhaustive", seed=7)
    narrow, _ = mf.knn_graph(
        X, k=10, ann="hnsw", nn_params=mf.NeighbourParams(m=4, ef_search=10), seed=7
    )
    wide, _ = mf.knn_graph(
        X, k=10, ann="hnsw", nn_params=mf.NeighbourParams(m=32, ef_search=300), seed=7
    )

    def recall(found: np.ndarray) -> float:
        hits = sum(len(set(f) & set(t)) for f, t in zip(found, truth, strict=True))
        return hits / truth.size

    assert recall(wide) >= recall(narrow)


def test_euclidean_and_l2_are_the_same_metric(X: np.ndarray) -> None:
    """They map to the same metric in the core, so nothing downstream may tell
    them apart. It used to: the squared-distance convention was detected by
    comparing the metric name against "euclidean", and "l2" fell through it."""
    ei, ed = mf.knn_graph(X, k=10, metric="euclidean", seed=7)
    li, ld = mf.knn_graph(X, k=10, metric="l2", seed=7)
    assert np.array_equal(ei, li)
    assert np.array_equal(ed, ld)

    a = mf.TSNE(metric="euclidean", n_epochs=40, seed=7).fit_transform(X)
    b = mf.TSNE(metric="l2", n_epochs=40, seed=7).fit_transform(X)
    assert np.array_equal(a, b)


def test_nndescent_graph_is_full_and_self_free(X: np.ndarray) -> None:
    """NN-Descent hands back the graph it built. It still owes the caller full,
    self-free, sorted rows."""
    truth, _ = mf.knn_graph(X, k=10, ann="exhaustive", seed=7)
    ind, dist = mf.knn_graph(X, k=10, ann="nndescent", seed=7)

    assert (ind >= 0).all(), "rows came back short"
    assert not (ind == np.arange(X.shape[0])[:, None]).any()
    assert (np.diff(dist, axis=1) >= 0).all()

    hits = sum(len(set(a) & set(b)) for a, b in zip(ind, truth, strict=True))
    assert hits / truth.size > 0.9


def test_cosine_differs_from_euclidean(X: np.ndarray) -> None:
    euclidean, _ = mf.knn_graph(X, k=10, metric="euclidean", seed=7)
    cosine, _ = mf.knn_graph(X, k=10, metric="cosine", seed=7)
    assert not np.array_equal(euclidean, cosine)


def test_unknown_backend_is_refused(X: np.ndarray) -> None:
    with pytest.raises(ValueError, match="ann"):
        mf.knn_graph(X, k=10, ann="faiss")


@pytest.mark.parametrize("k_means", ["emeans", "lloyd"])
def test_ivf_k_means_reaches_the_search(k_means: str, X: np.ndarray) -> None:
    ind, _ = mf.knn_graph(
        X, k=10, ann="ivf", nn_params=mf.NeighbourParams(k_means=k_means), seed=7
    )
    assert ind.shape == (X.shape[0], 10)


def test_unknown_k_means_is_refused() -> None:
    with pytest.raises(ValueError, match="k_means"):
        mf.NeighbourParams(k_means="kmeans++")


def test_empty_input_is_refused() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        mf.knn_graph(np.zeros((0, 5)), k=10)


@pytest.mark.parametrize("cls", [mf.UMAP, mf.DensMAP, mf.ForceAtlas2, mf.NCVis])
def test_wider_graph_is_cut_to_n_neighbors(
    cls: type, X: np.ndarray, knn: tuple[np.ndarray, np.ndarray]
) -> None:
    ind, dist = knn
    with reproducible(cls.__name__):
        wide = cls(n_neighbors=15, n_epochs=20).fit_transform(
            X, knn_indices=ind, knn_distances=dist
        )
        cut = cls(n_neighbors=15, n_epochs=20).fit_transform(
            X, knn_indices=ind[:, :15], knn_distances=dist[:, :15]
        )
        other = cls(n_neighbors=30, n_epochs=20).fit_transform(
            X, knn_indices=ind, knn_distances=dist
        )
    assert np.array_equal(wide, cut)
    assert not np.array_equal(wide, other)


def test_phate_refuses_manhattan(X: np.ndarray) -> None:
    with pytest.raises(ValueError, match="metric"):
        mf.PHATE(metric="manhattan").fit_transform(X)


def test_landmark_diffusion_maps_refuse_manhattan(X: np.ndarray) -> None:
    with pytest.raises(ValueError, match="manhattan"):
        mf.DiffusionMaps(metric="manhattan", n_landmarks=50).fit_transform(X)


@needs_rinnd
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_rinnd_matches_exhaustive(metric: str, X: np.ndarray) -> None:
    """High recall, and true distances in the same metric as the exact search."""
    truth, truth_dist = mf.knn_graph(X, k=10, metric=metric, ann="exhaustive")
    ind, dist = mf.knn_graph(X, k=10, metric=metric, ann="rinnd", seed=7)
    hits = sum(len(set(a) & set(b)) for a, b in zip(ind, truth, strict=True))
    assert hits / truth.size > 0.95
    assert np.allclose(dist[:, 0], truth_dist[:, 0], rtol=1e-4, atol=1e-5)


@needs_rinnd
@pytest.mark.parametrize("ann", ["nndescent", "rinnd"])
def test_nnd_n_trees_reaches_the_search(ann: str, X: np.ndarray) -> None:
    params = mf.NeighbourParams(nnd_n_trees=2)
    a = mf.knn_graph(X, k=10, ann=ann, nn_params=params, seed=7)
    b = mf.knn_graph(X, k=10, ann=ann, nn_params=params, seed=7)
    assert np.array_equal(a[0], b[0])


@needs_rinnd
def test_rinnd_drives_an_embedding(X: np.ndarray) -> None:
    emb = mf.UMAP(ann="rinnd", n_epochs=20).fit_transform(X)
    assert emb.shape == (X.shape[0], 2)
    assert np.isfinite(emb).all()


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_pipnn_matches_exhaustive(metric: str, X: np.ndarray) -> None:
    """High recall, and true distances in the same metric as the exact search."""
    truth, truth_dist = mf.knn_graph(X, k=10, metric=metric, ann="exhaustive")
    ind, dist = mf.knn_graph(X, k=10, metric=metric, ann="pipnn", seed=7)
    hits = sum(len(set(a) & set(b)) for a, b in zip(ind, truth, strict=True))
    assert hits / truth.size > 0.95
    # Approximate: a few rows miss their true nearest neighbour, so compare
    # distances only where the neighbour agrees.
    same = ind[:, 0] == truth[:, 0]
    assert same.mean() > 0.95
    assert np.allclose(dist[same, 0], truth_dist[same, 0], rtol=1e-4, atol=1e-5)


def test_pipnn_is_reproducible(X: np.ndarray) -> None:
    a = mf.knn_graph(X, k=10, ann="pipnn", seed=3)
    b = mf.knn_graph(X, k=10, ann="pipnn", seed=3)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


def test_pipnn_r_reaches_the_build(X: np.ndarray) -> None:
    """Only the PiPNN build checks the degree, so an invalid one proves it got there."""
    with pytest.raises(ValueError, match="r"):
        mf.knn_graph(X, k=10, ann="pipnn", nn_params=mf.NeighbourParams(pipnn_r=0))


def test_pipnn_ef_search_reaches_the_search(X: np.ndarray) -> None:
    """A narrow PiPNN beam should not recall as well as a wide one."""
    truth, _ = mf.knn_graph(X, k=10, ann="exhaustive", seed=7)

    def recall(ef: int) -> float:
        params = mf.NeighbourParams(pipnn_ef_search=ef)
        ind, _ = mf.knn_graph(X, k=10, ann="pipnn", nn_params=params, seed=7)
        hits = sum(len(set(f) & set(t)) for f, t in zip(ind, truth, strict=True))
        return hits / truth.size

    assert recall(300) >= recall(10)


def test_pipnn_rejects_manhattan(X: np.ndarray) -> None:
    with pytest.raises(ValueError):
        mf.knn_graph(X, k=10, metric="manhattan", ann="pipnn")
