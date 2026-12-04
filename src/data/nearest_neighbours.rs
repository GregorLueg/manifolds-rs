//! Module containing (approximate) nearest neighbour generation functions.

use ann_search_rs::cpu::hnsw::{HnswIndex, HnswState};
use ann_search_rs::cpu::nndescent::{NNDescent, NNDescentQuery};
use ann_search_rs::prelude::*;
use ann_search_rs::utils::dist::{parse_ann_dist, Dist};
use ann_search_rs::utils::nndescent_utils::ApplySortedUpdates;

use ann_search_rs::*;
use faer::MatRef;
use num_traits::Float;
use rayon::prelude::*;
use std::default::Default;

use crate::prelude::*;

/////////////
// Helpers //
/////////////

/// Which search algorithm to use for the approximate nearest neighbour search
#[derive(Default, Clone, Copy, Debug)]
pub enum AnnSearch {
    /// KmKnn
    #[default]
    KmKnn,
    /// HNSW
    Hnsw,
    /// NNDescent
    NNDescent,
    /// Annoy
    Annoy,
    /// IVF
    Ivf,
    /// BallTree
    BallTree,
    /// Exhaustive
    Exhaustive,
    /// PiPNN
    Pipnn,
    /// Exhaustive on MLX (Apple Silicon, `mlx` feature)
    #[cfg(mlx_available)]
    ExhaustiveMlx,
    /// IVF on MLX (Apple Silicon, `mlx` feature)
    #[cfg(mlx_available)]
    IvfMlx,
    /// NNDescent on MLX (Apple Silicon, `mlx` feature)
    #[cfg(mlx_available)]
    NNDescentMlx,
    /// PiPNN on MLX (Apple Silicon, `mlx` feature): CPU build, beam search on
    /// the device
    #[cfg(mlx_available)]
    PipnnMlx,
    /// A backend from outside this crate, see [`ExternalKnn`]
    External(ExternalKnn),
}

/// Signature of an external kNN backend plugged in via [`ExternalKnn`].
///
/// Arguments in order: row-major `f32` data, number of samples, number of
/// features, neighbours to return (self included, the caller removes it),
/// distance metric name, NN-Descent seeding trees (`None` for the backend's
/// default), convergence delta, seed and verbosity. Must return rows sorted by
/// distance ascending. For `"euclidean"` the distances must be squared, as
/// [`run_ann_search`] takes the square root afterwards.
pub type ExternalKnnFn = fn(
    &[f32],
    usize,
    usize,
    usize,
    &str,
    Option<usize>,
    f64,
    usize,
    Verbosity,
) -> ManifoldsKnnResults<f32>;

/// A kNN backend that lives outside this crate, selected by `ann_type`.
///
/// Lets a downstream crate add a backend this crate cannot depend on (e.g. one
/// that is not on crates.io) while keeping k resolution, self removal and the
/// Euclidean square root in [`run_ann_search`].
#[derive(Debug, Clone, Copy)]
pub struct ExternalKnn {
    /// The `ann_type` key that selects this backend, matched case-insensitively
    pub name: &'static str,
    /// The search itself
    pub run: ExternalKnnFn,
}

/// Parameters for the nearest neighbour search
#[derive(Debug, Clone)]
pub struct NearestNeighbourParams<T> {
    /// Distance metric, one of `"euclidean"` or `"cosine"`
    pub dist_metric: String,
    /// Annoy: Number of trees to use to build the index. Defaults to `50` like
    /// the `uwot` package.
    pub n_tree: usize,
    /// Annoy: Optional search budget per tree. If not provided, defaults to
    /// `k * n_tree * 20` candidates.
    pub search_budget: Option<usize>,
    /// HNSW: connections per given layer to use
    pub m: usize,
    /// HNSW: construction budget
    pub ef_construction: usize,
    /// HNSW: search budget
    pub ef_search: usize,
    /// NNDescent: convergence criterion. If less than these percentage of
    /// neighbours have been updated, the algorithm counts as converged.
    pub delta: T,
    /// NNDescent: number of trees seeding the graph. `None` uses the backend's
    /// default: `5 + sqrt(n) / 20`, capped at 64 (the umap-learn / scanpy rule)
    /// for `"nndescent"`; an external backend applies its own.
    pub nnd_n_trees: Option<usize>,
    /// BallTree: Proportions of N to search in the BallTree
    pub bt_budget: T,
    /// IVF: Number of lists, clusters to use. If not provided, will default
    /// to `sqrt(n)` lists.
    pub n_list: Option<usize>,
    /// IVF: Number of lists to probe. Defaults to `sqrt(n_list)`.
    pub n_probes: Option<usize>,
    /// IVF / KmKNN: k-means algorithm training the centroids, `"emeans"`
    /// (default) or `"lloyd"`.
    pub k_means: String,
    /// PiPNN: build parameters. `None` uses the ann-search-rs defaults.
    pub pipnn: Option<PipnnParams>,
    /// PiPNN: beam width of the self-query, the recall knob. Defaults to `64`.
    pub pipnn_ef_search: usize,
    /// Optional backend from outside this crate, used when `ann_type` matches
    /// its name. Not set by [`NearestNeighbourParams::new`]; assign the field.
    pub external_knn: Option<ExternalKnn>,
}

impl<T> NearestNeighbourParams<T> {
    /// Generate a new instance
    ///
    /// ### Params
    ///
    /// General parameters
    ///
    /// * `dist_metric` - One of `"euclidean"` or `"cosine"`
    ///
    /// **Annoy**
    ///
    /// * `dist_metric` - One of `"euclidean"` or `"cosine"`
    /// * `n_tree` - Number of trees to use to build the index. Defaults to `50`
    ///   like the `uwot` package.
    /// * `search_budget` - Optional search budget. The algorithm will set the
    ///   search budget to `k * n_tree * 20` if not provided.
    ///
    /// **HNSW**
    ///
    /// * `m` - Number of edges to generate per layer.
    /// * `ef_construction` - Budget during the construction of the index.
    /// * `ef_search` - Budget during the search of the index.
    ///
    /// **NN Descent**
    ///
    /// * `delta` - Early termination criterion.
    /// * `nnd_n_trees` - Trees seeding the graph. `None` for the backend's
    ///   default.
    ///
    /// **BallTree**
    ///
    /// * `bt_budget` - Budget to use for BallTree
    ///
    /// **IVF**
    ///
    /// * `n_list` - Number of lists to use for IVF
    /// * `n_probes` - Number of lists/clusters to probe during querying
    /// * `k_means` - k-means algorithm for the centroids, `"emeans"` or
    ///   `"lloyd"`. Also used by KmKNN.
    ///
    /// **PiPNN**
    ///
    /// * `pipnn` - Build parameters. `None` for the ann-search-rs defaults.
    /// * `pipnn_ef_search` - Beam width of the self-query.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dist_metric: String,
        // annoy
        n_tree: usize,
        search_budget: Option<usize>,
        // hnsw
        m: usize,
        ef_construction: usize,
        ef_search: usize,
        // nndescent
        delta: T,
        nnd_n_trees: Option<usize>,
        // balltree
        bt_budget: T,
        // ivf / kmknn
        n_list: Option<usize>,
        n_probes: Option<usize>,
        k_means: String,
        // pipnn
        pipnn: Option<PipnnParams>,
        pipnn_ef_search: usize,
    ) -> Self {
        Self {
            dist_metric,
            n_tree,
            search_budget,
            m,
            ef_construction,
            ef_search,
            delta,
            nnd_n_trees,
            bt_budget,
            n_list,
            n_probes,
            k_means,
            pipnn,
            pipnn_ef_search,
            external_knn: None,
        }
    }
}

impl<T> Default for NearestNeighbourParams<T>
where
    T: Float,
{
    /// Returns sensible defaults for the approximate nearest neighbour search
    ///
    /// ### Returns
    ///
    /// Initialised self with sensible default parameters.
    fn default() -> Self {
        Self {
            dist_metric: "euclidean".to_string(),
            // annoy
            n_tree: 50,
            search_budget: None,
            // hnsw
            m: 16,
            ef_construction: 200,
            ef_search: 100,
            // nndescent
            delta: T::from(0.001).unwrap(),
            nnd_n_trees: None,
            // balltree
            bt_budget: T::from(0.1).unwrap(),
            // ivf
            n_list: None,
            n_probes: None,
            k_means: "emeans".to_string(),
            // pipnn
            pipnn: None,
            pipnn_ef_search: 64,
            external_knn: None,
        }
    }
}

/// Whether a metric name resolves to a squared distance in `ann-search-rs`.
///
/// Squared Euclidean is the only one; cosine and Manhattan already come back as
/// true distances.
///
/// ### Params
///
/// * `metric` - Metric name as handed to the ANN backend.
///
/// ### Returns
///
/// `true` when the backend's distances need a square root to become true
/// distances.
#[inline]
pub fn metric_returns_squared(metric: &str) -> bool {
    matches!(parse_ann_dist(metric), Some(Dist::SquaredEuclidean))
}

/// Cast matrix to `fp32` for the neighbour searches, all of which bar the CPU
/// exhaustive one run in `f32`.
///
/// ### Params
///
/// * `data` - The MatRef to cast to `fp32`.
///
/// ### Returns
///
/// `Mat` in f32
pub(crate) fn cast_matrix_to_fp32<T>(data: MatRef<T>) -> faer::Mat<f32>
where
    T: AnnSearchFloat,
{
    faer::Mat::<f32>::from_fn(data.nrows(), data.ncols(), |i, j| {
        data[(i, j)].to_f32().unwrap()
    })
}

/// Cast the f32 distances of a neighbour search back up to `T`.
///
/// ### Params
///
/// * `knn` - `(knn_indices, optional distances)` from an `f32` search
///
/// ### Returns
///
/// The same rows with the distances in `T`.
fn cast_knn<T>(knn: KnnOptionResult<f32>) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (indices, dist) = knn?;
    let dist = dist.map(|rows| {
        rows.into_par_iter()
            .map(|row| row.into_iter().map(|d| T::from(d).unwrap()).collect())
            .collect()
    });
    Ok((indices, dist))
}

/// Unpack a flat NN-Descent kNN graph into per-node rows.
///
/// Unfilled slots sit at the end of a row as [`KNN_GRAPH_EMPTY`] and are
/// dropped, so a row can come back shorter than the graph's `k`.
///
/// ### Params
///
/// * `graph` - The flat graph from one of the `build_knn_graph_*` builders
///
/// ### Returns
///
/// `(knn_indices, optional distances)`, rows sorted by distance ascending.
pub(crate) fn knn_graph_to_rows<U>(graph: KnnGraph<U>) -> (Vec<Vec<usize>>, Option<Vec<Vec<U>>>)
where
    U: Copy + Send + Sync,
{
    let KnnGraph {
        indices,
        distances,
        k,
        ..
    } = graph;
    let k = k.max(1);

    let rows: Vec<Vec<usize>> = indices
        .par_chunks(k)
        .map(|row| {
            row.iter()
                .take_while(|&&j| j != KNN_GRAPH_EMPTY)
                .map(|&j| j as usize)
                .collect()
        })
        .collect();

    let dist = distances.map(|d| {
        d.par_chunks(k)
            .zip(rows.par_iter())
            .map(|(row, idx)| row[..idx.len()].to_vec())
            .collect()
    });

    (rows, dist)
}

/// Parse the AnnSearch to use
///
/// ### Params
///
/// * `s` - String defining the ANN search to use. `"exhaustive_mlx"`,
///   `"ivf_mlx"`, `"nndescent_mlx"` and `"pipnn_mlx"` are only recognised when
///   the MLX backend is compiled in.
///
/// ### Returns
///
/// Option of AnnSearch
pub fn parse_ann_search(s: &str) -> Option<AnnSearch> {
    match s.to_lowercase().as_str() {
        "annoy" => Some(AnnSearch::Annoy),
        "balltree" => Some(AnnSearch::BallTree),
        "exhaustive" => Some(AnnSearch::Exhaustive),
        "hnsw" => Some(AnnSearch::Hnsw),
        "ivf" => Some(AnnSearch::Ivf),
        "kmknn" => Some(AnnSearch::KmKnn),
        "nndescent" => Some(AnnSearch::NNDescent),
        "pipnn" => Some(AnnSearch::Pipnn),
        #[cfg(mlx_available)]
        "exhaustive_mlx" => Some(AnnSearch::ExhaustiveMlx),
        #[cfg(mlx_available)]
        "ivf_mlx" => Some(AnnSearch::IvfMlx),
        #[cfg(mlx_available)]
        "nndescent_mlx" => Some(AnnSearch::NNDescentMlx),
        #[cfg(mlx_available)]
        "pipnn_mlx" => Some(AnnSearch::PipnnMlx),
        _ => None,
    }
}

/// Parse the k-means algorithm for the IVF and KmKNN centroids.
///
/// Unrecognised keys warn on stderr and fall back to e-means, as unknown
/// `ann_type` keys do.
///
/// ### Params
///
/// * `s` - `"emeans"` or `"lloyd"`
///
/// ### Returns
///
/// The [`KMeansAlgorithm`] at the ann-search-rs defaults.
pub fn parse_k_means(s: &str) -> KMeansAlgorithm {
    match s.to_lowercase().as_str() {
        "emeans" | "e-means" => KMeansAlgorithm::default(),
        "lloyd" => KMeansAlgorithm::Lloyd,
        _ => {
            eprintln!(
                "Warning: unrecognised k-means algorithm provided: {:?}. Default to e-means.",
                s
            );
            KMeansAlgorithm::default()
        }
    }
}

/// Cut a precomputed kNN graph down to `k` neighbours per point.
///
/// A graph wider than asked for would otherwise count in full, so a shared graph
/// would quietly override `k`. Warns on stderr at every verbosity level, since the
/// caller handed in more than gets used.
///
/// ### Params
///
/// * `indices` - Neighbour indices, excluding self, sorted by distance
/// * `distances` - Neighbour distances, aligned with `indices`
/// * `k` - Neighbours to keep per point
///
/// ### Returns
///
/// The graph with at most `k` neighbours per point. A narrower graph is left alone.
pub(crate) fn truncate_knn<T>(
    mut indices: Vec<Vec<usize>>,
    mut distances: Vec<Vec<T>>,
    k: usize,
) -> (Vec<Vec<usize>>, Vec<Vec<T>>)
where
    T: Send,
{
    let width = indices.iter().map(Vec::len).max().unwrap_or(0);
    if width > k {
        eprintln!(
            "Warning: precomputed kNN graph has {} neighbours per point, using the nearest {}.",
            width, k
        );
        indices.par_iter_mut().for_each(|row| row.truncate(k));
        distances.par_iter_mut().for_each(|row| row.truncate(k));
    }
    (indices, distances)
}

//////////
// Main //
//////////

/// Run the approximate nearest neighbour search prior to UMAP
///
/// Every backend bar `"exhaustive"` searches in `f32` whatever `T` is, and the
/// distances are cast back up to `T`. `"exhaustive"` stays in `T`, so `f64`
/// ground truth remains available.
///
/// ### Params
///
/// * `data` - The data with samples x features
/// * `k` - Number of neighbours to return
/// * `ann_type` - Which approximate nearest neighbour search to use. One of
///   `"annoy"`, `"balltree"`, `"exhaustive"`, `"hnsw"`, `"ivf"`, `"kmknn"`,
///   `"nndescent"` or `"pipnn"`. With the MLX backend compiled in also
///   `"exhaustive_mlx"`, `"ivf_mlx"`, `"nndescent_mlx"` and `"pipnn_mlx"`. The
///   name of
///   `params_nn.external_knn`, if set, selects that backend.
/// * `params_nn` - The parameters for the approximate nearest neighbour search.
/// * `seed` - Seed for reproducibility.
/// * `verbose` - If `0` -> silent or `1` for normal verbosity, `2` for detailed
///   verbosity.
///
/// ### Returns
///
/// `(knn_indices, knn_dist)` excluding self. Distances are true distances in
/// whatever metric was asked for: the Euclidean backends compute squared
/// distances for speed and this takes the square root before returning, so
/// every metric means the same thing to a caller.
pub fn run_ann_search<T>(
    data: MatRef<T>,
    k: usize,
    ann_type: String,
    params_nn: &NearestNeighbourParams<T>,
    seed: usize,
    verbose: usize,
) -> ManifoldsKnnResults<T>
where
    T: AnnSearchFloat,
    HnswIndex<T>: HnswState<T>,
    NNDescent<T>: ApplySortedUpdates<T> + NNDescentQuery<T>,
{
    let verbosity = parse_verbosity_level(verbose);

    let external = params_nn
        .external_knn
        .filter(|e| e.name.eq_ignore_ascii_case(&ann_type));

    let ann_search = match external {
        Some(ext) => AnnSearch::External(ext),
        None => parse_ann_search(&ann_type).unwrap_or_else(|| {
            eprintln!(
                "Warning: unrecognised approximate nearest neighbour method provided: {:?}. Default to KmKnn.",
                ann_type
            );
            AnnSearch::default()
        }),
    };

    let k_means_params =
        KMeansTrainingParams::default().with_algorithm(parse_k_means(&params_nn.k_means));

    let (knn_indices, knn_dist) = match ann_search {
        AnnSearch::External(ext) => {
            let (n, dim) = (data.nrows(), data.ncols());
            let mut flat = vec![0.0_f32; n * dim];
            flat.par_chunks_exact_mut(dim.max(1))
                .enumerate()
                .for_each(|(i, row)| {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = data[(i, j)].to_f32().unwrap();
                    }
                });
            let (indices, dist) = (ext.run)(
                &flat,
                n,
                dim,
                k + 1,
                &params_nn.dist_metric,
                params_nn.nnd_n_trees,
                params_nn.delta.to_f64().unwrap(),
                seed,
                verbosity,
            )?;

            cast_knn(Ok((indices, Some(dist))))?
        }
        AnnSearch::Annoy => {
            let index = build_annoy_index::<f32>(
                cast_matrix_to_fp32(data),
                &params_nn.dist_metric,
                params_nn.n_tree,
                seed,
                verbosity,
            )?;

            cast_knn(query_annoy_self(
                &index,
                k + 1,
                params_nn.search_budget,
                true,
                verbosity,
            ))?
        }
        AnnSearch::Hnsw => {
            let index = build_hnsw_index::<f32>(
                cast_matrix_to_fp32(data),
                params_nn.m,
                params_nn.ef_construction,
                &params_nn.dist_metric,
                seed,
                verbosity,
            )?;

            cast_knn(query_hnsw_self::<f32>(
                &index,
                k + 1,
                params_nn.ef_search,
                true,
                verbosity,
            ))?
        }
        AnnSearch::NNDescent => {
            let knn_params = NNDescentKnnParams::new(
                k,
                None,
                None,
                params_nn.nnd_n_trees,
                params_nn.delta.to_f64().unwrap(),
                false,
                true,
            );
            let graph = build_knn_graph_nndescent::<f32>(
                cast_matrix_to_fp32(data),
                &params_nn.dist_metric,
                Some(knn_params),
                seed,
                verbosity,
            )?;

            cast_knn(Ok(knn_graph_to_rows(graph)))?
        }
        AnnSearch::Pipnn => {
            let index = build_pipnn_index::<f32>(
                cast_matrix_to_fp32(data),
                params_nn.pipnn.clone(),
                &params_nn.dist_metric,
                seed,
                verbosity,
            )?;

            cast_knn(query_pipnn_self(
                &index,
                k + 1,
                Some(params_nn.pipnn_ef_search),
                true,
                verbosity,
            ))?
        }
        AnnSearch::BallTree => {
            let index = build_balltree_index::<f32>(
                cast_matrix_to_fp32(data),
                &params_nn.dist_metric,
                seed,
                verbosity,
            )?;

            let budget = (data.nrows() as f32 * params_nn.bt_budget.to_f32().unwrap()) as usize;

            cast_knn(query_balltree_self(
                &index,
                k + 1,
                Some(budget),
                true,
                verbosity,
            ))?
        }
        AnnSearch::Exhaustive => {
            let index = build_exhaustive_index(data, &params_nn.dist_metric, verbosity);

            query_exhaustive_self(&index, k + 1, true, verbosity)?
        }
        AnnSearch::Ivf => {
            let index = build_ivf_index::<f32>(
                cast_matrix_to_fp32(data),
                params_nn.n_list,
                Some(k_means_params),
                &params_nn.dist_metric,
                seed,
                verbosity,
            )?;

            cast_knn(query_ivf_self(
                &index,
                k + 1,
                params_nn.n_probes,
                true,
                verbosity,
            ))?
        }
        AnnSearch::KmKnn => {
            let index = build_kmknn_index::<f32>(
                cast_matrix_to_fp32(data),
                &params_nn.dist_metric,
                params_nn.n_list,
                Some(k_means_params),
                seed,
                verbosity,
            )?;

            cast_knn(query_kmknn_self(&index, k + 1, true, verbosity))?
        }
        #[cfg(mlx_available)]
        AnnSearch::ExhaustiveMlx => {
            let data_fp32 = cast_matrix_to_fp32(data);
            let index =
                build_exhaustive_index_mlx(data_fp32.as_ref(), &params_nn.dist_metric, verbosity)?;

            cast_knn(query_exhaustive_index_mlx_self(
                &index,
                k + 1,
                true,
                verbosity,
            ))?
        }
        #[cfg(mlx_available)]
        AnnSearch::IvfMlx => {
            let data_fp32 = cast_matrix_to_fp32(data);
            let index = build_ivf_index_mlx(
                data_fp32.as_ref(),
                params_nn.n_list,
                Some(k_means_params),
                &params_nn.dist_metric,
                seed,
                verbosity,
            )?;

            cast_knn(query_ivf_index_mlx_self(
                &index,
                k + 1,
                params_nn.n_probes,
                None,
                true,
                verbosity,
            ))?
        }
        #[cfg(mlx_available)]
        AnnSearch::NNDescentMlx => {
            let data_fp32 = cast_matrix_to_fp32(data);
            let graph = build_knn_graph_mlx(
                data_fp32.as_ref(),
                &params_nn.dist_metric,
                Some(k),
                None,
                None,
                params_nn.nnd_n_trees,
                params_nn.delta.to_f32(),
                None,
                None,
                seed,
                verbosity,
            )?;
            cast_knn(Ok(graph.extract_knn(Some(k), false, true)))?
        }
        #[cfg(mlx_available)]
        AnnSearch::PipnnMlx => {
            let index = build_pipnn_index_mlx(
                cast_matrix_to_fp32(data).as_ref(),
                params_nn.pipnn.clone(),
                &params_nn.dist_metric,
                seed,
                verbosity,
            )?;

            cast_knn(query_pipnn_index_mlx_self(
                &index,
                k + 1,
                None,
                true,
                verbosity,
            ))?
        }
    };

    let knn_dist = knn_dist.unwrap();

    // Remove self by index rather than position: the f32 backends can
    // rank an exact duplicate ahead of the point itself. The NN-Descent graphs
    // carry no self edge, so nothing is removed for them. In place: rebuilding
    // the rows through an iterator loses the size hint and over-allocates.
    let (knn_indices, mut knn_dist): (Vec<Vec<usize>>, Vec<Vec<T>>) = knn_indices
        .into_par_iter()
        .zip(knn_dist.into_par_iter())
        .enumerate()
        .map(|(i, (mut idx, mut dist))| {
            if let Some(p) = idx.iter().position(|&j| j == i) {
                idx.remove(p);
                dist.remove(p);
            }
            idx.truncate(k);
            dist.truncate(k);
            (idx, dist)
        })
        .unzip();

    // The Euclidean backends skip the square root, since it does not change the
    // ordering they sort on and is faster.
    if metric_returns_squared(&params_nn.dist_metric) {
        knn_dist
            .par_iter_mut()
            .for_each(|row| row.iter_mut().for_each(|d| *d = d.sqrt()));
    }

    Ok((knn_indices, knn_dist))
}
