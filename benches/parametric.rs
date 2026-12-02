//! End-to-end timing and kNN recall of the parametric UMAP trainers.
//!
//! Trains on synthetic clusters and reports wall time and recall@15: the share
//! of each point's 15 exact nearest neighbours in the input that are also
//! among its 15 nearest in the embedding.
//!
//! Environment:
//! - `PARAM_BENCH_TRAINER` = `param` (default) | `umap` (non-parametric
//!   reference)
//! - `PARAM_BENCH_DATA` = path to raw f32 data with 50 columns, replacing the
//!   synthetic clusters
//! - `PARAM_BENCH_DEVICE` = `flex` (default, the faer CPU trainer) | `metal` |
//!   `wgpu` (burn, need `parametric_gpu`) | `vulkan` (needs `parametric_vulkan`)
//! - `PARAM_BENCH_BATCH`, `PARAM_BENCH_EPOCHS`, `PARAM_BENCH_LR` override batch
//!   size, epochs and learning rate (batch size and learning rate default per
//!   trainer when unset)
//!
//! ```sh
//! cargo bench --features parametric,large_scale_diagnostics --bench parametric
//! ```

use burn::tensor::Device;
use faer::Mat;
use manifolds_rs::data::graph::UmapGraphParams;
use manifolds_rs::data::synthetic::generate_clustered_data;
use manifolds_rs::parametric::model::UmapMlpConfig;
use manifolds_rs::parametric::parametric_train::train_parametric_umap;
use manifolds_rs::parametric::sampling::EdgeSampler;
use manifolds_rs::prelude::*;
use manifolds_rs::*;
use rand::{rngs::StdRng, SeedableRng};
use rayon::prelude::*;
use std::time::Instant;

/// Number of samples.
const N_SAMPLES: usize = 10_000;

/// Ambient dimensionality of the synthetic data.
const N_DIM: usize = 50;

/// Number of clusters in the synthetic data.
const N_CLUSTERS: usize = 5;

/// Neighbours for the UMAP graph and for recall.
const K: usize = 15;

/// Seed for data, graph and training.
const SEED: usize = 42;

/// Exact `k` nearest neighbours of every row, self excluded.
///
/// ### Params
///
/// * `x` - Row-major points, `n x d`
/// * `d` - Dimensionality
/// * `k` - Neighbours per point
///
/// ### Returns
///
/// Neighbour indices per point.
fn exact_knn(x: &[f32], d: usize, k: usize) -> Vec<Vec<usize>> {
    let n = x.len() / d;
    (0..n)
        .into_par_iter()
        .map(|i| {
            let xi = &x[i * d..(i + 1) * d];
            let mut dist: Vec<(f32, usize)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    let xj = &x[j * d..(j + 1) * d];
                    (xi.iter().zip(xj).map(|(a, b)| (a - b) * (a - b)).sum(), j)
                })
                .collect();
            dist.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            dist[..k].iter().map(|&(_, j)| j).collect()
        })
        .collect()
}

/// Mean share of input neighbours kept in the embedding.
///
/// ### Params
///
/// * `a` - Neighbours in the input
/// * `b` - Neighbours in the embedding
///
/// ### Returns
///
/// Recall in `[0, 1]`.
fn recall(a: &[Vec<usize>], b: &[Vec<usize>]) -> f64 {
    let hits: usize = a
        .iter()
        .zip(b)
        .map(|(x, y)| x.iter().filter(|j| y.contains(j)).count())
        .sum();
    hits as f64 / (a.len() * a[0].len()) as f64
}

/// Read an integer from the environment.
///
/// ### Params
///
/// * `key` - Variable name
/// * `default` - Value when unset or unparsable
///
/// ### Returns
///
/// The value.
fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    // PARAM_BENCH_DATA: raw little-endian f32, row-major, N_DIM columns.
    let data: Mat<f32> = match std::env::var("PARAM_BENCH_DATA") {
        Ok(path) => {
            let raw: Vec<f32> = std::fs::read(&path)
                .expect("read PARAM_BENCH_DATA")
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            let n = raw.len() / N_DIM;
            Mat::from_fn(n, N_DIM, |i, j| raw[i * N_DIM + j])
        }
        Err(_) => {
            let (d, _) = generate_clustered_data(N_SAMPLES, N_DIM, N_CLUSTERS, SEED as u64);
            Mat::from_fn(d.nrows(), d.ncols(), |i, j| d[(i, j)] as f32)
        }
    };
    let n_samples = data.nrows();

    let params = ParametricUmapParams::<f32>::default();
    let mut train_params = params.train_param.clone();
    train_params.n_epochs = env_usize("PARAM_BENCH_EPOCHS", train_params.n_epochs);
    train_params.batch_size = std::env::var("PARAM_BENCH_BATCH")
        .ok()
        .and_then(|v| v.parse().ok());
    train_params.lr = std::env::var("PARAM_BENCH_LR")
        .ok()
        .and_then(|v| v.parse().ok());
    let trainer = std::env::var("PARAM_BENCH_TRAINER").unwrap_or_else(|_| "param".into());
    let backend = std::env::var("PARAM_BENCH_DEVICE").unwrap_or_else(|_| "flex".into());

    let (graph, _, _) = construct_umap_graph(
        data.as_ref(),
        None,
        K,
        params.ann_type.clone(),
        &UmapGraphParams::default(),
        &params.nn_params,
        train_params.n_epochs,
        SEED,
        0,
    )
    .expect("graph construction");

    let sampler = EdgeSampler::new(&graph);
    let mut kept = Vec::new();
    sampler.sample_epoch(&mut StdRng::seed_from_u64(0), &mut kept);
    println!(
        "n = {n_samples}, edges = {}, kept per epoch = {}",
        sampler.n_edges(),
        kept.len()
    );

    let t = Instant::now();
    let embd: Vec<Vec<f32>> = match trainer.as_str() {
        "umap" => umap(
            data.as_ref(),
            None,
            &UmapParams::new_default_2d(None, None),
            SEED,
            0,
        )
        .expect("umap"),
        _ => {
            let device = match backend.as_str() {
                #[cfg(feature = "parametric_gpu")]
                "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice),
                #[cfg(feature = "parametric_vulkan")]
                "vulkan" => Device::vulkan(burn::tensor::DeviceKind::DefaultDevice),
                #[cfg(feature = "parametric_gpu")]
                "metal" => Device::metal(burn::tensor::DeviceKind::DefaultDevice),
                _ => Device::flex(),
            };
            #[cfg(feature = "parametric_gpu")]
            println!("device: {:?}", device.identity());
            let config = UmapMlpConfig::from_params(N_DIM, params.hidden_layers.clone(), 2);
            train_parametric_umap(
                data.as_ref(),
                graph.clone(),
                &config,
                &train_params,
                &device,
                SEED,
                Verbosity::Quiet,
            )
            .0
        }
    };
    let wall = t.elapsed();

    let x = data.as_ref();
    let x_rm: Vec<f32> = (0..n_samples)
        .flat_map(|i| (0..N_DIM).map(move |j| x[(i, j)]))
        .collect();
    let y_rm: Vec<f32> = (0..n_samples)
        .flat_map(|i| [embd[0][i], embd[1][i]])
        .collect();
    let r = recall(&exact_knn(&x_rm, N_DIM, K), &exact_knn(&y_rm, 2, K));

    println!(
        "{trainer:<5} {:<6} batch {:<12} epochs {:>4} lr {:<12} | {:>8.2?} total, {:>7.3} s/epoch | recall@{K} {:.3}",
        if trainer == "param" { backend.as_str() } else { "cpu" },
        format!("{:?}", train_params.batch_size),
        train_params.n_epochs,
        format!("{:?}", train_params.lr),
        wall,
        wall.as_secs_f64() / train_params.n_epochs as f64,
        r
    );
}
