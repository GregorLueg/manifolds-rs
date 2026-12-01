//! Stage-split timing of one parametric UMAP training step.
//!
//! Replicates the loop in `train_parametric_umap` with a timer around each
//! stage: batch build, row gather, forward, loss, backward, optimiser step.
//! burn's `flex` backend runs eagerly, so wall time per stage is the cost of
//! that stage. Runs one epoch only; the per-step split is what matters.
//! `PARAM_BENCH_DTYPE=f16|bf16` switches burn's default float dtype. Ends with
//! a faer reference for the same MLP shapes, with faer's parallel GEMM and with
//! rayon over row blocks.
//!
//! ```sh
//! cargo bench --features parametric,large_scale_diagnostics --bench parametric
//! ```

use burn::{
    data::dataloader::{DataLoaderBuilder, Dataset},
    optim::{AdamConfig, GradientsParams},
    prelude::*,
    tensor::FloatDType,
};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use manifolds_rs::data::graph::UmapGraphParams;
use manifolds_rs::data::synthetic::generate_clustered_data;
use manifolds_rs::parametric::batch::UmapBatcher;
use manifolds_rs::parametric::dataset::umap_loss;
use manifolds_rs::parametric::model::{UmapMlp, UmapMlpConfig};
use manifolds_rs::parametric::parametric_train::{
    data_to_tensor, graph_to_trainings_data, TrainParametricParams,
};
use manifolds_rs::*;
use rayon::prelude::*;
use std::time::{Duration, Instant};

/// Number of samples.
const N_SAMPLES: usize = 10_000;

/// Ambient dimensionality of the synthetic data.
const N_DIM: usize = 50;

/// Number of clusters in the synthetic data.
const N_CLUSTERS: usize = 5;

/// Neighbours for the UMAP graph.
const K: usize = 15;

/// Epochs to time. The split per step is stable after the first few hundred
/// steps, so a full run adds nothing.
const N_EPOCHS_TIMED: usize = 1;

/// Seed for data, graph and training.
const SEED: usize = 42;

/// Per-stage accumulated wall time.
#[derive(Default)]
struct StageTimes {
    /// Pulling the next batch out of the `DataLoader`
    batch: Duration,
    /// `select` of the source and destination rows
    gather: Duration,
    /// Both MLP forward passes
    forward: Duration,
    /// Loss evaluation
    loss: Duration,
    /// `backward` plus `GradientsParams::from_grads`
    backward: Duration,
    /// Adam step
    optim: Duration,
}

/// Time `f` and add the elapsed wall time to `acc`.
///
/// ### Params
///
/// * `acc` - Accumulator to add to
/// * `f` - Closure to time
///
/// ### Returns
///
/// Whatever `f` returns.
fn timed<R>(acc: &mut Duration, f: impl FnOnce() -> R) -> R {
    let t = Instant::now();
    let r = f();
    *acc += t.elapsed();
    r
}

/// Repetitions for the faer reference timing.
const N_REPS: usize = 200;

/// Time a hand-written MLP forward and backward in faer at the shapes one burn
/// step sees: `rows` inputs through `dims` (input, hidden..., output), leaky
/// ReLU between layers. Backward is `dW = A^T dZ` and `dA = dZ W^T` per layer,
/// skipping `dA` for the input layer.
///
/// ### Params
///
/// * `rows` - Rows per step
/// * `dims` - Layer widths, input first
fn faer_reference(rows: usize, dims: &[usize]) {
    let x = Mat::<f32>::from_fn(rows, dims[0], |i, j| ((i * 7 + j * 3) % 11) as f32 * 0.1);
    let ws: Vec<Mat<f32>> = dims
        .windows(2)
        .map(|w| Mat::from_fn(w[0], w[1], |i, j| ((i + j) % 5) as f32 * 0.01))
        .collect();
    let mut acts: Vec<Mat<f32>> = dims.iter().map(|&d| Mat::zeros(rows, d)).collect();
    let mut d_acts: Vec<Mat<f32>> = dims.iter().map(|&d| Mat::zeros(rows, d)).collect();
    let mut d_ws: Vec<Mat<f32>> = ws
        .iter()
        .map(|w| Mat::zeros(w.nrows(), w.ncols()))
        .collect();
    acts[0] = x;
    let par = Par::rayon(0);

    let (mut t_fwd, mut t_bwd) = (Duration::ZERO, Duration::ZERO);
    for _ in 0..N_REPS {
        let t = Instant::now();
        for l in 0..ws.len() {
            let (lo, hi) = acts.split_at_mut(l + 1);
            matmul(
                hi[0].as_mut(),
                Accum::Replace,
                lo[l].as_ref(),
                ws[l].as_ref(),
                1.0,
                par,
            );
            if l + 1 < ws.len() {
                for v in hi[0].col_iter_mut().flat_map(|c| c.iter_mut()) {
                    if *v < 0.0 {
                        *v *= 0.1;
                    }
                }
            }
        }
        t_fwd += t.elapsed();

        let t = Instant::now();
        let last = d_acts.len() - 1;
        d_acts[last] = acts[last].clone();
        for l in (0..ws.len()).rev() {
            matmul(
                d_ws[l].as_mut(),
                Accum::Replace,
                acts[l].transpose(),
                d_acts[l + 1].as_ref(),
                1.0,
                par,
            );
            if l > 0 {
                let (lo, hi) = d_acts.split_at_mut(l + 1);
                matmul(
                    lo[l].as_mut(),
                    Accum::Replace,
                    hi[0].as_ref(),
                    ws[l].transpose(),
                    1.0,
                    par,
                );
            }
        }
        t_bwd += t.elapsed();
    }
    let us = |d: Duration| d.as_secs_f64() * 1e6 / N_REPS as f64;
    // Row-chunked forward: rayon over row blocks, sequential faer per block.
    let n_threads = rayon::current_num_threads();
    let chunk = rows.div_ceil(n_threads);
    let x0 = acts[0].clone();
    let t = Instant::now();
    for _ in 0..N_REPS {
        (0..n_threads).into_par_iter().for_each(|c| {
            let r0 = (c * chunk).min(rows);
            let r1 = ((c + 1) * chunk).min(rows);
            let mut a = x0.as_ref().subrows(r0, r1 - r0).to_owned();
            for (l, w) in ws.iter().enumerate() {
                let mut z = Mat::<f32>::zeros(r1 - r0, w.ncols());
                matmul(
                    z.as_mut(),
                    Accum::Replace,
                    a.as_ref(),
                    w.as_ref(),
                    1.0,
                    Par::Seq,
                );
                if l + 1 < ws.len() {
                    for v in z.col_iter_mut().flat_map(|c| c.iter_mut()) {
                        if *v < 0.0 {
                            *v *= 0.1;
                        }
                    }
                }
                a = z;
            }
            std::hint::black_box(&a);
        });
    }
    println!(
        "faer row-chunked forward ({n_threads} threads): {:.1} us",
        t.elapsed().as_secs_f64() * 1e6 / N_REPS as f64
    );
    println!(
        "faer reference, {rows} rows x {dims:?}: forward {:.1} us, backward {:.1} us",
        us(t_fwd),
        us(t_bwd)
    );
}

fn main() {
    let (data, _) = generate_clustered_data(N_SAMPLES, N_DIM, N_CLUSTERS, SEED as u64);
    let data = Mat::from_fn(data.nrows(), data.ncols(), |i, j| data[(i, j)] as f32);

    let params = ParametricUmapParams::<f32>::default();
    let train_params: TrainParametricParams<f32> = params.train_param.clone();

    let t = Instant::now();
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
    println!("graph: {:.2?}", t.elapsed());

    // PARAM_BENCH_DTYPE = f16 | bf16 switches the default float dtype.
    let dtype = match std::env::var("PARAM_BENCH_DTYPE").as_deref() {
        Ok("f16") => FloatDType::F16,
        Ok("bf16") => FloatDType::BF16,
        _ => FloatDType::F32,
    };
    let mut device = Device::flex();
    device.configure(dtype).expect("device dtype");
    let device = device.autodiff();
    println!("dtype: {dtype:?}");
    let tensor_data: Tensor<2> = data_to_tensor(data.as_ref(), &device).cast(dtype);
    let edges = graph_to_trainings_data(&graph);
    let n_edges = edges.len();

    let batcher = UmapBatcher::new(train_params.neg_sample_rate, N_SAMPLES, SEED as u64);
    let dataloader = DataLoaderBuilder::new(batcher)
        .set_device(device.clone())
        .batch_size(train_params.batch_size)
        .shuffle(SEED as u64)
        .num_workers(4)
        .build(edges);

    let config = UmapMlpConfig::from_params(N_DIM, params.hidden_layers.clone(), 2);
    let mut model: UmapMlp = config.init(&device);
    let mut optim = AdamConfig::new().init();
    let lr = train_params.lr as f64;

    let mut st = StageTimes::default();
    let mut n_steps = 0usize;
    let t_train = Instant::now();

    for _ in 0..N_EPOCHS_TIMED {
        let mut iter = dataloader.iter();
        loop {
            let Some(batch) = timed(&mut st.batch, || iter.next()) else {
                break;
            };
            let batch = batch.expect("batch");

            let (src, dst) = timed(&mut st.gather, || {
                (
                    tensor_data.clone().select(0, batch.src_indices.clone()),
                    tensor_data.clone().select(0, batch.dst_indices.clone()),
                )
            });
            let (src_e, dst_e) =
                timed(&mut st.forward, || (model.forward(src), model.forward(dst)));
            let loss = timed(&mut st.loss, || {
                umap_loss(src_e, dst_e, batch.targets, train_params.a, train_params.b)
            });
            let grads = timed(&mut st.backward, || {
                GradientsParams::from_grads(loss.backward(), &model)
            });
            model = timed(&mut st.optim, || optim.step(lr, model, grads));
            n_steps += 1;
        }
    }
    let wall = t_train.elapsed();

    let per_step = |d: Duration| d.as_secs_f64() * 1e6 / n_steps as f64;
    let total = st.batch + st.gather + st.forward + st.loss + st.backward + st.optim;
    println!(
        "n = {N_SAMPLES}, D = {N_DIM}, hidden = {:?}, edges = {n_edges}, batch = {} pos x {} neg, \
         steps/epoch = {}",
        params.hidden_layers,
        train_params.batch_size,
        train_params.neg_sample_rate,
        n_steps / N_EPOCHS_TIMED
    );
    println!(
        "{N_EPOCHS_TIMED} epochs: {:.2?} wall, {:.2?} per epoch, {:.1} us per step",
        wall,
        wall / N_EPOCHS_TIMED as u32,
        per_step(wall)
    );
    for (name, d) in [
        ("batch", st.batch),
        ("gather", st.gather),
        ("forward", st.forward),
        ("loss", st.loss),
        ("backward", st.backward),
        ("optim", st.optim),
    ] {
        println!(
            "  {name:<9} {:>9.1} us/step  {:>5.1} %",
            per_step(d),
            100.0 * d.as_secs_f64() / total.as_secs_f64()
        );
    }
    println!(
        "projected {} epochs: {:.1} min",
        train_params.n_epochs,
        wall.as_secs_f64() / N_EPOCHS_TIMED as f64 * train_params.n_epochs as f64 / 60.0
    );

    let mut dims = vec![N_DIM];
    dims.extend(params.hidden_layers.iter().copied());
    dims.push(2);
    let rows = 2 * train_params.batch_size * (1 + train_params.neg_sample_rate);
    faer_reference(rows, &dims);
}
