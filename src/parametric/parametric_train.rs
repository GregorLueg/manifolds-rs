//! The trainings parameters and trainings loop for the parametric UMAP.

use burn::{
    optim::{AdamConfig, GradientsParams},
    prelude::*,
    tensor::Element,
};
use faer::MatRef;
use num_traits::{Float, FromPrimitive, ToPrimitive};
use rand::rngs::StdRng;
use rand::SeedableRng;

use crate::data::structures::*;
use crate::parametric::cpu_trainer::train_parametric_umap_cpu;
use crate::parametric::dataset::*;
use crate::parametric::model::*;
use crate::parametric::sampling::EdgeSampler;
use crate::prelude::Verbosity;
use crate::training::umap_optimisers::{DEFAULT_MIN_DIST, DEFAULT_SPREAD};
use crate::utils::traits::ManifoldsFloat;

////////////
// Params //
////////////

/// Default batch size of the faer CPU trainer. CPU time per row does not
/// depend on the batch size, so small batches buy more optimiser steps per
/// epoch for free.
const CPU_BATCH_SIZE: usize = 256;

/// Default learning rate of the faer CPU trainer.
const CPU_LR: f64 = 1e-3;

/// Default batch size of the burn trainer on a GPU. Small batches leave the
/// device idle between dispatches; large ones amortise them.
const GPU_BATCH_SIZE: usize = 4096;

/// Default learning rate of the burn trainer on a GPU, raised over the CPU
/// one to make up for the fewer steps per epoch of the larger batch.
const GPU_LR: f64 = 4e-3;

/// Parameters for parametric UMAP training
#[derive(Clone, Debug)]
pub struct TrainParametricParams<T> {
    /// Curve parameter for attractive force. Fitted from `min_dist` and `spread`.
    pub a: T,
    /// Curve parameter for repulsive force. Fitted from `min_dist` and `spread`.
    pub b: T,
    /// Learning rate for the optimiser. `None` picks `1e-3` on the faer CPU
    /// trainer and `4e-3` on burn devices.
    pub lr: Option<T>,
    /// Coefficient in front of the negative Pearson correlation coefficient
    /// that encourages similar distance in the embedding space as in the
    /// original target space.
    pub corr_weight: T,
    /// Number of epochs to train the neural net for (typically 500).
    pub n_epochs: usize,
    /// Positive edges per batch. `None` picks `256` on the faer CPU trainer
    /// and `4096` on burn devices.
    pub batch_size: Option<usize>,
    /// Number of negative samples per positive edge (typically 5).
    pub neg_sample_rate: usize,
}

impl<T> TrainParametricParams<T>
where
    T: Float + FromPrimitive + Element,
{
    /// Default parameters for 2D embedding
    ///
    /// The curve is fitted to the same `min_dist` and `spread` as standard UMAP.
    ///
    /// ### Returns
    ///
    /// Sensible default parameters for 2D embeddings
    pub fn default_2d() -> Self {
        Self::from_min_dist_spread(
            T::from_f64(DEFAULT_MIN_DIST).unwrap(),
            T::from_f64(DEFAULT_SPREAD).unwrap(),
            T::zero(),
            None,
            None,
            None,
            None,
        )
    }

    /// Parameters from specified minimum distance, spread and correlation loss
    ///
    /// ### Params
    ///
    /// * `min_dist` - Minimum distance parameter
    /// * `spread` - Effective scale of embedded points
    /// * `corr_weight` - Coefficient in front of the Pearson correlation loss
    ///   that encourages similar distance between embedding space and original
    ///   space.
    /// * `lr` - Optional learning rate. Default: picked per trainer, see
    ///   [`TrainParametricParams::lr`].
    /// * `n_epochs` - Optional number of epochs. Default: `500`.
    /// * `batch_size` - Optional batch size. Default: picked per trainer, see
    ///   [`TrainParametricParams::batch_size`].
    /// * `neg_sample_rate` - Optional negative sampling rate. Defaults to `5`.
    pub fn from_min_dist_spread(
        min_dist: T,
        spread: T,
        corr_weight: T,
        lr: Option<T>,
        n_epochs: Option<usize>,
        batch_size: Option<usize>,
        neg_sample_rate: Option<usize>,
    ) -> Self {
        // calculate alpha and beta
        let (a, b) = Self::fit_params(min_dist, spread, None);
        // return
        Self {
            a,
            b,
            corr_weight,
            lr,
            n_epochs: n_epochs.unwrap_or(500),
            batch_size,
            neg_sample_rate: neg_sample_rate.unwrap_or(5),
        }
    }

    /// Fit curve parameters from min_dist and spread
    ///
    /// Fits the UMAP curve `f(x) = 1 / (1 + a * x^(2b))` to `1` below `min_dist`
    /// and `exp(-(x - min_dist) / spread)` above it.
    ///
    /// ### Params
    ///
    /// * `min_dist` - Minimum distance parameter
    /// * `spread` - Effective scale of embedded points
    /// * `n_iter` - Number of optimisation iterations (default: 300)
    ///
    /// ### Returns
    ///
    /// Tuple of `(a, b)` according to the optimisation problem above.
    fn fit_params(min_dist: T, spread: T, n_iter: Option<usize>) -> (T, T) {
        let n_iter = n_iter.unwrap_or(300);
        let n_points = 300;

        // Generate x values from 0 to spread * 3
        let three = T::from_f64(3.0).unwrap();
        let max_x = spread * three;
        let step = max_x / T::from_usize(n_points - 1).unwrap();

        // Generate target y values
        let mut xv = Vec::with_capacity(n_points);
        let mut yv = Vec::with_capacity(n_points);

        for i in 0..n_points {
            let x = step * T::from_usize(i).unwrap();
            let y = if x < min_dist {
                T::one()
            } else {
                (-(x - min_dist) / spread).exp()
            };
            xv.push(x);
            yv.push(y);
        }

        let mut a = T::one();
        let mut b = T::one();
        let two = T::from_f64(2.0).unwrap();

        for _ in 0..n_iter {
            let mut grad_a = T::zero();
            let mut grad_b = T::zero();
            let n_points_t = T::from_usize(n_points).unwrap();

            for i in 0..n_points {
                let x = xv[i];
                if x <= T::zero() {
                    continue;
                }

                let y_target = yv[i];
                let x_2b = x.powf(two * b);
                let denom = T::one() + a * x_2b;
                let pred = T::one() / denom;
                let err = pred - y_target;

                grad_a = grad_a + err * (-x_2b / (denom * denom));

                let log_x = x.ln();
                grad_b = grad_b + err * (-two * a * x_2b * log_x / (denom * denom));
            }

            // Normalise gradients and use adaptive learning rate
            grad_a = grad_a / n_points_t;
            grad_b = grad_b / n_points_t;

            let lr_a = T::from_f64(1.0).unwrap();
            let lr_b = T::from_f64(1.0).unwrap();

            a = a - lr_a * grad_a;
            b = b - lr_b * grad_b;

            a = a
                .max(T::from_f64(0.001).unwrap())
                .min(T::from_f64(10.0).unwrap());
            b = b
                .max(T::from_f64(0.1).unwrap())
                .min(T::from_f64(2.0).unwrap());
        }

        (a, b)
    }
}

impl<T: Float + FromPrimitive> TrainParametricParams<T> {
    /// Batch size and learning rate, with unset values filled in for the
    /// trainer that runs.
    ///
    /// ### Params
    ///
    /// * `gpu` - `true` for the burn trainer, `false` for the faer CPU trainer
    ///
    /// ### Returns
    ///
    /// `(batch_size, lr)`.
    pub(crate) fn resolve_batch_lr(&self, gpu: bool) -> (usize, T) {
        let (batch, lr) = if gpu {
            (GPU_BATCH_SIZE, GPU_LR)
        } else {
            (CPU_BATCH_SIZE, CPU_LR)
        };
        (
            self.batch_size.unwrap_or(batch),
            self.lr.unwrap_or_else(|| T::from_f64(lr).unwrap()),
        )
    }
}

impl<T> Default for TrainParametricParams<T>
where
    T: Float + FromPrimitive + Element,
{
    fn default() -> Self {
        TrainParametricParams::default_2d()
    }
}

/////////////
// Helpers //
/////////////

/// Data to tensor
///
/// ### Params
///
/// * `data` - The data to transform to the tensor
/// * `device` - The device on which to store the tensor
///
/// ### Returns
///
/// Tensor of the data
pub fn data_to_tensor<T>(data: MatRef<T>, device: &Device) -> Tensor<2>
where
    T: Element + Float + FromPrimitive,
{
    let n_samples = data.nrows();
    let n_features = data.ncols();
    let data_flat: Vec<T> = (0..n_samples)
        .flat_map(|i| (0..n_features).map(move |j| data[(i, j)]))
        .collect();

    Tensor::<2>::from_data(TensorData::new(data_flat, [n_samples, n_features]), device)
}

//////////////
// Training //
//////////////

/// Training loop for parametric UMAP
///
/// On `Device::flex()` the network trains on the faer CPU trainer, which runs
/// this model several times faster than burn's CPU backends, and its weights
/// are loaded into the burn model afterwards. Every other device trains with
/// burn's autodiff. Unset batch size and learning rate default per trainer,
/// see [`TrainParametricParams::batch_size`] and [`TrainParametricParams::lr`].
///
/// ### Params
///
/// * `data` - The underlying data.
/// * `graph_data` - The graph data.
/// * `model_config` - The model configuration.
/// * `train_params` - The training parameters for the parametric UMAP
/// * `device` - The device on which to train the model on
/// * `seed` - Seed for reproducibility.
/// * `verbosity` - Epoch lines print at normal verbosity and above.
///
/// ### Returns
///
/// A tuple of `(embedding, trained model)`
pub fn train_parametric_umap<T>(
    data: MatRef<T>,
    graph_data: CoordinateList<T>,
    model_config: &UmapMlpConfig,
    train_params: &TrainParametricParams<T>,
    device: &Device,
    seed: usize,
    verbosity: Verbosity,
) -> (Vec<Vec<T>>, TrainedUmapModel<T>)
where
    T: ManifoldsFloat + Element,
{
    if *device == Device::flex() {
        let mut dims = vec![model_config.input_size];
        dims.extend(&model_config.hidden_sizes);
        dims.push(model_config.output_size);
        let (embd, mlp) =
            train_parametric_umap_cpu(data, &graph_data, &dims, train_params, seed, verbosity);
        let model = UmapMlp::from_dense_layers(model_config, mlp.dense_layers(), device);
        return (
            embd,
            TrainedUmapModel::new(model, model_config.clone(), device.clone()),
        );
    }

    // `backward()` needs an autodiff device; a no-op if the caller passed one.
    let device = &device.clone().autodiff();
    let n_samples = data.nrows();

    let tensor_data: Tensor<2> = data_to_tensor(data, device);
    let sampler = EdgeSampler::new(&graph_data);
    let neg_rate = train_params.neg_sample_rate;

    if verbosity.normal_verbosity() {
        println!(" Training on {} positive edges ...", sampler.n_edges());
    }

    let mut rng = StdRng::seed_from_u64(seed as u64);
    let mut epoch_edges: Vec<u32> = Vec::with_capacity(sampler.n_edges());
    let (batch_size, lr) = train_params.resolve_batch_lr(true);
    let lr = ToPrimitive::to_f64(&lr).unwrap();
    let mut rows: Vec<u32> = Vec::with_capacity(batch_size * (2 + neg_rate));

    let mut model: UmapMlp = model_config.init(device);
    let mut optim = AdamConfig::new().init();

    let use_correlation = train_params.corr_weight > T::zero();

    for epoch in 0..train_params.n_epochs {
        let should_log = verbosity.normal_verbosity()
            && ((epoch + 1) % 50 == 0 || epoch + 1 == train_params.n_epochs);

        let mut total_loss = 0.0;
        let mut n_batches = 0;

        sampler.sample_epoch(&mut rng, &mut epoch_edges);
        for edges in epoch_edges.chunks(batch_size) {
            sampler.fill_batch(edges, neg_rate, &mut rng, &mut rows);
            let n_rows = rows.len();
            let idx = Tensor::<1, Int>::from_ints(TensorData::new(rows.clone(), [n_rows]), device);
            let feats = tensor_data.clone().select(0, idx);
            let embed = model.forward(feats.clone());

            let loss = if use_correlation {
                umap_loss_contiguous_with_correlation(
                    embed,
                    feats,
                    edges.len(),
                    neg_rate,
                    train_params.a,
                    train_params.b,
                    train_params.corr_weight,
                )
            } else {
                umap_loss_contiguous(embed, edges.len(), neg_rate, train_params.a, train_params.b)
            };

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, grads);

            // Only sync when we actually need the value
            if should_log {
                total_loss += loss.clone().into_scalar::<f64>();
                n_batches += 1;
            }
        }

        if should_log {
            println!(
                "  Epoch {}/{} | loss = {:.6}",
                epoch + 1,
                train_params.n_epochs,
                total_loss / n_batches as f64
            );
        }
    }

    // Get final embeddings
    let embeddings = model.forward(tensor_data);

    let trained_model = TrainedUmapModel::new(model, model_config.clone(), device.clone());

    // Convert to Vec<Vec<f32>> format [n_components][n_samples]
    let n_components = model_config.output_size;
    let embedding_data: Vec<T> = embeddings.into_data().try_to_vec().unwrap();

    let mut result = vec![vec![T::zero(); n_samples]; n_components];
    for i in 0..n_samples {
        for j in 0..n_components {
            result[j][i] = embedding_data[i * n_components + j];
        }
    }

    (result, trained_model)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod parametric_train_tests {
    use super::*;
    use faer::Mat;
    #[test]
    fn test_data_to_tensor_shape() {
        let data = Mat::from_fn(10, 5, |i, j| (i * 5 + j) as f32);
        let device = Device::flex();

        let tensor = data_to_tensor::<f32>(data.as_ref(), &device);

        assert_eq!(tensor.dims()[0], 10);
        assert_eq!(tensor.dims()[1], 5);
    }

    #[test]
    fn test_train_params_default() {
        let params = TrainParametricParams::<f64>::default_2d();

        assert!(params.a > 0.0);
        assert!(params.b > 0.0);
        assert!(params.n_epochs > 0);
        assert!(params.neg_sample_rate > 0);
    }

    #[test]
    fn test_resolve_batch_lr_defaults_per_trainer_and_keeps_overrides() {
        let mut params = TrainParametricParams::<f64>::default_2d();
        assert_eq!(params.resolve_batch_lr(false), (CPU_BATCH_SIZE, CPU_LR));
        assert_eq!(params.resolve_batch_lr(true), (GPU_BATCH_SIZE, GPU_LR));
        params.batch_size = Some(512);
        params.lr = Some(0.01);
        assert_eq!(params.resolve_batch_lr(false), (512, 0.01));
        assert_eq!(params.resolve_batch_lr(true), (512, 0.01));
    }

    #[test]
    fn test_train_params_from_min_dist_spread() {
        let params = TrainParametricParams::<f64>::from_min_dist_spread(
            0.1, 1.0, 0.0, None, None, None, None,
        );

        assert!(params.a > 0.0);
        assert!(params.b > 0.0);
        assert_eq!(params.corr_weight, 0.0);
    }

    #[test]
    fn test_flex_training_hands_weights_to_burn_model() {
        use approx::assert_relative_eq;
        use rand::Rng;

        let n = 40;
        let mut rng = StdRng::seed_from_u64(3);
        let data = Mat::<f32>::from_fn(n, 6, |_, _| rng.random_range(-1.0..1.0));
        let (mut row_indices, mut col_indices) = (Vec::new(), Vec::new());
        for i in 0..n {
            let j = (i + 1) % n;
            row_indices.extend([i, j]);
            col_indices.extend([j, i]);
        }
        let graph = CoordinateList {
            row_indices,
            col_indices,
            values: vec![1.0; 2 * n],
            n_samples: n,
        };
        let config = UmapMlpConfig::from_params(6, vec![16, 8], 2);
        let mut params = TrainParametricParams::<f32>::default_2d();
        params.n_epochs = 3;
        params.batch_size = Some(16);

        let device = Device::flex();
        let (embd, model) = train_parametric_umap(
            data.as_ref(),
            graph,
            &config,
            &params,
            &device,
            1,
            Verbosity::Quiet,
        );
        let reloaded =
            TrainedUmapModel::<f32>::from_bytes(&model.to_bytes().unwrap(), device).unwrap();
        for pred in [
            model.predict(data.as_ref()),
            reloaded.predict(data.as_ref()),
        ] {
            for d in 0..2 {
                for i in 0..n {
                    assert_relative_eq!(
                        pred[d][i],
                        embd[d][i],
                        epsilon = 1e-5,
                        max_relative = 1e-4
                    );
                }
            }
        }
    }
}
