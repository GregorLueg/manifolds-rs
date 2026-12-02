//! Dataset generation prior to training of the parametric UMAP

use burn::{
    data::dataset::{Dataset, DatasetError},
    prelude::*,
    tensor::{Element, Int},
};
use num_traits::{Float, FromPrimitive, ToPrimitive};

////////////
// Losses //
////////////

/// Compute UMAP loss for a batch
///
/// ### Params
///
/// * `src_embed` - Source node embeddings [batch_size, n_components]
/// * `dst_embed` - Destination node embeddings [batch_size, n_components]
/// * `targets` - Target values (1.0 for edges in graph, 0.0 for negatives)
/// * `a` - Curve parameter for attractive force (typically ~1.5 for 2D)
/// * `b` - Curve parameter for repulsive force (typically ~0.9 for 2D)
///
/// ### Returns
///
/// Binary cross-entropy loss between predicted and target probabilities
pub fn umap_loss<T>(
    src_embed: Tensor<2>,
    dst_embed: Tensor<2>,
    targets: Tensor<1>,
    a: T,
    b: T,
) -> Tensor<1>
where
    T: Float + FromPrimitive + Element,
{
    // compute squared distances
    let diff: Tensor<2> = src_embed - dst_embed;
    let dist_sq: Tensor<1> = diff.clone().powf_scalar(2.0).sum_dim(1).squeeze_dims(&[1]);

    let epsilon = T::from_f32(1e-6).unwrap();
    let dist_sq_safe = dist_sq + Tensor::from_floats([epsilon], &diff.device());

    // UMAP probability: 1 / (1 + a * dist^(2b))
    let a_tensor: Tensor<1> = Tensor::from_floats([a], &diff.device());
    let power: Tensor<1> = dist_sq_safe.powf_scalar(b);
    let qs: Tensor<1> = (Tensor::ones_like(&power) + a_tensor * power).powf_scalar(-1.0);

    // binary cross-entropy: -[t*log(q) + (1-t)*log(1-q)]
    let eps = 1e-7;
    let qs_clamp: Tensor<1> = qs.clamp(eps, 1.0 - eps);
    let log_qs: Tensor<1> = qs_clamp.clone().log();
    let log_one_minus_qs: Tensor<1> = (Tensor::ones_like(&qs_clamp) - qs_clamp).log();

    let bce: Tensor<1> =
        -(targets.clone() * log_qs + (Tensor::ones_like(&targets) - targets) * log_one_minus_qs);

    bce.mean()
}

/// Compute negative Pearson correlation between input and embedding distances
///
/// Encourages embedding distances to correlate with original space distances.
///
/// ### Params
///
/// * `x_dist` - Distances in original space `[batch_size]`
/// * `z_dist` - Distances in embedding space `[batch_size]`
///
/// ### Returns
///
/// Negative correlation (to minimise during training)
pub fn correlation_loss(x_dist: Tensor<1>, z_dist: Tensor<1>) -> Tensor<1> {
    let epsilon = 1e-8; // Small constant to prevent division by zero

    let x_mean = x_dist.clone().mean();
    let z_mean = z_dist.clone().mean();

    let x_centered = x_dist - x_mean;
    let z_centered = z_dist - z_mean;

    let numerator = (x_centered.clone() * z_centered.clone()).mean();

    let x_var = x_centered.powf_scalar(2.0).mean();
    let z_var = z_centered.powf_scalar(2.0).mean();

    let x_std = (x_var + epsilon).sqrt();
    let z_std = (z_var + epsilon).sqrt();

    let correlation = numerator / (x_std * z_std + epsilon);

    -correlation
}

/// Full UMAP loss with correlation regularisation
///
/// Combines standard UMAP loss with a correlation-based regularisation term
/// that encourages embedding distances to correlate with original space
/// distances.
///
/// ### Params
///
/// * `src_embed` - Source node embeddings [batch_size, n_components]
/// * `dst_embed` - Destination node embeddings [batch_size, n_components]
/// * `src_orig` - Original high-dimensional data [batch_size, n_features]
/// * `dst_orig` - Original high-dimensional data for destination nodes
///   [batch_size, n_features]
/// * `targets` - Target values (1.0 for edges in graph, 0.0 for negatives)
/// * `a` - Curve parameter for attractive force (typically ~1.5 for 2D)
/// * `b` - Curve parameter for repulsive force (typically ~0.9 for 2D)
/// * `correlation_weight` - Weight for correlation regularisation term
///
/// ### Returns
///
/// Combined loss: UMAP BCE loss + correlation_weight * correlation_loss
#[allow(clippy::too_many_arguments)]
pub fn umap_loss_with_correlation<T>(
    src_embed: Tensor<2>,
    dst_embed: Tensor<2>,
    src_orig: Tensor<2>, // original high-dim data
    dst_orig: Tensor<2>,
    targets: Tensor<1>,
    a: T,
    b: T,
    correlation_weight: T,
) -> Tensor<1>
where
    T: Float + FromPrimitive + Element,
{
    let eps = 1e-8;

    let umap = umap_loss(src_embed.clone(), dst_embed.clone(), targets, a, b);

    // Distances in embedding space
    let z_diff = src_embed - dst_embed;
    let z_dist = (z_diff.powf_scalar(2.0).sum_dim(1).squeeze_dims(&[1]) + eps).sqrt();

    // Distances in original space
    let x_diff = src_orig - dst_orig;
    let x_dist = (x_diff.powf_scalar(2.0).sum_dim(1).squeeze_dims(&[1]) + eps).sqrt();

    let corr = correlation_loss(x_dist, z_dist);

    umap.clone() + Tensor::from_floats([correlation_weight], &umap.device()) * corr
}

/// Offset added to squared embedding distances before the power, keeping the
/// gradient of `d^(2b)` finite at `d = 0`.
const DIST_SQ_EPS: f64 = 1e-6;

/// Clamp on the UMAP similarity before the logarithms of the cross-entropy.
const Q_CLAMP: f64 = 1e-7;

/// Squared distances of the positive and negative pairs of a contiguous batch.
///
/// ### Params
///
/// * `y` - Rows `[src (n_pos); dst (n_pos); neg (n_pos * neg_rate)]`, the
///   negatives of source `i` at `2 * n_pos + i * neg_rate ..`
/// * `n_pos` - Number of positive edges in the batch
/// * `neg_rate` - Negatives per positive edge
///
/// ### Returns
///
/// `(pos, neg)` squared distances, shapes `[n_pos]` and `[n_pos * neg_rate]`.
fn contiguous_pair_dist_sq(y: Tensor<2>, n_pos: usize, neg_rate: usize) -> (Tensor<1>, Tensor<1>) {
    let d = y.dims()[1];
    let src = y.clone().narrow(0, 0, n_pos);
    let dst = y.clone().narrow(0, n_pos, n_pos);
    let neg: Tensor<3> = y
        .narrow(0, 2 * n_pos, n_pos * neg_rate)
        .reshape([n_pos, neg_rate, d]);
    let src_b: Tensor<3> = src
        .clone()
        .unsqueeze_dim::<3>(1)
        .expand([n_pos, neg_rate, d]);

    let pos = (src - dst).powf_scalar(2.0).sum_dim(1).flatten::<1>(0, 1);
    let neg = (src_b - neg).powf_scalar(2.0).sum_dim(2).flatten::<1>(0, 2);
    (pos, neg)
}

/// UMAP cross-entropy for a contiguous batch.
///
/// Same loss as [`umap_loss`], but the targets are implicit in the layout, so
/// every point is forwarded once and the sources of the negative pairs are
/// broadcast in the 2-D output rather than re-forwarded.
///
/// ### Params
///
/// * `y` - Embeddings of the batch rows, `[src; dst; neg]` (see
///   `contiguous_pair_dist_sq`)
/// * `n_pos` - Number of positive edges in the batch
/// * `neg_rate` - Negatives per positive edge
/// * `a` - Curve parameter for attractive force
/// * `b` - Curve parameter for repulsive force
///
/// ### Returns
///
/// Mean binary cross-entropy over all `n_pos * (1 + neg_rate)` pairs.
pub fn umap_loss_contiguous<T>(y: Tensor<2>, n_pos: usize, neg_rate: usize, a: T, b: T) -> Tensor<1>
where
    T: Float + ToPrimitive,
{
    let (pos, neg) = contiguous_pair_dist_sq(y, n_pos, neg_rate);
    let a = a.to_f64().unwrap();
    let b = b.to_f64().unwrap();
    let q = |d2: Tensor<1>| {
        ((d2 + DIST_SQ_EPS).powf_scalar(b) * a + 1.0)
            .recip()
            .clamp(Q_CLAMP, 1.0 - Q_CLAMP)
    };

    let attr = q(pos).log().sum();
    let rep = (-q(neg) + 1.0).log().sum();
    -(attr + rep) / (n_pos * (1 + neg_rate)) as f64
}

/// UMAP cross-entropy plus the correlation term for a contiguous batch.
///
/// ### Params
///
/// * `y` - Embeddings of the batch rows, `[src; dst; neg]`
/// * `x` - Input rows of the batch in the same order
/// * `n_pos` - Number of positive edges in the batch
/// * `neg_rate` - Negatives per positive edge
/// * `a` - Curve parameter for attractive force
/// * `b` - Curve parameter for repulsive force
/// * `correlation_weight` - Weight of the negative Pearson correlation between
///   input and embedding distances, over all pairs
///
/// ### Returns
///
/// `umap_loss_contiguous + correlation_weight * correlation_loss`.
pub fn umap_loss_contiguous_with_correlation<T>(
    y: Tensor<2>,
    x: Tensor<2>,
    n_pos: usize,
    neg_rate: usize,
    a: T,
    b: T,
    correlation_weight: T,
) -> Tensor<1>
where
    T: Float + ToPrimitive,
{
    let eps = 1e-8;
    let umap = umap_loss_contiguous(y.clone(), n_pos, neg_rate, a, b);
    let dist = |t: Tensor<2>| {
        let (pos, neg) = contiguous_pair_dist_sq(t, n_pos, neg_rate);
        (Tensor::cat(vec![pos, neg], 0) + eps).sqrt()
    };
    let corr = correlation_loss(dist(x), dist(y));
    umap + corr * correlation_weight.to_f64().unwrap()
}

//////////////
// Data set //
//////////////

/// Batch for UMAP edge training
#[derive(Clone, Debug)]
pub struct UmapBatch {
    /// Source node tensor
    pub src_indices: Tensor<1, Int>,
    /// Target node tensor
    pub dst_indices: Tensor<1, Int>,
    /// Type of edge: `1.0` for positive edge, `0.0` for negative edge
    pub targets: Tensor<1>,
}

/// UmapEdgeDataset
pub struct UmapEdgeDataset {
    /// Vector of edges with `(src, dst, target)`
    pub edges: Vec<(usize, usize, f32)>,
}

impl Dataset<(usize, usize, f32)> for UmapEdgeDataset {
    /// Get the indices and the targets
    ///
    /// ### Params
    ///
    /// * `index` - Index of the data
    ///
    /// ### Returns
    ///
    /// Tuple of `(src, dst, target)`. Panics when `index` is out of bounds, as
    /// burn's `Dataset` contract requires.
    fn get(&self, index: usize) -> Result<(usize, usize, f32), DatasetError> {
        Ok(self.edges[index])
    }

    /// Get the total data set size
    ///
    /// ### Returns
    ///
    /// Get the number of edges
    fn len(&self) -> usize {
        self.edges.len()
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod dataset_tests {
    use super::*;
    #[test]
    fn test_umap_loss_shape() {
        let device = Device::flex();

        let src = Tensor::<2>::from_floats([[0.0, 0.0], [1.0, 1.0]], &device);
        let dst = Tensor::<2>::from_floats([[0.1, 0.1], [1.1, 1.1]], &device);
        let targets = Tensor::<1>::from_floats([1.0, 0.0], &device);

        let loss = umap_loss(src, dst, targets, 1.5f32, 0.9f32);

        assert_eq!(loss.dims().len(), 1);
        assert_eq!(loss.dims()[0], 1);
    }

    #[test]
    fn test_umap_loss_is_finite() {
        let device = Device::flex();

        let src = Tensor::<2>::random(
            [10, 5],
            burn::tensor::Distribution::Uniform(-1.0, 1.0),
            &device,
        );
        let dst = Tensor::<2>::random(
            [10, 5],
            burn::tensor::Distribution::Uniform(-1.0, 1.0),
            &device,
        );
        let targets = Tensor::<1>::from_floats([1.0; 10], &device);

        let loss = umap_loss(src, dst, targets, 1.5f32, 0.9f32);
        let loss_val: f32 = loss.into_scalar::<f32>();

        assert!(loss_val.is_finite(), "Loss should be finite");
        assert!(loss_val >= 0.0, "Loss should be non-negative");
    }

    #[test]
    fn test_umap_loss_identical_embeddings() {
        let device = Device::flex();

        let src = Tensor::<2>::from_floats([[1.0, 2.0]], &device);
        let dst = Tensor::<2>::from_floats([[1.0, 2.0]], &device);
        let targets = Tensor::<1>::from_floats([1.0], &device);

        let loss = umap_loss(src, dst, targets, 1.5f32, 0.9f32);
        let loss_val: f32 = loss.into_scalar::<f32>();

        // Identical points with target=1.0 should have low loss
        assert!(
            loss_val < 0.1,
            "Loss for identical positive pair should be small"
        );
    }

    #[test]
    fn test_umap_loss_distant_embeddings() {
        let device = Device::flex();

        let src = Tensor::<2>::from_floats([[0.0, 0.0]], &device);
        let dst = Tensor::<2>::from_floats([[10.0, 10.0]], &device);
        let targets = Tensor::<1>::from_floats([0.0], &device);

        let loss = umap_loss(src, dst, targets, 1.5f32, 0.9f32);
        let loss_val: f32 = loss.into_scalar::<f32>();

        // Distant points with target=0.0 should have low loss
        assert!(
            loss_val < 0.5,
            "Loss for distant negative pair should be reasonable"
        );
    }

    #[test]
    fn test_correlation_loss_shape() {
        let device = Device::flex();

        let x_dist = Tensor::<1>::from_floats([1.0, 2.0, 3.0], &device);
        let z_dist = Tensor::<1>::from_floats([1.1, 2.1, 3.1], &device);

        let loss = correlation_loss(x_dist, z_dist);

        assert_eq!(loss.dims().len(), 1);
        assert_eq!(loss.dims()[0], 1);
    }

    #[test]
    fn test_correlation_loss_perfect_correlation() {
        let device = Device::flex();

        let x_dist = Tensor::<1>::from_floats([1.0, 2.0, 3.0, 4.0], &device);
        let z_dist = Tensor::<1>::from_floats([2.0, 4.0, 6.0, 8.0], &device);

        let loss = correlation_loss(x_dist, z_dist);
        let loss_val: f32 = loss.into_scalar::<f32>();

        // Perfect correlation should give loss close to -1.0
        assert!(
            loss_val < -0.99,
            "Perfect correlation should give loss ~-1.0, got {}",
            loss_val
        );
    }

    #[test]
    fn test_correlation_loss_no_correlation() {
        let device = Device::flex();

        let x_dist = Tensor::<1>::from_floats([1.0, 2.0, 3.0, 4.0], &device);
        let z_dist = Tensor::<1>::from_floats([4.0, 3.0, 2.0, 1.0], &device);

        let loss = correlation_loss(x_dist, z_dist);
        let loss_val: f32 = loss.into_scalar::<f32>();

        // Negative correlation should give positive loss
        assert!(
            loss_val > 0.99,
            "Negative correlation should give positive loss, got {}",
            loss_val
        );
    }

    #[test]
    fn test_umap_loss_with_correlation_shape() {
        let device = Device::flex();

        let src_embed = Tensor::<2>::from_floats([[0.0, 0.0], [1.0, 1.0]], &device);
        let dst_embed = Tensor::<2>::from_floats([[0.1, 0.1], [1.1, 1.1]], &device);
        let src_orig = Tensor::<2>::from_floats([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], &device);
        let dst_orig = Tensor::<2>::from_floats([[0.1, 0.1, 0.1], [1.1, 1.1, 1.1]], &device);
        let targets = Tensor::<1>::from_floats([1.0, 0.0], &device);

        let loss = umap_loss_with_correlation(
            src_embed, dst_embed, src_orig, dst_orig, targets, 1.5f32, 0.9f32, 0.1f32,
        );

        assert_eq!(loss.dims().len(), 1);
        assert_eq!(loss.dims()[0], 1);
    }

    #[test]
    fn test_umap_loss_with_correlation_is_finite() {
        let device = Device::flex();

        let src_embed = Tensor::<2>::random(
            [10, 2],
            burn::tensor::Distribution::Uniform(-1.0, 1.0),
            &device,
        );
        let dst_embed = Tensor::<2>::random(
            [10, 2],
            burn::tensor::Distribution::Uniform(-1.0, 1.0),
            &device,
        );
        let src_orig = Tensor::<2>::random(
            [10, 5],
            burn::tensor::Distribution::Uniform(-1.0, 1.0),
            &device,
        );
        let dst_orig = Tensor::<2>::random(
            [10, 5],
            burn::tensor::Distribution::Uniform(-1.0, 1.0),
            &device,
        );
        let targets = Tensor::<1>::from_floats([1.0; 10], &device);

        let loss = umap_loss_with_correlation(
            src_embed, dst_embed, src_orig, dst_orig, targets, 1.5f32, 0.9f32, 0.5f32,
        );
        let loss_val: f32 = loss.into_scalar::<f32>();

        assert!(loss_val.is_finite(), "Loss should be finite");
        assert!(loss_val >= 0.0, "Loss should be non-negative");
    }

    #[test]
    fn test_umap_edge_dataset_get() {
        let edges = vec![(0, 1, 1.0), (2, 3, 0.5), (4, 5, 1.0)];
        let dataset = UmapEdgeDataset { edges };

        assert_eq!(dataset.get(0).unwrap(), (0, 1, 1.0));
        assert_eq!(dataset.get(1).unwrap(), (2, 3, 0.5));
        assert_eq!(dataset.get(2).unwrap(), (4, 5, 1.0));
    }

    #[test]
    #[should_panic]
    fn test_umap_edge_dataset_get_out_of_bounds_panics() {
        let dataset = UmapEdgeDataset {
            edges: vec![(0, 1, 1.0)],
        };
        let _ = dataset.get(1);
    }

    #[test]
    fn test_umap_edge_dataset_len() {
        let edges = vec![(0, 1, 1.0), (2, 3, 0.5)];
        let dataset = UmapEdgeDataset { edges };

        assert_eq!(dataset.len(), 2);
    }

    #[test]
    fn test_umap_edge_dataset_empty() {
        let dataset = UmapEdgeDataset { edges: vec![] };

        assert_eq!(dataset.len(), 0);
    }
}
