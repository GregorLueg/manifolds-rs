//! Losses of the burn parametric UMAP trainer.

use burn::prelude::*;
use num_traits::{Float, ToPrimitive};

////////////
// Losses //
////////////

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
/// The targets are implicit in the layout, so every point is forwarded once
/// and the sources of the negative pairs are broadcast in the 2-D output
/// rather than re-forwarded.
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

///////////
// Tests //
///////////

#[cfg(test)]
mod dataset_tests {
    use super::*;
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
}
