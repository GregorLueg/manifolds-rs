//! Parametric UMAP on the CPU with a hand-written MLP on faer.
//!
//! burn's CPU backends run the small, tall GEMMs of this model several times
//! slower than faer, so the CPU path skips the autodiff framework: the loss
//! gradient is taken in closed form in the embedding, and the MLP backward is
//! two GEMMs per layer. Rows of a batch are split into one block per thread;
//! each block runs sequential faer GEMMs and keeps its own weight gradient,
//! summed at the end of the step.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::data::structures::CoordinateList;
use crate::parametric::parametric_train::TrainParametricParams;
use crate::parametric::sampling::EdgeSampler;
use crate::prelude::Verbosity;
use crate::training::{BETA1, BETA2, EPS};
use crate::utils::traits::ManifoldsFloat;

/// Negative slope of the leaky ReLU, as in the burn model.
const LEAKY_SLOPE: f64 = 0.1;

/// Offset added to squared embedding distances before the power, as in the
/// burn loss.
const DIST_SQ_EPS: f64 = 1e-6;

/// Clamp on the UMAP similarity, as in the burn loss. The gradient is zero
/// where the clamp is active.
const Q_CLAMP: f64 = 1e-7;

/// Offset inside the square roots and the denominator of the correlation
/// term, as in the burn loss.
const CORR_EPS: f64 = 1e-8;

/// Rows per block below which a batch is not split further. Keeps the per
/// block GEMMs from becoming too short to amortise their setup.
const MIN_BLOCK_ROWS: usize = 256;

/////////
// MLP //
/////////

/// Fully connected network with leaky ReLU between layers and none after the
/// last one.
#[derive(Clone, Debug)]
pub struct CpuMlp<T> {
    /// Layer widths, input first, output last
    dims: Vec<usize>,
    /// All parameters, per layer the weight (`in x out`, column-major) then the
    /// bias (`out`)
    params: Vec<T>,
}

impl<T: ManifoldsFloat> CpuMlp<T> {
    /// Initialise with uniform weights and biases in `[-1/sqrt(fan_in),
    /// 1/sqrt(fan_in)]`, the default of burn's and torch's linear layers.
    ///
    /// ### Params
    ///
    /// * `dims` - Layer widths, input first, output last
    /// * `seed` - Seed for the initialisation
    ///
    /// ### Returns
    ///
    /// The initialised network.
    pub fn new(dims: &[usize], seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut params = Vec::new();
        for w in dims.windows(2) {
            let bound = 1.0 / (w[0] as f64).sqrt();
            for _ in 0..(w[0] * w[1] + w[1]) {
                params.push(T::from_f64(rng.random_range(-bound..bound)).unwrap());
            }
        }
        Self {
            dims: dims.to_vec(),
            params,
        }
    }

    /// Number of layers.
    ///
    /// ### Returns
    ///
    /// `dims.len() - 1`.
    fn n_layers(&self) -> usize {
        self.dims.len() - 1
    }

    /// Offsets of layer `l` in the flat parameter buffer.
    ///
    /// ### Params
    ///
    /// * `l` - Layer index
    ///
    /// ### Returns
    ///
    /// `(weight offset, bias offset, bias end)`.
    fn offsets(&self, l: usize) -> (usize, usize, usize) {
        let w_off: usize = self
            .dims
            .windows(2)
            .take(l)
            .map(|w| w[0] * w[1] + w[1])
            .sum();
        let b_off = w_off + self.dims[l] * self.dims[l + 1];
        (w_off, b_off, b_off + self.dims[l + 1])
    }

    /// Weight and bias of layer `l`.
    ///
    /// ### Params
    ///
    /// * `l` - Layer index
    ///
    /// ### Returns
    ///
    /// The `in x out` weight and the bias.
    fn layer(&self, l: usize) -> (MatRef<'_, T>, &[T]) {
        let (w, b, e) = self.offsets(l);
        let w = MatRef::from_column_major_slice(&self.params[w..b], self.dims[l], self.dims[l + 1]);
        (w, &self.params[b..e])
    }

    /// Forward pass of one block of rows, keeping every layer's output.
    ///
    /// ### Params
    ///
    /// * `x` - Input rows
    /// * `acts` - Filled with the output of each layer (post-activation for
    ///   hidden layers)
    fn forward_block(&self, x: MatRef<'_, T>, acts: &mut Vec<Mat<T>>) {
        let slope = T::from_f64(LEAKY_SLOPE).unwrap();
        acts.clear();
        for l in 0..self.n_layers() {
            let (w, b) = self.layer(l);
            let mut z = Mat::<T>::zeros(x.nrows(), w.ncols());
            let input = if l == 0 { x } else { acts[l - 1].as_ref() };
            matmul(z.as_mut(), Accum::Replace, input, w, T::one(), Par::Seq);
            let hidden = l + 1 < self.n_layers();
            for (j, &bj) in b.iter().enumerate() {
                for v in z.col_mut(j).iter_mut() {
                    *v += bj;
                    if hidden && *v < T::zero() {
                        *v *= slope;
                    }
                }
            }
            acts.push(z);
        }
    }

    /// Backward pass of one block, adding the parameter gradient to `grad`.
    ///
    /// The leaky ReLU keeps the sign, so its derivative is read off the stored
    /// post-activation output.
    ///
    /// ### Params
    ///
    /// * `x` - Input rows of the block
    /// * `acts` - Layer outputs from `forward_block`
    /// * `dy` - Gradient of the loss w.r.t. the block's output rows
    /// * `grad` - Flat gradient buffer, same layout as the parameters
    fn backward_block(&self, x: MatRef<'_, T>, acts: &[Mat<T>], dy: MatRef<'_, T>, grad: &mut [T]) {
        let slope = T::from_f64(LEAKY_SLOPE).unwrap();
        let mut dz = dy.to_owned();
        for l in (0..self.n_layers()).rev() {
            let (w_off, b_off, b_end) = self.offsets(l);
            let (n_in, n_out) = (self.dims[l], self.dims[l + 1]);
            let input = if l == 0 { x } else { acts[l - 1].as_ref() };

            let (g_w, g_b) = grad[w_off..b_end].split_at_mut(b_off - w_off);
            let g_w = MatMut::from_column_major_slice_mut(g_w, n_in, n_out);
            matmul(
                g_w,
                Accum::Add,
                input.transpose(),
                dz.as_ref(),
                T::one(),
                Par::Seq,
            );
            for (j, gb) in g_b.iter_mut().enumerate() {
                *gb += dz.col(j).iter().copied().sum::<T>();
            }

            if l > 0 {
                let (w, _) = self.layer(l);
                let mut d_in = Mat::<T>::zeros(dz.nrows(), n_in);
                matmul(
                    d_in.as_mut(),
                    Accum::Replace,
                    dz.as_ref(),
                    w.transpose(),
                    T::one(),
                    Par::Seq,
                );
                for j in 0..n_in {
                    for (g, &a) in d_in.col_mut(j).iter_mut().zip(acts[l - 1].col(j).iter()) {
                        if a < T::zero() {
                            *g *= slope;
                        }
                    }
                }
                dz = d_in;
            }
        }
    }

    /// Weights and biases per layer, weights row-major `in x out` as burn's
    /// `Linear` stores them.
    ///
    /// ### Returns
    ///
    /// `(weight, bias)` per layer.
    pub fn dense_layers(&self) -> Vec<(Vec<T>, Vec<T>)> {
        (0..self.n_layers())
            .map(|l| {
                let (w, b) = self.layer(l);
                let w_rm = (0..w.nrows())
                    .flat_map(|i| w.row(i).iter().copied().collect::<Vec<_>>())
                    .collect();
                (w_rm, b.to_vec())
            })
            .collect()
    }

    /// Embed data with the trained network.
    ///
    /// ### Params
    ///
    /// * `x` - Input rows, `n x dims[0]`
    ///
    /// ### Returns
    ///
    /// Embedding as `[n_components][n_samples]`.
    pub fn predict(&self, x: MatRef<'_, T>) -> Vec<Vec<T>> {
        let n = x.nrows();
        let n_out = *self.dims.last().unwrap();
        let blocks = row_blocks(n);
        let outs: Vec<Mat<T>> = blocks
            .par_iter()
            .map(|&(r0, r1)| {
                let mut acts = Vec::new();
                self.forward_block(x.subrows(r0, r1 - r0), &mut acts);
                acts.pop().unwrap()
            })
            .collect();
        let mut res = vec![vec![T::zero(); n]; n_out];
        for (&(r0, _), y) in blocks.iter().zip(&outs) {
            for (j, col) in res.iter_mut().enumerate() {
                for (i, v) in y.col(j).iter().enumerate() {
                    col[r0 + i] = *v;
                }
            }
        }
        res
    }
}

/////////////
// Helpers //
/////////////

/// Split `n` rows into contiguous blocks, one per thread, none shorter than
/// `MIN_BLOCK_ROWS` unless `n` itself is.
///
/// ### Params
///
/// * `n` - Number of rows
///
/// ### Returns
///
/// `(start, end)` per block.
fn row_blocks(n: usize) -> Vec<(usize, usize)> {
    let n_blocks = rayon::current_num_threads()
        .min(n.div_ceil(MIN_BLOCK_ROWS))
        .max(1);
    let size = n.div_ceil(n_blocks);
    (0..n_blocks)
        .map(|b| ((b * size).min(n), ((b + 1) * size).min(n)))
        .filter(|(s, e)| e > s)
        .collect()
}

/// UMAP cross-entropy and its gradient w.r.t. the embedded batch rows.
///
/// With `s = d^2 + eps`, `p = s^b` and `q = 1 / (1 + a p)`:
/// `dL/ds = a b p q / s` for a positive pair (`L = -ln q`) and
/// `dL/ds = -a b p q^2 / (s (1 - q))` for a negative pair (`L = -ln(1 - q)`),
/// then `dL/dy_i = 2 dL/ds (y_i - y_j)` and the opposite for `y_j`. Averaged
/// over all pairs, as the burn loss is.
///
/// ### Params
///
/// * `y` - Embedded rows `[src; dst; neg]`, row-major `n_rows x n_dim`
/// * `n_dim` - Embedding dimension
/// * `n_pos` - Number of positive edges
/// * `neg_rate` - Negatives per positive edge
/// * `a` - Curve parameter
/// * `b` - Curve parameter
/// * `dy` - Filled with the gradient, same layout as `y`
///
/// ### Returns
///
/// The mean loss.
#[allow(clippy::too_many_arguments)]
fn umap_loss_grad<T: ManifoldsFloat>(
    y: &[T],
    n_dim: usize,
    n_pos: usize,
    neg_rate: usize,
    a: T,
    b: T,
    dy: &mut [T],
) -> T {
    let eps = T::from_f64(DIST_SQ_EPS).unwrap();
    let lo = T::from_f64(Q_CLAMP).unwrap();
    let hi = T::one() - lo;
    let two = T::from_f64(2.0).unwrap();
    let n_pairs = T::from_usize(n_pos * (1 + neg_rate)).unwrap();
    let ab = a * b;

    // Returns (loss, dL/ds) of one pair.
    let pair = |yi: &[T], yj: &[T], positive: bool| -> (T, T) {
        let d2: T = yi.iter().zip(yj).map(|(&u, &v)| (u - v) * (u - v)).sum();
        let s = d2 + eps;
        let p = s.powf(b);
        let q = T::one() / (T::one() + a * p);
        let qc = q.max(lo).min(hi);
        let inside = q > lo && q < hi;
        if positive {
            let g = if inside { ab * p * q / s } else { T::zero() };
            (-qc.ln(), g)
        } else {
            let g = if inside {
                -ab * p * q * q / (s * (T::one() - q))
            } else {
                T::zero()
            };
            (-(T::one() - qc).ln(), g)
        }
    };

    let (y_src, rest) = y.split_at(n_pos * n_dim);
    let (y_dst, y_neg) = rest.split_at(n_pos * n_dim);
    let (d_src, rest) = dy.split_at_mut(n_pos * n_dim);
    let (d_dst, d_neg) = rest.split_at_mut(n_pos * n_dim);
    let scale = two / n_pairs;

    let loss: T = d_src
        .par_chunks_mut(n_dim)
        .zip(d_dst.par_chunks_mut(n_dim))
        .zip(d_neg.par_chunks_mut(n_dim * neg_rate))
        .enumerate()
        .map(|(i, ((gs, gd), gn))| {
            let ys = &y_src[i * n_dim..(i + 1) * n_dim];
            let yd = &y_dst[i * n_dim..(i + 1) * n_dim];
            gs.fill(T::zero());

            let (mut loss, g) = pair(ys, yd, true);
            for k in 0..n_dim {
                let f = g * scale * (ys[k] - yd[k]);
                gs[k] += f;
                gd[k] = -f;
            }
            for (j, gnj) in gn.chunks_exact_mut(n_dim).enumerate() {
                let base = (i * neg_rate + j) * n_dim;
                let yn = &y_neg[base..base + n_dim];
                let (l, g) = pair(ys, yn, false);
                loss += l;
                for k in 0..n_dim {
                    let f = g * scale * (ys[k] - yn[k]);
                    gs[k] += f;
                    gnj[k] = -f;
                }
            }
            loss
        })
        .sum();
    loss / n_pairs
}

/// Negative Pearson correlation between input and embedding distances over
/// all pairs of a batch, added to `dy` with weight `w`.
///
/// Pair `p` joins row `n_pos + p` (its destination or negative) with the
/// source `p` for `p < n_pos`, else `(p - n_pos) / neg_rate`. With centred
/// distances `xc`, `zc`, `num = mean(xc zc)`, `sx`, `sz` the standard
/// deviations and `D = sx sz + eps`: `dcorr/dz_p = xc_p / (N D) - num sx zc_p
/// / (N sz D^2)`, using that centred values sum to zero, then `dz_p/dy_i =
/// (y_i - y_j) / z_p`.
///
/// ### Params
///
/// * `x` - Batch input rows `[src; dst; neg]`
/// * `y` - Embedded rows, row-major `n_rows x n_dim`
/// * `n_dim` - Embedding dimension
/// * `n_pos` - Number of positive edges
/// * `neg_rate` - Negatives per positive edge
/// * `w` - Weight of the term
/// * `dy` - Gradient w.r.t. `y`, added to
///
/// ### Returns
///
/// `w` times the negative correlation.
#[allow(clippy::too_many_arguments)]
fn corr_loss_grad<T: ManifoldsFloat>(
    x: MatRef<'_, T>,
    y: &[T],
    n_dim: usize,
    n_pos: usize,
    neg_rate: usize,
    w: T,
    dy: &mut [T],
) -> T {
    let eps = T::from_f64(CORR_EPS).unwrap();
    let n_pairs = n_pos * (1 + neg_rate);
    let n = T::from_usize(n_pairs).unwrap();
    let src = |p: usize| if p < n_pos { p } else { (p - n_pos) / neg_rate };

    // (input distance, embedding distance) per pair
    let dist: Vec<(T, T)> = (0..n_pairs)
        .into_par_iter()
        .map(|p| {
            let (i, j) = (src(p), n_pos + p);
            let dx: T = x
                .row(i)
                .iter()
                .zip(x.row(j).iter())
                .map(|(&u, &v)| (u - v) * (u - v))
                .sum();
            let dz: T = y[i * n_dim..(i + 1) * n_dim]
                .iter()
                .zip(&y[j * n_dim..(j + 1) * n_dim])
                .map(|(&u, &v)| (u - v) * (u - v))
                .sum();
            ((dx + eps).sqrt(), (dz + eps).sqrt())
        })
        .collect();

    let (sum_x, sum_z) = dist
        .iter()
        .fold((T::zero(), T::zero()), |(a, b), &(u, v)| (a + u, b + v));
    let (mx, mz) = (sum_x / n, sum_z / n);
    let (mut num, mut vx, mut vz) = (T::zero(), T::zero(), T::zero());
    for &(u, v) in &dist {
        let (xc, zc) = (u - mx, v - mz);
        num += xc * zc;
        vx += xc * xc;
        vz += zc * zc;
    }
    let (num, sx, sz) = (num / n, (vx / n + eps).sqrt(), (vz / n + eps).sqrt());
    let den = sx * sz + eps;

    // dL/dz_p = -w dcorr/dz_p
    let coef = |p: usize| {
        let (u, v) = dist[p];
        -w * ((u - mx) / (n * den) - num * sx * (v - mz) / (n * sz * den * den))
    };

    let (d_src, rest) = dy.split_at_mut(n_pos * n_dim);
    let (d_dst, d_neg) = rest.split_at_mut(n_pos * n_dim);
    d_src
        .par_chunks_mut(n_dim)
        .zip(d_dst.par_chunks_mut(n_dim))
        .zip(d_neg.par_chunks_mut(n_dim * neg_rate))
        .enumerate()
        .for_each(|(i, ((gs, gd), gn))| {
            let ys = &y[i * n_dim..(i + 1) * n_dim];
            let pairs = std::iter::once((i, gd)).chain(
                gn.chunks_exact_mut(n_dim)
                    .enumerate()
                    .map(|(k, g)| (n_pos + i * neg_rate + k, g)),
            );
            for (p, g_other) in pairs {
                let j = n_pos + p;
                let yo = &y[j * n_dim..(j + 1) * n_dim];
                let c = coef(p) / dist[p].1;
                for k in 0..n_dim {
                    let f = c * (ys[k] - yo[k]);
                    gs[k] += f;
                    g_other[k] -= f;
                }
            }
        });

    -w * num / den
}

/// Loss and parameter gradient for one batch.
///
/// ### Params
///
/// * `mlp` - The network
/// * `x` - Batch input rows `[src; dst; neg]`
/// * `n_pos` - Number of positive edges
/// * `neg_rate` - Negatives per positive edge
/// * `a` - Curve parameter
/// * `b` - Curve parameter
/// * `corr_weight` - Weight of the correlation term, skipped at zero
/// * `grad` - Filled with the gradient, same layout as the parameters
///
/// ### Returns
///
/// The mean loss.
#[allow(clippy::too_many_arguments)]
fn batch_loss_grad<T: ManifoldsFloat>(
    mlp: &CpuMlp<T>,
    x: MatRef<'_, T>,
    n_pos: usize,
    neg_rate: usize,
    a: T,
    b: T,
    corr_weight: T,
    grad: &mut [T],
) -> T {
    let n_rows = x.nrows();
    let n_dim = *mlp.dims.last().unwrap();
    let blocks = row_blocks(n_rows);

    let acts: Vec<Vec<Mat<T>>> = blocks
        .par_iter()
        .map(|&(r0, r1)| {
            let mut acts = Vec::with_capacity(mlp.n_layers());
            mlp.forward_block(x.subrows(r0, r1 - r0), &mut acts);
            acts
        })
        .collect();

    let mut y = vec![T::zero(); n_rows * n_dim];
    for (&(r0, _), a) in blocks.iter().zip(&acts) {
        let out = a.last().unwrap();
        for i in 0..out.nrows() {
            for k in 0..n_dim {
                y[(r0 + i) * n_dim + k] = out[(i, k)];
            }
        }
    }
    let mut dy = vec![T::zero(); n_rows * n_dim];
    let mut loss = umap_loss_grad(&y, n_dim, n_pos, neg_rate, a, b, &mut dy);
    if corr_weight > T::zero() {
        loss += corr_loss_grad(x, &y, n_dim, n_pos, neg_rate, corr_weight, &mut dy);
    }

    let n_params = mlp.params.len();
    let total = blocks
        .par_iter()
        .zip(acts.par_iter())
        .map(|(&(r0, r1), a)| {
            let mut g = vec![T::zero(); n_params];
            let dy_block =
                MatRef::from_row_major_slice(&dy[r0 * n_dim..r1 * n_dim], r1 - r0, n_dim);
            mlp.backward_block(x.subrows(r0, r1 - r0), a, dy_block, &mut g);
            g
        })
        .reduce(
            || vec![T::zero(); n_params],
            |mut acc, g| {
                acc.iter_mut().zip(&g).for_each(|(s, &v)| *s += v);
                acc
            },
        );
    grad.copy_from_slice(&total);
    loss
}

//////////////
// Training //
//////////////

/// Train parametric UMAP on the CPU with the faer MLP.
///
/// Same sampling, batch layout and loss as the burn trainer: edges kept per
/// epoch with probability `w / w_max`, `neg_sample_rate` uniform negatives per
/// positive edge, mean cross-entropy, Adam.
///
/// ### Params
///
/// * `data` - Input data, samples x features
/// * `graph` - The UMAP graph
/// * `dims` - Layer widths, input first, output last
/// * `train_params` - Training parameters
/// * `seed` - Seed for initialisation and sampling
/// * `verbosity` - Epoch lines print at normal verbosity and above
///
/// ### Returns
///
/// `(embedding as [n_components][n_samples], trained network)`.
pub fn train_parametric_umap_cpu<T: ManifoldsFloat>(
    data: MatRef<'_, T>,
    graph: &CoordinateList<T>,
    dims: &[usize],
    train_params: &TrainParametricParams<T>,
    seed: usize,
    verbosity: Verbosity,
) -> (Vec<Vec<T>>, CpuMlp<T>) {
    let n_features = data.ncols();
    let neg_rate = train_params.neg_sample_rate;
    let sampler = EdgeSampler::new(graph);
    let mut rng = StdRng::seed_from_u64(seed as u64);
    let mut mlp = CpuMlp::<T>::new(dims, seed as u64 ^ 0x9e37_79b9);

    // Row-major copy, so gathering a batch row is one contiguous copy.
    let x_rm: Vec<T> = (0..data.nrows())
        .flat_map(|i| (0..n_features).map(move |j| data[(i, j)]))
        .collect();

    let n_params = mlp.params.len();
    let (mut m, mut v, mut grad) = (
        vec![T::zero(); n_params],
        vec![T::zero(); n_params],
        vec![T::zero(); n_params],
    );
    let (beta1, beta2, eps) = (
        T::from_f64(BETA1).unwrap(),
        T::from_f64(BETA2).unwrap(),
        T::from_f64(EPS).unwrap(),
    );
    let (mut beta1_t, mut beta2_t) = (T::one(), T::one());

    let (batch_size, lr) = train_params.resolve_batch_lr(false);
    let mut epoch_edges = Vec::with_capacity(sampler.n_edges());
    let mut rows = Vec::new();
    let mut xb: Vec<T> = Vec::new();

    for epoch in 0..train_params.n_epochs {
        let should_log = verbosity.normal_verbosity()
            && ((epoch + 1) % 50 == 0 || epoch + 1 == train_params.n_epochs);
        let (mut total_loss, mut n_batches) = (0.0, 0usize);

        sampler.sample_epoch(&mut rng, &mut epoch_edges);
        for edges in epoch_edges.chunks(batch_size) {
            sampler.fill_batch(edges, neg_rate, &mut rng, &mut rows);
            xb.resize(rows.len() * n_features, T::zero());
            xb.par_chunks_mut(n_features)
                .zip(rows.par_iter())
                .for_each(|(dst, &r)| {
                    let r = r as usize;
                    dst.copy_from_slice(&x_rm[r * n_features..(r + 1) * n_features]);
                });
            let x = MatRef::from_row_major_slice(&xb, rows.len(), n_features);

            let loss = batch_loss_grad(
                &mlp,
                x,
                edges.len(),
                neg_rate,
                train_params.a,
                train_params.b,
                train_params.corr_weight,
                &mut grad,
            );

            beta1_t *= beta1;
            beta2_t *= beta2;
            let lr_t = lr * (T::one() - beta2_t).sqrt() / (T::one() - beta1_t);
            mlp.params
                .iter_mut()
                .zip(m.iter_mut().zip(v.iter_mut()))
                .zip(&grad)
                .for_each(|((p, (mi, vi)), &g)| {
                    *mi = beta1 * *mi + (T::one() - beta1) * g;
                    *vi = beta2 * *vi + (T::one() - beta2) * g * g;
                    *p -= lr_t * *mi / (vi.sqrt() + eps);
                });

            if should_log {
                total_loss += loss.to_f64().unwrap();
                n_batches += 1;
            }
        }

        if should_log {
            println!(
                "  Epoch {}/{} | loss = {:.6}",
                epoch + 1,
                train_params.n_epochs,
                total_loss / n_batches.max(1) as f64
            );
        }
    }

    let embedding = mlp.predict(data);
    (embedding, mlp)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod cpu_trainer_tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Small random batch: 3 positives, 2 negatives each, 4 input features.
    fn toy_batch() -> (Mat<f64>, usize, usize) {
        let n_pos = 3;
        let neg_rate = 2;
        let n_rows = n_pos * (2 + neg_rate);
        let mut rng = StdRng::seed_from_u64(11);
        let x = Mat::from_fn(n_rows, 4, |_, _| rng.random_range(-1.0..1.0));
        (x, n_pos, neg_rate)
    }

    #[test]
    fn test_cpu_mlp_gradient_matches_finite_differences() {
        let (x, n_pos, neg_rate) = toy_batch();
        let (a, b) = (1.577, 0.895);
        for corr in [0.0, 0.7] {
            let mut mlp = CpuMlp::<f64>::new(&[4, 6, 5, 2], 3);
            let mut grad = vec![0.0; mlp.params.len()];
            batch_loss_grad(&mlp, x.as_ref(), n_pos, neg_rate, a, b, corr, &mut grad);

            let h = 1e-6;
            let mut scratch = vec![0.0; mlp.params.len()];
            for k in 0..mlp.params.len() {
                let orig = mlp.params[k];
                mlp.params[k] = orig + h;
                let lp =
                    batch_loss_grad(&mlp, x.as_ref(), n_pos, neg_rate, a, b, corr, &mut scratch);
                mlp.params[k] = orig - h;
                let lm =
                    batch_loss_grad(&mlp, x.as_ref(), n_pos, neg_rate, a, b, corr, &mut scratch);
                mlp.params[k] = orig;
                let fd = (lp - lm) / (2.0 * h);
                assert_relative_eq!(grad[k], fd, epsilon = 1e-7, max_relative = 1e-5);
            }
        }
    }

    #[test]
    fn test_cpu_loss_matches_burn_loss() {
        use crate::parametric::dataset::umap_loss_contiguous_with_correlation;
        use burn::tensor::{Device, Tensor, TensorData};

        let (x, n_pos, neg_rate) = toy_batch();
        let n_rows = x.nrows();
        let (a, b, corr) = (1.577, 0.895, 0.7);
        let mut rng = StdRng::seed_from_u64(17);
        let y: Vec<f64> = (0..n_rows * 2)
            .map(|_| rng.random_range(-2.0..2.0))
            .collect();
        let x_rm: Vec<f64> = (0..n_rows)
            .flat_map(|i| (0..4).map(move |j| (i, j)))
            .map(|(i, j)| x[(i, j)])
            .collect();

        let mut dy = vec![0.0; y.len()];
        let ours = umap_loss_grad(&y, 2, n_pos, neg_rate, a, b, &mut dy)
            + corr_loss_grad(x.as_ref(), &y, 2, n_pos, neg_rate, corr, &mut dy);

        let device = Device::flex();
        let y_t = Tensor::<2>::from_data(TensorData::new(y, [n_rows, 2]), &device);
        let x_t = Tensor::<2>::from_data(TensorData::new(x_rm, [n_rows, 4]), &device);
        let burn: f64 =
            umap_loss_contiguous_with_correlation(y_t, x_t, n_pos, neg_rate, a, b, corr)
                .into_scalar::<f64>();
        assert_relative_eq!(ours, burn, max_relative = 1e-4);
    }

    #[test]
    fn test_cpu_mlp_predict_matches_forward_block() {
        let (x, _, _) = toy_batch();
        let mlp = CpuMlp::<f64>::new(&[4, 6, 2], 5);
        let mut acts = Vec::new();
        mlp.forward_block(x.as_ref(), &mut acts);
        let pred = mlp.predict(x.as_ref());
        let out = acts.last().unwrap();
        for i in 0..x.nrows() {
            for j in 0..2 {
                assert_relative_eq!(pred[j][i], out[(i, j)]);
            }
        }
    }

    #[test]
    fn test_cpu_mlp_block_split_matches_single_block() {
        let (n_pos, neg_rate) = (150, 4);
        let n_rows = n_pos * (2 + neg_rate);
        let mut rng = StdRng::seed_from_u64(13);
        let x = Mat::<f64>::from_fn(n_rows, 5, |_, _| rng.random_range(-1.0..1.0));
        let mlp = CpuMlp::<f64>::new(&[5, 16, 2], 7);
        let (a, b) = (1.577, 0.895);

        let mut grad = vec![0.0; mlp.params.len()];
        batch_loss_grad(&mlp, x.as_ref(), n_pos, neg_rate, a, b, 0.0, &mut grad);

        let mut acts = Vec::new();
        mlp.forward_block(x.as_ref(), &mut acts);
        let out = acts.last().unwrap();
        let y: Vec<f64> = (0..n_rows)
            .flat_map(|i| [out[(i, 0)], out[(i, 1)]])
            .collect();
        let mut dy = vec![0.0; y.len()];
        umap_loss_grad(&y, 2, n_pos, neg_rate, a, b, &mut dy);
        let mut single = vec![0.0; mlp.params.len()];
        let dy = MatRef::from_row_major_slice(&dy, n_rows, 2);
        mlp.backward_block(x.as_ref(), &acts, dy, &mut single);

        for (g, s) in grad.iter().zip(&single) {
            assert_relative_eq!(*g, *s, epsilon = 1e-12, max_relative = 1e-10);
        }
    }

    #[test]
    fn test_row_blocks_cover_all_rows() {
        for n in [1, 255, 256, 1000, 28_672] {
            let blocks = row_blocks(n);
            assert_eq!(blocks.first().unwrap().0, 0);
            assert_eq!(blocks.last().unwrap().1, n);
            assert!(blocks.windows(2).all(|w| w[0].1 == w[1].0));
        }
    }
}
