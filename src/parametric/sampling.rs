//! Edge sampling for parametric training, independent of the backend.
//!
//! Each epoch keeps edge `e` with probability `w_e / w_max`, which matches
//! umap-learn's `epochs_per_sample` schedule in expectation, then shuffles the
//! kept edges. Batches use a contiguous row layout `[src; dst; neg]` so every
//! point of a batch is forwarded once.

use num_traits::ToPrimitive;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;

use crate::data::structures::CoordinateList;

/// Directed edges with their per-epoch keep probability.
#[derive(Clone, Debug)]
pub struct EdgeSampler {
    /// Source vertex per edge
    src: Vec<u32>,
    /// Destination vertex per edge
    dst: Vec<u32>,
    /// `w_e / w_max` per edge
    keep_prob: Vec<f32>,
    /// Number of vertices
    n_samples: usize,
}

impl EdgeSampler {
    /// Build the sampler from the UMAP graph.
    ///
    /// ### Params
    ///
    /// * `graph` - The fuzzy simplicial set as COO, both directions present
    ///
    /// ### Returns
    ///
    /// The sampler.
    pub fn new<T: ToPrimitive>(graph: &CoordinateList<T>) -> Self {
        let w: Vec<f32> = graph
            .values
            .iter()
            .map(|v| v.to_f32().unwrap_or(0.0))
            .collect();
        let w_max = w.iter().copied().fold(0.0f32, f32::max);
        let keep_prob = if w_max > 0.0 {
            w.iter().map(|&x| x / w_max).collect()
        } else {
            vec![1.0; w.len()]
        };
        Self {
            src: graph.row_indices.iter().map(|&i| i as u32).collect(),
            dst: graph.col_indices.iter().map(|&i| i as u32).collect(),
            keep_prob,
            n_samples: graph.n_samples,
        }
    }

    /// Number of edges in the graph.
    ///
    /// ### Returns
    ///
    /// Edge count before sampling.
    pub fn n_edges(&self) -> usize {
        self.src.len()
    }

    /// Draw the shuffled edge list of one epoch.
    ///
    /// ### Params
    ///
    /// * `rng` - Seeded RNG
    /// * `out` - Cleared and filled with the kept edge indices
    pub fn sample_epoch(&self, rng: &mut StdRng, out: &mut Vec<u32>) {
        out.clear();
        out.extend(
            self.keep_prob
                .iter()
                .enumerate()
                .filter(|&(_, &p)| p >= 1.0 || rng.random::<f32>() < p)
                .map(|(e, _)| e as u32),
        );
        out.shuffle(rng);
    }

    /// Fill the row indices of one batch.
    ///
    /// Layout: sources of the `n_pos` edges, then their destinations, then
    /// `neg_rate` uniform negatives per source (never the source itself).
    ///
    /// ### Params
    ///
    /// * `edges` - Edge indices of this batch
    /// * `neg_rate` - Negatives per positive edge
    /// * `rng` - Seeded RNG
    /// * `rows` - Cleared and filled with `n_pos * (2 + neg_rate)` vertex ids
    pub fn fill_batch(
        &self,
        edges: &[u32],
        neg_rate: usize,
        rng: &mut StdRng,
        rows: &mut Vec<u32>,
    ) {
        rows.clear();
        rows.extend(edges.iter().map(|&e| self.src[e as usize]));
        rows.extend(edges.iter().map(|&e| self.dst[e as usize]));
        let n = self.n_samples as u32;
        for &e in edges {
            let s = self.src[e as usize];
            for _ in 0..neg_rate {
                let neg = loop {
                    let c = rng.random_range(0..n);
                    if c != s || n == 1 {
                        break c;
                    }
                };
                rows.push(neg);
            }
        }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod sampling_tests {
    use super::*;
    use rand::SeedableRng;

    /// Four-vertex graph with one dominant and one weak edge per direction.
    fn toy_graph() -> CoordinateList<f32> {
        CoordinateList {
            row_indices: vec![0, 1, 2, 3],
            col_indices: vec![1, 0, 3, 2],
            values: vec![1.0, 1.0, 0.1, 0.1],
            n_samples: 4,
        }
    }

    #[test]
    fn test_sampler_keeps_max_weight_edges_every_epoch() {
        let s = EdgeSampler::new(&toy_graph());
        let mut rng = StdRng::seed_from_u64(1);
        let mut out = Vec::new();
        for _ in 0..20 {
            s.sample_epoch(&mut rng, &mut out);
            assert!(out.contains(&0) && out.contains(&1));
        }
    }

    #[test]
    fn test_sampler_weak_edge_rate_follows_weight() {
        let s = EdgeSampler::new(&toy_graph());
        let mut rng = StdRng::seed_from_u64(2);
        let mut out = Vec::new();
        let mut hits = 0;
        let n_epochs = 5000;
        for _ in 0..n_epochs {
            s.sample_epoch(&mut rng, &mut out);
            hits += out.iter().filter(|&&e| e == 2).count();
        }
        let rate = hits as f64 / n_epochs as f64;
        assert!((rate - 0.1).abs() < 0.02, "rate {rate}");
    }

    #[test]
    fn test_fill_batch_layout_and_no_self_negatives() {
        let s = EdgeSampler::new(&toy_graph());
        let mut rng = StdRng::seed_from_u64(3);
        let mut rows = Vec::new();
        s.fill_batch(&[0, 2], 5, &mut rng, &mut rows);
        assert_eq!(rows.len(), 2 * (2 + 5));
        assert_eq!(&rows[..4], &[0, 2, 1, 3]);
        assert!(rows[4..9].iter().all(|&r| r != 0));
        assert!(rows[9..14].iter().all(|&r| r != 2));
    }

    #[test]
    fn test_sampler_reproducible() {
        let s = EdgeSampler::new(&toy_graph());
        let (mut a, mut b) = (Vec::new(), Vec::new());
        s.sample_epoch(&mut StdRng::seed_from_u64(7), &mut a);
        s.sample_epoch(&mut StdRng::seed_from_u64(7), &mut b);
        assert_eq!(a, b);
    }
}
