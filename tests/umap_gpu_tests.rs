#![cfg(feature = "gpu")]
#![allow(clippy::needless_range_loop)]

mod commons;
use commons::*;

use cubecl::wgpu::WgpuDevice;
use manifolds_rs::prelude::*;
use manifolds_rs::*;
use rustc_hash::FxHashMap;

/// Test 1: GPU kNN search returns sensible neighbours (no self, intra-cluster)
#[test]
fn umap_gpu_integration_01_knn_correctness() {
    let (data, labels) = create_diagnostic_data(50, 10, 42);
    let data = mat_to_f32(data);

    let k = 15;

    let device = WgpuDevice::default();
    let nn_params = NearestNeighbourParamsGpu::default();
    let (knn_indices, knn_dist) = run_ann_search_gpu::<f32>(
        data.as_ref(),
        k,
        "exhaustive_gpu".to_string(),
        &nn_params,
        device.clone().into(),
        42,
        0,
    )
    .unwrap();

    println!("\n=== GPU UMAP DIAGNOSTIC 1: kNN Search Correctness ===");
    println!("Returned {} neighbours per point", knn_indices[0].len());

    let mut self_in_neighbours = 0;
    for (i, neighbours) in knn_indices.iter().enumerate() {
        if neighbours.contains(&i) {
            self_in_neighbours += 1;
        }
    }
    assert_eq!(self_in_neighbours, 0, "Self should not be in neighbours");

    let mut intra_ratio = 0.0;
    for (i, neighbours) in knn_indices.iter().enumerate() {
        let same = neighbours
            .iter()
            .filter(|&&j| labels[j] == labels[i])
            .count();
        intra_ratio += same as f64 / neighbours.len() as f64;
    }
    intra_ratio /= knn_indices.len() as f64;
    println!("Intra-cluster ratio: {:.2}%", intra_ratio * 100.0);
    assert!(intra_ratio > 0.8);

    let all_dists: Vec<f32> = knn_dist.iter().flatten().copied().collect();
    let min_d = all_dists.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(min_d > 0.0, "Min distance should be > 0 (no self)");
}

/// Test 2: GPU ANN dispatch works for all three backends
#[test]
fn umap_gpu_integration_02_ann_dispatch() {
    let (data, _labels) = create_diagnostic_data(50, 10, 42);
    let data = mat_to_f32(data);

    let k = 15;
    let nn_params = NearestNeighbourParamsGpu::default();

    for ann_type in ["exhaustive_gpu", "ivf_gpu", "nndescent_gpu"] {
        let device = WgpuDevice::default();
        let (indices, dist) = run_ann_search_gpu::<f32>(
            data.as_ref(),
            k,
            ann_type.to_string(),
            &nn_params,
            device.clone().into(),
            42,
            0,
        )
        .unwrap();
        assert_eq!(indices.len(), data.nrows());
        assert_eq!(indices[0].len(), k);
        assert_eq!(dist.len(), data.nrows());
        println!("{} dispatch ok", ann_type);
    }
}

/// Test 3: GPU graph construction produces connected intra-cluster edges
#[test]
fn umap_gpu_integration_03_graph_connectivity() {
    let (data, labels) = create_diagnostic_data(50, 10, 42);
    let data = mat_to_f32(data);

    let k = 15;

    let device = WgpuDevice::default();
    let nn_params = NearestNeighbourParamsGpu::default();
    let umap_params = UmapGraphParams::default();

    let (graph, _, _) = construct_umap_graph_gpu::<f32>(
        data.as_ref(),
        None,
        k,
        "exhaustive_gpu".to_string(),
        &umap_params,
        &nn_params,
        500,
        device.clone().into(),
        42,
        0,
    )
    .unwrap();

    println!("\n=== GPU UMAP DIAGNOSTIC 3: Graph Connectivity ===");
    println!("Graph has {} edges", graph.values.len());

    let n = graph.n_samples;
    let mut adj: Vec<Vec<usize>> = vec![vec![]; n];
    for (&i, &j) in graph.row_indices.iter().zip(&graph.col_indices) {
        adj[i].push(j);
    }

    for cluster_id in 0..5 {
        let cluster_points: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter(|(_, &l)| l == cluster_id)
            .map(|(i, _)| i)
            .collect();

        let mut visited = vec![false; n];
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(cluster_points[0]);
        visited[cluster_points[0]] = true;
        let mut reachable = 1;

        while let Some(node) = queue.pop_front() {
            for &neighbour in &adj[node] {
                if !visited[neighbour] && cluster_points.contains(&neighbour) {
                    visited[neighbour] = true;
                    queue.push_back(neighbour);
                    reachable += 1;
                }
            }
        }

        assert_eq!(
            reachable,
            cluster_points.len(),
            "Cluster {} fragmented: {}/{} reachable",
            cluster_id,
            reachable,
            cluster_points.len()
        );
    }
}

/// Test 4: Full GPU UMAP pipeline produces valid separated embedding
#[test]
fn umap_gpu_integration_04_optimisation_quality() {
    let (data, labels) = create_diagnostic_data(50, 10, 123);
    let data = mat_to_f32(data);

    println!("\n=== GPU UMAP DIAGNOSTIC 4: Optimisation Quality ===");

    let device = WgpuDevice::default();
    let params = UmapParamsGpu {
        ann_type: "exhaustive_gpu".to_string(),
        ..UmapParamsGpu::default()
    };

    let embedding =
        umap_gpu::<f32>(data.as_ref(), None, &params, device.clone().into(), 42, 0).unwrap();

    for i in 0..embedding[0].len() {
        assert!(
            embedding[0][i].is_finite() && embedding[1][i].is_finite(),
            "Non-finite coords at point {}",
            i
        );
    }

    let mut cluster_centres: FxHashMap<usize, (f32, f32, usize)> = FxHashMap::default();
    for (i, &label) in labels.iter().enumerate() {
        let e = cluster_centres.entry(label).or_insert((0.0, 0.0, 0));
        e.0 += embedding[0][i];
        e.1 += embedding[1][i];
        e.2 += 1;
    }

    let centroids: Vec<(usize, f32, f32)> = cluster_centres
        .iter()
        .map(|(&l, &(sx, sy, c))| (l, sx / c as f32, sy / c as f32))
        .collect();

    let mut min_inter = f32::INFINITY;
    for i in 0..centroids.len() {
        for j in (i + 1)..centroids.len() {
            let d = ((centroids[i].1 - centroids[j].1).powi(2)
                + (centroids[i].2 - centroids[j].2).powi(2))
            .sqrt();
            min_inter = min_inter.min(d);
        }
    }

    let mut avg_intra = 0.0;
    for (label, cx, cy) in &centroids {
        let pts: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter(|(_, &l)| l == *label)
            .map(|(i, _)| i)
            .collect();
        let intra: f32 = pts
            .iter()
            .map(|&i| ((embedding[0][i] - cx).powi(2) + (embedding[1][i] - cy).powi(2)).sqrt())
            .sum::<f32>()
            / pts.len() as f32;
        avg_intra += intra;
    }
    avg_intra /= 5.0;

    println!(
        "Min inter-cluster: {:.3}, avg intra: {:.3}",
        min_inter, avg_intra
    );
    assert!(min_inter > 0.5);
    assert!(min_inter / avg_intra > 0.3);
}

/// Test 5: GPU UMAP is reproducible with same seed
#[test]
fn umap_gpu_integration_05_reproducibility() {
    let (data, _) = create_diagnostic_data(50, 10, 42);
    let data = mat_to_f32(data);

    let params = UmapParamsGpu {
        ann_type: "exhaustive_gpu".to_string(),
        ..UmapParamsGpu::default()
    };

    let device1 = WgpuDevice::default();
    let embd1 =
        umap_gpu::<f32>(data.as_ref(), None, &params, device1.clone().into(), 42, 0).unwrap();
    let device2 = WgpuDevice::default();
    let embd2 =
        umap_gpu::<f32>(data.as_ref(), None, &params, device2.clone().into(), 42, 0).unwrap();

    let mut max_diff: f32 = 0.0;
    for i in 0..embd1[0].len() {
        for dim in 0..2 {
            max_diff = max_diff.max((embd1[dim][i] - embd2[dim][i]).abs());
        }
    }
    println!("Max coordinate difference: {:.10}", max_diff);
    assert!(max_diff < 1e-6, "Not reproducible: max diff = {}", max_diff);
}

/// Test 6: Precomputed kNN produces identical embedding to internal kNN
#[test]
fn umap_gpu_integration_06_precomputed_knn() {
    let (data, _) = create_diagnostic_data(50, 10, 42);
    let data = mat_to_f32(data);

    let k = 15;

    let device = WgpuDevice::default();
    let nn_params = NearestNeighbourParamsGpu::default();
    let (knn_indices, knn_dist) = run_ann_search_gpu::<f32>(
        data.as_ref(),
        k,
        "exhaustive_gpu".to_string(),
        &nn_params,
        device.clone().into(),
        42,
        0,
    )
    .unwrap();

    let params = UmapParamsGpu {
        ann_type: "exhaustive_gpu".to_string(),
        ..UmapParamsGpu::default()
    };

    let device_pre = WgpuDevice::default();
    let embd_pre = umap_gpu::<f32>(
        data.as_ref(),
        Some((knn_indices.clone(), knn_dist.clone())),
        &params,
        device_pre.clone().into(),
        42,
        0,
    )
    .unwrap();

    let device_int = WgpuDevice::default();
    let embd_int = umap_gpu::<f32>(
        data.as_ref(),
        None,
        &params,
        device_int.clone().into(),
        42,
        0,
    )
    .unwrap();

    let mut max_diff: f32 = 0.0;
    for i in 0..embd_pre[0].len() {
        for dim in 0..2 {
            max_diff = max_diff.max((embd_pre[dim][i] - embd_int[dim][i]).abs());
        }
    }
    println!("Max diff precomputed vs internal: {:.10}", max_diff);
    assert!(max_diff < 1e-6);
}

/// Test 7: the umap-learn 0.6 Adam on the device with the recursive
/// initialisation: finite, reproducible, and the clusters come apart
#[test]
fn umap_gpu_integration_07_adam_v06_gpu() {
    let (data, labels) = create_diagnostic_data(50, 10, 123);
    let data = mat_to_f32(data);

    let params = UmapParamsGpu {
        ann_type: "exhaustive_gpu".to_string(),
        optimiser: "adam_v06_gpu".to_string(),
        initialisation: "recursive".to_string(),
        ..UmapParamsGpu::default()
    };

    let embd1 = umap_gpu::<f32>(
        data.as_ref(),
        None,
        &params,
        WgpuDevice::default().into(),
        42,
        0,
    )
    .unwrap();
    let embd2 = umap_gpu::<f32>(
        data.as_ref(),
        None,
        &params,
        WgpuDevice::default().into(),
        42,
        0,
    )
    .unwrap();

    assert!(embd1.iter().flatten().all(|x| x.is_finite()));
    assert_eq!(
        embd1, embd2,
        "adam_v06_gpu should be reproducible with one seed"
    );

    let n_clusters = labels.iter().max().unwrap() + 1;
    let mut centres = vec![[0.0f32; 3]; n_clusters];
    for (i, &l) in labels.iter().enumerate() {
        centres[l][0] += embd1[0][i];
        centres[l][1] += embd1[1][i];
        centres[l][2] += 1.0;
    }
    for c in centres.iter_mut() {
        c[0] /= c[2];
        c[1] /= c[2];
    }
    let mut min_inter = f32::INFINITY;
    for a in 0..n_clusters {
        for b in (a + 1)..n_clusters {
            let d = ((centres[a][0] - centres[b][0]).powi(2)
                + (centres[a][1] - centres[b][1]).powi(2))
            .sqrt();
            min_inter = min_inter.min(d);
        }
    }
    let intra = labels
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            ((embd1[0][i] - centres[l][0]).powi(2) + (embd1[1][i] - centres[l][1]).powi(2)).sqrt()
        })
        .sum::<f32>()
        / labels.len() as f32;

    println!("adam_v06_gpu separation ratio: {:.3}", min_inter / intra);
    assert!(min_inter / intra > 1.0);
}

/// Recall of a device kNN backend against the exact CPU search, after checking
/// that every row is full and free of self.
///
/// ### Params
///
/// * `ann` - Device backend key
/// * `params` - Device kNN parameters
///
/// ### Returns
///
/// Recall at `k = 15` on 2000 clustered points in 16 dimensions.
fn device_knn_recall(ann: &str, params: &NearestNeighbourParamsGpu<f32>) -> f64 {
    let (data, _) = create_diagnostic_data(400, 16, 42);
    let k = 15;
    let (exact, _) = run_ann_search(
        data.as_ref(),
        k,
        "exhaustive".into(),
        &NearestNeighbourParams::<f64>::default(),
        42,
        0,
    )
    .unwrap();

    let data = mat_to_f32(data);
    let device = WgpuDevice::default();
    let (idx, dist) =
        run_ann_search_gpu::<f32>(data.as_ref(), k, ann.into(), params, device.into(), 42, 0)
            .unwrap();

    assert!(idx
        .iter()
        .enumerate()
        .all(|(i, row)| row.len() == k && !row.contains(&i)));
    assert!(dist.iter().flatten().all(|d| d.is_finite() && *d >= 0.0));

    let hits: usize = idx
        .iter()
        .zip(&exact)
        .map(|(a, b)| a.iter().filter(|j| b.contains(j)).count())
        .sum();
    hits as f64 / (idx.len() * k) as f64
}

/// Test 8: PiPNN on wgpu agrees with the exact search, with the default beam
/// and with an explicit one
#[test]
fn umap_gpu_integration_08_pipnn_gpu_recall() {
    let default = device_knn_recall("pipnn_gpu", &NearestNeighbourParamsGpu::default());
    let wide = device_knn_recall(
        "pipnn_gpu",
        &NearestNeighbourParamsGpu {
            beam_width: Some(64),
            ..NearestNeighbourParamsGpu::default()
        },
    );
    println!("pipnn_gpu: recall {default:.4}, beam 64 {wide:.4}");
    assert!(default >= 0.9, "recall {default:.4} < 0.9");
    assert!(wide >= 0.9, "beam 64 recall {wide:.4} < 0.9");
}

/// Test 9: PiPNN build parameters reach the build behind the device search
#[test]
fn umap_gpu_integration_09_pipnn_gpu_params_reach_the_build() {
    let data = mat_to_f32(create_diagnostic_data(40, 8, 42).0);
    let params = NearestNeighbourParamsGpu::<f32> {
        pipnn: Some(PipnnParams {
            r: 0,
            ..PipnnParams::default()
        }),
        ..NearestNeighbourParamsGpu::default()
    };
    let res = run_ann_search_gpu::<f32>(
        data.as_ref(),
        5,
        "pipnn_gpu".into(),
        &params,
        WgpuDevice::default().into(),
        42,
        0,
    );
    assert!(res.is_err(), "r = 0 must be rejected");
}

/// Test 10: PiPNN on MLX through the device dispatch honours `beam_width`
#[cfg(mlx_available)]
#[test]
fn umap_gpu_integration_10_pipnn_mlx_recall() {
    let wide = device_knn_recall(
        "pipnn_mlx",
        &NearestNeighbourParamsGpu {
            beam_width: Some(64),
            ..NearestNeighbourParamsGpu::default()
        },
    );
    println!("pipnn_mlx: beam 64 recall {wide:.4}");
    assert!(wide >= 0.9, "recall {wide:.4} < 0.9");
}
