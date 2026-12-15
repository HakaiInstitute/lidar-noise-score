//! Pure-Rust extraction of all 49 aerial LiDAR noise features (exact schema parity with Python).

use std::collections::HashMap;
use std::num::NonZero;

use kiddo::{ImmutableKdTree, SquaredEuclidean};
use nalgebra::Matrix3;
use rayon::prelude::*;

use crate::las_io::PointCloud;

const EPS: f32 = 1e-6;

/// Exact 49-column feature schema matching `lidar_noise.features.FEATURE_COLUMNS`.
pub const FEATURE_COLUMNS: [&str; 49] = [
    // Return / scan metadata (0..8)
    "ret_num",
    "num_ret",
    "ret_ratio",
    "is_last_ret",
    "is_single_ret",
    "abs_scan_angle",
    "edge_of_flight_line",
    "scan_channel",
    // Pre-pass signals (8..11)
    "is_elm_low",
    "rough_hag",
    "log_cluster_size",
    // Relative / uncalibrated intensity + 2D grid quantiles (11..23)
    "intensity_zero",
    "intensity_z_swath",
    "dz_p05_c5",
    "dz_p50_c5",
    "dz_p95_c5",
    "I_ratio_c5",
    "I_local_z_c5",
    "dz_p05_c20",
    "dz_p50_c20",
    "dz_p95_c20",
    "I_ratio_c20",
    "I_local_z_c20",
    // Optional Riegl extra dimensions (23..30)
    "reflectance",
    "reflectance_local_z_c20",
    "amplitude",
    "amplitude_local_z_c20",
    "deviation",
    "deviation_local_z_c20",
    "pulse_width",
    // Multi-scale k-NN distance & radius density (30..38)
    "d_k1",
    "d_k5",
    "d_k15",
    "d_k31",
    "d_ratio_31_5",
    "d_mean_15",
    "n_neighbors_r1",
    "n_neighbors_r4",
    // Multi-scale 3D covariance geometry (38..48)
    "planarity_k10",
    "linearity_k10",
    "sphericity_k10",
    "verticality_k10",
    "surface_variation_k10",
    "planarity_k32",
    "linearity_k32",
    "sphericity_k32",
    "verticality_k32",
    "surface_variation_k32",
    // Cross-swath overlap consistency (48)
    "cross_swath_d3d",
];

#[derive(Debug, Clone, Copy)]
pub struct FeatureParams {
    pub cluster_tolerance: f64,
    pub elm_cell: f64,
    pub elm_threshold: f64,
    pub smrf_cell: f64,
    pub smrf_slope: f64,
    pub smrf_window: f64,
    pub smrf_threshold: f64,
    pub smrf_scalar: f64,
    pub cross_swath_max_dist: f64,
}

impl Default for FeatureParams {
    fn default() -> Self {
        Self {
            cluster_tolerance: 2.0,
            elm_cell: 10.0,
            elm_threshold: 1.0,
            smrf_cell: 1.0,
            smrf_slope: 0.15,
            smrf_window: 18.0,
            smrf_threshold: 0.5,
            smrf_scalar: 1.25,
            cross_swath_max_dist: 10.0,
        }
    }
}

/// Column-major 49-feature table (`columns[feat_idx][point_idx]`).
pub struct FeatureTable {
    pub columns: Vec<Vec<f32>>,
    pub n_points: usize,
}

impl FeatureTable {
    pub fn rough_hag(&self) -> &[f32] {
        &self.columns[9]
    }
}

#[inline]
fn percentile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return f32::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (q / 100.0) * ((sorted.len() - 1) as f32);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f32);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn robust_z_per_group(values: &[f32], groups: &[i32]) -> Vec<f32> {
    let mut by_group: HashMap<i32, Vec<usize>> = HashMap::new();
    for (i, &g) in groups.iter().enumerate() {
        by_group.entry(g).or_default().push(i);
    }

    let mut out = vec![0.0f32; values.len()];
    let mut scratch = Vec::new();
    for indices in by_group.values() {
        scratch.clear();
        scratch.extend(indices.iter().map(|&i| values[i]).filter(|v| v.is_finite()));
        if scratch.is_empty() {
            continue;
        }
        scratch.sort_unstable_by(f32::total_cmp);
        let med = percentile_sorted(&scratch, 50.0);
        let q25 = percentile_sorted(&scratch, 25.0);
        let q75 = percentile_sorted(&scratch, 75.0);
        let denom = (q75 - q25) + EPS;
        for &i in indices {
            out[i] = (values[i] - med) / denom;
        }
    }
    out
}

fn cell_ids(x: &[f64], y: &[f64], cell: f64) -> Vec<i64> {
    let mut gy_max = 0i64;
    let mut gx = Vec::with_capacity(x.len());
    let mut gy = Vec::with_capacity(y.len());
    for i in 0..x.len() {
        let cx = (x[i] / cell).floor() as i64;
        let cy = (y[i] / cell).floor() as i64;
        if cy > gy_max {
            gy_max = cy;
        }
        gx.push(cx);
        gy.push(cy);
    }
    let stride = gy_max + 1;
    (0..x.len()).map(|i| gx[i] * stride + gy[i]).collect()
}

struct GridStats {
    cell_ids: Vec<i64>,
    dz_p05: Vec<f32>,
    dz_p50: Vec<f32>,
    dz_p95: Vec<f32>,
    i_ratio: Vec<f32>,
    i_local_z: Vec<f32>,
}

fn compute_grid_stats(x: &[f64], y: &[f64], z: &[f64], intensity: &[f32], cell: f64) -> GridStats {
    let n = x.len();
    let cids = cell_ids(x, y, cell);
    let mut by_cell: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, &c) in cids.iter().enumerate() {
        by_cell.entry(c).or_default().push(i);
    }

    let mut dz_p05 = vec![0.0f32; n];
    let mut dz_p50 = vec![0.0f32; n];
    let mut dz_p95 = vec![0.0f32; n];
    let mut i_ratio = vec![0.0f32; n];
    let mut i_local_z = vec![0.0f32; n];

    let mut zbuf = Vec::new();
    let mut ibuf = Vec::new();
    for indices in by_cell.values() {
        zbuf.clear();
        ibuf.clear();
        for &i in indices {
            zbuf.push(z[i] as f32);
            ibuf.push(intensity[i]);
        }
        zbuf.sort_unstable_by(f32::total_cmp);
        ibuf.sort_unstable_by(f32::total_cmp);

        let zp05 = percentile_sorted(&zbuf, 5.0);
        let zp50 = percentile_sorted(&zbuf, 50.0);
        let zp95 = percentile_sorted(&zbuf, 95.0);
        let imed = percentile_sorted(&ibuf, 50.0);
        let iiqr = percentile_sorted(&ibuf, 75.0) - percentile_sorted(&ibuf, 25.0);

        for &i in indices {
            let zi = z[i] as f32;
            dz_p05[i] = zi - zp05;
            dz_p50[i] = zi - zp50;
            dz_p95[i] = zi - zp95;
            i_ratio[i] = intensity[i] / (imed + 1.0);
            i_local_z[i] = (intensity[i] - imed) / (iiqr + 1.0);
        }
    }

    GridStats {
        cell_ids: cids,
        dz_p05,
        dz_p50,
        dz_p95,
        i_ratio,
        i_local_z,
    }
}

fn cell_local_z(values: &[f32], cids: &[i64]) -> Vec<f32> {
    let n = values.len();
    let mut by_cell: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, &c) in cids.iter().enumerate() {
        by_cell.entry(c).or_default().push(i);
    }

    let mut out = vec![f32::NAN; n];
    let mut buf = Vec::new();
    for indices in by_cell.values() {
        buf.clear();
        buf.extend(indices.iter().map(|&i| values[i]).filter(|v| v.is_finite()));
        if buf.is_empty() {
            continue;
        }
        buf.sort_unstable_by(f32::total_cmp);
        let med = percentile_sorted(&buf, 50.0);
        let iqr = percentile_sorted(&buf, 75.0) - percentile_sorted(&buf, 25.0);
        for &i in indices {
            if values[i].is_finite() {
                out[i] = (values[i] - med) / (iqr + 1.0);
            }
        }
    }
    out
}

/// Extended Local Minimum (ELM) low-noise filter matching PDAL `filters.elm` (unshifted + half-cell shifted pass).
fn compute_elm_low(x: &[f64], y: &[f64], z: &[f64], cell: f64, threshold: f64) -> Vec<f32> {
    let n = x.len();
    let mut out = vec![0.0f32; n];

    for &(ox, oy) in &[(0.0, 0.0), (cell * 0.5, cell * 0.5)] {
        let mut by_cell: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for i in 0..n {
            if out[i] > 0.5 {
                continue;
            }
            let key = (
                ((x[i] + ox) / cell).floor() as i64,
                ((y[i] + oy) / cell).floor() as i64,
            );
            by_cell.entry(key).or_default().push(i);
        }

        for indices in by_cell.values_mut() {
            let m = indices.len();
            if m < 2 {
                continue;
            }
            indices.sort_unstable_by(|&a, &b| z[a].total_cmp(&z[b]));
            let max_low_cluster = (m / 3).clamp(1, 8).min(m - 1);
            for k in (0..max_low_cluster).rev() {
                if z[indices[k + 1]] - z[indices[k]] > threshold {
                    for &low_idx in &indices[..=k] {
                        out[low_idx] = 1.0;
                    }
                    break;
                }
            }
        }
    }
    out
}

/// Disjoint-set union for exact Euclidean connected-component clustering.
struct UnionFind {
    parent: Vec<usize>,
    size: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.size[ra] < self.size[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        self.size[ra] += self.size[rb];
    }
}

/// Exact Euclidean connected-component cluster size (`log1p(cluster_size)`), mathematically
/// equivalent to PDAL `filters.cluster` with `tolerance` and `min_points=1`.
fn compute_log_cluster_size(x: &[f64], y: &[f64], z: &[f64], tolerance: f64) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let inv_tol = 1.0 / tolerance;
    let tol_sq = tolerance * tolerance;

    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(n / 4 + 1);
    for i in 0..n {
        let key = (
            (x[i] * inv_tol).floor() as i64,
            (y[i] * inv_tol).floor() as i64,
            (z[i] * inv_tol).floor() as i64,
        );
        grid.entry(key).or_default().push(i);
    }

    let mut uf = UnionFind::new(n);

    for (&(gx, gy, gz), cell_pts) in &grid {
        // Connect pairs within the same voxel
        for a_idx in 0..cell_pts.len() {
            let i = cell_pts[a_idx];
            for &j in &cell_pts[(a_idx + 1)..] {
                if uf.find(i) == uf.find(j) {
                    continue;
                }
                let dx = x[i] - x[j];
                let dy = y[i] - y[j];
                let dz = z[i] - z[j];
                if dx * dx + dy * dy + dz * dz <= tol_sq {
                    uf.union(i, j);
                }
            }
        }

        // Check only half of the 26 neighbor voxels to avoid duplicate checks
        for ox in -1..=1i64 {
            for oy in -1..=1i64 {
                for oz in -1..=1i64 {
                    if (ox, oy, oz) <= (0, 0, 0) {
                        continue;
                    }
                    if let Some(nb_pts) = grid.get(&(gx + ox, gy + oy, gz + oz)) {
                        for &i in cell_pts {
                            for &j in nb_pts {
                                if uf.find(i) == uf.find(j) {
                                    continue;
                                }
                                let dx = x[i] - x[j];
                                let dy = y[i] - y[j];
                                let dz = z[i] - z[j];
                                if dx * dx + dy * dy + dz * dz <= tol_sq {
                                    uf.union(i, j);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    (0..n)
        .map(|i| {
            let root = uf.find(i);
            (uf.size[root] as f32).ln_1p()
        })
        .collect()
}

/// Separable 1D sliding window min/max for O(W*H) morphological erosion/dilation.
fn morph_1d(src: &[f64], dst: &mut [f64], rows: usize, cols: usize, r: usize, is_min: bool) {
    let mut tmp = vec![0.0f64; rows * cols];
    // Horizontal pass
    for row in 0..rows {
        let base = row * cols;
        for col in 0..cols {
            let c0 = col.saturating_sub(r);
            let c1 = (col + r).min(cols - 1);
            let mut best = src[base + c0];
            for c in (c0 + 1)..=c1 {
                let v = src[base + c];
                if (is_min && v < best) || (!is_min && v > best) {
                    best = v;
                }
            }
            tmp[base + col] = best;
        }
    }
    // Vertical pass
    for row in 0..rows {
        let r0 = row.saturating_sub(r);
        let r1 = (row + r).min(rows - 1);
        for col in 0..cols {
            let mut best = tmp[r0 * cols + col];
            for rr in (r0 + 1)..=r1 {
                let v = tmp[rr * cols + col];
                if (is_min && v < best) || (!is_min && v > best) {
                    best = v;
                }
            }
            dst[row * cols + col] = best;
        }
    }
}

/// Fill NaN cells in a 2D raster by iterative 4/8-neighbor diffusion (fast & dependency-free).
fn inpaint_grid(grid: &mut [f64], rows: usize, cols: usize, max_iters: usize) {
    let mut valid: Vec<bool> = grid.iter().map(|v| v.is_finite()).collect();
    let mut next_grid = grid.to_vec();
    let mut next_valid = valid.clone();

    for _ in 0..max_iters {
        let mut any_filled = false;
        let mut any_missing = false;
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if valid[idx] {
                    continue;
                }
                any_missing = true;
                let mut sum = 0.0;
                let mut cnt = 0usize;
                for dr in -1..=1isize {
                    let nr = r as isize + dr;
                    if nr < 0 || nr >= rows as isize {
                        continue;
                    }
                    for dc in -1..=1isize {
                        if dr == 0 && dc == 0 {
                            continue;
                        }
                        let nc = c as isize + dc;
                        if nc < 0 || nc >= cols as isize {
                            continue;
                        }
                        let nidx = (nr as usize) * cols + (nc as usize);
                        if valid[nidx] {
                            sum += grid[nidx];
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    next_grid[idx] = sum / (cnt as f64);
                    next_valid[idx] = true;
                    any_filled = true;
                }
            }
        }
        grid.copy_from_slice(&next_grid);
        valid.copy_from_slice(&next_valid);
        if !any_missing || !any_filled {
            break;
        }
    }

    // Fallback for completely disconnected NaNs
    let fallback = grid.iter().copied().find(|v| v.is_finite()).unwrap_or(0.0);
    for v in grid.iter_mut() {
        if !v.is_finite() {
            *v = fallback;
        }
    }
}

/// Pure-Rust Simple Morphological Filter (Pingel et al., 2013) + k=6 nearest-ground HAG (`hag_nn`).
fn compute_smrf_hag(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    elm_low: &[f32],
    params: &FeatureParams,
    fallback_hag: &[f32],
) -> Vec<f32> {
    let n = x.len();
    if n < 10 {
        return fallback_hag.to_vec();
    }

    let max_x = x.iter().copied().fold(0.0f64, f64::max);
    let max_y = y.iter().copied().fold(0.0f64, f64::max);
    let cell = params.smrf_cell;
    let cols = ((max_x / cell).floor() as usize + 1).max(1);
    let rows = ((max_y / cell).floor() as usize + 1).max(1);

    // Guard against extreme scattered outlier coordinates blowing up grid RAM
    if rows.saturating_mul(cols) > 4_000_000 {
        return fallback_hag.to_vec();
    }

    let mut z_min = vec![f64::NAN; rows * cols];
    for i in 0..n {
        if elm_low[i] > 0.5 {
            continue;
        }
        let c = ((x[i] / cell).floor() as usize).min(cols - 1);
        let r = ((y[i] / cell).floor() as usize).min(rows - 1);
        let idx = r * cols + c;
        if !z_min[idx].is_finite() || z[i] < z_min[idx] {
            z_min[idx] = z[i];
        }
    }

    let mut filled = z_min.clone();
    inpaint_grid(&mut filled, rows, cols, rows.max(cols).min(64));

    // Progressive morphological opening (radii 1..=smrf_window)
    let max_r = (params.smrf_window / cell).round().max(1.0) as usize;
    let mut z_curr = filled.clone();
    let mut eroded = vec![0.0f64; rows * cols];
    let mut opened = vec![0.0f64; rows * cols];
    let mut is_obj = vec![false; rows * cols];

    for r in 1..=max_r {
        morph_1d(&z_curr, &mut eroded, rows, cols, r, true);
        morph_1d(&eroded, &mut opened, rows, cols, r, false);
        let tol = params.smrf_slope * (r as f64) * cell;
        for idx in 0..(rows * cols) {
            if filled[idx] - opened[idx] > tol {
                is_obj[idx] = true;
            }
        }
        z_curr.copy_from_slice(&opened);
    }

    // Build bare-earth raster from non-object cells and inpaint object holes
    let mut ground_grid = vec![f64::NAN; rows * cols];
    let mut any_ground_cell = false;
    for idx in 0..(rows * cols) {
        if !is_obj[idx] && z_min[idx].is_finite() {
            ground_grid[idx] = z_min[idx];
            any_ground_cell = true;
        }
    }
    if !any_ground_cell {
        return fallback_hag.to_vec();
    }
    inpaint_grid(&mut ground_grid, rows, cols, rows.max(cols).min(128));

    // Estimate per-cell slope magnitude for SMRF point classification
    let mut slope_grid = vec![0.0f64; rows * cols];
    for r in 0..rows {
        let rm = r.saturating_sub(1);
        let rp = (r + 1).min(rows - 1);
        for c in 0..cols {
            let cm = c.saturating_sub(1);
            let cp = (c + 1).min(cols - 1);
            let dzdx = (ground_grid[r * cols + cp] - ground_grid[r * cols + cm])
                / (((cp - cm).max(1) as f64) * cell);
            let dzdy = (ground_grid[rp * cols + c] - ground_grid[rm * cols + c])
                / (((rp - rm).max(1) as f64) * cell);
            slope_grid[r * cols + c] = (dzdx * dzdx + dzdy * dzdy).sqrt();
        }
    }

    // Identify ground points
    let mut ground_xy: Vec<[f64; 2]> = Vec::new();
    let mut ground_z: Vec<f64> = Vec::new();
    for i in 0..n {
        if elm_low[i] > 0.5 {
            continue;
        }
        let c = ((x[i] / cell).floor() as usize).min(cols - 1);
        let r = ((y[i] / cell).floor() as usize).min(rows - 1);
        let idx = r * cols + c;
        let dz = (z[i] - ground_grid[idx]).abs();
        let thr = params.smrf_threshold + params.smrf_scalar * slope_grid[idx];
        if dz <= thr {
            ground_xy.push([x[i], y[i]]);
            ground_z.push(z[i]);
        }
    }

    if ground_xy.is_empty() {
        return (0..n)
            .map(|i| {
                let c = ((x[i] / cell).floor() as usize).min(cols - 1);
                let r = ((y[i] / cell).floor() as usize).min(rows - 1);
                (z[i] - ground_grid[r * cols + c]) as f32
            })
            .collect();
    }

    // HAG_NN: inverse-distance / mean elevation of k=6 nearest ground points in 2D
    let k_g = NonZero::new(ground_xy.len().min(6)).unwrap();
    let g_tree: ImmutableKdTree<f64, 2> =
        ImmutableKdTree::new_from_slice(&ground_xy).expect("failed to build 2D ground k-d tree");

    (0..n)
        .into_par_iter()
        .map(|i| {
            let nbrs = g_tree
                .query(&[x[i], y[i]])
                .nearest_n::<SquaredEuclidean<f64>>(k_g)
                .execute();
            let mut w_sum = 0.0f64;
            let mut wz_sum = 0.0f64;
            for nb in &nbrs {
                let gz = ground_z[nb.item as usize];
                if nb.distance <= 1e-12 {
                    return (z[i] - gz) as f32;
                }
                let w = 1.0 / nb.distance.sqrt();
                w_sum += w;
                wz_sum += w * gz;
            }
            (z[i] - (wz_sum / w_sum)) as f32
        })
        .collect()
}

/// 3D distance to nearest point from a different `PointSourceId` inside 2D overlap.
fn compute_cross_swath_d3d(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    psid: &[i32],
    overlap_2d_radius: f64,
    max_dist: f64,
) -> Vec<f32> {
    let n = x.len();
    let mut out = vec![f32::NAN; n];

    let mut by_swath: HashMap<i32, Vec<usize>> = HashMap::new();
    for (i, &s) in psid.iter().enumerate() {
        by_swath.entry(s).or_default().push(i);
    }
    if by_swath.len() < 2 {
        return out;
    }

    let r2d_sq = overlap_2d_radius * overlap_2d_radius;
    let max_d_sq = max_dist * max_dist;

    for (&swath, indices) in &by_swath {
        let mut other_xy: Vec<[f64; 2]> = Vec::with_capacity(n - indices.len());
        let mut other_xyz: Vec<[f64; 3]> = Vec::with_capacity(n - indices.len());
        for i in 0..n {
            if psid[i] != swath {
                other_xy.push([x[i], y[i]]);
                other_xyz.push([x[i], y[i], z[i]]);
            }
        }
        if other_xy.is_empty() {
            continue;
        }
        let tree_2d: ImmutableKdTree<f64, 2> = ImmutableKdTree::new_from_slice(&other_xy)
            .expect("failed to build 2D cross-swath k-d tree");
        let tree_3d: ImmutableKdTree<f64, 3> = ImmutableKdTree::new_from_slice(&other_xyz)
            .expect("failed to build 3D cross-swath k-d tree");

        let swath_vals: Vec<(usize, f32)> = indices
            .par_iter()
            .filter_map(|&i| {
                let d2 = tree_2d
                    .query(&[x[i], y[i]])
                    .nearest_one::<SquaredEuclidean<f64>>()
                    .execute()
                    .distance;
                if d2 > r2d_sq {
                    return None;
                }
                let d3_sq = tree_3d
                    .query(&[x[i], y[i], z[i]])
                    .nearest_one::<SquaredEuclidean<f64>>()
                    .execute()
                    .distance;
                let d3 = if d3_sq < max_d_sq {
                    d3_sq.sqrt()
                } else {
                    max_dist
                };
                Some((i, d3 as f32))
            })
            .collect();

        for (i, v) in swath_vals {
            out[i] = v;
        }
    }

    out
}

#[inline]
fn cov_descriptors(pts: &[[f64; 3]], k_indices: &[usize]) -> [f32; 5] {
    let k = k_indices.len();
    if k < 3 {
        return [f32::NAN; 5];
    }
    let inv_k = 1.0 / (k as f64);
    let mut mx = 0.0;
    let mut my = 0.0;
    let mut mz = 0.0;
    for &idx in k_indices {
        let p = pts[idx];
        mx += p[0];
        my += p[1];
        mz += p[2];
    }
    mx *= inv_k;
    my *= inv_k;
    mz *= inv_k;

    let mut cxx = 0.0;
    let mut cxy = 0.0;
    let mut cxz = 0.0;
    let mut cyy = 0.0;
    let mut cyz = 0.0;
    let mut czz = 0.0;
    for &idx in k_indices {
        let p = pts[idx];
        let dx = p[0] - mx;
        let dy = p[1] - my;
        let dz = p[2] - mz;
        cxx += dx * dx;
        cxy += dx * dy;
        cxz += dx * dz;
        cyy += dy * dy;
        cyz += dy * dz;
        czz += dz * dz;
    }
    cxx *= inv_k;
    cxy *= inv_k;
    cxz *= inv_k;
    cyy *= inv_k;
    cyz *= inv_k;
    czz *= inv_k;

    let mat = Matrix3::new(cxx, cxy, cxz, cxy, cyy, cyz, cxz, cyz, czz);
    let eig = mat.symmetric_eigen();

    // Sort eigenvalues ascending: e3 <= e2 <= e1
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));

    let e3 = eig.eigenvalues[order[0]].max(0.0) as f32;
    let e2 = eig.eigenvalues[order[1]].max(0.0) as f32;
    let e1 = eig.eigenvalues[order[2]].max(0.0) as f32;
    let esum = e1 + e2 + e3 + EPS;

    // Normal vector is the eigenvector of the smallest eigenvalue (order[0])
    let nz = eig.eigenvectors[(2, order[0])].abs() as f32;

    let planarity = (e2 - e3) / (e1 + EPS);
    let linearity = (e1 - e2) / (e1 + EPS);
    let sphericity = e3 / (e1 + EPS);
    let verticality = 1.0 - nz;
    let surface_variation = e3 / esum;

    [planarity, linearity, sphericity, verticality, surface_variation]
}

/// Extract all 49 features for every point in `cloud`.
pub fn extract_features(cloud: &PointCloud, params: &FeatureParams) -> FeatureTable {
    let n = cloud.len();
    if n == 0 {
        return FeatureTable {
            columns: vec![Vec::new(); FEATURE_COLUMNS.len()],
            n_points: 0,
        };
    }

    // Shift XYZ locally for numerical stability
    let min_x = cloud.x.iter().copied().fold(f64::INFINITY, f64::min);
    let min_y = cloud.y.iter().copied().fold(f64::INFINITY, f64::min);
    let min_z = cloud.z.iter().copied().fold(f64::INFINITY, f64::min);

    let x: Vec<f64> = cloud.x.iter().map(|&v| v - min_x).collect();
    let y: Vec<f64> = cloud.y.iter().map(|&v| v - min_y).collect();
    let z: Vec<f64> = cloud.z.iter().map(|&v| v - min_z).collect();

    // 1. Return & scan metadata
    let ret_num = cloud.return_number.clone();
    let num_ret = cloud.number_of_returns.clone();
    let ret_ratio: Vec<f32> = (0..n).map(|i| ret_num[i] / num_ret[i]).collect();
    let is_last_ret: Vec<f32> = (0..n)
        .map(|i| if (ret_num[i] - num_ret[i]).abs() < 0.5 { 1.0 } else { 0.0 })
        .collect();
    let is_single_ret: Vec<f32> = (0..n)
        .map(|i| if (num_ret[i] - 1.0).abs() < 0.5 { 1.0 } else { 0.0 })
        .collect();
    let abs_scan_angle = cloud.scan_angle.clone();
    let edge_of_flight_line = cloud.edge_of_flight_line.clone();
    let scan_channel = cloud.scan_channel.clone();

    // 2. Grid stats (5m and 20m) & relative intensity
    let intensity_zero: Vec<f32> = cloud
        .intensity
        .iter()
        .map(|&v| if v == 0.0 { 1.0 } else { 0.0 })
        .collect();
    let intensity_z_swath = robust_z_per_group(&cloud.intensity, &cloud.point_source_id);
    let gs5 = compute_grid_stats(&x, &y, &z, &cloud.intensity, 5.0);
    let gs20 = compute_grid_stats(&x, &y, &z, &cloud.intensity, 20.0);

    // 3. ELM, SMRF+HAG, Euclidean clusters
    let is_elm_low = compute_elm_low(&x, &y, &z, params.elm_cell, params.elm_threshold);
    let rough_hag = compute_smrf_hag(&x, &y, &z, &is_elm_low, params, &gs20.dz_p05);
    let log_cluster_size = compute_log_cluster_size(&x, &y, &z, params.cluster_tolerance);

    // 4. Optional Riegl extra dimensions
    let (reflectance, reflectance_local_z_c20) = match &cloud.reflectance {
        Some(v) => (v.clone(), cell_local_z(v, &gs20.cell_ids)),
        None => (vec![f32::NAN; n], vec![f32::NAN; n]),
    };
    let (amplitude, amplitude_local_z_c20) = match &cloud.amplitude {
        Some(v) => (v.clone(), cell_local_z(v, &gs20.cell_ids)),
        None => (vec![f32::NAN; n], vec![f32::NAN; n]),
    };
    let (deviation, deviation_local_z_c20) = match &cloud.deviation {
        Some(v) => (v.clone(), cell_local_z(v, &gs20.cell_ids)),
        None => (vec![f32::NAN; n], vec![f32::NAN; n]),
    };
    let pulse_width = match &cloud.pulse_width {
        Some(v) => v.clone(),
        None => vec![f32::NAN; n],
    };

    // 5. Parallel 3D k-NN distances, radius neighbor counts, and k=10 / k=32 covariance geometry
    let pts: Vec<[f64; 3]> = (0..n).map(|i| [x[i], y[i], z[i]]).collect();
    let tree: ImmutableKdTree<f64, 3> =
        ImmutableKdTree::new_from_slice(&pts).expect("failed to build 3D k-d tree");
    let k_eff = NonZero::new(n.min(32)).unwrap();

    // Per-point tuple: [d_k1, d_k5, d_k15, d_k31, d_ratio_31_5, d_mean_15, n_r1, n_r4, cov10(5), cov32(5)] = 18 floats
    let knn_geom: Vec<[f32; 18]> = (0..n)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(32),
            |idx_buf, i| {
                let q = pts[i];
                let nbrs = tree
                    .query(&q)
                    .nearest_n::<SquaredEuclidean<f64>>(k_eff)
                    .execute();
                idx_buf.clear();
                for nb in &nbrs {
                    idx_buf.push(nb.item as usize);
                }

                let get_d = |pos: usize| -> f32 {
                    if pos < nbrs.len() {
                        nbrs[pos].distance.sqrt() as f32
                    } else {
                        f32::NAN
                    }
                };

                let d1 = get_d(1);
                let d5 = get_d(5);
                let d15 = get_d(15);
                let d31 = get_d(31);
                let d_ratio = d31 / (d5 + EPS);

                let end15 = nbrs.len().min(16);
                let d_mean_15 = if end15 > 1 {
                    let s: f64 = nbrs[1..end15].iter().map(|nb| nb.distance.sqrt()).sum();
                    (s / ((end15 - 1) as f64)) as f32
                } else {
                    f32::NAN
                };

                let nr1 = (tree
                    .query(&q)
                    .within::<SquaredEuclidean<f64>>(1.0)
                    .unsorted()
                    .execute()
                    .len() as f32
                    - 1.0)
                    .max(0.0);
                let nr4 = (tree
                    .query(&q)
                    .within::<SquaredEuclidean<f64>>(16.0)
                    .unsorted()
                    .execute()
                    .len() as f32
                    - 1.0)
                    .max(0.0);

                let c10 = cov_descriptors(&pts, &idx_buf[..idx_buf.len().min(10)]);
                let c32 = cov_descriptors(&pts, idx_buf);

                [
                    d1, d5, d15, d31, d_ratio, d_mean_15, nr1, nr4, c10[0], c10[1], c10[2], c10[3],
                    c10[4], c32[0], c32[1], c32[2], c32[3], c32[4],
                ]
            },
        )
        .collect();

    let mut d_k1 = Vec::with_capacity(n);
    let mut d_k5 = Vec::with_capacity(n);
    let mut d_k15 = Vec::with_capacity(n);
    let mut d_k31 = Vec::with_capacity(n);
    let mut d_ratio_31_5 = Vec::with_capacity(n);
    let mut d_mean_15 = Vec::with_capacity(n);
    let mut n_neighbors_r1 = Vec::with_capacity(n);
    let mut n_neighbors_r4 = Vec::with_capacity(n);
    let mut planarity_k10 = Vec::with_capacity(n);
    let mut linearity_k10 = Vec::with_capacity(n);
    let mut sphericity_k10 = Vec::with_capacity(n);
    let mut verticality_k10 = Vec::with_capacity(n);
    let mut surface_variation_k10 = Vec::with_capacity(n);
    let mut planarity_k32 = Vec::with_capacity(n);
    let mut linearity_k32 = Vec::with_capacity(n);
    let mut sphericity_k32 = Vec::with_capacity(n);
    let mut verticality_k32 = Vec::with_capacity(n);
    let mut surface_variation_k32 = Vec::with_capacity(n);

    for row in knn_geom {
        d_k1.push(row[0]);
        d_k5.push(row[1]);
        d_k15.push(row[2]);
        d_k31.push(row[3]);
        d_ratio_31_5.push(row[4]);
        d_mean_15.push(row[5]);
        n_neighbors_r1.push(row[6]);
        n_neighbors_r4.push(row[7]);
        planarity_k10.push(row[8]);
        linearity_k10.push(row[9]);
        sphericity_k10.push(row[10]);
        verticality_k10.push(row[11]);
        surface_variation_k10.push(row[12]);
        planarity_k32.push(row[13]);
        linearity_k32.push(row[14]);
        sphericity_k32.push(row[15]);
        verticality_k32.push(row[16]);
        surface_variation_k32.push(row[17]);
    }

    // 6. Cross-swath consistency
    let cross_swath_d3d =
        compute_cross_swath_d3d(&x, &y, &z, &cloud.point_source_id, 5.0, params.cross_swath_max_dist);

    let columns = vec![
        ret_num,
        num_ret,
        ret_ratio,
        is_last_ret,
        is_single_ret,
        abs_scan_angle,
        edge_of_flight_line,
        scan_channel,
        is_elm_low,
        rough_hag,
        log_cluster_size,
        intensity_zero,
        intensity_z_swath,
        gs5.dz_p05,
        gs5.dz_p50,
        gs5.dz_p95,
        gs5.i_ratio,
        gs5.i_local_z,
        gs20.dz_p05,
        gs20.dz_p50,
        gs20.dz_p95,
        gs20.i_ratio,
        gs20.i_local_z,
        reflectance,
        reflectance_local_z_c20,
        amplitude,
        amplitude_local_z_c20,
        deviation,
        deviation_local_z_c20,
        pulse_width,
        d_k1,
        d_k5,
        d_k15,
        d_k31,
        d_ratio_31_5,
        d_mean_15,
        n_neighbors_r1,
        n_neighbors_r4,
        planarity_k10,
        linearity_k10,
        sphericity_k10,
        verticality_k10,
        surface_variation_k10,
        planarity_k32,
        linearity_k32,
        sphericity_k32,
        verticality_k32,
        surface_variation_k32,
        cross_swath_d3d,
    ];
    debug_assert_eq!(columns.len(), FEATURE_COLUMNS.len());

    FeatureTable {
        columns,
        n_points: n,
    }
}
