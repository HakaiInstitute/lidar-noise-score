//! Pure-Rust extraction of all 49 aerial LiDAR noise features (exact schema parity with Python).

use std::collections::HashMap;
use std::num::NonZero;
use std::time::{Duration, Instant};

use kiddo::{ImmutableKdTree, SquaredEuclidean};
use nalgebra::Matrix3;
use rayon::prelude::*;

use crate::las_io::PointCloud;

const EPS: f32 = 1e-6;
const MAX_PACKED_COORD: f64 = 1_000_000.0; // fits in 20 bits (< 2^21)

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

/// Per-stage wall-clock timing breakdown for `extract_features_timed`.
#[derive(Debug, Default, Clone, Copy)]
pub struct FeatureTimings {
    pub meta_grid: Duration,
    pub elm: Duration,
    pub smrf_hag: Duration,
    pub cluster: Duration,
    pub extra_dims: Duration,
    pub knn_build: Duration,
    pub knn_cov: Duration,
    pub radius: Duration,
    pub cross_swath: Duration,
}

impl FeatureTimings {
    pub fn total(&self) -> Duration {
        self.meta_grid
            + self.elm
            + self.smrf_hag
            + self.cluster
            + self.extra_dims
            + self.knn_build
            + self.knn_cov
            + self.radius
            + self.cross_swath
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.meta_grid += other.meta_grid;
        self.elm += other.elm;
        self.smrf_hag += other.smrf_hag;
        self.cluster += other.cluster;
        self.extra_dims += other.extra_dims;
        self.knn_build += other.knn_build;
        self.knn_cov += other.knn_cov;
        self.radius += other.radius;
        self.cross_swath += other.cross_swath;
    }
}

/// Compact open-addressed hash table mapping 63-bit packed voxel keys -> `u32` index.
struct VoxelMap {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
}

impl VoxelMap {
    fn new(expected: usize) -> Self {
        let cap = (expected.saturating_mul(2)).next_power_of_two().max(16);
        Self {
            keys: vec![u64::MAX; cap],
            vals: vec![0; cap],
            mask: cap - 1,
        }
    }

    #[inline(always)]
    fn hash(key: u64) -> usize {
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h ^ (h >> 32)) as usize
    }

    #[inline(always)]
    fn insert(&mut self, key: u64, val: u32) {
        let mut slot = Self::hash(key) & self.mask;
        while self.keys[slot] != u64::MAX {
            slot = (slot + 1) & self.mask;
        }
        self.keys[slot] = key;
        self.vals[slot] = val;
    }

    #[inline(always)]
    fn get(&self, key: u64) -> Option<u32> {
        let mut slot = Self::hash(key) & self.mask;
        loop {
            let k = self.keys[slot];
            if k == key {
                return Some(self.vals[slot]);
            }
            if k == u64::MAX {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

#[inline(always)]
fn pack_3d(gx: u64, gy: u64, gz: u64) -> u64 {
    (gx << 42) | (gy << 21) | gz
}

#[inline(always)]
fn unpack_3d(key: u64) -> (u64, u64, u64) {
    let mask = (1u64 << 21) - 1;
    ((key >> 42) & mask, (key >> 21) & mask, key & mask)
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

fn robust_z_per_group(values: &[f32], groups: &[i32], core_n: usize) -> Vec<f32> {
    let mut by_group: HashMap<i32, Vec<u32>> = HashMap::new();
    for (i, &g) in groups.iter().enumerate() {
        by_group.entry(g).or_default().push(i as u32);
    }

    let groups_vec: Vec<Vec<u32>> = by_group.into_values().collect();
    let stats: Vec<(f32, f32)> = groups_vec
        .par_iter()
        .map(|indices| {
            let mut scratch: Vec<f32> = indices
                .iter()
                .map(|&i| values[i as usize])
                .filter(|v| v.is_finite())
                .collect();
            if scratch.is_empty() {
                return (f32::NAN, 1.0);
            }
            scratch.sort_unstable_by(f32::total_cmp);
            let med = percentile_sorted(&scratch, 50.0);
            let q25 = percentile_sorted(&scratch, 25.0);
            let q75 = percentile_sorted(&scratch, 75.0);
            (med, (q75 - q25) + EPS)
        })
        .collect();

    let mut out = vec![0.0f32; core_n];
    for (indices, (med, denom)) in groups_vec.iter().zip(stats.iter()) {
        if !med.is_finite() {
            continue;
        }
        let inv_denom = 1.0 / *denom;
        for &idx in indices {
            let i = idx as usize;
            if i < core_n {
                out[i] = (values[i] - *med) * inv_denom;
            }
        }
    }
    out
}

/// Flat CSR grouping of point indices by 2D grid cell.
struct CellGroups {
    order: Vec<u32>,
    ranges: Vec<(u32, u32)>,
}

fn build_2d_cell_groups(x: &[f64], y: &[f64], cell: f64) -> CellGroups {
    let n = x.len();
    let inv_cell = 1.0 / cell;
    let mut pairs: Vec<(u64, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let cx = (x[i] * inv_cell).floor().max(0.0) as u64;
            let cy = (y[i] * inv_cell).floor().max(0.0) as u64;
            ((cx << 32) | (cy & 0xFFFF_FFFF), i as u32)
        })
        .collect();
    pairs.par_sort_unstable_by_key(|&(k, _)| k);

    let mut order = Vec::with_capacity(n);
    let mut ranges = Vec::with_capacity(n / 16 + 1);
    let mut start = 0u32;
    for i in 0..n {
        order.push(pairs[i].1);
        if i + 1 == n || pairs[i + 1].0 != pairs[i].0 {
            ranges.push((start, (i + 1) as u32));
            start = (i + 1) as u32;
        }
    }
    CellGroups { order, ranges }
}

struct GridStats {
    groups: CellGroups,
    dz_p05: Vec<f32>,
    dz_p50: Vec<f32>,
    dz_p95: Vec<f32>,
    i_ratio: Vec<f32>,
    i_local_z: Vec<f32>,
}

fn compute_grid_stats(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    intensity: &[f32],
    cell: f64,
    core_n: usize,
) -> GridStats {
    let groups = build_2d_cell_groups(x, y, cell);
    let cell_stats: Vec<[f32; 5]> = groups
        .ranges
        .par_iter()
        .map_init(
            || (Vec::with_capacity(64), Vec::with_capacity(64)),
            |(zbuf, ibuf), &(s, e)| {
                zbuf.clear();
                ibuf.clear();
                for &idx in &groups.order[s as usize..e as usize] {
                    let i = idx as usize;
                    zbuf.push(z[i] as f32);
                    ibuf.push(intensity[i]);
                }
                zbuf.sort_unstable_by(f32::total_cmp);
                ibuf.sort_unstable_by(f32::total_cmp);

                let zp05 = percentile_sorted(zbuf, 5.0);
                let zp50 = percentile_sorted(zbuf, 50.0);
                let zp95 = percentile_sorted(zbuf, 95.0);
                let imed = percentile_sorted(ibuf, 50.0);
                let iiqr = percentile_sorted(ibuf, 75.0) - percentile_sorted(ibuf, 25.0);
                [zp05, zp50, zp95, imed, iiqr]
            },
        )
        .collect();

    let mut dz_p05 = vec![0.0f32; core_n];
    let mut dz_p50 = vec![0.0f32; core_n];
    let mut dz_p95 = vec![0.0f32; core_n];
    let mut i_ratio = vec![0.0f32; core_n];
    let mut i_local_z = vec![0.0f32; core_n];

    for (&(s, e), st) in groups.ranges.iter().zip(cell_stats.iter()) {
        let zp05 = st[0];
        let zp50 = st[1];
        let zp95 = st[2];
        let imed = st[3];
        let inv_imed1 = 1.0 / (imed + 1.0);
        let inv_iiqr1 = 1.0 / (st[4] + 1.0);
        for &idx in &groups.order[s as usize..e as usize] {
            let i = idx as usize;
            if i < core_n {
                let zi = z[i] as f32;
                dz_p05[i] = zi - zp05;
                dz_p50[i] = zi - zp50;
                dz_p95[i] = zi - zp95;
                i_ratio[i] = intensity[i] * inv_imed1;
                i_local_z[i] = (intensity[i] - imed) * inv_iiqr1;
            }
        }
    }

    GridStats {
        groups,
        dz_p05,
        dz_p50,
        dz_p95,
        i_ratio,
        i_local_z,
    }
}

fn cell_local_z_grouped(values: &[f32], groups: &CellGroups, core_n: usize) -> Vec<f32> {
    let cell_stats: Vec<(f32, f32)> = groups
        .ranges
        .par_iter()
        .map_init(
            || Vec::with_capacity(64),
            |buf, &(s, e)| {
                buf.clear();
                for &idx in &groups.order[s as usize..e as usize] {
                    let v = values[idx as usize];
                    if v.is_finite() {
                        buf.push(v);
                    }
                }
                if buf.is_empty() {
                    return (f32::NAN, 1.0);
                }
                buf.sort_unstable_by(f32::total_cmp);
                let med = percentile_sorted(buf, 50.0);
                let iqr = percentile_sorted(buf, 75.0) - percentile_sorted(buf, 25.0);
                (med, 1.0 / (iqr + 1.0))
            },
        )
        .collect();

    let mut out = vec![f32::NAN; core_n];
    for (&(s, e), &(med, inv_denom)) in groups.ranges.iter().zip(cell_stats.iter()) {
        if !med.is_finite() {
            continue;
        }
        for &idx in &groups.order[s as usize..e as usize] {
            let i = idx as usize;
            if i < core_n {
                let v = values[i];
                if v.is_finite() {
                    out[i] = (v - med) * inv_denom;
                }
            }
        }
    }
    out
}

/// Extended Local Minimum (ELM) low-noise filter matching PDAL `filters.elm` (unshifted + half-cell shifted pass).
fn compute_elm_low(x: &[f64], y: &[f64], z: &[f64], cell: f64, threshold: f64) -> Vec<f32> {
    let n = x.len();
    let mut out = vec![0.0f32; n];
    let inv_cell = 1.0 / cell;

    for &(ox, oy) in &[(0.0, 0.0), (cell * 0.5, cell * 0.5)] {
        let mut pairs: Vec<(u64, u32)> = (0..n)
            .into_par_iter()
            .filter_map(|i| {
                if out[i] > 0.5 {
                    return None;
                }
                let cx = ((x[i] + ox) * inv_cell).floor().max(0.0) as u64;
                let cy = ((y[i] + oy) * inv_cell).floor().max(0.0) as u64;
                Some(((cx << 32) | (cy & 0xFFFF_FFFF), i as u32))
            })
            .collect();
        pairs.par_sort_unstable_by_key(|&(k, _)| k);

        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        for i in 0..pairs.len() {
            if i + 1 == pairs.len() || pairs[i + 1].0 != pairs[i].0 {
                if i + 1 - start >= 2 {
                    ranges.push((start, i + 1));
                }
                start = i + 1;
            }
        }

        let flagged: Vec<u32> = ranges
            .par_iter()
            .flat_map_iter(|&(s, e)| {
                let m = e - s;
                let mut indices: Vec<u32> = pairs[s..e].iter().map(|&(_, idx)| idx).collect();
                indices.sort_unstable_by(|&a, &b| z[a as usize].total_cmp(&z[b as usize]));
                let max_low_cluster = (m / 3).clamp(1, 8).min(m - 1);
                let mut low_end = 0usize;
                for k in (0..max_low_cluster).rev() {
                    if z[indices[k + 1] as usize] - z[indices[k] as usize] > threshold {
                        low_end = k + 1;
                        break;
                    }
                }
                indices.truncate(low_end);
                indices
            })
            .collect();

        for idx in flagged {
            out[idx as usize] = 1.0;
        }
    }
    out
}

/// Disjoint-set union for exact Euclidean connected-component clustering.
struct UnionFind {
    parent: Vec<u32>,
    size: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            size: vec![1; n],
        }
    }

    #[inline(always)]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = self.parent[x as usize];
        }
        x
    }

    #[inline(always)]
    fn union(&mut self, a: u32, b: u32) {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.size[ra as usize] < self.size[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        self.size[ra as usize] += self.size[rb as usize];
    }
}

/// Exact Euclidean connected-component cluster size (`log1p(cluster_size)`), mathematically
/// equivalent to PDAL `filters.cluster` with `tolerance` and `min_points=1`.
fn compute_log_cluster_size(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    tolerance: f64,
    core_n: usize,
) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let inv_tol = 1.0 / tolerance;
    let tol_sq = tolerance * tolerance;

    let max_coord = x
        .iter()
        .chain(y.iter())
        .chain(z.iter())
        .copied()
        .fold(0.0f64, f64::max);

    if max_coord * inv_tol >= MAX_PACKED_COORD {
        return compute_log_cluster_size_fallback(x, y, z, tolerance, core_n);
    }

    // Build flat sorted CSR voxel grid
    let mut pairs: Vec<(u64, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let gx = (x[i] * inv_tol).floor().max(0.0) as u64;
            let gy = (y[i] * inv_tol).floor().max(0.0) as u64;
            let gz = (z[i] * inv_tol).floor().max(0.0) as u64;
            (pack_3d(gx, gy, gz), i as u32)
        })
        .collect();
    pairs.par_sort_unstable_by_key(|&(k, _)| k);

    let mut order: Vec<u32> = Vec::with_capacity(n);
    let mut voxels: Vec<(u64, u32, u32)> = Vec::with_capacity(n / 8 + 1);
    let mut start = 0u32;
    for i in 0..n {
        order.push(pairs[i].1);
        if i + 1 == n || pairs[i + 1].0 != pairs[i].0 {
            voxels.push((pairs[i].0, start, (i + 1) as u32));
            start = (i + 1) as u32;
        }
    }

    let mut vmap = VoxelMap::new(voxels.len());
    for (vi, &(key, _, _)) in voxels.iter().enumerate() {
        vmap.insert(key, vi as u32);
    }

    // Store XYZ in voxel-sorted order for cache-friendly inner loops
    let mut sx = Vec::with_capacity(n);
    let mut sy = Vec::with_capacity(n);
    let mut sz = Vec::with_capacity(n);
    for &idx in &order {
        let i = idx as usize;
        sx.push(x[i]);
        sy.push(y[i]);
        sz.push(z[i]);
    }

    let mut uf = UnionFind::new(n);
    let mut single_comp = vec![false; voxels.len()];

    // Pass 1: intra-voxel connections (in sorted-index space)
    for (vi, &(_, s, e)) in voxels.iter().enumerate() {
        let s = s as usize;
        let e = e as usize;
        if e - s <= 1 {
            single_comp[vi] = true;
            continue;
        }
        for a in s..e {
            let ax = sx[a];
            let ay = sy[a];
            let az = sz[a];
            let ra = uf.find(a as u32);
            for b in (a + 1)..e {
                if ra == uf.find(b as u32) {
                    continue;
                }
                let dx = ax - sx[b];
                let dy = ay - sy[b];
                let dz = az - sz[b];
                if dx * dx + dy * dy + dz * dz <= tol_sq {
                    uf.union(a as u32, b as u32);
                }
            }
        }
        let r0 = uf.find(s as u32);
        let mut all_same = true;
        for a in (s + 1)..e {
            if uf.find(a as u32) != r0 {
                all_same = false;
                break;
            }
        }
        single_comp[vi] = all_same;
    }

    // Pass 2: 13 forward neighbor voxels with exact single-component early-out
    const FORWARD_OFFSETS: [(i64, i64, i64); 13] = [
        (0, 0, 1),
        (0, 1, -1),
        (0, 1, 0),
        (0, 1, 1),
        (1, -1, -1),
        (1, -1, 0),
        (1, -1, 1),
        (1, 0, -1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, -1),
        (1, 1, 0),
        (1, 1, 1),
    ];

    for (vi, &(key, s1, e1)) in voxels.iter().enumerate() {
        let (gx, gy, gz) = unpack_3d(key);
        let s1 = s1 as usize;
        let e1 = e1 as usize;
        let sc1 = single_comp[vi];

        for &(ox, oy, oz) in &FORWARD_OFFSETS {
            let nx = gx as i64 + ox;
            let ny = gy as i64 + oy;
            let nz = gz as i64 + oz;
            if nx < 0 || ny < 0 || nz < 0 {
                continue;
            }
            let Some(vj) = vmap.get(pack_3d(nx as u64, ny as u64, nz as u64)) else {
                continue;
            };
            let (_, s2, e2) = voxels[vj as usize];
            let s2 = s2 as usize;
            let e2 = e2 as usize;

            if sc1 && single_comp[vj as usize] {
                if uf.find(s1 as u32) == uf.find(s2 as u32) {
                    continue;
                }
                'pair: for a in s1..e1 {
                    let ax = sx[a];
                    let ay = sy[a];
                    let az = sz[a];
                    for b in s2..e2 {
                        let dx = ax - sx[b];
                        let dy = ay - sy[b];
                        let dz = az - sz[b];
                        if dx * dx + dy * dy + dz * dz <= tol_sq {
                            uf.union(a as u32, b as u32);
                            break 'pair;
                        }
                    }
                }
            } else {
                for a in s1..e1 {
                    let ax = sx[a];
                    let ay = sy[a];
                    let az = sz[a];
                    for b in s2..e2 {
                        if uf.find(a as u32) == uf.find(b as u32) {
                            continue;
                        }
                        let dx = ax - sx[b];
                        let dy = ay - sy[b];
                        let dz = az - sz[b];
                        if dx * dx + dy * dy + dz * dz <= tol_sq {
                            uf.union(a as u32, b as u32);
                        }
                    }
                }
            }
        }
    }

    let mut out = vec![0.0f32; core_n];
    for (sorted_idx, &orig_idx) in order.iter().enumerate() {
        let orig = orig_idx as usize;
        if orig < core_n {
            let root = uf.find(sorted_idx as u32);
            out[orig] = (uf.size[root as usize] as f32).ln_1p();
        }
    }
    out
}

fn compute_log_cluster_size_fallback(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    tolerance: f64,
    core_n: usize,
) -> Vec<f32> {
    let n = x.len();
    let inv_tol = 1.0 / tolerance;
    let tol_sq = tolerance * tolerance;
    let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::with_capacity(n / 4 + 1);
    for i in 0..n {
        let key = (
            (x[i] * inv_tol).floor() as i64,
            (y[i] * inv_tol).floor() as i64,
            (z[i] * inv_tol).floor() as i64,
        );
        grid.entry(key).or_default().push(i as u32);
    }
    let mut uf = UnionFind::new(n);
    for (&(gx, gy, gz), cell_pts) in &grid {
        for a_idx in 0..cell_pts.len() {
            let i = cell_pts[a_idx];
            for &j in &cell_pts[(a_idx + 1)..] {
                if uf.find(i) == uf.find(j) {
                    continue;
                }
                let dx = x[i as usize] - x[j as usize];
                let dy = y[i as usize] - y[j as usize];
                let dz = z[i as usize] - z[j as usize];
                if dx * dx + dy * dy + dz * dz <= tol_sq {
                    uf.union(i, j);
                }
            }
        }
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
                                let dx = x[i as usize] - x[j as usize];
                                let dy = y[i as usize] - y[j as usize];
                                let dz = z[i as usize] - z[j as usize];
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
    (0..core_n)
        .map(|i| {
            let root = uf.find(i as u32);
            (uf.size[root as usize] as f32).ln_1p()
        })
        .collect()
}

/// Van Herk / Gil-Werman O(len) 1D sliding-window min/max (3 comparisons per element,
/// independent of window radius `r`, bit-exact with clamped boundaries).
#[inline]
fn sliding_1d_van_herk(
    src: &[f64],
    dst: &mut [f64],
    prefix: &mut [f64],
    suffix: &mut [f64],
    r: usize,
    is_min: bool,
) {
    let len = src.len();
    if len == 0 {
        return;
    }
    let w = 2 * r + 1;
    let op = |a: f64, b: f64| if is_min { a.min(b) } else { a.max(b) };

    let mut b_start = 0usize;
    while b_start < len {
        let b_end = (b_start + w).min(len);
        prefix[b_start] = src[b_start];
        for i in (b_start + 1)..b_end {
            prefix[i] = op(prefix[i - 1], src[i]);
        }
        suffix[b_end - 1] = src[b_end - 1];
        for i in (b_start..(b_end - 1)).rev() {
            suffix[i] = op(src[i], suffix[i + 1]);
        }
        b_start = b_end;
    }

    for i in 0..len {
        let lo = i.saturating_sub(r);
        let hi = (i + r).min(len - 1);
        let b_lo = lo / w;
        let b_hi = hi / w;
        dst[i] = if b_lo < b_hi {
            op(suffix[lo], prefix[hi])
        } else if lo == b_lo * w {
            prefix[hi]
        } else {
            suffix[lo]
        };
    }
}

/// Separable O(W*H) van Herk morphological erosion/dilation (parallelized across rows/columns).
fn morph_1d(src: &[f64], dst: &mut [f64], rows: usize, cols: usize, r: usize, is_min: bool) {
    let mut tmp = vec![0.0f64; rows * cols];

    // Horizontal pass (parallel over rows)
    tmp.par_chunks_mut(cols)
        .enumerate()
        .for_each_init(
            || (vec![0.0f64; cols], vec![0.0f64; cols]),
            |(prefix, suffix), (row, dst_row)| {
                let src_row = &src[row * cols..(row + 1) * cols];
                sliding_1d_van_herk(src_row, dst_row, prefix, suffix, r, is_min);
            },
        );

    // Transpose tmp (rows x cols) -> tmp_t (cols x rows), run vertical pass in parallel, write dst
    let mut tmp_t = vec![0.0f64; rows * cols];
    for row in 0..rows {
        let base = row * cols;
        for col in 0..cols {
            tmp_t[col * rows + row] = tmp[base + col];
        }
    }

    let mut dst_t = vec![0.0f64; rows * cols];
    dst_t
        .par_chunks_mut(rows)
        .enumerate()
        .for_each_init(
            || (vec![0.0f64; rows], vec![0.0f64; rows]),
            |(prefix, suffix), (col, dst_col)| {
                let src_col = &tmp_t[col * rows..(col + 1) * rows];
                sliding_1d_van_herk(src_col, dst_col, prefix, suffix, r, is_min);
            },
        );

    for row in 0..rows {
        let base = row * cols;
        for col in 0..cols {
            dst[base + col] = dst_t[col * rows + row];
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
    core_n: usize,
) -> Vec<f32> {
    let n = x.len();
    if n < 10 {
        return fallback_hag[..core_n].to_vec();
    }

    let max_x = x.iter().copied().fold(0.0f64, f64::max);
    let max_y = y.iter().copied().fold(0.0f64, f64::max);
    let cell = params.smrf_cell;
    let cols = ((max_x / cell).floor() as usize + 1).max(1);
    let rows = ((max_y / cell).floor() as usize + 1).max(1);

    if rows.saturating_mul(cols) > 4_000_000 {
        return fallback_hag[..core_n].to_vec();
    }

    let inv_cell = 1.0 / cell;
    let mut z_min = vec![f64::NAN; rows * cols];
    for i in 0..n {
        if elm_low[i] > 0.5 {
            continue;
        }
        let c = ((x[i] * inv_cell).floor() as usize).min(cols - 1);
        let r = ((y[i] * inv_cell).floor() as usize).min(rows - 1);
        let idx = r * cols + c;
        if !z_min[idx].is_finite() || z[i] < z_min[idx] {
            z_min[idx] = z[i];
        }
    }

    let mut filled = z_min.clone();
    inpaint_grid(&mut filled, rows, cols, rows.max(cols).min(64));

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

    let mut ground_grid = vec![f64::NAN; rows * cols];
    let mut any_ground_cell = false;
    for idx in 0..(rows * cols) {
        if !is_obj[idx] && z_min[idx].is_finite() {
            ground_grid[idx] = z_min[idx];
            any_ground_cell = true;
        }
    }
    if !any_ground_cell {
        return fallback_hag[..core_n].to_vec();
    }
    inpaint_grid(&mut ground_grid, rows, cols, rows.max(cols).min(128));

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

    let mut ground_xy: Vec<[f32; 2]> = Vec::new();
    let mut ground_z: Vec<f32> = Vec::new();
    for i in 0..n {
        if elm_low[i] > 0.5 {
            continue;
        }
        let c = ((x[i] * inv_cell).floor() as usize).min(cols - 1);
        let r = ((y[i] * inv_cell).floor() as usize).min(rows - 1);
        let idx = r * cols + c;
        let dz = (z[i] - ground_grid[idx]).abs();
        let thr = params.smrf_threshold + params.smrf_scalar * slope_grid[idx];
        if dz <= thr {
            ground_xy.push([x[i] as f32, y[i] as f32]);
            ground_z.push(z[i] as f32);
        }
    }

    if ground_xy.is_empty() {
        return (0..core_n)
            .map(|i| {
                let c = ((x[i] * inv_cell).floor() as usize).min(cols - 1);
                let r = ((y[i] * inv_cell).floor() as usize).min(rows - 1);
                (z[i] - ground_grid[r * cols + c]) as f32
            })
            .collect();
    }

    let k_g = NonZero::new(ground_xy.len().min(6)).unwrap();
    let g_tree: ImmutableKdTree<f32, 2> =
        ImmutableKdTree::new_from_slice(&ground_xy).expect("failed to build 2D ground k-d tree");

    (0..core_n)
        .into_par_iter()
        .map(|i| {
            let nbrs = g_tree
                .query(&[x[i] as f32, y[i] as f32])
                .nearest_n::<SquaredEuclidean<f32>>(k_g)
                .execute();
            let mut w_sum = 0.0f64;
            let mut wz_sum = 0.0f64;
            for nb in &nbrs {
                let gz = ground_z[nb.item as usize] as f64;
                let d2 = nb.distance as f64;
                if d2 <= 1e-10 {
                    return (z[i] - gz) as f32;
                }
                let w = 1.0 / d2.sqrt();
                w_sum += w;
                wz_sum += w * gz;
            }
            (z[i] - (wz_sum / w_sum)) as f32
        })
        .collect()
}

/// Zero-allocation exact radius neighbor counts (`r=1.0m` and `r=4.0m`) using a flat CSR 3D voxel
/// grid of cell size 4.0m, processed in parallel per voxel so all points in a voxel share the
/// exact same L1-hot neighbor slices.
fn compute_radius_counts(
    pts: &[[f32; 3]],
    core_n: usize,
    tree_fallback: &ImmutableKdTree<f32, 3>,
) -> (Vec<f32>, Vec<f32>) {
    let n = pts.len();
    let max_coord = pts
        .iter()
        .fold(0.0f32, |acc, p| acc.max(p[0]).max(p[1]).max(p[2])) as f64;

    let cell = 4.0f32;
    let inv_cell = 0.25f32;

    if max_coord * (inv_cell as f64) >= MAX_PACKED_COORD {
        let mut r1 = vec![0.0f32; core_n];
        let mut r4 = vec![0.0f32; core_n];
        let pairs: Vec<(f32, f32)> = (0..core_n)
            .into_par_iter()
            .map(|i| {
                let q = pts[i];
                let c1 = (tree_fallback
                    .query(&q)
                    .within::<SquaredEuclidean<f32>>(1.0)
                    .unsorted()
                    .execute()
                    .len() as f32
                    - 1.0)
                    .max(0.0);
                let c4 = (tree_fallback
                    .query(&q)
                    .within::<SquaredEuclidean<f32>>(16.0)
                    .unsorted()
                    .execute()
                    .len() as f32
                    - 1.0)
                    .max(0.0);
                (c1, c4)
            })
            .collect();
        for (i, (c1, c4)) in pairs.into_iter().enumerate() {
            r1[i] = c1;
            r4[i] = c4;
        }
        return (r1, r4);
    }

    let _ = cell;
    let mut pairs: Vec<(u64, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = pts[i];
            let gx = (p[0] * inv_cell).floor().max(0.0) as u64;
            let gy = (p[1] * inv_cell).floor().max(0.0) as u64;
            let gz = (p[2] * inv_cell).floor().max(0.0) as u64;
            (pack_3d(gx, gy, gz), i as u32)
        })
        .collect();
    pairs.par_sort_unstable_by_key(|&(k, _)| k);

    let mut order = Vec::with_capacity(n);
    let mut sorted_pts = Vec::with_capacity(n);
    let mut voxels: Vec<(u64, u32, u32)> = Vec::with_capacity(n / 16 + 1);
    let mut start = 0u32;
    for i in 0..n {
        let orig = pairs[i].1;
        order.push(orig);
        sorted_pts.push(pts[orig as usize]);
        if i + 1 == n || pairs[i + 1].0 != pairs[i].0 {
            voxels.push((pairs[i].0, start, (i + 1) as u32));
            start = (i + 1) as u32;
        }
    }

    let mut vmap = VoxelMap::new(voxels.len());
    for (vi, &(key, _, _)) in voxels.iter().enumerate() {
        vmap.insert(key, vi as u32);
    }

    // Compute counts in parallel per voxel into sorted-order buffers, then scatter to core_n
    let voxel_results: Vec<Vec<(u32, f32, f32)>> = voxels
        .par_iter()
        .map(|&(key, s, e)| {
            let s = s as usize;
            let e = e as usize;
            let mut has_core = false;
            for &orig in &order[s..e] {
                if (orig as usize) < core_n {
                    has_core = true;
                    break;
                }
            }
            if !has_core {
                return Vec::new();
            }

            let (gx, gy, gz) = unpack_3d(key);
            let mut nb_slices: [(usize, usize); 27] = [(0, 0); 27];
            let mut n_nb = 0usize;
            for ox in -1..=1i64 {
                let nx = gx as i64 + ox;
                if nx < 0 {
                    continue;
                }
                for oy in -1..=1i64 {
                    let ny = gy as i64 + oy;
                    if ny < 0 {
                        continue;
                    }
                    for oz in -1..=1i64 {
                        let nz = gz as i64 + oz;
                        if nz < 0 {
                            continue;
                        }
                        if let Some(vj) = vmap.get(pack_3d(nx as u64, ny as u64, nz as u64)) {
                            let (_, ns, ne) = voxels[vj as usize];
                            nb_slices[n_nb] = (ns as usize, ne as usize);
                            n_nb += 1;
                        }
                    }
                }
            }

            let mut out = Vec::with_capacity(e - s);
            for pos in s..e {
                let orig = order[pos];
                if (orig as usize) >= core_n {
                    continue;
                }
                let p = sorted_pts[pos];
                let px = p[0];
                let py = p[1];
                let pz = p[2];
                let mut c1 = 0u32;
                let mut c4 = 0u32;
                for &(ns, ne) in &nb_slices[..n_nb] {
                    for q in &sorted_pts[ns..ne] {
                        let dx = px - q[0];
                        let dy = py - q[1];
                        let dz = pz - q[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 <= 16.0 {
                            c4 += 1;
                            if d2 <= 1.0 {
                                c1 += 1;
                            }
                        }
                    }
                }
                out.push((
                    orig,
                    c1.saturating_sub(1) as f32,
                    c4.saturating_sub(1) as f32,
                ));
            }
            out
        })
        .collect();

    let mut n_r1 = vec![0.0f32; core_n];
    let mut n_r4 = vec![0.0f32; core_n];
    for chunk in voxel_results {
        for (orig, c1, c4) in chunk {
            let i = orig as usize;
            n_r1[i] = c1;
            n_r4[i] = c4;
        }
    }
    (n_r1, n_r4)
}

/// 3D distance to nearest point from a different `PointSourceId` inside 2D overlap,
/// computed with a 1 m 2D CSR grid + coarse 5 m O(1) non-overlap skip + exact expanding-ring
/// early termination (stays fast even on dense 50+ pts/m² multi-swath overlap).
fn compute_cross_swath_d3d(
    pts: &[[f32; 3]],
    psid: &[i32],
    core_n: usize,
    overlap_2d_radius: f32,
    max_dist: f32,
) -> Vec<f32> {
    let n = pts.len();
    let mut out = vec![f32::NAN; core_n];
    if n < 2 || core_n == 0 {
        return out;
    }

    let first_s = psid[0];
    if !psid.iter().any(|&s| s != first_s) {
        return out;
    }

    let cell = overlap_2d_radius.min(1.0);
    let inv_cell = 1.0 / cell;
    let r2d_sq = overlap_2d_radius * overlap_2d_radius;
    let max_d_sq = max_dist * max_dist;
    let max_ring_d3 = (max_dist / cell).ceil() as i64;

    let max_xy = pts
        .iter()
        .fold(0.0f32, |acc, p| acc.max(p[0]).max(p[1])) as f64;
    if max_xy * (inv_cell as f64) >= 1_000_000_000.0 {
        return compute_cross_swath_d3d_kdtree(pts, psid, core_n, overlap_2d_radius, max_dist);
    }

    // Build flat sorted CSR 1 m 2D cell grid
    let mut pairs: Vec<(u64, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = pts[i];
            let gx = (p[0] * inv_cell).floor().max(0.0) as u64;
            let gy = (p[1] * inv_cell).floor().max(0.0) as u64;
            ((gx << 32) | (gy & 0xFFFF_FFFF), i as u32)
        })
        .collect();
    pairs.par_sort_unstable_by_key(|&(k, _)| k);

    let mut order = Vec::with_capacity(n);
    let mut sorted_pts = Vec::with_capacity(n);
    let mut sorted_psid = Vec::with_capacity(n);
    // (key, start, end, uniform_swath or i32::MIN if mixed)
    let mut cells: Vec<(u64, u32, u32, i32)> = Vec::with_capacity(n / 8 + 1);

    let mut start = 0u32;
    let mut cur_swath = psid[pairs[0].1 as usize];
    for i in 0..n {
        let orig = pairs[i].1;
        let s = psid[orig as usize];
        if s != cur_swath {
            cur_swath = i32::MIN;
        }
        order.push(orig);
        sorted_pts.push(pts[orig as usize]);
        sorted_psid.push(s);
        if i + 1 == n || pairs[i + 1].0 != pairs[i].0 {
            cells.push((pairs[i].0, start, (i + 1) as u32, cur_swath));
            start = (i + 1) as u32;
            if i + 1 < n {
                cur_swath = psid[pairs[i + 1].1 as usize];
            }
        }
    }

    let mut cmap = VoxelMap::new(cells.len());
    // Coarse cell grid (size >= overlap_2d_radius) for O(1) non-overlap interior short-circuit
    let coarse_ratio = (overlap_2d_radius / cell).ceil().max(1.0) as u64;
    let mut coarse_swath: HashMap<u64, i32> = HashMap::with_capacity(cells.len() / 16 + 16);
    for (ci, &(key, _, _, sw)) in cells.iter().enumerate() {
        cmap.insert(key, ci as u32);
        let cx = (key >> 32) / coarse_ratio;
        let cy = (key & 0xFFFF_FFFF) / coarse_ratio;
        let ckey = (cx << 32) | cy;
        coarse_swath
            .entry(ckey)
            .and_modify(|e| {
                if *e != sw {
                    *e = i32::MIN;
                }
            })
            .or_insert(sw);
    }

    let cell_results: Vec<Vec<(u32, f32)>> = cells
        .par_iter()
        .map(|&(key, s, e, cell_swath)| {
            let s = s as usize;
            let e = e as usize;
            let mut has_core = false;
            for &orig in &order[s..e] {
                if (orig as usize) < core_n {
                    has_core = true;
                    break;
                }
            }
            if !has_core {
                return Vec::new();
            }

            let gx = (key >> 32) as i64;
            let gy = (key & 0xFFFF_FFFF) as i64;

            // O(1) short-circuit for non-overlap interior regions using coarse 5m swath map
            if cell_swath != i32::MIN {
                let cx = gx / (coarse_ratio as i64);
                let cy = gy / (coarse_ratio as i64);
                let mut all_same = true;
                'coarse: for ox in -1..=1i64 {
                    let nx = cx + ox;
                    if nx < 0 {
                        continue;
                    }
                    for oy in -1..=1i64 {
                        let ny = cy + oy;
                        if ny < 0 {
                            continue;
                        }
                        let ckey = ((nx as u64) << 32) | (ny as u64);
                        if let Some(&sw) = coarse_swath.get(&ckey) {
                            if sw != cell_swath {
                                all_same = false;
                                break 'coarse;
                            }
                        }
                    }
                }
                if all_same {
                    return Vec::new();
                }
            }

            let cell_x0 = (gx as f32) * cell;
            let cell_x1 = cell_x0 + cell;
            let cell_y0 = (gy as f32) * cell;
            let cell_y1 = cell_y0 + cell;

            let mut res = Vec::with_capacity(e - s);
            for pos in s..e {
                let orig = order[pos];
                if (orig as usize) >= core_n {
                    continue;
                }
                let p = sorted_pts[pos];
                let px = p[0];
                let py = p[1];
                let pz = p[2];
                let my_s = sorted_psid[pos];

                let d_edge = (px - cell_x0)
                    .min(cell_x1 - px)
                    .min(py - cell_y0)
                    .min(cell_y1 - py)
                    .max(0.0);

                let mut has_overlap = false;
                let mut best_d3_sq = max_d_sq;

                for ring in 0..=max_ring_d3 {
                    let min_cur_d = if ring == 0 {
                        0.0
                    } else {
                        ((ring - 1) as f32) * cell + d_edge
                    };
                    let min_cur_d2 = min_cur_d * min_cur_d;
                    if !has_overlap && min_cur_d2 > r2d_sq {
                        break;
                    }
                    if has_overlap && min_cur_d2 >= best_d3_sq {
                        break;
                    }

                    // Visit every cell on the Chebyshev perimeter max(|ox|, |oy|) == ring
                    for ox in -ring..=ring {
                        let nx = gx + ox;
                        if nx < 0 {
                            continue;
                        }
                        let y_step = if ox.abs() == ring { 1 } else { (2 * ring).max(1) };
                        let mut oy = -ring;
                        while oy <= ring {
                            let ny = gy + oy;
                            oy += y_step;
                            if ny < 0 {
                                continue;
                            }
                            let nkey = ((nx as u64) << 32) | (ny as u64);
                            let Some(cj) = cmap.get(nkey) else {
                                continue;
                            };
                            let (_, ns, ne, sw) = cells[cj as usize];
                            if sw == my_s {
                                continue;
                            }

                            if ring > 0 {
                                let bx0 = (nx as f32) * cell;
                                let bx1 = bx0 + cell;
                                let by0 = (ny as f32) * cell;
                                let by1 = by0 + cell;
                                let cdx = if px < bx0 {
                                    bx0 - px
                                } else if px > bx1 {
                                    px - bx1
                                } else {
                                    0.0
                                };
                                let cdy = if py < by0 {
                                    by0 - py
                                } else if py > by1 {
                                    py - by1
                                } else {
                                    0.0
                                };
                                let cell_d2 = cdx * cdx + cdy * cdy;
                                if cell_d2 >= best_d3_sq {
                                    continue;
                                }
                            }

                            let ns = ns as usize;
                            let ne = ne as usize;
                            if sw != i32::MIN {
                                for q in &sorted_pts[ns..ne] {
                                    let dx = px - q[0];
                                    let dy = py - q[1];
                                    let d2 = dx * dx + dy * dy;
                                    if d2 <= r2d_sq {
                                        has_overlap = true;
                                    }
                                    if d2 < best_d3_sq {
                                        let dz = pz - q[2];
                                        let d3 = d2 + dz * dz;
                                        if d3 < best_d3_sq {
                                            best_d3_sq = d3;
                                        }
                                    }
                                }
                            } else {
                                for idx in ns..ne {
                                    if sorted_psid[idx] == my_s {
                                        continue;
                                    }
                                    let q = sorted_pts[idx];
                                    let dx = px - q[0];
                                    let dy = py - q[1];
                                    let d2 = dx * dx + dy * dy;
                                    if d2 <= r2d_sq {
                                        has_overlap = true;
                                    }
                                    if d2 < best_d3_sq {
                                        let dz = pz - q[2];
                                        let d3 = d2 + dz * dz;
                                        if d3 < best_d3_sq {
                                            best_d3_sq = d3;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if has_overlap {
                    res.push((orig, best_d3_sq.sqrt()));
                }
            }
            res
        })
        .collect();

    for chunk in cell_results {
        for (orig, v) in chunk {
            out[orig as usize] = v;
        }
    }
    out
}

fn compute_cross_swath_d3d_kdtree(
    pts: &[[f32; 3]],
    psid: &[i32],
    core_n: usize,
    overlap_2d_radius: f32,
    max_dist: f32,
) -> Vec<f32> {
    let n = pts.len();
    let mut out = vec![f32::NAN; core_n];
    let mut by_swath_core: HashMap<i32, Vec<usize>> = HashMap::new();
    for (i, &s) in psid.iter().take(core_n).enumerate() {
        by_swath_core.entry(s).or_default().push(i);
    }

    let r2d_sq = overlap_2d_radius * overlap_2d_radius;
    let max_d_sq = max_dist * max_dist;

    for (&swath, core_indices) in &by_swath_core {
        if core_indices.is_empty() {
            continue;
        }
        let mut other_xy: Vec<[f32; 2]> = Vec::with_capacity(n);
        let mut other_xyz: Vec<[f32; 3]> = Vec::with_capacity(n);
        for i in 0..n {
            if psid[i] != swath {
                let p = pts[i];
                other_xy.push([p[0], p[1]]);
                other_xyz.push(p);
            }
        }
        if other_xy.is_empty() {
            continue;
        }
        let (tree_2d, tree_3d) = rayon::join(
            || {
                ImmutableKdTree::<f32, 2>::new_from_slice(&other_xy)
                    .expect("failed to build 2D cross-swath k-d tree")
            },
            || {
                ImmutableKdTree::<f32, 3>::new_from_slice(&other_xyz)
                    .expect("failed to build 3D cross-swath k-d tree")
            },
        );

        let swath_vals: Vec<(usize, f32)> = core_indices
            .par_iter()
            .filter_map(|&i| {
                let p = pts[i];
                let d2 = tree_2d
                    .query(&[p[0], p[1]])
                    .nearest_one::<SquaredEuclidean<f32>>()
                    .execute()
                    .distance;
                if d2 > r2d_sq {
                    return None;
                }
                let d3_sq = tree_3d
                    .query(&p)
                    .nearest_one::<SquaredEuclidean<f32>>()
                    .execute()
                    .distance;
                let d3 = if d3_sq < max_d_sq {
                    d3_sq.sqrt()
                } else {
                    max_dist
                };
                Some((i, d3))
            })
            .collect();

        for (i, v) in swath_vals {
            out[i] = v;
        }
    }
    out
}

/// Fast closed-form 3×3 symmetric covariance descriptors `[planarity, linearity, sphericity,
/// verticality, surface_variation]` using Cardano's trigonometric eigensolver with `nalgebra`
/// fallback for degenerate/isotropic matrices.
#[inline]
fn cov_descriptors_from_cov(
    cxx: f64,
    cxy: f64,
    cxz: f64,
    cyy: f64,
    cyz: f64,
    czz: f64,
) -> [f32; 5] {
    let q = (cxx + cyy + czz) * (1.0 / 3.0);
    let bxx = cxx - q;
    let byy = cyy - q;
    let bzz = czz - q;
    let p2 = (bxx * bxx + byy * byy + bzz * bzz + 2.0 * (cxy * cxy + cxz * cxz + cyz * cyz))
        * (1.0 / 6.0);

    if p2 > 1e-20 {
        let p = p2.sqrt();
        let inv_p = 1.0 / p;
        let m00 = bxx * inv_p;
        let m01 = cxy * inv_p;
        let m02 = cxz * inv_p;
        let m11 = byy * inv_p;
        let m12 = cyz * inv_p;
        let m22 = bzz * inv_p;

        let det = m00 * (m11 * m22 - m12 * m12)
            - m01 * (m01 * m22 - m12 * m02)
            + m02 * (m01 * m12 - m11 * m02);
        let r = (0.5 * det).clamp(-1.0, 1.0);
        let phi = r.acos() * (1.0 / 3.0);

        let e1_f64 = q + 2.0 * p * phi.cos();
        let e3_f64 = q + 2.0 * p * (phi + (2.0 * std::f64::consts::FRAC_PI_3)).cos();
        let e2_f64 = 3.0 * q - e1_f64 - e3_f64;

        // Compute smallest-eigenvalue eigenvector via cross product of rows of (C - e3 * I)
        let a00 = cxx - e3_f64;
        let a11 = cyy - e3_f64;
        let a22 = czz - e3_f64;

        // Cross products of row pairs: (r0 x r1), (r0 x r2), (r1 x r2)
        let v0x = cxy * cyz - cxz * a11;
        let v0y = cxz * cxy - a00 * cyz;
        let v0z = a00 * a11 - cxy * cxy;
        let n0 = v0x * v0x + v0y * v0y + v0z * v0z;

        let v1x = cxy * a22 - cxz * cyz;
        let v1y = cxz * cxz - a00 * a22;
        let v1z = a00 * cyz - cxy * cxz;
        let n1 = v1x * v1x + v1y * v1y + v1z * v1z;

        let v2x = a11 * a22 - cyz * cyz;
        let v2y = cyz * cxz - cxy * a22;
        let v2z = cxy * cyz - a11 * cxz;
        let n2 = v2x * v2x + v2y * v2y + v2z * v2z;

        let (best_n, best_z) = if n0 >= n1 && n0 >= n2 {
            (n0, v0z)
        } else if n1 >= n2 {
            (n1, v1z)
        } else {
            (n2, v2z)
        };

        if best_n > 1e-24 && (e2_f64 - e3_f64) > 1e-9 * (e1_f64.abs() + 1e-12) {
            let e3 = e3_f64.max(0.0) as f32;
            let e2 = e2_f64.max(0.0) as f32;
            let e1 = e1_f64.max(0.0) as f32;
            let esum = e1 + e2 + e3 + EPS;
            let nz = (best_z.abs() / best_n.sqrt()).min(1.0) as f32;
            return [
                (e2 - e3) / (e1 + EPS),
                (e1 - e2) / (e1 + EPS),
                e3 / (e1 + EPS),
                1.0 - nz,
                e3 / esum,
            ];
        }
    }

    // Fallback to nalgebra Jacobi solver for degenerate/isotropic cases
    let mat = Matrix3::new(cxx, cxy, cxz, cxy, cyy, cyz, cxz, cyz, czz);
    let eig = mat.symmetric_eigen();
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));

    let e3 = eig.eigenvalues[order[0]].max(0.0) as f32;
    let e2 = eig.eigenvalues[order[1]].max(0.0) as f32;
    let e1 = eig.eigenvalues[order[2]].max(0.0) as f32;
    let esum = e1 + e2 + e3 + EPS;
    let nz = eig.eigenvectors[(2, order[0])].abs() as f32;

    [
        (e2 - e3) / (e1 + EPS),
        (e1 - e2) / (e1 + EPS),
        e3 / (e1 + EPS),
        1.0 - nz,
        e3 / esum,
    ]
}

/// Compute `k=10` and `k=32` covariance descriptors in a single pass using shifted local sums
/// (shifted relative to the query point `q` to prevent catastrophic cancellation).
#[inline]
fn cov_descriptors_10_and_32(
    pts: &[[f32; 3]],
    q: [f32; 3],
    k_indices: &[u32],
) -> ([f32; 5], [f32; 5]) {
    let k = k_indices.len();
    if k < 3 {
        return ([f32::NAN; 5], [f32::NAN; 5]);
    }
    let qx = q[0] as f64;
    let qy = q[1] as f64;
    let qz = q[2] as f64;

    let k10 = k.min(10);
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sz = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut sxz = 0.0;
    let mut syy = 0.0;
    let mut syz = 0.0;
    let mut szz = 0.0;

    for &idx in &k_indices[..k10] {
        let p = pts[idx as usize];
        let dx = p[0] as f64 - qx;
        let dy = p[1] as f64 - qy;
        let dz = p[2] as f64 - qz;
        sx += dx;
        sy += dy;
        sz += dz;
        sxx += dx * dx;
        sxy += dx * dy;
        sxz += dx * dz;
        syy += dy * dy;
        syz += dy * dz;
        szz += dz * dz;
    }

    let inv10 = 1.0 / (k10 as f64);
    let mx10 = sx * inv10;
    let my10 = sy * inv10;
    let mz10 = sz * inv10;
    let c10 = cov_descriptors_from_cov(
        (sxx * inv10 - mx10 * mx10).max(0.0),
        sxy * inv10 - mx10 * my10,
        sxz * inv10 - mx10 * mz10,
        (syy * inv10 - my10 * my10).max(0.0),
        syz * inv10 - my10 * mz10,
        (szz * inv10 - mz10 * mz10).max(0.0),
    );

    if k <= 10 {
        return (c10, c10);
    }

    for &idx in &k_indices[k10..k] {
        let p = pts[idx as usize];
        let dx = p[0] as f64 - qx;
        let dy = p[1] as f64 - qy;
        let dz = p[2] as f64 - qz;
        sx += dx;
        sy += dy;
        sz += dz;
        sxx += dx * dx;
        sxy += dx * dy;
        sxz += dx * dz;
        syy += dy * dy;
        syz += dy * dz;
        szz += dz * dz;
    }

    let inv_k = 1.0 / (k as f64);
    let mx = sx * inv_k;
    let my = sy * inv_k;
    let mz = sz * inv_k;
    let c32 = cov_descriptors_from_cov(
        (sxx * inv_k - mx * mx).max(0.0),
        sxy * inv_k - mx * my,
        sxz * inv_k - mx * mz,
        (syy * inv_k - my * my).max(0.0),
        syz * inv_k - my * mz,
        (szz * inv_k - mz * mz).max(0.0),
    );

    (c10, c32)
}

/// Compute per-swath robust intensity z-score for the first `core_n` points using all points in `intensity`/`psid`.
pub fn compute_intensity_z_swath(intensity: &[f32], psid: &[i32], core_n: usize) -> Vec<f32> {
    robust_z_per_group(intensity, psid, core_n)
}

/// Extract all 49 features for every point in `cloud`.
pub fn extract_features(cloud: &PointCloud, params: &FeatureParams) -> FeatureTable {
    extract_features_timed(cloud, cloud.len(), params).0
}

/// Extract all 49 features for the first `core_count` points of `cloud` (using all `cloud.len()`
/// points as spatial context) and return per-stage timings.
pub fn extract_features_timed(
    cloud: &PointCloud,
    core_count: usize,
    params: &FeatureParams,
) -> (FeatureTable, FeatureTimings) {
    extract_features_with_swath_z(cloud, core_count, params, None)
}

/// Like [`extract_features_timed`], with an optional precomputed full-tile `intensity_z_swath`
/// slice (length `>= core_count`) so spatial sub-tiles keep consistent swath normalization.
pub fn extract_features_with_swath_z(
    cloud: &PointCloud,
    core_count: usize,
    params: &FeatureParams,
    precomputed_intensity_z_swath: Option<&[f32]>,
) -> (FeatureTable, FeatureTimings) {
    extract_features_with_progress(cloud, core_count, params, precomputed_intensity_z_swath, None)
}

/// Like [`extract_features_with_swath_z`], additionally invoking `on_stage` before each major
/// compute phase for live progress reporting.
pub fn extract_features_with_progress(
    cloud: &PointCloud,
    core_count: usize,
    params: &FeatureParams,
    precomputed_intensity_z_swath: Option<&[f32]>,
    on_stage: Option<&dyn Fn(&str)>,
) -> (FeatureTable, FeatureTimings) {
    let report = |stage: &str| {
        if let Some(cb) = on_stage {
            cb(stage);
        }
    };
    let mut timings = FeatureTimings::default();
    let n = cloud.len();
    let core_n = core_count.min(n);
    if core_n == 0 {
        return (
            FeatureTable {
                columns: vec![Vec::new(); FEATURE_COLUMNS.len()],
                n_points: 0,
            },
            timings,
        );
    }

    report("grid stats");
    let t0 = Instant::now();
    // Shift XYZ locally for numerical stability
    let min_x = cloud.x.iter().copied().fold(f64::INFINITY, f64::min);
    let min_y = cloud.y.iter().copied().fold(f64::INFINITY, f64::min);
    let min_z = cloud.z.iter().copied().fold(f64::INFINITY, f64::min);

    let x: Vec<f64> = cloud.x.iter().map(|&v| v - min_x).collect();
    let y: Vec<f64> = cloud.y.iter().map(|&v| v - min_y).collect();
    let z: Vec<f64> = cloud.z.iter().map(|&v| v - min_z).collect();

    // 1. Return & scan metadata (core points only)
    let ret_num = cloud.return_number[..core_n].to_vec();
    let num_ret = cloud.number_of_returns[..core_n].to_vec();
    let ret_ratio: Vec<f32> = (0..core_n).map(|i| ret_num[i] / num_ret[i]).collect();
    let is_last_ret: Vec<f32> = (0..core_n)
        .map(|i| {
            if (ret_num[i] - num_ret[i]).abs() < 0.5 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let is_single_ret: Vec<f32> = (0..core_n)
        .map(|i| if (num_ret[i] - 1.0).abs() < 0.5 { 1.0 } else { 0.0 })
        .collect();
    let abs_scan_angle = cloud.scan_angle[..core_n].to_vec();
    let edge_of_flight_line = cloud.edge_of_flight_line[..core_n].to_vec();
    let scan_channel = cloud.scan_channel[..core_n].to_vec();

    // 2. Grid stats (5m and 20m) & relative intensity
    let intensity_zero: Vec<f32> = cloud.intensity[..core_n]
        .iter()
        .map(|&v| if v == 0.0 { 1.0 } else { 0.0 })
        .collect();
    let intensity_z_swath = match precomputed_intensity_z_swath {
        Some(pre) => pre[..core_n].to_vec(),
        None => robust_z_per_group(&cloud.intensity, &cloud.point_source_id, core_n),
    };
    let gs5 = compute_grid_stats(&x, &y, &z, &cloud.intensity, 5.0, core_n);
    let gs20 = compute_grid_stats(&x, &y, &z, &cloud.intensity, 20.0, core_n);
    timings.meta_grid = t0.elapsed();

    // 3. ELM, SMRF+HAG, Euclidean clusters
    report("elm");
    let t = Instant::now();
    let is_elm_low_all = compute_elm_low(&x, &y, &z, params.elm_cell, params.elm_threshold);
    timings.elm = t.elapsed();

    report("smrf/hag");
    let t = Instant::now();
    let rough_hag = compute_smrf_hag(
        &x,
        &y,
        &z,
        &is_elm_low_all,
        params,
        &gs20.dz_p05,
        core_n,
    );
    let is_elm_low = is_elm_low_all[..core_n].to_vec();
    timings.smrf_hag = t.elapsed();

    report("clustering");
    let t = Instant::now();
    let log_cluster_size = compute_log_cluster_size(&x, &y, &z, params.cluster_tolerance, core_n);
    timings.cluster = t.elapsed();

    // 4. Optional Riegl extra dimensions (reusing 20m CSR cell groups)
    report("extra dims");
    let t = Instant::now();
    let (reflectance, reflectance_local_z_c20) = match &cloud.reflectance {
        Some(v) => (
            v[..core_n].to_vec(),
            cell_local_z_grouped(v, &gs20.groups, core_n),
        ),
        None => (vec![f32::NAN; core_n], vec![f32::NAN; core_n]),
    };
    let (amplitude, amplitude_local_z_c20) = match &cloud.amplitude {
        Some(v) => (
            v[..core_n].to_vec(),
            cell_local_z_grouped(v, &gs20.groups, core_n),
        ),
        None => (vec![f32::NAN; core_n], vec![f32::NAN; core_n]),
    };
    let (deviation, deviation_local_z_c20) = match &cloud.deviation {
        Some(v) => (
            v[..core_n].to_vec(),
            cell_local_z_grouped(v, &gs20.groups, core_n),
        ),
        None => (vec![f32::NAN; core_n], vec![f32::NAN; core_n]),
    };
    let pulse_width = match &cloud.pulse_width {
        Some(v) => v[..core_n].to_vec(),
        None => vec![f32::NAN; core_n],
    };
    timings.extra_dims = t.elapsed();

    // 5. Parallel 3D k-NN distances, k=10 / k=32 covariance geometry, and zero-alloc voxel radius counts
    report("k-d tree");
    let t = Instant::now();
    let pts: Vec<[f32; 3]> = (0..n)
        .map(|i| [x[i] as f32, y[i] as f32, z[i] as f32])
        .collect();
    let tree: ImmutableKdTree<f32, 3> =
        ImmutableKdTree::new_from_slice(&pts).expect("failed to build 3D k-d tree");
    let k_eff = NonZero::new(n.min(32)).unwrap();
    timings.knn_build = t.elapsed();

    report("knn/cov");
    let t = Instant::now();
    let knn_geom: Vec<[f32; 16]> = (0..core_n)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(32),
            |idx_buf, i| {
                let q = pts[i];
                let nbrs = tree
                    .query(&q)
                    .nearest_n::<SquaredEuclidean<f32>>(k_eff)
                    .execute();
                idx_buf.clear();
                for nb in &nbrs {
                    idx_buf.push(nb.item);
                }

                let get_d = |pos: usize| -> f32 {
                    if pos < nbrs.len() {
                        nbrs[pos].distance.sqrt()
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
                    let s: f32 = nbrs[1..end15].iter().map(|nb| nb.distance.sqrt()).sum();
                    s / ((end15 - 1) as f32)
                } else {
                    f32::NAN
                };

                let (c10, c32) = cov_descriptors_10_and_32(&pts, q, idx_buf);

                [
                    d1, d5, d15, d31, d_ratio, d_mean_15, c10[0], c10[1], c10[2], c10[3], c10[4],
                    c32[0], c32[1], c32[2], c32[3], c32[4],
                ]
            },
        )
        .collect();
    timings.knn_cov = t.elapsed();

    report("radius");
    let t = Instant::now();
    let (n_neighbors_r1, n_neighbors_r4) = compute_radius_counts(&pts, core_n, &tree);
    timings.radius = t.elapsed();

    let mut d_k1 = Vec::with_capacity(core_n);
    let mut d_k5 = Vec::with_capacity(core_n);
    let mut d_k15 = Vec::with_capacity(core_n);
    let mut d_k31 = Vec::with_capacity(core_n);
    let mut d_ratio_31_5 = Vec::with_capacity(core_n);
    let mut d_mean_15 = Vec::with_capacity(core_n);
    let mut planarity_k10 = Vec::with_capacity(core_n);
    let mut linearity_k10 = Vec::with_capacity(core_n);
    let mut sphericity_k10 = Vec::with_capacity(core_n);
    let mut verticality_k10 = Vec::with_capacity(core_n);
    let mut surface_variation_k10 = Vec::with_capacity(core_n);
    let mut planarity_k32 = Vec::with_capacity(core_n);
    let mut linearity_k32 = Vec::with_capacity(core_n);
    let mut sphericity_k32 = Vec::with_capacity(core_n);
    let mut verticality_k32 = Vec::with_capacity(core_n);
    let mut surface_variation_k32 = Vec::with_capacity(core_n);

    for row in knn_geom {
        d_k1.push(row[0]);
        d_k5.push(row[1]);
        d_k15.push(row[2]);
        d_k31.push(row[3]);
        d_ratio_31_5.push(row[4]);
        d_mean_15.push(row[5]);
        planarity_k10.push(row[6]);
        linearity_k10.push(row[7]);
        sphericity_k10.push(row[8]);
        verticality_k10.push(row[9]);
        surface_variation_k10.push(row[10]);
        planarity_k32.push(row[11]);
        linearity_k32.push(row[12]);
        sphericity_k32.push(row[13]);
        verticality_k32.push(row[14]);
        surface_variation_k32.push(row[15]);
    }

    // 6. Cross-swath consistency
    report("cross-swath");
    let t = Instant::now();
    let cross_swath_d3d = compute_cross_swath_d3d(
        &pts,
        &cloud.point_source_id,
        core_n,
        5.0,
        params.cross_swath_max_dist as f32,
    );
    timings.cross_swath = t.elapsed();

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

    (
        FeatureTable {
            columns,
            n_points: core_n,
        },
        timings,
    )
}
