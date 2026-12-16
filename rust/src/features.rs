//! Pure-Rust extraction of all 49 aerial LiDAR noise features (exact schema parity with Python).

use std::collections::HashMap;
use std::num::NonZero;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use kiddo::{ImmutableKdTree, SquaredEuclidean};

type KdTree3D = ImmutableKdTree<f32, 3>;
type KdTree2D = ImmutableKdTree<f32, 2>;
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

    /// Insert `sw` for `key`, or mark the slot mixed (`i32::MIN as u32`) if a different swath already exists.
    #[inline(always)]
    fn insert_or_mark_mixed(&mut self, key: u64, sw: i32) {
        let mut slot = Self::hash(key) & self.mask;
        loop {
            let k = self.keys[slot];
            if k == u64::MAX {
                self.keys[slot] = key;
                self.vals[slot] = sw as u32;
                return;
            }
            if k == key {
                if self.vals[slot] as i32 != sw {
                    self.vals[slot] = i32::MIN as u32;
                }
                return;
            }
            slot = (slot + 1) & self.mask;
        }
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

/// Compute 3 ordered percentiles (`q1 < q2 < q3`) in-place in O(len) using `select_nth_unstable_by`
/// (bit-exact with full sort + `percentile_sorted`, much faster on medium/large buffers).
#[inline]
fn percentiles_3_in_place(buf: &mut [f32], q1: f32, q2: f32, q3: f32) -> (f32, f32, f32) {
    let len = buf.len();
    if len == 0 {
        return (f32::NAN, f32::NAN, f32::NAN);
    }
    if len == 1 {
        let v = buf[0];
        return (v, v, v);
    }
    if len <= 32 {
        buf.sort_unstable_by(f32::total_cmp);
        return (
            percentile_sorted(buf, q1),
            percentile_sorted(buf, q2),
            percentile_sorted(buf, q3),
        );
    }

    let n1 = (len - 1) as f32;
    let p1 = (q1 / 100.0) * n1;
    let lo1 = p1.floor() as usize;
    let hi1 = p1.ceil() as usize;
    let f1 = p1 - (lo1 as f32);

    let p2 = (q2 / 100.0) * n1;
    let lo2 = p2.floor() as usize;
    let hi2 = p2.ceil() as usize;
    let f2 = p2 - (lo2 as f32);

    let p3 = (q3 / 100.0) * n1;
    let lo3 = p3.floor() as usize;
    let hi3 = p3.ceil() as usize;
    let f3 = p3 - (lo3 as f32);

    // 1. Partition around q2 (median)
    buf.select_nth_unstable_by(lo2, f32::total_cmp);
    let v2_lo = buf[lo2];
    let v2 = if hi2 > lo2 {
        let v2_hi = buf[lo2 + 1..]
            .iter()
            .copied()
            .min_by(f32::total_cmp)
            .unwrap();
        v2_lo * (1.0 - f2) + v2_hi * f2
    } else {
        v2_lo
    };

    // 2. Partition left half [0..lo2] around q1
    let v1 = if lo1 < lo2 {
        buf[..lo2].select_nth_unstable_by(lo1, f32::total_cmp);
        let v1_lo = buf[lo1];
        if hi1 > lo1 {
            let v1_hi = if hi1 == lo2 {
                v2_lo
            } else {
                buf[lo1 + 1..lo2]
                    .iter()
                    .copied()
                    .min_by(f32::total_cmp)
                    .unwrap()
            };
            v1_lo * (1.0 - f1) + v1_hi * f1
        } else {
            v1_lo
        }
    } else {
        // Only possible if q1 == q2
        v2
    };

    // 3. Partition right half [lo2+1..len] around q3
    let v3 = if lo3 > lo2 {
        let rel = lo3 - (lo2 + 1);
        buf[lo2 + 1..].select_nth_unstable_by(rel, f32::total_cmp);
        let v3_lo = buf[lo3];
        if hi3 > lo3 {
            let v3_hi = buf[lo3 + 1..]
                .iter()
                .copied()
                .min_by(f32::total_cmp)
                .unwrap();
            v3_lo * (1.0 - f3) + v3_hi * f3
        } else {
            v3_lo
        }
    } else {
        v2
    };

    (v1, v2, v3)
}

fn robust_z_per_group(values: &[f32], groups: &[i32], core_n: usize) -> Vec<f32> {
    let mut by_group: HashMap<i32, Vec<u32>> = HashMap::new();
    for (i, &g) in groups.iter().enumerate() {
        by_group.entry(g).or_default().push(i as u32);
    }

    let groups_vec: Vec<Vec<u32>> = by_group.into_values().collect();
    let mut out = vec![0.0f32; core_n];
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    groups_vec.par_iter().for_each(|indices| {
        let mut scratch: Vec<f32> = indices
            .iter()
            .map(|&i| values[i as usize])
            .filter(|v| v.is_finite())
            .collect();
        if scratch.is_empty() {
            return;
        }
        let (q25, med, q75) = percentiles_3_in_place(&mut scratch, 25.0, 50.0, 75.0);
        if !med.is_finite() {
            return;
        }
        let inv_denom = 1.0 / ((q75 - q25) + EPS);
        for &idx in indices {
            let i = idx as usize;
            if i < core_n {
                // SAFETY: `groups_vec` partitions `0..groups.len()`, so every `i < core_n` is unique.
                unsafe {
                    out_ptr.write(i, (values[i] - med) * inv_denom);
                }
            }
        }
    });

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

    let mut dz_p05 = vec![0.0f32; core_n];
    let mut dz_p50 = vec![0.0f32; core_n];
    let mut dz_p95 = vec![0.0f32; core_n];
    let mut i_ratio = vec![0.0f32; core_n];
    let mut i_local_z = vec![0.0f32; core_n];

    let p05_ptr = SyncMutPtr(dz_p05.as_mut_ptr());
    let p50_ptr = SyncMutPtr(dz_p50.as_mut_ptr());
    let p95_ptr = SyncMutPtr(dz_p95.as_mut_ptr());
    let ir_ptr = SyncMutPtr(i_ratio.as_mut_ptr());
    let iz_ptr = SyncMutPtr(i_local_z.as_mut_ptr());

    groups.ranges.par_iter().for_each_init(
        || (Vec::with_capacity(128), Vec::with_capacity(128)),
        |(zbuf, ibuf), &(s, e)| {
            let slice = &groups.order[s as usize..e as usize];
            zbuf.clear();
            ibuf.clear();
            for &idx in slice {
                let i = idx as usize;
                zbuf.push(z[i] as f32);
                ibuf.push(intensity[i]);
            }

            let (zp05, zp50, zp95) = percentiles_3_in_place(zbuf, 5.0, 50.0, 95.0);
            let (iq25, imed, iq75) = percentiles_3_in_place(ibuf, 25.0, 50.0, 75.0);
            let inv_imed1 = 1.0 / (imed + 1.0);
            let inv_iiqr1 = 1.0 / ((iq75 - iq25) + 1.0);

            for &idx in slice {
                let i = idx as usize;
                if i < core_n {
                    let zi = z[i] as f32;
                    let ii = intensity[i];
                    // SAFETY: `groups.order` is a bijection on `0..n`.
                    unsafe {
                        p05_ptr.write(i, zi - zp05);
                        p50_ptr.write(i, zi - zp50);
                        p95_ptr.write(i, zi - zp95);
                        ir_ptr.write(i, ii * inv_imed1);
                        iz_ptr.write(i, (ii - imed) * inv_iiqr1);
                    }
                }
            }
        },
    );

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
    let mut out = vec![f32::NAN; core_n];
    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    groups.ranges.par_iter().for_each_init(
        || Vec::with_capacity(128),
        |buf, &(s, e)| {
            let slice = &groups.order[s as usize..e as usize];
            buf.clear();
            for &idx in slice {
                let v = values[idx as usize];
                if v.is_finite() {
                    buf.push(v);
                }
            }
            if buf.is_empty() {
                return;
            }
            let (q25, med, q75) = percentiles_3_in_place(buf, 25.0, 50.0, 75.0);
            if !med.is_finite() {
                return;
            }
            let inv_denom = 1.0 / ((q75 - q25) + 1.0);
            for &idx in slice {
                let i = idx as usize;
                if i < core_n {
                    let v = values[i];
                    if v.is_finite() {
                        // SAFETY: `groups.order` is a bijection on `0..n`.
                        unsafe {
                            out_ptr.write(i, (v - med) * inv_denom);
                        }
                    }
                }
            }
        },
    );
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

        let flagged_chunks: Vec<Vec<u32>> = ranges
            .par_iter()
            .map_init(
                || Vec::<u32>::with_capacity(64),
                |indices, &(s, e)| {
                    let m = e - s;
                    indices.clear();
                    for &(_, idx) in &pairs[s..e] {
                        indices.push(idx);
                    }
                    let max_low_cluster = (m / 3).clamp(1, 8).min(m - 1);
                    let cmp_z = |&a: &u32, &b: &u32| z[a as usize].total_cmp(&z[b as usize]);
                    // Only the lowest `max_low_cluster + 1` (at most 9) points are needed
                    if m > max_low_cluster + 1 {
                        indices.select_nth_unstable_by(max_low_cluster, cmp_z);
                    }
                    indices[..=max_low_cluster].sort_unstable_by(cmp_z);
                    let mut low_end = 0usize;
                    for k in (0..max_low_cluster).rev() {
                        if z[indices[k + 1] as usize] - z[indices[k] as usize] > threshold {
                            low_end = k + 1;
                            break;
                        }
                    }
                    if low_end == 0 {
                        Vec::new()
                    } else {
                        indices[..low_end].to_vec()
                    }
                },
            )
            .collect();

        for chunk in flagged_chunks {
            for idx in chunk {
                out[idx as usize] = 1.0;
            }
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

/// Lock-free parallel disjoint-set union (union-by-smaller-index with path halving).
///
/// Invariant: `parent[x] <= x` always decreases monotonically, so cycles are impossible and
/// concurrent `union` calls converge to the exact same connected components as serial DSU.
struct AtomicUnionFind {
    parent: Vec<AtomicU32>,
}

impl AtomicUnionFind {
    fn new(n: usize) -> Self {
        let parent = (0..n as u32).map(AtomicU32::new).collect();
        Self { parent }
    }

    #[inline(always)]
    fn find(&self, mut x: u32) -> u32 {
        loop {
            let p = self.parent[x as usize].load(Ordering::Relaxed);
            if p == x {
                return x;
            }
            let gp = self.parent[p as usize].load(Ordering::Relaxed);
            if gp != p {
                let _ = self.parent[x as usize].compare_exchange_weak(
                    p,
                    gp,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
            x = gp;
        }
    }

    #[inline(always)]
    fn union(&self, mut a: u32, mut b: u32) {
        loop {
            a = self.find(a);
            b = self.find(b);
            if a == b {
                return;
            }
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            if self.parent[hi as usize]
                .compare_exchange_weak(hi, lo, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
        }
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

    // Gather XYZ in voxel-sorted order in parallel for cache-friendly inner loops
    let mut sx = vec![0.0f64; n];
    let mut sy = vec![0.0f64; n];
    let mut sz = vec![0.0f64; n];
    sx.par_iter_mut()
        .zip(sy.par_iter_mut())
        .zip(sz.par_iter_mut())
        .zip(order.par_iter())
        .for_each(|(((dx, dy), dz), &orig)| {
            let i = orig as usize;
            *dx = x[i];
            *dy = y[i];
            *dz = z[i];
        });

    let uf = AtomicUnionFind::new(n);

    // Pass 1 (parallel): per-voxel tight AABB + intra-voxel connections
    let voxel_meta: Vec<([f64; 6], bool)> = voxels
        .par_iter()
        .map(|&(_, s, e)| {
            let s = s as usize;
            let e = e as usize;
            let mut min_x = sx[s];
            let mut max_x = min_x;
            let mut min_y = sy[s];
            let mut max_y = min_y;
            let mut min_z = sz[s];
            let mut max_z = min_z;
            for a in (s + 1)..e {
                let ax = sx[a];
                let ay = sy[a];
                let az = sz[a];
                if ax < min_x { min_x = ax; }
                if ax > max_x { max_x = ax; }
                if ay < min_y { min_y = ay; }
                if ay > max_y { max_y = ay; }
                if az < min_z { min_z = az; }
                if az > max_z { max_z = az; }
            }
            let bbox = [min_x, max_x, min_y, max_y, min_z, max_z];
            if e - s <= 1 {
                return (bbox, true);
            }
            let span_x = max_x - min_x;
            let span_y = max_y - min_y;
            let span_z = max_z - min_z;
            if span_x * span_x + span_y * span_y + span_z * span_z <= tol_sq {
                // Entire voxel fits within `tolerance`: connect all to `s` in O(m)
                for a in (s + 1)..e {
                    uf.parent[a].store(s as u32, Ordering::Relaxed);
                }
                return (bbox, true);
            }

            let mut merges = 0usize;
            let need = (e - s) - 1;
            'intra: for a in s..e {
                let ax = sx[a];
                let ay = sy[a];
                let az = sz[a];
                let mut ra = uf.find(a as u32);
                for b in (a + 1)..e {
                    let rb = uf.find(b as u32);
                    if ra == rb {
                        continue;
                    }
                    let dx = ax - sx[b];
                    let dy = ay - sy[b];
                    let dz = az - sz[b];
                    if dx * dx + dy * dy + dz * dz <= tol_sq {
                        uf.union(ra, rb);
                        ra = uf.find(a as u32);
                        merges += 1;
                        if merges == need {
                            break 'intra;
                        }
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
            (bbox, all_same)
        })
        .collect();

    // Pass 2 (parallel): 13 forward neighbor voxels with AABB pruning + single-comp early-out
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

    voxels.par_iter().enumerate().for_each(|(vi, &(key, s1, e1))| {
        let (gx, gy, gz) = unpack_3d(key);
        let s1 = s1 as usize;
        let e1 = e1 as usize;
        let (b1, sc1) = voxel_meta[vi];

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
            let vji = vj as usize;
            let (_, s2, e2) = voxels[vji];
            let s2 = s2 as usize;
            let e2 = e2 as usize;
            let (b2, sc2) = voxel_meta[vji];

            if sc1 && sc2 && uf.find(s1 as u32) == uf.find(s2 as u32) {
                continue;
            }

            // O(1) exact AABB-to-AABB minimum squared distance pruning
            let gdx = (b1[0] - b2[1]).max(b2[0] - b1[1]).max(0.0);
            let gdy = (b1[2] - b2[3]).max(b2[2] - b1[3]).max(0.0);
            let gdz = (b1[4] - b2[5]).max(b2[4] - b1[5]).max(0.0);
            if gdx * gdx + gdy * gdy + gdz * gdz > tol_sq {
                continue;
            }

            if sc1 && sc2 {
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
                        let ra = uf.find(a as u32);
                        let rb = uf.find(b as u32);
                        if ra == rb {
                            continue;
                        }
                        let dx = ax - sx[b];
                        let dy = ay - sy[b];
                        let dz = az - sz[b];
                        if dx * dx + dy * dy + dz * dz <= tol_sq {
                            uf.union(ra, rb);
                        }
                    }
                }
            }
        }
    });

    // Finalize roots and count component sizes
    let mut roots = vec![0u32; n];
    roots.par_iter_mut().enumerate().for_each(|(i, r)| {
        *r = uf.find(i as u32);
    });
    let mut sizes = vec![0u32; n];
    for &r in &roots {
        sizes[r as usize] += 1;
    }

    let mut out = vec![0.0f32; core_n];
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    order.par_iter().enumerate().for_each(|(sorted_idx, &orig_idx)| {
        let orig = orig_idx as usize;
        if orig < core_n {
            let sz = sizes[roots[sorted_idx] as usize];
            // SAFETY: `order` is a bijection on `0..n`.
            unsafe {
                out_ptr.write(orig, (sz as f32).ln_1p());
            }
        }
    });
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
/// independent of window radius `r`, zero inner-loop integer divisions, bit-exact with clamped
/// boundaries).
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

    if w >= len {
        // Every element's window spans at most one block boundary (single block [0..len))
        for i in 0..len {
            let lo = i.saturating_sub(r);
            let hi = (i + r).min(len - 1);
            dst[i] = if lo == 0 {
                prefix[hi]
            } else if hi == len - 1 {
                suffix[lo]
            } else {
                op(suffix[lo], prefix[hi])
            };
        }
        return;
    }

    // Left boundary: lo == 0, hi == i + r < w (always inside block 0)
    for i in 0..r {
        dst[i] = prefix[i + r];
    }
    // Branchless, division-free interior: hi - lo == w - 1
    for i in r..(len - r) {
        dst[i] = op(suffix[i - r], prefix[i + r]);
    }
    // Right boundary: hi == len - 1
    let last_block_start = ((len - 1) / w) * w;
    for i in (len - r)..len {
        let lo = i - r;
        dst[i] = if lo >= last_block_start {
            suffix[lo]
        } else {
            op(suffix[lo], prefix[len - 1])
        };
    }
}

/// Vertical 1D van Herk pass over a strip of `c_len <= 16` contiguous columns with ZERO matrix
/// transpose: every row access touches a contiguous cache line and auto-vectorizes across columns.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sliding_vertical_strip(
    src: &[f64],
    dst_ptr: SyncMutPtrF64,
    rows: usize,
    cols: usize,
    c0: usize,
    c_len: usize,
    r: usize,
    is_min: bool,
    prefix: &mut [[f64; 16]],
    suffix: &mut [[f64; 16]],
) {
    if rows == 0 {
        return;
    }
    let w = 2 * r + 1;
    let op = |a: f64, b: f64| if is_min { a.min(b) } else { a.max(b) };

    let mut b_start = 0usize;
    while b_start < rows {
        let b_end = (b_start + w).min(rows);
        let s0 = b_start * cols + c0;
        for dc in 0..c_len {
            prefix[b_start][dc] = src[s0 + dc];
        }
        for row in (b_start + 1)..b_end {
            let s = row * cols + c0;
            for dc in 0..c_len {
                prefix[row][dc] = op(prefix[row - 1][dc], src[s + dc]);
            }
        }
        let s_last = (b_end - 1) * cols + c0;
        for dc in 0..c_len {
            suffix[b_end - 1][dc] = src[s_last + dc];
        }
        for row in (b_start..(b_end - 1)).rev() {
            let s = row * cols + c0;
            for dc in 0..c_len {
                suffix[row][dc] = op(src[s + dc], suffix[row + 1][dc]);
            }
        }
        b_start = b_end;
    }

    if w >= rows {
        for row in 0..rows {
            let lo = row.saturating_sub(r);
            let hi = (row + r).min(rows - 1);
            let d = row * cols + c0;
            if lo == 0 {
                for dc in 0..c_len {
                    unsafe { dst_ptr.write(d + dc, prefix[hi][dc]); }
                }
            } else if hi == rows - 1 {
                for dc in 0..c_len {
                    unsafe { dst_ptr.write(d + dc, suffix[lo][dc]); }
                }
            } else {
                for dc in 0..c_len {
                    unsafe { dst_ptr.write(d + dc, op(suffix[lo][dc], prefix[hi][dc])); }
                }
            }
        }
        return;
    }

    for row in 0..r {
        let d = row * cols + c0;
        let p = &prefix[row + r];
        for dc in 0..c_len {
            unsafe { dst_ptr.write(d + dc, p[dc]); }
        }
    }
    for row in r..(rows - r) {
        let d = row * cols + c0;
        let sf = &suffix[row - r];
        let pf = &prefix[row + r];
        for dc in 0..c_len {
            unsafe { dst_ptr.write(d + dc, op(sf[dc], pf[dc])); }
        }
    }
    let last_block_start = ((rows - 1) / w) * w;
    for row in (rows - r)..rows {
        let d = row * cols + c0;
        let lo = row - r;
        if lo >= last_block_start {
            let sf = &suffix[lo];
            for dc in 0..c_len {
                unsafe { dst_ptr.write(d + dc, sf[dc]); }
            }
        } else {
            let sf = &suffix[lo];
            let pf = &prefix[rows - 1];
            for dc in 0..c_len {
                unsafe { dst_ptr.write(d + dc, op(sf[dc], pf[dc])); }
            }
        }
    }
}

#[derive(Copy, Clone)]
struct SyncMutPtrF64(*mut f64);
unsafe impl Send for SyncMutPtrF64 {}
unsafe impl Sync for SyncMutPtrF64 {}

impl SyncMutPtrF64 {
    #[inline(always)]
    unsafe fn write(self, idx: usize, val: f64) {
        *self.0.add(idx) = val;
    }
}

/// Separable O(W*H) van Herk morphological erosion/dilation (zero-transpose strip-vertical pass).
#[allow(clippy::too_many_arguments)]
fn morph_1d_with_scratch(
    src: &[f64],
    dst: &mut [f64],
    tmp: &mut [f64],
    rows: usize,
    cols: usize,
    r: usize,
    is_min: bool,
) {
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

    // Vertical pass in parallel over disjoint 16-column strips (zero transposes!)
    const STRIP: usize = 16;
    let n_strips = cols.div_ceil(STRIP);
    let dst_ptr = SyncMutPtrF64(dst.as_mut_ptr());
    (0..n_strips).into_par_iter().for_each_init(
        || (vec![[0.0f64; STRIP]; rows], vec![[0.0f64; STRIP]; rows]),
        |(prefix, suffix), strip_idx| {
            let c0 = strip_idx * STRIP;
            let c_len = (cols - c0).min(STRIP);
            sliding_vertical_strip(
                tmp, dst_ptr, rows, cols, c0, c_len, r, is_min, prefix, suffix,
            );
        },
    );
}

/// Fill NaN cells in a 2D raster by iterative 8-neighbor diffusion using a compact missing-cell
/// worklist (bit-exact with full-grid passes, orders of magnitude faster on sparse holes).
fn inpaint_grid(grid: &mut [f64], rows: usize, cols: usize, max_iters: usize) {
    let n = rows * cols;
    let mut valid = vec![false; n];
    let mut missing = Vec::new();
    for (idx, &v) in grid.iter().enumerate() {
        if v.is_finite() {
            valid[idx] = true;
        } else {
            missing.push(idx);
        }
    }
    if missing.is_empty() {
        return;
    }

    let mut next_missing = Vec::with_capacity(missing.len());
    let mut filled_batch: Vec<(usize, f64)> = Vec::with_capacity(missing.len().min(4096));

    for _ in 0..max_iters {
        next_missing.clear();
        filled_batch.clear();
        for &idx in &missing {
            let r = idx / cols;
            let c = idx - r * cols;
            let r0 = r.saturating_sub(1);
            let r1 = (r + 1).min(rows - 1);
            let c0 = c.saturating_sub(1);
            let c1 = (c + 1).min(cols - 1);
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for nr in r0..=r1 {
                let base = nr * cols;
                for nc in c0..=c1 {
                    let nidx = base + nc;
                    if valid[nidx] {
                        sum += grid[nidx];
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                filled_batch.push((idx, sum / (cnt as f64)));
            } else {
                next_missing.push(idx);
            }
        }
        if filled_batch.is_empty() {
            break;
        }
        for &(idx, val) in &filled_batch {
            grid[idx] = val;
            valid[idx] = true;
        }
        std::mem::swap(&mut missing, &mut next_missing);
        if missing.is_empty() {
            return;
        }
    }

    let fallback = grid.iter().copied().find(|v| v.is_finite()).unwrap_or(0.0);
    for &idx in &missing {
        grid[idx] = fallback;
    }
}

/// Pure-Rust Simple Morphological Filter (Pingel et al., 2013) + k=6 nearest-ground HAG (`hag_nn`).
#[allow(clippy::too_many_arguments)]
fn compute_smrf_hag(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    elm_low: &[f32],
    params: &FeatureParams,
    fallback_hag: &[f32],
    spatial_order: &[u32],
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
    let grid_len = rows * cols;
    let mut z_curr = filled.clone();
    let mut eroded = vec![0.0f64; grid_len];
    let mut opened = vec![0.0f64; grid_len];
    let mut morph_tmp = vec![0.0f64; grid_len];
    let mut is_obj = vec![false; grid_len];

    for r in 1..=max_r {
        morph_1d_with_scratch(&z_curr, &mut eroded, &mut morph_tmp, rows, cols, r, true);
        morph_1d_with_scratch(&eroded, &mut opened, &mut morph_tmp, rows, cols, r, false);
        let tol = params.smrf_slope * (r as f64) * cell;
        for idx in 0..grid_len {
            if filled[idx] - opened[idx] > tol {
                is_obj[idx] = true;
            }
        }
        std::mem::swap(&mut z_curr, &mut opened);
    }

    let mut ground_grid = vec![f64::NAN; grid_len];
    let mut any_ground_cell = false;
    for idx in 0..grid_len {
        if !is_obj[idx] && z_min[idx].is_finite() {
            ground_grid[idx] = z_min[idx];
            any_ground_cell = true;
        }
    }
    if !any_ground_cell {
        return fallback_hag[..core_n].to_vec();
    }
    inpaint_grid(&mut ground_grid, rows, cols, rows.max(cols).min(128));

    let mut slope_grid = vec![0.0f64; grid_len];
    for r in 0..rows {
        let rm = r.saturating_sub(1);
        let rp = (r + 1).min(rows - 1);
        let inv_dy = 1.0 / (((rp - rm).max(1) as f64) * cell);
        for c in 0..cols {
            let cm = c.saturating_sub(1);
            let cp = (c + 1).min(cols - 1);
            let dzdx = (ground_grid[r * cols + cp] - ground_grid[r * cols + cm])
                / (((cp - cm).max(1) as f64) * cell);
            let dzdy = (ground_grid[rp * cols + c] - ground_grid[rm * cols + c]) * inv_dy;
            slope_grid[r * cols + c] = (dzdx * dzdx + dzdy * dzdy).sqrt();
        }
    }

    // Collect ground points in spatial order (5m grid order) and track non-ground core points.
    // Every ground point has exact nearest-ground distance 0 -> rough_hag == 0.0, so we skip
    // querying `g_tree` for ground points (typically 40-70% of all points!).
    let mut ground_xy: Vec<[f32; 2]> = Vec::with_capacity(n / 2);
    let mut ground_z: Vec<f32> = Vec::with_capacity(n / 2);
    let mut non_ground_core: Vec<u32> = Vec::with_capacity(core_n / 2);
    for &idx_u32 in spatial_order {
        let i = idx_u32 as usize;
        let is_ground = if elm_low[i] > 0.5 {
            false
        } else {
            let c = ((x[i] * inv_cell).floor() as usize).min(cols - 1);
            let r = ((y[i] * inv_cell).floor() as usize).min(rows - 1);
            let gidx = r * cols + c;
            let dz = (z[i] - ground_grid[gidx]).abs();
            let thr = params.smrf_threshold + params.smrf_scalar * slope_grid[gidx];
            dz <= thr
        };
        if is_ground {
            ground_xy.push([x[i] as f32, y[i] as f32]);
            ground_z.push(z[i] as f32);
        } else if i < core_n {
            non_ground_core.push(idx_u32);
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

    let mut out = vec![0.0f32; core_n];
    if non_ground_core.is_empty() {
        return out;
    }

    let k_g = NonZero::new(ground_xy.len().min(6)).unwrap();
    let g_tree: KdTree2D =
        KdTree2D::new_from_slice(&ground_xy).expect("failed to build 2D ground k-d tree");

    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    // Query only non-ground core points (already in 5m spatial order!)
    non_ground_core.par_iter().for_each_init(
        || g_tree.create_scratch::<SquaredEuclidean<f32>>(),
        |scratch, &idx_u32| {
            let i = idx_u32 as usize;
            let nbrs = g_tree
                .query(&[x[i] as f32, y[i] as f32])
                .nearest_n::<SquaredEuclidean<f32>>(k_g)
                .unsorted()
                .with_scratch(scratch)
                .execute();
            let mut w_sum = 0.0f64;
            let mut wz_sum = 0.0f64;
            let mut val = None;
            for nb in &nbrs {
                let gz = ground_z[nb.item as usize] as f64;
                let d2 = nb.distance as f64;
                if d2 <= 1e-10 {
                    val = Some((z[i] - gz) as f32);
                    break;
                }
                let w = 1.0 / d2.sqrt();
                w_sum += w;
                wz_sum += w * gz;
            }
            let hag = val.unwrap_or_else(|| (z[i] - (wz_sum / w_sum)) as f32);
            // SAFETY: `non_ground_core` contains unique indices in `0..core_n`.
            unsafe {
                out_ptr.write(i, hag);
            }
        },
    );
    out
}

/// Wrapper for disjoint parallel scatter into pre-allocated output slices when indices are a
/// known bijection (every `orig < core_n` is written by exactly one task).
#[derive(Copy, Clone)]
struct SyncMutPtr(*mut f32);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

impl SyncMutPtr {
    #[inline(always)]
    unsafe fn write(self, idx: usize, val: f32) {
        *self.0.add(idx) = val;
    }
}

/// Reusable 4 m 3D CSR voxel grid (SoA + AoS) shared between spatially-ordered k-NN and radius counts.
struct VoxelGrid4m {
    order: Vec<u32>,
    sorted_pts: Vec<[f32; 3]>,
    sx: Vec<f32>,
    sy: Vec<f32>,
    sz: Vec<f32>,
    voxels: Vec<(u64, u32, u32)>,
    vmap: VoxelMap,
}

fn build_voxel_grid_4m(x: &[f64], y: &[f64], z: &[f64]) -> Option<VoxelGrid4m> {
    let n = x.len();
    let max_coord = x
        .iter()
        .chain(y.iter())
        .chain(z.iter())
        .copied()
        .fold(0.0f64, f64::max);
    let inv_cell = 0.25f32;
    if max_coord * (inv_cell as f64) >= MAX_PACKED_COORD {
        return None;
    }

    // Compute voxel keys from the exact f32 coordinates used in distance checks so 4 m voxel
    // boundaries match f32 squared distances without f64->f32 rounding edge cases.
    let mut pairs: Vec<(u64, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let px = x[i] as f32;
            let py = y[i] as f32;
            let pz = z[i] as f32;
            let gx = (px * inv_cell).floor().max(0.0) as u64;
            let gy = (py * inv_cell).floor().max(0.0) as u64;
            let gz = (pz * inv_cell).floor().max(0.0) as u64;
            (pack_3d(gx, gy, gz), i as u32)
        })
        .collect();
    pairs.par_sort_unstable_by_key(|&(k, _)| k);

    let mut order = Vec::with_capacity(n);
    let mut sorted_pts = Vec::with_capacity(n);
    let mut sx = Vec::with_capacity(n);
    let mut sy = Vec::with_capacity(n);
    let mut sz = Vec::with_capacity(n);
    let mut voxels: Vec<(u64, u32, u32)> = Vec::with_capacity(n / 16 + 1);
    let mut start = 0u32;
    for i in 0..n {
        let orig = pairs[i].1;
        let oi = orig as usize;
        let px = x[oi] as f32;
        let py = y[oi] as f32;
        let pz = z[oi] as f32;
        order.push(orig);
        sorted_pts.push([px, py, pz]);
        sx.push(px);
        sy.push(py);
        sz.push(pz);
        if i + 1 == n || pairs[i + 1].0 != pairs[i].0 {
            voxels.push((pairs[i].0, start, (i + 1) as u32));
            start = (i + 1) as u32;
        }
    }

    let mut vmap = VoxelMap::new(voxels.len());
    for (vi, &(key, _, _)) in voxels.iter().enumerate() {
        vmap.insert(key, vi as u32);
    }

    Some(VoxelGrid4m {
        order,
        sorted_pts,
        sx,
        sy,
        sz,
        voxels,
        vmap,
    })
}

/// 27 neighbor voxel offsets ordered from closest to farthest (center, 6 faces, 12 edges, 8 corners)
/// so the running top-32 distance threshold tightens as early as possible.
const NB27_OFFSETS: [(i64, i64, i64); 27] = [
    (0, 0, 0),
    (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1),
    (-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0),
    (-1, 0, -1), (-1, 0, 1), (1, 0, -1), (1, 0, 1),
    (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1),
    (-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
    (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1),
];

/// Pack `(d2 >= 0.0, sorted_idx)` into a single `u64` whose native unsigned integer ordering
/// matches exact `f32` distance ordering (for non-negative finite IEEE-754 floats).
#[inline(always)]
fn pack_dist_idx(d2: f32, idx: u32) -> u64 {
    ((d2.to_bits() as u64) << 32) | (idx as u64)
}

#[inline(always)]
fn unpack_d2(packed: u64) -> f32 {
    f32::from_bits((packed >> 32) as u32)
}

#[inline(always)]
fn unpack_idx(packed: u64) -> usize {
    (packed & 0xFFFF_FFFF) as usize
}

/// Compute k=10 and k=32 covariance descriptors from `u64`-packed `(d2, sorted_idx)` pairs.
#[inline]
fn cov_descriptors_10_and_32_soa(
    sx_all: &[f32],
    sy_all: &[f32],
    sz_all: &[f32],
    px: f32,
    py: f32,
    pz: f32,
    cand: &[u64],
) -> ([f32; 5], [f32; 5]) {
    let k = cand.len();
    if k < 3 {
        return ([f32::NAN; 5], [f32::NAN; 5]);
    }
    let qx = px as f64;
    let qy = py as f64;
    let qz = pz as f64;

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

    for &packed in &cand[..k10] {
        let i = unpack_idx(packed);
        let dx = sx_all[i] as f64 - qx;
        let dy = sy_all[i] as f64 - qy;
        let dz = sz_all[i] as f64 - qz;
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

    for &packed in &cand[k10..k] {
        let i = unpack_idx(packed);
        let dx = sx_all[i] as f64 - qx;
        let dy = sy_all[i] as f64 - qy;
        let dz = sz_all[i] as f64 - qz;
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

/// Fused exact radius (`r=1m`, `r=4m`) + exact k=32 nearest-neighbor distances & covariance
/// descriptors using the 4 m 3D CSR voxel grid.
///
/// Uses branchless SIMD squared-distance scans per neighbor voxel and native `u64` integer
/// quickselect (`(d2.to_bits() << 32) | idx`) so any point with `>= 32` neighbors strictly
/// within `r < 4.0 m` (`d2 <= 15.99`) completes without touching the k-d tree.
fn compute_fused_voxel_knn_and_radius(
    grid: &VoxelGrid4m,
    core_n: usize,
    out_ptrs: &[SyncMutPtr; 16],
    r1_ptr: SyncMutPtr,
    r4_ptr: SyncMutPtr,
) -> Vec<u32> {
    const SAFE_R4_SQ: f32 = 15.99;
    let sx = &grid.sx;
    let sy = &grid.sy;
    let sz = &grid.sz;
    let order = &grid.order;
    let voxels = &grid.voxels;
    let vmap = &grid.vmap;
    let can_fast_k32 = grid.order.len() >= 32;

    let sparse_chunks: Vec<Vec<u32>> = voxels
        .par_iter()
        .map_init(
            || (Vec::<u64>::with_capacity(128), Vec::<f32>::with_capacity(128)),
            |(cand, d2_buf), &(key, s, e)| {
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
                let mut nb_slices: [(usize, usize, f32, f32, f32); 27] =
                    [(0, 0, 0.0, 0.0, 0.0); 27];
                let mut n_nb = 0usize;
                for &(ox, oy, oz) in &NB27_OFFSETS {
                    let nx = gx as i64 + ox;
                    let ny = gy as i64 + oy;
                    let nz = gz as i64 + oz;
                    if nx < 0 || ny < 0 || nz < 0 {
                        continue;
                    }
                    if let Some(vj) = vmap.get(pack_3d(nx as u64, ny as u64, nz as u64)) {
                        let (_, ns, ne) = voxels[vj as usize];
                        nb_slices[n_nb] = (
                            ns as usize,
                            ne as usize,
                            (nx as f32) * 4.0,
                            (ny as f32) * 4.0,
                            (nz as f32) * 4.0,
                        );
                        n_nb += 1;
                    }
                }

                let mut sparse_local = Vec::new();

                for pos in s..e {
                    let orig = order[pos] as usize;
                    if orig >= core_n {
                        continue;
                    }
                    let px = sx[pos];
                    let py = sy[pos];
                    let pz = sz[pos];
                    let mut c1 = 0u32;
                    let mut c4 = 0u32;
                    let mut k32_max = SAFE_R4_SQ;
                    cand.clear();

                    for &(ns, ne, bx0, by0, bz0) in &nb_slices[..n_nb] {
                        let cdx = (bx0 - px).max(0.0).max(px - (bx0 + 4.0));
                        let cdy = (by0 - py).max(0.0).max(py - (by0 + 4.0));
                        let cdz = (bz0 - pz).max(0.0).max(pz - (bz0 + 4.0));
                        let box_d2 = cdx * cdx + cdy * cdy + cdz * cdz;
                        if box_d2 > 16.0 {
                            continue;
                        }
                        let xs = &sx[ns..ne];
                        let ys = &sy[ns..ne];
                        let zs = &sz[ns..ne];
                        let len = xs.len();

                        if !can_fast_k32 || box_d2 > k32_max {
                            // Voxel cannot improve top-32; run branchless SIMD count-only loop
                            if box_d2 > 1.0 {
                                for k in 0..len {
                                    let dx = px - xs[k];
                                    let dy = py - ys[k];
                                    let dz = pz - zs[k];
                                    let d2 = dx * dx + dy * dy + dz * dz;
                                    c4 += u32::from(d2 <= 16.0);
                                }
                            } else {
                                for k in 0..len {
                                    let dx = px - xs[k];
                                    let dy = py - ys[k];
                                    let dz = pz - zs[k];
                                    let d2 = dx * dx + dy * dy + dz * dz;
                                    c4 += u32::from(d2 <= 16.0);
                                    c1 += u32::from(d2 <= 1.0);
                                }
                            }
                        } else {
                            // Pass A: branchless SIMD distances + counts
                            d2_buf.resize(len, 0.0);
                            let mut any_cand = 0u32;
                            if box_d2 > 1.0 {
                                for k in 0..len {
                                    let dx = px - xs[k];
                                    let dy = py - ys[k];
                                    let dz = pz - zs[k];
                                    let d2 = dx * dx + dy * dy + dz * dz;
                                    d2_buf[k] = d2;
                                    c4 += u32::from(d2 <= 16.0);
                                    any_cand |= u32::from(d2 <= k32_max);
                                }
                            } else {
                                for k in 0..len {
                                    let dx = px - xs[k];
                                    let dy = py - ys[k];
                                    let dz = pz - zs[k];
                                    let d2 = dx * dx + dy * dy + dz * dz;
                                    d2_buf[k] = d2;
                                    c4 += u32::from(d2 <= 16.0);
                                    c1 += u32::from(d2 <= 1.0);
                                    any_cand |= u32::from(d2 <= k32_max);
                                }
                            }
                            // Pass B: collect top-32 candidates only if this voxel had any hit
                            if any_cand != 0 {
                                for k in 0..len {
                                    let d2 = d2_buf[k];
                                    if d2 <= k32_max {
                                        cand.push(pack_dist_idx(d2, (ns + k) as u32));
                                    }
                                }
                                if cand.len() >= 64 {
                                    cand.select_nth_unstable(31);
                                    cand.truncate(32);
                                    k32_max = unpack_d2(cand[31]);
                                }
                            }
                        }
                    }

                    // SAFETY: `order` is a bijection on `0..n`, so every `orig < core_n` is written once.
                    unsafe {
                        r1_ptr.write(orig, c1.saturating_sub(1) as f32);
                        r4_ptr.write(orig, c4.saturating_sub(1) as f32);
                    }

                    if can_fast_k32 && cand.len() >= 32 {
                        // Native u64 integer quickselect for exact k=32, 16, 10, 6, 2
                        if cand.len() > 32 {
                            cand.select_nth_unstable(31);
                            cand.truncate(32);
                        }
                        let d31 = unpack_d2(cand.iter().copied().max().unwrap()).sqrt();
                        cand[..32].select_nth_unstable(15);
                        let d15 = unpack_d2(cand[15]).sqrt();
                        // Self-point has d2 == 0.0 (sqrt == 0.0), so summing 0..16 equals summing 1..16
                        let mut sum15 = 0.0f32;
                        for &packed in &cand[..16] {
                            sum15 += unpack_d2(packed).sqrt();
                        }
                        let d_mean = sum15 * (1.0 / 15.0);

                        cand[..16].select_nth_unstable(9);
                        cand[..10].select_nth_unstable(5);
                        let d5 = unpack_d2(cand[5]).sqrt();
                        cand[..5].select_nth_unstable(1);
                        let d1 = unpack_d2(cand[1]).sqrt();
                        let d_ratio = d31 / (d5 + EPS);

                        let (c10, c32) =
                            cov_descriptors_10_and_32_soa(sx, sy, sz, px, py, pz, &cand[..32]);

                        unsafe {
                            out_ptrs[0].write(orig, d1);
                            out_ptrs[1].write(orig, d5);
                            out_ptrs[2].write(orig, d15);
                            out_ptrs[3].write(orig, d31);
                            out_ptrs[4].write(orig, d_ratio);
                            out_ptrs[5].write(orig, d_mean);
                            out_ptrs[6].write(orig, c10[0]);
                            out_ptrs[7].write(orig, c10[1]);
                            out_ptrs[8].write(orig, c10[2]);
                            out_ptrs[9].write(orig, c10[3]);
                            out_ptrs[10].write(orig, c10[4]);
                            out_ptrs[11].write(orig, c32[0]);
                            out_ptrs[12].write(orig, c32[1]);
                            out_ptrs[13].write(orig, c32[2]);
                            out_ptrs[14].write(orig, c32[3]);
                            out_ptrs[15].write(orig, c32[4]);
                        }
                    } else {
                        sparse_local.push(pos as u32);
                    }
                }
                sparse_local
            },
        )
        .collect();

    let total_sparse: usize = sparse_chunks.iter().map(Vec::len).sum();
    let mut sparse_positions = Vec::with_capacity(total_sparse);
    for chunk in sparse_chunks {
        sparse_positions.extend_from_slice(&chunk);
    }
    sparse_positions
}

fn compute_radius_counts_fallback(
    pts: &[[f32; 3]],
    core_n: usize,
    tree_fallback: &KdTree3D,
) -> (Vec<f32>, Vec<f32>) {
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
    (r1, r4)
}

/// 3D distance to nearest point from a different `PointSourceId` inside 2D overlap,
/// computed with a 1 m 2D CSR grid + coarse 5 m O(1) non-overlap skip + exact expanding-ring
/// early termination (stays fast even on dense 50+ pts/m² multi-swath overlap).
fn compute_cross_swath_d3d(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    psid: &[i32],
    core_n: usize,
    overlap_2d_radius: f32,
    max_dist: f32,
) -> Vec<f32> {
    let n = x.len();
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

    let max_xy = x
        .iter()
        .chain(y.iter())
        .copied()
        .fold(0.0f64, f64::max);
    if max_xy * (inv_cell as f64) >= 1_000_000_000.0 {
        let pts: Vec<[f32; 3]> = (0..n)
            .map(|i| [x[i] as f32, y[i] as f32, z[i] as f32])
            .collect();
        return compute_cross_swath_d3d_kdtree(&pts, psid, core_n, overlap_2d_radius, max_dist);
    }

    // Build flat sorted CSR 1 m 2D cell grid
    let inv_cell64 = inv_cell as f64;
    let mut pairs: Vec<(u64, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let gx = (x[i] * inv_cell64).floor().max(0.0) as u64;
            let gy = (y[i] * inv_cell64).floor().max(0.0) as u64;
            ((gx << 32) | (gy & 0xFFFF_FFFF), i as u32)
        })
        .collect();
    pairs.par_sort_unstable_by_key(|&(k, _)| k);

    let mut order = Vec::with_capacity(n);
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
        if i + 1 == n || pairs[i + 1].0 != pairs[i].0 {
            cells.push((pairs[i].0, start, (i + 1) as u32, cur_swath));
            start = (i + 1) as u32;
            if i + 1 < n {
                cur_swath = psid[pairs[i + 1].1 as usize];
            }
        }
    }

    // Gather sorted coordinates & psid in parallel
    let mut sorted_pts = vec![[0.0f32; 3]; n];
    let mut sorted_psid = vec![0i32; n];
    sorted_pts
        .par_iter_mut()
        .zip(sorted_psid.par_iter_mut())
        .zip(order.par_iter())
        .for_each(|((pt, sp), &orig)| {
            let oi = orig as usize;
            *pt = [x[oi] as f32, y[oi] as f32, z[oi] as f32];
            *sp = psid[oi];
        });

    let mut cmap = VoxelMap::new(cells.len());
    // Coarse cell grid (size >= overlap_2d_radius) for O(1) non-overlap interior short-circuit
    let coarse_ratio = (overlap_2d_radius / cell).ceil().max(1.0) as u64;
    let mut coarse_swath = VoxelMap::new(cells.len());
    for (ci, &(key, _, _, sw)) in cells.iter().enumerate() {
        cmap.insert(key, ci as u32);
        let cx = (key >> 32) / coarse_ratio;
        let cy = (key & 0xFFFF_FFFF) / coarse_ratio;
        let ckey = (cx << 32) | cy;
        coarse_swath.insert_or_mark_mixed(ckey, sw);
    }

    let out_ptr = SyncMutPtr(out.as_mut_ptr());

    cells.par_iter().for_each(|&(key, s, e, cell_swath)| {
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
            return;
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
                    if let Some(sw_u32) = coarse_swath.get(ckey) {
                        if (sw_u32 as i32) != cell_swath {
                            all_same = false;
                            break 'coarse;
                        }
                    }
                }
            }
            if all_same {
                return;
            }
        }

        // Pre-cache ring-1 (8 surrounding 1m cells) ONCE per cell instead of per point
        let mut ring1_cells: [(usize, usize, i32, f32, f32); 8] = [(0, 0, 0, 0.0, 0.0); 8];
        let mut n_ring1 = 0usize;
        for &(ox, oy) in &[
            (-1i64, -1i64), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
        ] {
            let nx = gx + ox;
            let ny = gy + oy;
            if nx < 0 || ny < 0 {
                continue;
            }
            let nkey = ((nx as u64) << 32) | (ny as u64);
            if let Some(cj) = cmap.get(nkey) {
                let (_, ns, ne, sw) = cells[cj as usize];
                ring1_cells[n_ring1] = (
                    ns as usize,
                    ne as usize,
                    sw,
                    (nx as f32) * cell,
                    (ny as f32) * cell,
                );
                n_ring1 += 1;
            }
        }

        let cell_x0 = (gx as f32) * cell;
        let cell_x1 = cell_x0 + cell;
        let cell_y0 = (gy as f32) * cell;
        let cell_y1 = cell_y0 + cell;

        for pos in s..e {
            let orig = order[pos] as usize;
            if orig >= core_n {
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

            // Ring 0: own cell (only if mixed swath)
            if cell_swath != my_s {
                for idx in s..e {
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

            // Ring 1: pre-cached 8 immediate neighbor cells (resolves >90% of overlap points)
            let min_r1_d2 = d_edge * d_edge;
            if max_ring_d3 >= 1 && ((!has_overlap && min_r1_d2 <= r2d_sq) || (has_overlap && min_r1_d2 < best_d3_sq)) {
                for &(ns, ne, sw, bx0, by0) in &ring1_cells[..n_ring1] {
                    if sw == my_s {
                        continue;
                    }
                    let cdx = (bx0 - px).max(0.0).max(px - (bx0 + cell));
                    let cdy = (by0 - py).max(0.0).max(py - (by0 + cell));
                    if cdx * cdx + cdy * cdy >= best_d3_sq {
                        continue;
                    }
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

            // Rings 2..=max_ring_d3
            for ring in 2..=max_ring_d3 {
                let min_cur_d = ((ring - 1) as f32) * cell + d_edge;
                let min_cur_d2 = min_cur_d * min_cur_d;
                if !has_overlap && min_cur_d2 > r2d_sq {
                    break;
                }
                if has_overlap && min_cur_d2 >= best_d3_sq {
                    break;
                }

                for ox in -ring..=ring {
                    let nx = gx + ox;
                    if nx < 0 {
                        continue;
                    }
                    let y_step = if ox.abs() == ring { 1 } else { 2 * ring };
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

                        let bx0 = (nx as f32) * cell;
                        let by0 = (ny as f32) * cell;
                        let cdx = (bx0 - px).max(0.0).max(px - (bx0 + cell));
                        let cdy = (by0 - py).max(0.0).max(py - (by0 + cell));
                        if cdx * cdx + cdy * cdy >= best_d3_sq {
                            continue;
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
                // SAFETY: `order` is a bijection on `0..n`, so each `orig < core_n` is written once.
                unsafe {
                    out_ptr.write(orig, best_d3_sq.sqrt());
                }
            }
        }
    });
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
                KdTree2D::new_from_slice(&other_xy)
                    .expect("failed to build 2D cross-swath k-d tree")
            },
            || {
                KdTree3D::new_from_slice(&other_xyz)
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

/// Fast inline evaluation of `cos(acos(r) / 3.0)` for `r in [-1.0, 1.0]` with max error < 3e-12
/// (eliminates both `libm::acos` and `libm::cos` calls in 3×3 Cardano eigensolver).
#[inline(always)]
fn fast_cos_acos_div3(r: f64) -> f64 {
    // Substitute t = sqrt(0.5 * (1 + r)) = cos(acos(r) / 2), which is analytic on [0, 1]
    // with exact endpoint c(0) = 0.5, c'(0) = 1/sqrt(3).
    let t = (0.5 * (1.0 + r)).max(0.0).sqrt();
    let p = (((-0.003_006_564_950_748_422 * t + 0.013_123_161_314_084_624) * t
        - 0.029_197_882_000_632_752)
        * t
        + 0.052_807_518_943_276_21)
        * t
        - 0.111_076_832_250_662_28;
    const INV_SQRT3: f64 = 0.577_350_269_189_625_8;
    let c = 0.5 + t * (INV_SQRT3 + t * p);
    // 1 Newton step on 4*c^3 - 3*c - r = 0 -> precision < 3e-12 across [-1, 1]
    let fp = 12.0 * c * c - 3.0;
    if fp > 1e-12 {
        let f = (4.0 * c * c - 3.0) * c - r;
        (c - f / fp).clamp(0.5, 1.0)
    } else {
        c.clamp(0.5, 1.0)
    }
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

        let c = fast_cos_acos_div3(r);
        let s = (1.0 - c * c).max(0.0).sqrt();
        const SQRT3: f64 = 1.732_050_807_568_877_2;
        let e1_f64 = q + 2.0 * p * c;
        let e3_f64 = q - p * (c + SQRT3 * s);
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
    nbrs: &[kiddo::QueryResultItem<(), u32, f32>],
) -> ([f32; 5], [f32; 5]) {
    let k = nbrs.len();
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

    for nb in &nbrs[..k10] {
        let p = pts[nb.item as usize];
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

    for nb in &nbrs[k10..k] {
        let p = pts[nb.item as usize];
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
        &gs5.groups.order,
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

    // 5. Parallel 3D k-NN distances, k=10 / k=32 covariance geometry, and voxel radius counts
    report("k-d tree");
    let t = Instant::now();
    let grid4 = build_voxel_grid_4m(&x, &y, &z);
    let k_eff = NonZero::new(n.min(32)).unwrap();
    timings.knn_build = t.elapsed();

    report("knn/cov");
    let t = Instant::now();
    let mut d_k1 = vec![0.0f32; core_n];
    let mut d_k5 = vec![0.0f32; core_n];
    let mut d_k15 = vec![0.0f32; core_n];
    let mut d_k31 = vec![0.0f32; core_n];
    let mut d_ratio_31_5 = vec![0.0f32; core_n];
    let mut d_mean_15 = vec![0.0f32; core_n];
    let mut planarity_k10 = vec![0.0f32; core_n];
    let mut linearity_k10 = vec![0.0f32; core_n];
    let mut sphericity_k10 = vec![0.0f32; core_n];
    let mut verticality_k10 = vec![0.0f32; core_n];
    let mut surface_variation_k10 = vec![0.0f32; core_n];
    let mut planarity_k32 = vec![0.0f32; core_n];
    let mut linearity_k32 = vec![0.0f32; core_n];
    let mut sphericity_k32 = vec![0.0f32; core_n];
    let mut verticality_k32 = vec![0.0f32; core_n];
    let mut surface_variation_k32 = vec![0.0f32; core_n];

    let out_ptrs = [
        SyncMutPtr(d_k1.as_mut_ptr()),
        SyncMutPtr(d_k5.as_mut_ptr()),
        SyncMutPtr(d_k15.as_mut_ptr()),
        SyncMutPtr(d_k31.as_mut_ptr()),
        SyncMutPtr(d_ratio_31_5.as_mut_ptr()),
        SyncMutPtr(d_mean_15.as_mut_ptr()),
        SyncMutPtr(planarity_k10.as_mut_ptr()),
        SyncMutPtr(linearity_k10.as_mut_ptr()),
        SyncMutPtr(sphericity_k10.as_mut_ptr()),
        SyncMutPtr(verticality_k10.as_mut_ptr()),
        SyncMutPtr(surface_variation_k10.as_mut_ptr()),
        SyncMutPtr(planarity_k32.as_mut_ptr()),
        SyncMutPtr(linearity_k32.as_mut_ptr()),
        SyncMutPtr(sphericity_k32.as_mut_ptr()),
        SyncMutPtr(verticality_k32.as_mut_ptr()),
        SyncMutPtr(surface_variation_k32.as_mut_ptr()),
    ];

    let (n_neighbors_r1, n_neighbors_r4) = if let Some(ref g) = grid4 {
        let mut r1 = vec![0.0f32; core_n];
        let mut r4 = vec![0.0f32; core_n];
        let r1_ptr = SyncMutPtr(r1.as_mut_ptr());
        let r4_ptr = SyncMutPtr(r4.as_mut_ptr());

        let sparse_positions =
            compute_fused_voxel_knn_and_radius(g, core_n, &out_ptrs, r1_ptr, r4_ptr);
        let fused_dur = t.elapsed();

        if !sparse_positions.is_empty() {
            let t_tree = Instant::now();
            let tree: KdTree3D =
                KdTree3D::new_from_slice(&g.sorted_pts).expect("failed to build 3D k-d tree");
            timings.knn_build += t_tree.elapsed();

            let t_sp = Instant::now();
            let tree_pts = &g.sorted_pts;
            let ord = &g.order;
            sparse_positions.par_iter().for_each_init(
                || tree.create_scratch::<SquaredEuclidean<f32>>(),
                |scratch, &pos_u32| {
                    let pos = pos_u32 as usize;
                    let orig = ord[pos] as usize;
                    let q = tree_pts[pos];
                    let nbrs = tree
                        .query(&q)
                        .nearest_n::<SquaredEuclidean<f32>>(k_eff)
                        .with_scratch(scratch)
                        .execute();

                    let len = nbrs.len();
                    let end15 = len.min(16);
                    let mut d1 = f32::NAN;
                    let mut d5 = f32::NAN;
                    let mut d15 = f32::NAN;
                    let d_mean = if end15 > 1 {
                        let mut s = 0.0f32;
                        for j in 1..end15 {
                            let dj = nbrs[j].distance.sqrt();
                            s += dj;
                            if j == 1 {
                                d1 = dj;
                            } else if j == 5 {
                                d5 = dj;
                            } else if j == 15 {
                                d15 = dj;
                            }
                        }
                        s / ((end15 - 1) as f32)
                    } else {
                        f32::NAN
                    };
                    let d31 = if 31 < len {
                        nbrs[31].distance.sqrt()
                    } else {
                        f32::NAN
                    };
                    let d_ratio = d31 / (d5 + EPS);
                    let (c10, c32) = cov_descriptors_10_and_32(tree_pts, q, &nbrs);

                    unsafe {
                        out_ptrs[0].write(orig, d1);
                        out_ptrs[1].write(orig, d5);
                        out_ptrs[2].write(orig, d15);
                        out_ptrs[3].write(orig, d31);
                        out_ptrs[4].write(orig, d_ratio);
                        out_ptrs[5].write(orig, d_mean);
                        out_ptrs[6].write(orig, c10[0]);
                        out_ptrs[7].write(orig, c10[1]);
                        out_ptrs[8].write(orig, c10[2]);
                        out_ptrs[9].write(orig, c10[3]);
                        out_ptrs[10].write(orig, c10[4]);
                        out_ptrs[11].write(orig, c32[0]);
                        out_ptrs[12].write(orig, c32[1]);
                        out_ptrs[13].write(orig, c32[2]);
                        out_ptrs[14].write(orig, c32[3]);
                        out_ptrs[15].write(orig, c32[4]);
                    }
                },
            );
            timings.knn_cov = fused_dur + t_sp.elapsed();
        } else {
            timings.knn_cov = fused_dur;
        }
        timings.radius = Duration::ZERO;
        (r1, r4)
    } else {
        let t_tree = Instant::now();
        let fallback_pts: Vec<[f32; 3]> = (0..n)
            .into_par_iter()
            .map(|i| [x[i] as f32, y[i] as f32, z[i] as f32])
            .collect();
        let tree: KdTree3D =
            KdTree3D::new_from_slice(&fallback_pts).expect("failed to build 3D k-d tree");
        timings.knn_build += t_tree.elapsed();

        let t_knn = Instant::now();
        (0..core_n).into_par_iter().for_each_init(
            || tree.create_scratch::<SquaredEuclidean<f32>>(),
            |scratch, orig| {
                let q = fallback_pts[orig];
                let nbrs = tree
                    .query(&q)
                    .nearest_n::<SquaredEuclidean<f32>>(k_eff)
                    .with_scratch(scratch)
                    .execute();
                let len = nbrs.len();
                let end15 = len.min(16);
                let mut d1 = f32::NAN;
                let mut d5 = f32::NAN;
                let mut d15 = f32::NAN;
                let d_mean = if end15 > 1 {
                    let mut s = 0.0f32;
                    for j in 1..end15 {
                        let dj = nbrs[j].distance.sqrt();
                        s += dj;
                        if j == 1 {
                            d1 = dj;
                        } else if j == 5 {
                            d5 = dj;
                        } else if j == 15 {
                            d15 = dj;
                        }
                    }
                    s / ((end15 - 1) as f32)
                } else {
                    f32::NAN
                };
                let d31 = if 31 < len {
                    nbrs[31].distance.sqrt()
                } else {
                    f32::NAN
                };
                let d_ratio = d31 / (d5 + EPS);
                let (c10, c32) = cov_descriptors_10_and_32(&fallback_pts, q, &nbrs);

                unsafe {
                    out_ptrs[0].write(orig, d1);
                    out_ptrs[1].write(orig, d5);
                    out_ptrs[2].write(orig, d15);
                    out_ptrs[3].write(orig, d31);
                    out_ptrs[4].write(orig, d_ratio);
                    out_ptrs[5].write(orig, d_mean);
                    out_ptrs[6].write(orig, c10[0]);
                    out_ptrs[7].write(orig, c10[1]);
                    out_ptrs[8].write(orig, c10[2]);
                    out_ptrs[9].write(orig, c10[3]);
                    out_ptrs[10].write(orig, c10[4]);
                    out_ptrs[11].write(orig, c32[0]);
                    out_ptrs[12].write(orig, c32[1]);
                    out_ptrs[13].write(orig, c32[2]);
                    out_ptrs[14].write(orig, c32[3]);
                    out_ptrs[15].write(orig, c32[4]);
                }
            },
        );
        timings.knn_cov = t_knn.elapsed();

        report("radius");
        let t_rad = Instant::now();
        let res = compute_radius_counts_fallback(&fallback_pts, core_n, &tree);
        timings.radius = t_rad.elapsed();
        res
    };

    // 6. Cross-swath consistency
    report("cross-swath");
    let t = Instant::now();
    let cross_swath_d3d = compute_cross_swath_d3d(
        &x,
        &y,
        &z,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_percentiles_3_in_place_matches_full_sort() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 40) as f32) * 0.01 - 50.0
        };
        for len in [1usize, 2, 3, 5, 16, 32, 33, 50, 127, 128, 257] {
            let orig: Vec<f32> = (0..len).map(|_| next_f32()).collect();
            let mut sorted = orig.clone();
            sorted.sort_unstable_by(f32::total_cmp);
            for &(q1, q2, q3) in &[(5.0, 50.0, 95.0), (25.0, 50.0, 75.0)] {
                let mut buf = orig.clone();
                let (a, b, c) = percentiles_3_in_place(&mut buf, q1, q2, q3);
                assert_eq!(a.to_bits(), percentile_sorted(&sorted, q1).to_bits(), "len={len} q1={q1}");
                assert_eq!(b.to_bits(), percentile_sorted(&sorted, q2).to_bits(), "len={len} q2={q2}");
                assert_eq!(c.to_bits(), percentile_sorted(&sorted, q3).to_bits(), "len={len} q3={q3}");
            }
        }
    }

    #[test]
    fn test_fast_cos_acos_div3_accuracy() {
        for i in 0..=10_000 {
            let r = -1.0 + 2.0 * (i as f64) / 10_000.0;
            let got = fast_cos_acos_div3(r);
            let expected = (r.acos() / 3.0).cos();
            assert!(
                (got - expected).abs() < 1e-11,
                "r={r}: got={got}, expected={expected}, diff={}",
                (got - expected).abs()
            );
        }
    }

    #[test]
    fn test_morph_1d_matches_naive_2d() {
        for &(rows, cols, r) in &[(7usize, 9usize, 2usize), (17, 35, 3), (5, 20, 8)] {
            let src: Vec<f64> = (0..rows * cols)
                .map(|i| ((i * 37 + 11) % 101) as f64 * 0.13)
                .collect();
            for is_min in [true, false] {
                let mut got = vec![0.0f64; rows * cols];
                let mut tmp = vec![0.0f64; rows * cols];
                morph_1d_with_scratch(&src, &mut got, &mut tmp, rows, cols, r, is_min);

                for row in 0..rows {
                    for col in 0..cols {
                        let mut acc = if is_min { f64::INFINITY } else { f64::NEG_INFINITY };
                        let r0 = row.saturating_sub(r);
                        let r1 = (row + r).min(rows - 1);
                        let c0 = col.saturating_sub(r);
                        let c1 = (col + r).min(cols - 1);
                        for nr in r0..=r1 {
                            for nc in c0..=c1 {
                                let v = src[nr * cols + nc];
                                acc = if is_min { acc.min(v) } else { acc.max(v) };
                            }
                        }
                        assert!(
                            (got[row * cols + col] - acc).abs() < 1e-12,
                            "mismatch at ({row},{col}) for {rows}x{cols} r={r} is_min={is_min}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_parallel_cluster_matches_fallback() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        let n = 1500usize;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        for i in 0..n {
            // 3 distinct clusters plus scattered isolated points
            if i < 1200 {
                let c = (i % 3) as f64 * 15.0;
                x.push(c + next() * 6.0);
                y.push(c + next() * 6.0);
                z.push(next() * 3.0);
            } else {
                x.push(next() * 80.0);
                y.push(next() * 80.0);
                z.push(10.0 + next() * 40.0);
            }
        }
        let fast = compute_log_cluster_size(&x, &y, &z, 2.0, 1200);
        let exact = compute_log_cluster_size_fallback(&x, &y, &z, 2.0, 1200);
        assert_eq!(fast.len(), exact.len());
        for i in 0..fast.len() {
            assert_eq!(
                fast[i].to_bits(),
                exact[i].to_bits(),
                "cluster mismatch at i={i}: fast={} exact={}",
                fast[i],
                exact[i]
            );
        }
    }
}
