//! Pure-Rust LightGBM binary ensemble evaluator loaded from `06_export_model.py` JSON (.json or .json.gz).

use std::fs;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use rayon::prelude::*;
use serde::Deserialize;

use crate::features::FEATURE_COLUMNS;

#[derive(Debug, Deserialize)]
struct JsonModelBundleV1 {
    feature_columns: Vec<String>,
    recommended_threshold: f64,
    models: Vec<JsonFoldModel>,
}

#[derive(Debug, Deserialize)]
struct JsonFoldModel {
    tree_info: Vec<JsonTreeInfo>,
}

#[derive(Debug, Deserialize)]
struct JsonTreeInfo {
    tree_structure: JsonNode,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum JsonNode {
    Split {
        split_feature: usize,
        threshold: f64,
        default_left: bool,
        #[serde(default)]
        missing_type: Option<String>,
        left_child: Box<JsonNode>,
        right_child: Box<JsonNode>,
    },
    Leaf {
        leaf_value: f64,
    },
}

/// Compact format v2: each node is either `[leaf_value]` or `[feat, threshold, flags, left, right]`.
#[derive(Debug, Deserialize)]
struct JsonModelBundleV2 {
    feature_columns: Vec<String>,
    recommended_threshold: f64,
    folds: Vec<Vec<Vec<serde_json::Value>>>,
}

#[derive(Debug, Deserialize)]
struct FormatHeader {
    format_version: u32,
}

/// Exact `f64 -> f32` cutoff so that for every `x: f32`, `x <= quantize_threshold_le(t)`
/// is mathematically identical to `(x as f64) <= t`.
#[inline]
fn quantize_threshold_le(t: f64) -> f32 {
    if t.is_nan() {
        return f32::NAN;
    }
    let mut t32 = t as f32;
    if (t32 as f64) > t {
        t32 = t32.next_down();
    }
    t32
}

/// 8-byte cache-packed tree node stored in pre-order DFS inside a contiguous per-fold arena.
///
/// Layout of `meta`:
/// - bit 31: `is_leaf` (1 = leaf, 0 = split)
/// - bits 23..=30 (8 bits): mapped feature index in `FEATURE_COLUMNS`
/// - bit 22: `default_left`
/// - bit 21: `missing_zero` (1 = `MissingType::Zero`, 0 = `MissingType::NaN`)
/// - bits 0..=20 (21 bits): `right_child` offset within this tree (`left_child` is always `idx + 1`)
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CompactNode {
    val: f32,
    meta: u32,
}

const LEAF_BIT: u32 = 1 << 31;
const DEFAULT_LEFT_BIT: u32 = 1 << 22;
const MISSING_ZERO_BIT: u32 = 1 << 21;
const RIGHT_MASK: u32 = (1 << 21) - 1;

impl CompactNode {
    #[inline(always)]
    fn leaf(val: f64) -> Self {
        Self {
            val: val as f32,
            meta: LEAF_BIT,
        }
    }

    #[inline(always)]
    fn split(
        feature: usize,
        threshold: f64,
        default_left: bool,
        missing_zero: bool,
        right_rel: usize,
    ) -> Result<Self> {
        if feature > 255 {
            bail!("Feature index {feature} exceeds 8-bit compact node limit");
        }
        if right_rel > RIGHT_MASK as usize {
            bail!("Tree size {right_rel} exceeds 21-bit compact node limit");
        }
        let mut meta = ((feature as u32) << 23) | (right_rel as u32);
        if default_left {
            meta |= DEFAULT_LEFT_BIT;
        }
        if missing_zero {
            meta |= MISSING_ZERO_BIT;
        }
        Ok(Self {
            val: quantize_threshold_le(threshold),
            meta,
        })
    }

    #[inline(always)]
    fn is_leaf(self) -> bool {
        (self.meta & LEAF_BIT) != 0
    }

    #[inline(always)]
    fn feature(self) -> usize {
        ((self.meta >> 23) & 0xFF) as usize
    }

    #[inline(always)]
    fn default_left(self) -> bool {
        (self.meta & DEFAULT_LEFT_BIT) != 0
    }

    #[inline(always)]
    fn missing_zero(self) -> bool {
        (self.meta & MISSING_ZERO_BIT) != 0
    }

    #[inline(always)]
    fn right_rel(self) -> usize {
        (self.meta & RIGHT_MASK) as usize
    }
}

/// Evaluate a single pre-order tree slice against a 49-feature row (branchless split path
/// when `missing_zero` is never used in the fold).
#[inline(always)]
fn eval_tree_fast(nodes: &[CompactNode], row: &[f32; FEATURE_COLUMNS.len()]) -> f64 {
    let mut idx = 0usize;
    loop {
        // SAFETY: tree offsets are validated during construction.
        let node = unsafe { *nodes.get_unchecked(idx) };
        if node.is_leaf() {
            return node.val as f64;
        }
        let v = unsafe { *row.get_unchecked(node.feature()) };
        // IEEE-754 branchless NaN routing:
        // - default_left=false: `v <= thr` is false for NaN -> goes right
        // - default_left=true:  `!(v > thr)` is true for NaN -> goes left
        let go_left = if node.default_left() {
            !(v > node.val)
        } else {
            v <= node.val
        };
        idx = if go_left { idx + 1 } else { node.right_rel() };
    }
}

/// Advance one point one step through `nodes` without data-dependent branching (safe on leaves
/// because `CompactNode::leaf` has `feature = 0`).
#[inline(always)]
fn step_fast(node: CompactNode, idx: usize, row: &[f32; FEATURE_COLUMNS.len()]) -> usize {
    let v = unsafe { *row.get_unchecked(node.feature()) };
    let gl = if node.default_left() {
        !(v > node.val)
    } else {
        v <= node.val
    };
    let next = if gl { idx + 1 } else { node.right_rel() };
    if node.is_leaf() {
        idx
    } else {
        next
    }
}

/// Evaluate 8 independent rows through the same tree slice in branchless lockstep so the CPU
/// overlaps dependent node/feature loads across 8 points simultaneously.
#[inline(always)]
fn eval_tree_8_fast(nodes: &[CompactNode], rows: &[[f32; FEATURE_COLUMNS.len()]; 8]) -> [f64; 8] {
    let mut idx = [0usize; 8];
    loop {
        // SAFETY: tree offsets are validated during construction; leaves stay pinned at their own index.
        let n0 = unsafe { *nodes.get_unchecked(idx[0]) };
        let n1 = unsafe { *nodes.get_unchecked(idx[1]) };
        let n2 = unsafe { *nodes.get_unchecked(idx[2]) };
        let n3 = unsafe { *nodes.get_unchecked(idx[3]) };
        let n4 = unsafe { *nodes.get_unchecked(idx[4]) };
        let n5 = unsafe { *nodes.get_unchecked(idx[5]) };
        let n6 = unsafe { *nodes.get_unchecked(idx[6]) };
        let n7 = unsafe { *nodes.get_unchecked(idx[7]) };

        let all_leaves = n0.meta & n1.meta & n2.meta & n3.meta & n4.meta & n5.meta & n6.meta & n7.meta;
        if (all_leaves & LEAF_BIT) != 0 {
            return [
                n0.val as f64,
                n1.val as f64,
                n2.val as f64,
                n3.val as f64,
                n4.val as f64,
                n5.val as f64,
                n6.val as f64,
                n7.val as f64,
            ];
        }

        idx[0] = step_fast(n0, idx[0], &rows[0]);
        idx[1] = step_fast(n1, idx[1], &rows[1]);
        idx[2] = step_fast(n2, idx[2], &rows[2]);
        idx[3] = step_fast(n3, idx[3], &rows[3]);
        idx[4] = step_fast(n4, idx[4], &rows[4]);
        idx[5] = step_fast(n5, idx[5], &rows[5]);
        idx[6] = step_fast(n6, idx[6], &rows[6]);
        idx[7] = step_fast(n7, idx[7], &rows[7]);
    }
}

/// Evaluate a single pre-order tree slice supporting `MissingType::Zero`.
#[inline(always)]
fn eval_tree_generic(nodes: &[CompactNode], row: &[f32; FEATURE_COLUMNS.len()]) -> f64 {
    let mut idx = 0usize;
    loop {
        // SAFETY: tree offsets are validated during construction.
        let node = unsafe { *nodes.get_unchecked(idx) };
        if node.is_leaf() {
            return node.val as f64;
        }
        let v = unsafe { *row.get_unchecked(node.feature()) };
        let is_missing = v.is_nan() || (node.missing_zero() && v == 0.0);
        let go_left = if is_missing {
            node.default_left()
        } else {
            v <= node.val
        };
        idx = if go_left { idx + 1 } else { node.right_rel() };
    }
}

/// Contiguous arena holding all trees for a single CV fold.
#[derive(Debug, Clone)]
pub struct FoldBooster {
    nodes: Vec<CompactNode>,
    /// Start/end offsets (`tree_offsets[t]..tree_offsets[t+1]`) into `nodes` for each tree.
    tree_offsets: Vec<usize>,
    /// Exact upper bound on the sum of leaf values of all trees strictly after tree `t`.
    rem_max: Vec<f64>,
    has_missing_zero: bool,
}

fn compute_rem_max(nodes: &[CompactNode], tree_offsets: &[usize]) -> Vec<f64> {
    let n_trees = tree_offsets.len().saturating_sub(1);
    let mut tree_max = vec![0.0f64; n_trees];
    for t in 0..n_trees {
        let mut mx = f64::NEG_INFINITY;
        for &node in &nodes[tree_offsets[t]..tree_offsets[t + 1]] {
            if node.is_leaf() {
                let v = node.val as f64;
                if v > mx {
                    mx = v;
                }
            }
        }
        tree_max[t] = if mx.is_finite() { mx } else { 0.0 };
    }
    let mut rem_max = vec![0.0f64; n_trees];
    let mut acc = 0.0f64;
    for t in (0..n_trees).rev() {
        rem_max[t] = acc;
        acc += tree_max[t];
    }
    rem_max
}

impl FoldBooster {
    pub fn num_trees(&self) -> usize {
        self.tree_offsets.len().saturating_sub(1)
    }

    fn push_v1_node(
        node: &JsonNode,
        feature_map: &[usize],
        tree_base: usize,
        out: &mut Vec<CompactNode>,
    ) -> Result<()> {
        match node {
            JsonNode::Leaf { leaf_value } => {
                out.push(CompactNode::leaf(*leaf_value));
            }
            JsonNode::Split {
                split_feature,
                threshold,
                default_left,
                missing_type,
                left_child,
                right_child,
            } => {
                let mapped_feat = *feature_map
                    .get(*split_feature)
                    .with_context(|| format!("Invalid split_feature index {split_feature}"))?;
                let pos = out.len();
                out.push(CompactNode::leaf(0.0)); // placeholder
                // Pre-order: left child is always at `pos + 1`
                Self::push_v1_node(left_child, feature_map, tree_base, out)?;
                let right_rel = out.len() - tree_base;
                Self::push_v1_node(right_child, feature_map, tree_base, out)?;
                let missing_zero = matches!(missing_type.as_deref(), Some("Zero"));
                out[pos] = CompactNode::split(
                    mapped_feat,
                    *threshold,
                    *default_left,
                    missing_zero,
                    right_rel,
                )?;
            }
        }
        Ok(())
    }

    fn from_v1_trees(trees: &[JsonTreeInfo], feature_map: &[usize]) -> Result<Self> {
        let mut nodes = Vec::new();
        let mut tree_offsets = Vec::with_capacity(trees.len() + 1);
        tree_offsets.push(0);
        for ti in trees {
            let base = nodes.len();
            Self::push_v1_node(&ti.tree_structure, feature_map, base, &mut nodes)?;
            tree_offsets.push(nodes.len());
        }
        let has_missing_zero = nodes.iter().any(|n| !n.is_leaf() && n.missing_zero());
        let rem_max = compute_rem_max(&nodes, &tree_offsets);
        Ok(Self {
            nodes,
            tree_offsets,
            rem_max,
            has_missing_zero,
        })
    }

    fn push_v2_preorder(
        raw_nodes: &[serde_json::Value],
        raw_idx: usize,
        feature_map: &[usize],
        tree_base: usize,
        out: &mut Vec<CompactNode>,
    ) -> Result<()> {
        let entry = raw_nodes
            .get(raw_idx)
            .with_context(|| format!("v2 child index {raw_idx} out of bounds"))?;
        let arr = entry
            .as_array()
            .context("Compact v2 tree node must be a JSON array")?;
        match arr.len() {
            1 => {
                let val = arr[0].as_f64().context("Invalid v2 leaf value")?;
                out.push(CompactNode::leaf(val));
            }
            5 => {
                let raw_feat = arr[0].as_u64().context("Invalid v2 split feature")? as usize;
                let mapped_feat = *feature_map
                    .get(raw_feat)
                    .with_context(|| format!("Invalid v2 split feature {raw_feat}"))?;
                let threshold = arr[1].as_f64().context("Invalid v2 threshold")?;
                let flags = arr[2].as_u64().context("Invalid v2 flags")?;
                let left = arr[3].as_u64().context("Invalid v2 left child")? as usize;
                let right = arr[4].as_u64().context("Invalid v2 right child")? as usize;
                let default_left = (flags & 1) != 0;
                let missing_zero = (flags & 2) != 0;

                let pos = out.len();
                out.push(CompactNode::leaf(0.0));
                Self::push_v2_preorder(raw_nodes, left, feature_map, tree_base, out)?;
                let right_rel = out.len() - tree_base;
                Self::push_v2_preorder(raw_nodes, right, feature_map, tree_base, out)?;
                out[pos] = CompactNode::split(
                    mapped_feat,
                    threshold,
                    default_left,
                    missing_zero,
                    right_rel,
                )?;
            }
            other => bail!("Unexpected v2 node tuple length: {other}"),
        }
        Ok(())
    }

    fn from_v2_trees(fold_trees: &[Vec<serde_json::Value>], feature_map: &[usize]) -> Result<Self> {
        let total_est: usize = fold_trees.iter().map(|t| t.len()).sum();
        let mut nodes = Vec::with_capacity(total_est);
        let mut tree_offsets = Vec::with_capacity(fold_trees.len() + 1);
        tree_offsets.push(0);
        for raw_nodes in fold_trees {
            if raw_nodes.is_empty() {
                bail!("Empty v2 tree");
            }
            let base = nodes.len();
            Self::push_v2_preorder(raw_nodes, 0, feature_map, base, &mut nodes)?;
            tree_offsets.push(nodes.len());
        }
        let has_missing_zero = nodes.iter().any(|n| !n.is_leaf() && n.missing_zero());
        let rem_max = compute_rem_max(&nodes, &tree_offsets);
        Ok(Self {
            nodes,
            tree_offsets,
            rem_max,
            has_missing_zero,
        })
    }

    #[inline]
    pub fn predict_proba_row(&self, row: &[f32; FEATURE_COLUMNS.len()]) -> f32 {
        let mut raw = 0.0f64;
        if self.has_missing_zero {
            for w in self.tree_offsets.windows(2) {
                raw += eval_tree_generic(&self.nodes[w[0]..w[1]], row);
            }
        } else {
            for w in self.tree_offsets.windows(2) {
                raw += eval_tree_fast(&self.nodes[w[0]..w[1]], row);
            }
        }
        (1.0 / (1.0 + (-raw).exp())) as f32
    }
}

/// Loaded multi-fold LightGBM ensemble ready for cache-blocked parallel inference.
#[derive(Debug, Clone)]
pub struct NoiseModel {
    pub feature_columns: Vec<String>,
    pub recommended_threshold: f32,
    pub folds: Vec<FoldBooster>,
    /// Unique indices into `FEATURE_COLUMNS` actually needed by this model.
    active_cols: Vec<usize>,
}

fn maybe_decompress_gzip(bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut decoder = GzDecoder::new(bytes);
        let mut out = Vec::new();
        decoder
            .read_to_end(&mut out)
            .context("Failed to gunzip model file")?;
        Ok(out)
    } else {
        Ok(bytes.to_vec())
    }
}

fn build_feature_map(feature_columns: &[String]) -> Result<Vec<usize>> {
    let mut feature_map = Vec::with_capacity(feature_columns.len());
    for col in feature_columns {
        let pos = FEATURE_COLUMNS
            .iter()
            .position(|c| c == col)
            .with_context(|| format!("Model expects unknown feature column '{col}'"))?;
        feature_map.push(pos);
    }
    Ok(feature_map)
}

impl NoiseModel {
    pub fn from_json_path(path: &Path) -> Result<Self> {
        let raw = fs::read(path)
            .with_context(|| format!("Failed to read model file {}", path.display()))?;
        Self::from_json_bytes(&raw)
            .with_context(|| format!("Failed to parse model {}", path.display()))
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let decompressed = maybe_decompress_gzip(bytes)?;
        let hdr: FormatHeader =
            serde_json::from_slice(&decompressed).context("Missing format_version in model JSON")?;

        let (feature_columns, recommended_threshold, folds, feature_map) = match hdr.format_version
        {
            1 => {
                let b: JsonModelBundleV1 = serde_json::from_slice(&decompressed)?;
                let fmap = build_feature_map(&b.feature_columns)?;
                let mut folds = Vec::with_capacity(b.models.len());
                for fm in &b.models {
                    folds.push(FoldBooster::from_v1_trees(&fm.tree_info, &fmap)?);
                }
                (b.feature_columns, b.recommended_threshold, folds, fmap)
            }
            2 => {
                let b: JsonModelBundleV2 = serde_json::from_slice(&decompressed)?;
                let fmap = build_feature_map(&b.feature_columns)?;
                let mut folds = Vec::with_capacity(b.folds.len());
                for fold_trees in &b.folds {
                    folds.push(FoldBooster::from_v2_trees(fold_trees, &fmap)?);
                }
                (b.feature_columns, b.recommended_threshold, folds, fmap)
            }
            other => bail!("Unsupported model format_version: {other}"),
        };

        if folds.is_empty() {
            bail!("Model JSON contains zero fold boosters");
        }

        let mut active_cols = feature_map;
        active_cols.sort_unstable();
        active_cols.dedup();

        Ok(Self {
            feature_columns,
            recommended_threshold: recommended_threshold as f32,
            folds,
            active_cols,
        })
    }

    pub fn total_trees(&self) -> usize {
        self.folds.iter().map(FoldBooster::num_trees).sum()
    }

    /// Predict noise probability `[0, 1]` for the first `n_points` rows of a column-major
    /// feature matrix (`cols[feat_idx][point_idx]`).
    ///
    /// Uses L1-cache-blocked, tree-outer, 8-way branchless evaluation so both the active tree
    /// and the active block of 64 point feature rows stay resident in L1 cache.
    pub fn predict_proba_columns(&self, cols: &[Vec<f32>], n_points: usize) -> Vec<f32> {
        self.predict_proba_columns_with_early_exit(cols, n_points, None)
    }

    /// Like [`Self::predict_proba_columns`], with optional mathematically exact early-exit pruning.
    ///
    /// When `early_exit_prob = Some(p)` (with `0 < p < 1`), any point whose running margin plus
    /// the exact maximum possible sum of all remaining trees (`rem_max[t]`) is strictly below
    /// `logit(p)` stops evaluating remaining trees early. Every point whose true probability is
    /// `>= p` is guaranteed to be evaluated through 100% of all trees (zero false negatives).
    pub fn predict_proba_columns_with_early_exit(
        &self,
        cols: &[Vec<f32>],
        n_points: usize,
        early_exit_prob: Option<f32>,
    ) -> Vec<f32> {
        const BLOCK: usize = 64;
        const NF: usize = FEATURE_COLUMNS.len();

        let logit_cut = early_exit_prob
            .filter(|&p| p > 0.0 && p < 1.0)
            .map(|p| ((p as f64) / (1.0 - (p as f64))).ln());

        let mut out = vec![0.0f32; n_points];
        let inv_folds = 1.0f32 / (self.folds.len() as f32);

        out.par_chunks_mut(BLOCK)
            .enumerate()
            .for_each_init(
                || Box::new([[f32::NAN; NF]; BLOCK]),
                |rows, (block_idx, out_chunk)| {
                    let base = block_idx * BLOCK;
                    let m = out_chunk.len();

                    // Transpose active feature columns for this 64-point block into L1-resident rows
                    for &c in &self.active_cols {
                        let src = &cols[c][base..base + m];
                        for b in 0..m {
                            rows[b][c] = src[b];
                        }
                    }

                    let mut raw = [0.0f64; BLOCK];
                    let mut active = [0usize; BLOCK];
                    for fold in &self.folds {
                        raw[..m].fill(0.0);
                        let n_trees = fold.num_trees();
                        let mut n_active = m;
                        for b in 0..m {
                            active[b] = b;
                        }

                        for t in 0..n_trees {
                            let tree = &fold.nodes[fold.tree_offsets[t]..fold.tree_offsets[t + 1]];
                            if !fold.has_missing_zero {
                                if n_active == m {
                                    let m8 = m & !7;
                                    let mut b = 0usize;
                                    while b < m8 {
                                        let chunk_rows: &[[f32; NF]; 8] =
                                            (&rows[b..b + 8]).try_into().unwrap();
                                        let vals = eval_tree_8_fast(tree, chunk_rows);
                                        for k in 0..8 {
                                            raw[b + k] += vals[k];
                                        }
                                        b += 8;
                                    }
                                    while b < m {
                                        raw[b] += eval_tree_fast(tree, &rows[b]);
                                        b += 1;
                                    }
                                } else {
                                    for a in 0..n_active {
                                        let b = active[a];
                                        raw[b] += eval_tree_fast(tree, &rows[b]);
                                    }
                                }
                            } else {
                                for a in 0..n_active {
                                    let b = active[a];
                                    raw[b] += eval_tree_generic(tree, &rows[b]);
                                }
                            }

                            if let Some(cut) = logit_cut {
                                if (t & 15) == 15 && t + 1 < n_trees {
                                    let bound = fold.rem_max[t];
                                    let mut next_active = 0usize;
                                    for a in 0..n_active {
                                        let b = active[a];
                                        if raw[b] + bound >= cut {
                                            active[next_active] = b;
                                            next_active += 1;
                                        }
                                    }
                                    n_active = next_active;
                                    if n_active == 0 {
                                        break;
                                    }
                                }
                            }
                        }

                        for b in 0..m {
                            out_chunk[b] += (1.0 / (1.0 + (-raw[b]).exp())) as f32;
                        }
                    }

                    for p in out_chunk.iter_mut() {
                        *p *= inv_folds;
                    }
                },
            );

        out
    }
}
