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

const NF: usize = FEATURE_COLUMNS.len();
const NF2: usize = NF * 2;

/// 8-byte cache-packed tree node stored in pre-order DFS inside a contiguous per-fold arena.
///
/// Layout of `meta`:
/// - bit 31: `is_leaf` (1 = leaf, 0 = split)
/// - bits 23..=30 (8 bits): feature slot in `[0..NF2)`:
///   - `0..NF` for `default_left = false` (NaNs encoded as `+inf`, so `v <= thr` is false -> right)
///   - `NF..NF2` for `default_left = true` (NaNs encoded as `-inf`, so `v <= thr` is true -> left)
/// - bit 21: `missing_zero` (1 = `MissingType::Zero`, 0 = `MissingType::NaN`)
/// - bits 0..=20 (21 bits): `right_child` offset within this tree (`left_child` is always `idx + 1`).
///
/// For leaf nodes: `val = f32::NAN`, `slot = 0`, and `right_rel = self_rel` so `v <= val` is
/// always `false` in IEEE-754 (even for `±inf`) and branchless traversal self-pins leaves with
/// zero `is_leaf` check per step; the actual leaf value lives in `FoldBooster::leaf_vals[abs_idx]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CompactNode {
    val: f32,
    meta: u32,
}

const LEAF_BIT: u32 = 1 << 31;
const MISSING_ZERO_BIT: u32 = 1 << 21;
const RIGHT_MASK: u32 = (1 << 21) - 1;

impl CompactNode {
    #[inline(always)]
    fn leaf(self_rel: usize) -> Result<Self> {
        if self_rel > RIGHT_MASK as usize {
            bail!("Tree size {self_rel} exceeds 21-bit compact node limit");
        }
        Ok(Self {
            val: f32::NAN,
            meta: LEAF_BIT | (self_rel as u32),
        })
    }

    #[inline(always)]
    fn split(
        feature: usize,
        threshold: f64,
        default_left: bool,
        missing_zero: bool,
        right_rel: usize,
    ) -> Result<Self> {
        let slot = if default_left { feature + NF } else { feature };
        if slot > 255 {
            bail!("Feature slot {slot} exceeds 8-bit compact node limit");
        }
        if right_rel > RIGHT_MASK as usize {
            bail!("Tree size {right_rel} exceeds 21-bit compact node limit");
        }
        let mut meta = ((slot as u32) << 23) | (right_rel as u32);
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
    fn slot(self) -> usize {
        ((self.meta >> 23) & 0xFF) as usize
    }

    #[inline(always)]
    fn feature_and_default_left(self) -> (usize, bool) {
        let s = self.slot();
        if s >= NF {
            (s - NF, true)
        } else {
            (s, false)
        }
    }

    #[inline(always)]
    fn missing_zero(self) -> bool {
        (self.meta & MISSING_ZERO_BIT) != 0
    }

    #[inline(always)]
    fn right_rel(self) -> u32 {
        self.meta & RIGHT_MASK
    }
}

/// Evaluate a single pre-order tree slice against a dual-encoded 98-slot feature row.
#[inline(always)]
fn eval_tree_fast_slot(nodes: &[CompactNode], leaf_vals: &[f32], row: &[f32; NF2]) -> f64 {
    let mut idx = 0u32;
    loop {
        // SAFETY: tree offsets and feature slots are validated during construction.
        let node = unsafe { *nodes.get_unchecked(idx as usize) };
        if node.is_leaf() {
            return unsafe { *leaf_vals.get_unchecked(idx as usize) } as f64;
        }
        let v = unsafe { *row.get_unchecked(node.slot()) };
        idx = if v <= node.val { idx + 1 } else { node.right_rel() };
    }
}

/// Evaluate a single pre-order tree slice against a plain 49-feature row.
#[inline(always)]
fn eval_tree_fast_row49(nodes: &[CompactNode], leaf_vals: &[f32], row: &[f32; NF]) -> f64 {
    let mut idx = 0u32;
    loop {
        let node = unsafe { *nodes.get_unchecked(idx as usize) };
        if node.is_leaf() {
            return unsafe { *leaf_vals.get_unchecked(idx as usize) } as f64;
        }
        let (feat, dl) = node.feature_and_default_left();
        let v = unsafe { *row.get_unchecked(feat) };
        let go_left = if dl { !(v > node.val) } else { v <= node.val };
        idx = if go_left { idx + 1 } else { node.right_rel() };
    }
}

/// Ultra-fast branchless step using dual-encoded NaN slots (`+inf` / `-inf`) and self-pinning
/// leaves (`val = NaN`, `right_rel = idx`). Zero `default_left` or `is_leaf` checks per step!
#[inline(always)]
fn step_slot(node: CompactNode, idx: u32, row: &[f32; NF2]) -> u32 {
    let v = unsafe { *row.get_unchecked(node.slot()) };
    if v <= node.val {
        idx + 1
    } else {
        node.right_rel()
    }
}

/// Evaluate 8 independent dual-encoded rows in branchless lockstep.
#[inline(always)]
fn eval_tree_8_slot(nodes: &[CompactNode], leaf_vals: &[f32], rows: &[[f32; NF2]; 8]) -> [f64; 8] {
    let root = unsafe { *nodes.get_unchecked(0) };
    if root.is_leaf() {
        let lv = unsafe { *leaf_vals.get_unchecked(0) } as f64;
        return [lv; 8];
    }

    // Unroll root level: load root metadata once for all 8 rows
    let r_slot = root.slot();
    let r_val = root.val;
    let r_right = root.right_rel();
    let mut i0 = if unsafe { *rows[0].get_unchecked(r_slot) } <= r_val { 1u32 } else { r_right };
    let mut i1 = if unsafe { *rows[1].get_unchecked(r_slot) } <= r_val { 1u32 } else { r_right };
    let mut i2 = if unsafe { *rows[2].get_unchecked(r_slot) } <= r_val { 1u32 } else { r_right };
    let mut i3 = if unsafe { *rows[3].get_unchecked(r_slot) } <= r_val { 1u32 } else { r_right };
    let mut i4 = if unsafe { *rows[4].get_unchecked(r_slot) } <= r_val { 1u32 } else { r_right };
    let mut i5 = if unsafe { *rows[5].get_unchecked(r_slot) } <= r_val { 1u32 } else { r_right };
    let mut i6 = if unsafe { *rows[6].get_unchecked(r_slot) } <= r_val { 1u32 } else { r_right };
    let mut i7 = if unsafe { *rows[7].get_unchecked(r_slot) } <= r_val { 1u32 } else { r_right };

    loop {
        let n0 = unsafe { *nodes.get_unchecked(i0 as usize) };
        let n1 = unsafe { *nodes.get_unchecked(i1 as usize) };
        let n2 = unsafe { *nodes.get_unchecked(i2 as usize) };
        let n3 = unsafe { *nodes.get_unchecked(i3 as usize) };
        let n4 = unsafe { *nodes.get_unchecked(i4 as usize) };
        let n5 = unsafe { *nodes.get_unchecked(i5 as usize) };
        let n6 = unsafe { *nodes.get_unchecked(i6 as usize) };
        let n7 = unsafe { *nodes.get_unchecked(i7 as usize) };

        if n0.is_leaf()
            && ((n1.meta & n2.meta & n3.meta & n4.meta & n5.meta & n6.meta & n7.meta) & LEAF_BIT)
                != 0
        {
            return unsafe {
                [
                    *leaf_vals.get_unchecked(i0 as usize) as f64,
                    *leaf_vals.get_unchecked(i1 as usize) as f64,
                    *leaf_vals.get_unchecked(i2 as usize) as f64,
                    *leaf_vals.get_unchecked(i3 as usize) as f64,
                    *leaf_vals.get_unchecked(i4 as usize) as f64,
                    *leaf_vals.get_unchecked(i5 as usize) as f64,
                    *leaf_vals.get_unchecked(i6 as usize) as f64,
                    *leaf_vals.get_unchecked(i7 as usize) as f64,
                ]
            };
        }

        i0 = step_slot(n0, i0, &rows[0]);
        i1 = step_slot(n1, i1, &rows[1]);
        i2 = step_slot(n2, i2, &rows[2]);
        i3 = step_slot(n3, i3, &rows[3]);
        i4 = step_slot(n4, i4, &rows[4]);
        i5 = step_slot(n5, i5, &rows[5]);
        i6 = step_slot(n6, i6, &rows[6]);
        i7 = step_slot(n7, i7, &rows[7]);
    }
}

/// Evaluate a single pre-order tree slice supporting `MissingType::Zero` or non-finite thresholds.
#[inline(always)]
fn eval_tree_generic(nodes: &[CompactNode], leaf_vals: &[f32], row: &[f32; NF]) -> f64 {
    let mut idx = 0u32;
    loop {
        // SAFETY: tree offsets are validated during construction.
        let node = unsafe { *nodes.get_unchecked(idx as usize) };
        if node.is_leaf() {
            return unsafe { *leaf_vals.get_unchecked(idx as usize) } as f64;
        }
        let (feat, dl) = node.feature_and_default_left();
        let v = unsafe { *row.get_unchecked(feat) };
        let is_missing = v.is_nan() || (node.missing_zero() && v == 0.0);
        let go_left = if is_missing { dl } else { v <= node.val };
        idx = if go_left { idx + 1 } else { node.right_rel() };
    }
}

/// Contiguous arena holding all trees for a single CV fold.
#[derive(Debug, Clone)]
pub struct FoldBooster {
    nodes: Vec<CompactNode>,
    /// Leaf values parallel to `nodes` (only accessed once a traversal terminates on a leaf).
    leaf_vals: Vec<f32>,
    /// Start/end offsets (`tree_offsets[t]..tree_offsets[t+1]`) into `nodes` / `leaf_vals`.
    tree_offsets: Vec<usize>,
    /// Exact upper bound on the sum of leaf values of all trees strictly after tree `t`.
    rem_max: Vec<f64>,
    use_generic_path: bool,
}

fn compute_rem_max(nodes: &[CompactNode], leaf_vals: &[f32], tree_offsets: &[usize]) -> Vec<f64> {
    let n_trees = tree_offsets.len().saturating_sub(1);
    let mut tree_max = vec![0.0f64; n_trees];
    for t in 0..n_trees {
        let s = tree_offsets[t];
        let e = tree_offsets[t + 1];
        let mut mx = f64::NEG_INFINITY;
        for i in s..e {
            if nodes[i].is_leaf() {
                let v = leaf_vals[i] as f64;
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

fn needs_generic_path(nodes: &[CompactNode]) -> bool {
    nodes
        .iter()
        .any(|n| !n.is_leaf() && (n.missing_zero() || !n.val.is_finite()))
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
        leaf_vals: &mut Vec<f32>,
    ) -> Result<()> {
        match node {
            JsonNode::Leaf { leaf_value } => {
                let rel = out.len() - tree_base;
                out.push(CompactNode::leaf(rel)?);
                leaf_vals.push(*leaf_value as f32);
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
                out.push(CompactNode::leaf(0)?); // placeholder
                leaf_vals.push(0.0);
                // Pre-order: left child is always at `pos + 1`
                Self::push_v1_node(left_child, feature_map, tree_base, out, leaf_vals)?;
                let right_rel = out.len() - tree_base;
                Self::push_v1_node(right_child, feature_map, tree_base, out, leaf_vals)?;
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
        let mut leaf_vals = Vec::new();
        let mut tree_offsets = Vec::with_capacity(trees.len() + 1);
        tree_offsets.push(0);
        for ti in trees {
            let base = nodes.len();
            Self::push_v1_node(&ti.tree_structure, feature_map, base, &mut nodes, &mut leaf_vals)?;
            tree_offsets.push(nodes.len());
        }
        let use_generic_path = needs_generic_path(&nodes);
        let rem_max = compute_rem_max(&nodes, &leaf_vals, &tree_offsets);
        Ok(Self {
            nodes,
            leaf_vals,
            tree_offsets,
            rem_max,
            use_generic_path,
        })
    }

    fn push_v2_preorder(
        raw_nodes: &[serde_json::Value],
        raw_idx: usize,
        feature_map: &[usize],
        tree_base: usize,
        out: &mut Vec<CompactNode>,
        leaf_vals: &mut Vec<f32>,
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
                let rel = out.len() - tree_base;
                out.push(CompactNode::leaf(rel)?);
                leaf_vals.push(val as f32);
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
                out.push(CompactNode::leaf(0)?);
                leaf_vals.push(0.0);
                Self::push_v2_preorder(raw_nodes, left, feature_map, tree_base, out, leaf_vals)?;
                let right_rel = out.len() - tree_base;
                Self::push_v2_preorder(raw_nodes, right, feature_map, tree_base, out, leaf_vals)?;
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
        let mut leaf_vals = Vec::with_capacity(total_est);
        let mut tree_offsets = Vec::with_capacity(fold_trees.len() + 1);
        tree_offsets.push(0);
        for raw_nodes in fold_trees {
            if raw_nodes.is_empty() {
                bail!("Empty v2 tree");
            }
            let base = nodes.len();
            Self::push_v2_preorder(raw_nodes, 0, feature_map, base, &mut nodes, &mut leaf_vals)?;
            tree_offsets.push(nodes.len());
        }
        let use_generic_path = needs_generic_path(&nodes);
        let rem_max = compute_rem_max(&nodes, &leaf_vals, &tree_offsets);
        Ok(Self {
            nodes,
            leaf_vals,
            tree_offsets,
            rem_max,
            use_generic_path,
        })
    }

    #[inline]
    pub fn predict_proba_row(&self, row: &[f32; FEATURE_COLUMNS.len()]) -> f32 {
        let mut raw = 0.0f64;
        if self.use_generic_path {
            for w in self.tree_offsets.windows(2) {
                raw += eval_tree_generic(
                    &self.nodes[w[0]..w[1]],
                    &self.leaf_vals[w[0]..w[1]],
                    row,
                );
            }
        } else {
            for w in self.tree_offsets.windows(2) {
                raw += eval_tree_fast_row49(
                    &self.nodes[w[0]..w[1]],
                    &self.leaf_vals[w[0]..w[1]],
                    row,
                );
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

        let logit_cut = early_exit_prob
            .filter(|&p| p > 0.0 && p < 1.0)
            .map(|p| ((p as f64) / (1.0 - (p as f64))).ln());

        let any_generic = self.folds.iter().any(|f| f.use_generic_path);
        let mut out = vec![0.0f32; n_points];
        let inv_folds = 1.0f32 / (self.folds.len() as f32);

        if any_generic {
            out.par_chunks_mut(BLOCK)
                .enumerate()
                .for_each_init(
                    || Box::new([[f32::NAN; NF]; BLOCK]),
                    |rows, (block_idx, out_chunk)| {
                        let base = block_idx * BLOCK;
                        let m = out_chunk.len();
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
                                let s = fold.tree_offsets[t];
                                let e = fold.tree_offsets[t + 1];
                                let tree = &fold.nodes[s..e];
                                let lvals = &fold.leaf_vals[s..e];
                                for a in 0..n_active {
                                    let b = active[a];
                                    raw[b] += eval_tree_generic(tree, lvals, &rows[b]);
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
            return out;
        }

        out.par_chunks_mut(BLOCK)
            .enumerate()
            .for_each_init(
                || Box::new([[f32::INFINITY; NF2]; BLOCK]),
                |rows, (block_idx, out_chunk)| {
                    let base = block_idx * BLOCK;
                    let m = out_chunk.len();

                    // Transpose active feature columns into dual-encoded L1-resident rows:
                    // - slot `c`:      NaN -> +inf (so `v <= finite_thr` is false -> right)
                    // - slot `c + NF`: NaN -> -inf (so `v <= finite_thr` is true  -> left)
                    for &c in &self.active_cols {
                        let src = &cols[c][base..base + m];
                        let c_dl = c + NF;
                        for b in 0..m {
                            let v = src[b];
                            if v.is_nan() {
                                rows[b][c] = f32::INFINITY;
                                rows[b][c_dl] = f32::NEG_INFINITY;
                            } else {
                                rows[b][c] = v;
                                rows[b][c_dl] = v;
                            }
                        }
                    }

                    let mut raw = [0.0f64; BLOCK];
                    let m8 = m & !7;

                    if let Some(cut) = logit_cut {
                        let mut active = [0usize; BLOCK];
                        for fold in &self.folds {
                            raw[..m].fill(0.0);
                            let n_trees = fold.num_trees();
                            let mut n_active = m;
                            for b in 0..m {
                                active[b] = b;
                            }

                            for t in 0..n_trees {
                                let s = fold.tree_offsets[t];
                                let e = fold.tree_offsets[t + 1];
                                let tree = &fold.nodes[s..e];
                                let lvals = &fold.leaf_vals[s..e];
                                if n_active == m {
                                    let mut b = 0usize;
                                    while b < m8 {
                                        let chunk_rows: &[[f32; NF2]; 8] =
                                            (&rows[b..b + 8]).try_into().unwrap();
                                        let vals = eval_tree_8_slot(tree, lvals, chunk_rows);
                                        for k in 0..8 {
                                            raw[b + k] += vals[k];
                                        }
                                        b += 8;
                                    }
                                    while b < m {
                                        raw[b] += eval_tree_fast_slot(tree, lvals, &rows[b]);
                                        b += 1;
                                    }
                                } else {
                                    for a in 0..n_active {
                                        let b = active[a];
                                        raw[b] += eval_tree_fast_slot(tree, lvals, &rows[b]);
                                    }
                                }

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

                            for b in 0..m {
                                out_chunk[b] += (1.0 / (1.0 + (-raw[b]).exp())) as f32;
                            }
                        }
                    } else {
                        for fold in &self.folds {
                            raw[..m].fill(0.0);
                            let n_trees = fold.num_trees();
                            for t in 0..n_trees {
                                let s = fold.tree_offsets[t];
                                let e = fold.tree_offsets[t + 1];
                                let tree = &fold.nodes[s..e];
                                let lvals = &fold.leaf_vals[s..e];
                                let mut b = 0usize;
                                while b < m8 {
                                    let chunk_rows: &[[f32; NF2]; 8] =
                                        (&rows[b..b + 8]).try_into().unwrap();
                                    let vals = eval_tree_8_slot(tree, lvals, chunk_rows);
                                    for k in 0..8 {
                                        raw[b + k] += vals[k];
                                    }
                                    b += 8;
                                }
                                while b < m {
                                    raw[b] += eval_tree_fast_slot(tree, lvals, &rows[b]);
                                    b += 1;
                                }
                            }

                            for b in 0..m {
                                out_chunk[b] += (1.0 / (1.0 + (-raw[b]).exp())) as f32;
                            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dual_slot_batch_matches_row_evaluator_with_nans_and_unbalanced_trees() {
        let cols_json = serde_json::to_string(&FEATURE_COLUMNS.to_vec()).unwrap();
        // Mix of single-leaf tree, unbalanced depth-3 tree with default_left=true and false
        let json = format!(
            r#"{{
              "format_version": 2,
              "feature_columns": {cols_json},
              "recommended_threshold": 0.5,
              "folds": [
                [
                  [[-0.35]],
                  [
                    [23, 0.5, 1, 1, 2],
                    [9, -1.0, 0, 3, 4],
                    [0.75],
                    [25, 2.0, 1, 5, 6],
                    [-0.4],
                    [1.2],
                    [-0.9]
                  ],
                  [
                    [48, 3.0, 0, 1, 2],
                    [0.25],
                    [23, -2.0, 1, 3, 4],
                    [-0.6],
                    [0.8]
                  ]
                ]
              ]
            }}"#
        );
        let model = NoiseModel::from_json_bytes(json.as_bytes()).unwrap();
        let n = 139usize; // spans >2 full 64-blocks + non-multiple-of-8 tail
        let mut cols = vec![vec![0.0f32; n]; FEATURE_COLUMNS.len()];
        for i in 0..n {
            cols[9][i] = if i % 5 == 0 { f32::NAN } else { (i as f32 % 7.0) - 3.0 };
            cols[23][i] = if i % 3 == 0 { f32::NAN } else { (i as f32 % 5.0) - 2.5 };
            cols[25][i] = if i % 4 == 0 { f32::NAN } else { (i as f32 % 6.0) - 1.0 };
            cols[48][i] = if i % 2 == 0 { f32::NAN } else { i as f32 % 8.0 };
        }
        let batch = model.predict_proba_columns(&cols, n);
        for i in 0..n {
            let mut row = [0.0f32; FEATURE_COLUMNS.len()];
            for c in 0..FEATURE_COLUMNS.len() {
                row[c] = cols[c][i];
            }
            let single = model.folds[0].predict_proba_row(&row);
            assert!(
                (batch[i] - single).abs() < 1e-6,
                "mismatch at i={i}: batch={}, single={}",
                batch[i],
                single
            );
        }
    }
}
