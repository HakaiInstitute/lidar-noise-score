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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MissingMode {
    NaN,
    Zero,
}

/// Compact flat node layout for cache-friendly, branch-minimal inference.
#[derive(Debug, Clone, Copy)]
enum FlatNode {
    Split {
        feature: u16,
        threshold: f64,
        default_left: bool,
        missing: MissingMode,
        left: u32,
        right: u32,
    },
    Leaf(f64),
}

#[derive(Debug, Clone)]
struct FlatTree {
    nodes: Vec<FlatNode>,
}

impl FlatTree {
    fn from_json_v1(root: &JsonNode) -> Self {
        let mut nodes = Vec::new();
        Self::push_node_v1(root, &mut nodes);
        Self { nodes }
    }

    fn push_node_v1(node: &JsonNode, out: &mut Vec<FlatNode>) -> u32 {
        let idx = out.len() as u32;
        match node {
            JsonNode::Leaf { leaf_value } => {
                out.push(FlatNode::Leaf(*leaf_value));
            }
            JsonNode::Split {
                split_feature,
                threshold,
                default_left,
                missing_type,
                left_child,
                right_child,
            } => {
                out.push(FlatNode::Leaf(0.0));
                let left = Self::push_node_v1(left_child, out);
                let right = Self::push_node_v1(right_child, out);
                let missing = match missing_type.as_deref() {
                    Some("Zero") => MissingMode::Zero,
                    _ => MissingMode::NaN,
                };
                out[idx as usize] = FlatNode::Split {
                    feature: *split_feature as u16,
                    threshold: *threshold,
                    default_left: *default_left,
                    missing,
                    left,
                    right,
                };
            }
        }
        idx
    }

    fn from_json_v2(raw_nodes: &[serde_json::Value]) -> Result<Self> {
        let mut nodes = Vec::with_capacity(raw_nodes.len());
        for entry in raw_nodes {
            let arr = entry
                .as_array()
                .context("Compact v2 tree node must be a JSON array")?;
            match arr.len() {
                1 => {
                    let val = arr[0].as_f64().context("Invalid v2 leaf value")?;
                    nodes.push(FlatNode::Leaf(val));
                }
                5 => {
                    let feature = arr[0].as_u64().context("Invalid v2 split feature")? as u16;
                    let threshold = arr[1].as_f64().context("Invalid v2 threshold")?;
                    let flags = arr[2].as_u64().context("Invalid v2 flags")?;
                    let left = arr[3].as_u64().context("Invalid v2 left child")? as u32;
                    let right = arr[4].as_u64().context("Invalid v2 right child")? as u32;
                    let default_left = (flags & 1) != 0;
                    let missing = if (flags & 2) != 0 {
                        MissingMode::Zero
                    } else {
                        MissingMode::NaN
                    };
                    nodes.push(FlatNode::Split {
                        feature,
                        threshold,
                        default_left,
                        missing,
                        left,
                        right,
                    });
                }
                other => bail!("Unexpected v2 node tuple length: {other}"),
            }
        }
        Ok(Self { nodes })
    }

    #[inline(always)]
    fn eval(&self, features: &[f32]) -> f64 {
        let mut idx = 0usize;
        loop {
            match self.nodes[idx] {
                FlatNode::Leaf(val) => return val,
                FlatNode::Split {
                    feature,
                    threshold,
                    default_left,
                    missing,
                    left,
                    right,
                } => {
                    let v = features[feature as usize] as f64;
                    let go_left = if v.is_nan() || (missing == MissingMode::Zero && v == 0.0) {
                        default_left
                    } else {
                        v <= threshold
                    };
                    idx = if go_left { left as usize } else { right as usize };
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct FoldBooster {
    trees: Vec<FlatTree>,
}

impl FoldBooster {
    #[inline]
    pub fn predict_proba_row(&self, features: &[f32]) -> f32 {
        let mut raw = 0.0f64;
        for tree in &self.trees {
            raw += tree.eval(features);
        }
        (1.0 / (1.0 + (-raw).exp())) as f32
    }
}

/// Loaded multi-fold LightGBM ensemble ready for parallel inference.
#[derive(Debug, Clone)]
pub struct NoiseModel {
    pub feature_columns: Vec<String>,
    pub recommended_threshold: f32,
    pub folds: Vec<FoldBooster>,
    /// Mapping from model feature index -> index in `FEATURE_COLUMNS`
    feature_map: Vec<usize>,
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

        let (feature_columns, recommended_threshold, folds) = match hdr.format_version {
            1 => {
                let b: JsonModelBundleV1 = serde_json::from_slice(&decompressed)?;
                let folds = b
                    .models
                    .iter()
                    .map(|fm| FoldBooster {
                        trees: fm
                            .tree_info
                            .iter()
                            .map(|ti| FlatTree::from_json_v1(&ti.tree_structure))
                            .collect(),
                    })
                    .collect();
                (b.feature_columns, b.recommended_threshold, folds)
            }
            2 => {
                let b: JsonModelBundleV2 = serde_json::from_slice(&decompressed)?;
                let mut folds = Vec::with_capacity(b.folds.len());
                for fold_trees in &b.folds {
                    let mut trees = Vec::with_capacity(fold_trees.len());
                    for raw_nodes in fold_trees {
                        trees.push(FlatTree::from_json_v2(raw_nodes)?);
                    }
                    folds.push(FoldBooster { trees });
                }
                (b.feature_columns, b.recommended_threshold, folds)
            }
            other => bail!("Unsupported model format_version: {other}"),
        };

        if folds.is_empty() {
            bail!("Model JSON contains zero fold boosters");
        }

        let mut feature_map = Vec::with_capacity(feature_columns.len());
        for col in &feature_columns {
            let pos = FEATURE_COLUMNS
                .iter()
                .position(|c| c == col)
                .with_context(|| format!("Model expects unknown feature column '{col}'"))?;
            feature_map.push(pos);
        }

        Ok(Self {
            feature_columns,
            recommended_threshold: recommended_threshold as f32,
            folds,
            feature_map,
        })
    }

    pub fn total_trees(&self) -> usize {
        self.folds.iter().map(|f| f.trees.len()).sum()
    }

    /// Predict noise probability `[0, 1]` for every row of a column-major feature matrix
    /// (`cols[feat_idx][point_idx]`).
    pub fn predict_proba_columns(&self, cols: &[Vec<f32>], n_points: usize) -> Vec<f32> {
        let n_feats = self.feature_map.len();
        let inv_folds = 1.0f32 / (self.folds.len() as f32);

        (0..n_points)
            .into_par_iter()
            .map_init(
                || vec![f32::NAN; n_feats],
                |row_buf, i| {
                    for (dst, &src) in self.feature_map.iter().enumerate() {
                        row_buf[dst] = cols[src][i];
                    }
                    let mut sum_p = 0.0f32;
                    for fold in &self.folds {
                        sum_p += fold.predict_proba_row(row_buf);
                    }
                    sum_p * inv_folds
                },
            )
            .collect()
    }
}
