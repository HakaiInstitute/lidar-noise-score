//! Pure-Rust LightGBM binary ensemble evaluator loaded from `06_export_model.py` JSON.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::Deserialize;

use crate::features::FEATURE_COLUMNS;

#[derive(Debug, Deserialize)]
struct JsonModelBundle {
    format_version: u32,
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
    fn from_json(root: &JsonNode) -> Self {
        let mut nodes = Vec::new();
        Self::push_node(root, &mut nodes);
        Self { nodes }
    }

    fn push_node(node: &JsonNode, out: &mut Vec<FlatNode>) -> u32 {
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
                // Placeholder updated once children are flattened
                out.push(FlatNode::Leaf(0.0));
                let left = Self::push_node(left_child, out);
                let right = Self::push_node(right_child, out);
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

impl NoiseModel {
    pub fn from_json_path(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("Failed to open model JSON {}", path.display()))?;
        let bundle: JsonModelBundle = serde_json::from_reader(BufReader::new(file))
            .with_context(|| format!("Failed to parse model JSON {}", path.display()))?;
        Self::from_bundle(bundle)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let bundle: JsonModelBundle =
            serde_json::from_slice(bytes).context("Failed to parse embedded model JSON")?;
        Self::from_bundle(bundle)
    }

    fn from_bundle(bundle: JsonModelBundle) -> Result<Self> {
        if bundle.format_version != 1 {
            bail!("Unsupported model format_version: {}", bundle.format_version);
        }
        if bundle.models.is_empty() {
            bail!("Model JSON contains zero fold boosters");
        }

        let mut feature_map = Vec::with_capacity(bundle.feature_columns.len());
        for col in &bundle.feature_columns {
            let pos = FEATURE_COLUMNS
                .iter()
                .position(|c| c == col)
                .with_context(|| format!("Model expects unknown feature column '{col}'"))?;
            feature_map.push(pos);
        }

        let folds = bundle
            .models
            .iter()
            .map(|fm| FoldBooster {
                trees: fm
                    .tree_info
                    .iter()
                    .map(|ti| FlatTree::from_json(&ti.tree_structure))
                    .collect(),
            })
            .collect();

        Ok(Self {
            feature_columns: bundle.feature_columns,
            recommended_threshold: bundle.recommended_threshold as f32,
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
