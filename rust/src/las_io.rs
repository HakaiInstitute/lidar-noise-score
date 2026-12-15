//! Pure-Rust LAS/LAZ reading & writing with full ASPRS LAS 1.4 ExtraBytes VLR support.

use std::path::Path;

use anyhow::{bail, Context, Result};
use las::{Builder, Header, PointDataBuilder, Reader, Vlr, Writer};

const READ_CHUNK_SIZE: u64 = 250_000;

const EXTRA_BYTES_USER_ID: &str = "LASF_Spec";
const EXTRA_BYTES_RECORD_ID: u16 = 4;
const EXTRA_BYTES_RECORD_LEN: usize = 192;

/// Parsed description of a single LAS ExtraBytes field.
#[derive(Debug, Clone)]
pub struct ExtraDimSpec {
    pub name: String,
    pub data_type: u8,
    pub byte_offset: usize,
    pub byte_size: usize,
    pub scale: Option<f64>,
    pub offset: Option<f64>,
}

/// Header-only XY bounding box for fast spatial tile indexing.
#[derive(Debug, Clone, Copy)]
pub struct TileBounds {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub num_points: u64,
}

/// Struct-of-arrays point cloud representation used by the feature extractor.
#[derive(Debug, Clone)]
pub struct PointCloud {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub intensity: Vec<f32>,
    pub return_number: Vec<f32>,
    pub number_of_returns: Vec<f32>,
    pub scan_angle: Vec<f32>,
    pub edge_of_flight_line: Vec<f32>,
    pub scan_channel: Vec<f32>,
    pub point_source_id: Vec<i32>,
    pub orig_class: Vec<u8>,
    pub reflectance: Option<Vec<f32>>,
    pub amplitude: Option<Vec<f32>>,
    pub deviation: Option<Vec<f32>>,
    pub pulse_width: Option<Vec<f32>>,
}

impl PointCloud {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            x: Vec::with_capacity(cap),
            y: Vec::with_capacity(cap),
            z: Vec::with_capacity(cap),
            intensity: Vec::with_capacity(cap),
            return_number: Vec::with_capacity(cap),
            number_of_returns: Vec::with_capacity(cap),
            scan_angle: Vec::with_capacity(cap),
            edge_of_flight_line: Vec::with_capacity(cap),
            scan_channel: Vec::with_capacity(cap),
            point_source_id: Vec::with_capacity(cap),
            orig_class: Vec::with_capacity(cap),
            reflectance: None,
            amplitude: None,
            deviation: None,
            pulse_width: None,
        }
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    pub fn with_optional_like(cap: usize, template: &PointCloud) -> Self {
        let mut c = Self::with_capacity(cap);
        if template.reflectance.is_some() {
            c.reflectance = Some(Vec::with_capacity(cap));
        }
        if template.amplitude.is_some() {
            c.amplitude = Some(Vec::with_capacity(cap));
        }
        if template.deviation.is_some() {
            c.deviation = Some(Vec::with_capacity(cap));
        }
        if template.pulse_width.is_some() {
            c.pulse_width = Some(Vec::with_capacity(cap));
        }
        c
    }

    #[inline]
    pub fn push_from(&mut self, src: &PointCloud, idx: usize) {
        self.x.push(src.x[idx]);
        self.y.push(src.y[idx]);
        self.z.push(src.z[idx]);
        self.intensity.push(src.intensity[idx]);
        self.return_number.push(src.return_number[idx]);
        self.number_of_returns.push(src.number_of_returns[idx]);
        self.scan_angle.push(src.scan_angle[idx]);
        self.edge_of_flight_line.push(src.edge_of_flight_line[idx]);
        self.scan_channel.push(src.scan_channel[idx]);
        self.point_source_id.push(src.point_source_id[idx]);
        self.orig_class.push(src.orig_class[idx]);
        if let (Some(dst), Some(s)) = (&mut self.reflectance, &src.reflectance) {
            dst.push(s[idx]);
        }
        if let (Some(dst), Some(s)) = (&mut self.amplitude, &src.amplitude) {
            dst.push(s[idx]);
        }
        if let (Some(dst), Some(s)) = (&mut self.deviation, &src.deviation) {
            dst.push(s[idx]);
        }
        if let (Some(dst), Some(s)) = (&mut self.pulse_width, &src.pulse_width) {
            dst.push(s[idx]);
        }
    }
}

fn data_type_size(dt: u8) -> usize {
    match dt {
        1 | 2 => 1,      // u8, i8
        3 | 4 => 2,      // u16, i16
        5 | 6 | 9 => 4,  // u32, i32, f32
        7 | 8 | 10 => 8, // u64, i64, f64
        11 | 12 => 2,    // 2 x u8/i8
        13 | 14 => 4,    // 2 x u16/i16
        15 | 16 | 19 => 8,
        17 | 18 | 20 => 16,
        21 | 22 => 3,
        23 | 24 => 6,
        25 | 26 | 29 => 12,
        27 | 28 | 30 => 24,
        _ => 0,
    }
}

/// Parse LAS 1.4 ExtraBytes VLR records (`LASF_Spec`, record ID 4).
pub fn parse_extra_dims(header: &Header) -> Vec<ExtraDimSpec> {
    let mut specs = Vec::new();
    let mut offset = 0usize;

    for vlr in header.all_vlrs() {
        if vlr.user_id.eq_ignore_ascii_case(EXTRA_BYTES_USER_ID)
            && vlr.record_id == EXTRA_BYTES_RECORD_ID
        {
            for chunk in vlr.data.chunks_exact(EXTRA_BYTES_RECORD_LEN) {
                let data_type = chunk[2];
                let options = chunk[3];
                let raw_name = &chunk[4..36];
                let end = raw_name.iter().position(|&b| b == 0).unwrap_or(raw_name.len());
                let name = String::from_utf8_lossy(&raw_name[..end]).trim().to_string();
                let byte_size = data_type_size(data_type);

                let scale = if (options & 0x08) != 0 {
                    Some(f64::from_le_bytes(chunk[112..120].try_into().unwrap()))
                } else {
                    None
                };
                let off_val = if (options & 0x10) != 0 {
                    Some(f64::from_le_bytes(chunk[136..144].try_into().unwrap()))
                } else {
                    None
                };

                specs.push(ExtraDimSpec {
                    name,
                    data_type,
                    byte_offset: offset,
                    byte_size,
                    scale,
                    offset: off_val,
                });
                offset += byte_size;
            }
        }
    }
    specs
}

/// Build a standard 192-byte ASPRS LAS 1.4 ExtraBytes record for a `float32` scalar field.
pub fn make_f32_extra_bytes_record(name: &str, description: &str) -> [u8; EXTRA_BYTES_RECORD_LEN] {
    let mut rec = [0u8; EXTRA_BYTES_RECORD_LEN];
    rec[2] = 9; // data_type = 9 (float / f32)
    rec[3] = 0; // options = 0 (unscaled f32)

    let name_bytes = name.as_bytes();
    let nlen = name_bytes.len().min(31);
    rec[4..4 + nlen].copy_from_slice(&name_bytes[..nlen]);

    let desc_bytes = description.as_bytes();
    let dlen = desc_bytes.len().min(31);
    rec[160..160 + dlen].copy_from_slice(&desc_bytes[..dlen]);

    rec
}

#[inline]
fn decode_extra_f32(extra: &[u8], spec: &ExtraDimSpec) -> f32 {
    if spec.byte_offset + spec.byte_size > extra.len() || spec.byte_size == 0 {
        return f32::NAN;
    }
    let slice = &extra[spec.byte_offset..spec.byte_offset + spec.byte_size];
    let raw: f64 = match spec.data_type {
        1 => slice[0] as f64,
        2 => (slice[0] as i8) as f64,
        3 => u16::from_le_bytes(slice.try_into().unwrap()) as f64,
        4 => i16::from_le_bytes(slice.try_into().unwrap()) as f64,
        5 => u32::from_le_bytes(slice.try_into().unwrap()) as f64,
        6 => i32::from_le_bytes(slice.try_into().unwrap()) as f64,
        7 => u64::from_le_bytes(slice.try_into().unwrap()) as f64,
        8 => i64::from_le_bytes(slice.try_into().unwrap()) as f64,
        9 => f32::from_le_bytes(slice.try_into().unwrap()) as f64,
        10 => f64::from_le_bytes(slice.try_into().unwrap()),
        _ => return f32::NAN,
    };
    let scaled = match (spec.scale, spec.offset) {
        (Some(s), Some(o)) => raw * s + o,
        (Some(s), None) => raw * s,
        (None, Some(o)) => raw + o,
        (None, None) => raw,
    };
    scaled as f32
}

fn find_extra<'a>(specs: &'a [ExtraDimSpec], candidates: &[&str]) -> Option<&'a ExtraDimSpec> {
    for cand in candidates {
        if let Some(s) = specs.iter().find(|s| s.name.eq_ignore_ascii_case(cand)) {
            return Some(s);
        }
    }
    None
}

/// Read only the LAS/LAZ header to extract XY bounds (milliseconds per file).
pub fn read_tile_bounds(path: &Path) -> Result<TileBounds> {
    let reader = Reader::from_path(path)
        .with_context(|| format!("Failed to open LAS header {}", path.display()))?;
    let h = reader.header();
    let b = h.bounds();
    Ok(TileBounds {
        min_x: b.min.x,
        min_y: b.min.y,
        max_x: b.max.x,
        max_y: b.max.y,
        num_points: h.number_of_points(),
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn push_raw_record(
    cloud: &mut PointCloud,
    rec: &[u8],
    transforms: &las::Vector<las::Transform>,
    is_extended: bool,
    base_rec_len: usize,
    refl_spec: Option<&ExtraDimSpec>,
    amp_spec: Option<&ExtraDimSpec>,
    dev_spec: Option<&ExtraDimSpec>,
    pw_spec: Option<&ExtraDimSpec>,
) {
    let rx = i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
    let ry = i32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
    let rz = i32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]);
    let intensity = u16::from_le_bytes([rec[12], rec[13]]);

    let (ret_num, num_ret, edge, scan_ch, orig_cls, scan_angle, psid) = if is_extended {
        let b14 = rec[14];
        let b15 = rec[15];
        let sa = i16::from_le_bytes([rec[18], rec[19]]) as f32 * 0.006;
        let ps = u16::from_le_bytes([rec[20], rec[21]]);
        (
            b14 & 0x0F,
            (b14 >> 4) & 0x0F,
            (b15 & 0x80) != 0,
            ((b15 >> 4) & 0x03) as f32,
            rec[16],
            sa.abs(),
            ps as i32,
        )
    } else {
        let b14 = rec[14];
        let sa = (rec[16] as i8) as f32;
        let ps = u16::from_le_bytes([rec[18], rec[19]]);
        (
            b14 & 0x07,
            (b14 >> 3) & 0x07,
            (b14 & 0x80) != 0,
            f32::NAN,
            rec[15] & 0x1F,
            sa.abs(),
            ps as i32,
        )
    };

    cloud.x.push(transforms.x.direct(rx));
    cloud.y.push(transforms.y.direct(ry));
    cloud.z.push(transforms.z.direct(rz));
    cloud.intensity.push(intensity as f32);
    cloud.return_number.push(ret_num as f32);
    cloud.number_of_returns.push(num_ret.max(1) as f32);
    cloud.scan_angle.push(scan_angle);
    cloud.edge_of_flight_line.push(if edge { 1.0 } else { 0.0 });
    cloud.scan_channel.push(scan_ch);
    cloud.point_source_id.push(psid);
    cloud.orig_class.push(orig_cls);

    let extra = &rec[base_rec_len..];
    if let Some(v) = cloud.reflectance.as_mut() {
        v.push(refl_spec.map_or(f32::NAN, |s| decode_extra_f32(extra, s)));
    }
    if let Some(v) = cloud.amplitude.as_mut() {
        v.push(amp_spec.map_or(f32::NAN, |s| decode_extra_f32(extra, s)));
    }
    if let Some(v) = cloud.deviation.as_mut() {
        v.push(dev_spec.map_or(f32::NAN, |s| decode_extra_f32(extra, s)));
    }
    if let Some(v) = cloud.pulse_width.as_mut() {
        v.push(pw_spec.map_or(f32::NAN, |s| decode_extra_f32(extra, s)));
    }
}

/// Convert a world-coordinate interval `[w_min, w_max]` into an inclusive raw `i32` range
/// (padded by 1 ulp) so out-of-buffer neighbor points can be rejected in 2 integer comparisons.
#[inline]
fn world_bounds_to_raw_i32(t: &las::Transform, w_min: f64, w_max: f64) -> (i32, i32) {
    if t.scale == 0.0 {
        return (i32::MIN, i32::MAX);
    }
    let a = ((w_min - t.offset) / t.scale).floor() - 1.0;
    let b = ((w_max - t.offset) / t.scale).ceil() + 1.0;
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    (
        lo.clamp(i32::MIN as f64, i32::MAX as f64) as i32,
        hi.clamp(i32::MIN as f64, i32::MAX as f64) as i32,
    )
}

/// Read a core tile plus optional XY-cropped points from neighboring tiles into one `PointCloud`.
///
/// The first `core_count` points in the returned `PointCloud` correspond 1:1 (in exact order)
/// to the points in `core_path`, followed by any neighbor buffer points.
pub fn read_buffered_tile(
    core_path: &Path,
    neighbors: &[&Path],
    buffer_m: f64,
) -> Result<(PointCloud, usize)> {
    let mut reader = Reader::from_path(core_path)
        .with_context(|| format!("Failed to open {}", core_path.display()))?;
    let header = reader.header().clone();
    let specs = parse_extra_dims(&header);

    let refl_spec = find_extra(&specs, &["Reflectance"]);
    let amp_spec = find_extra(&specs, &["Amplitude"]);
    let dev_spec = find_extra(&specs, &["Deviation"]);
    let pw_spec = find_extra(&specs, &["Pulse width", "PulseWidth", "Pulse_Width"]);
    let is_extended = header.point_format().is_extended;
    let transforms = *header.transforms();

    let n_core = header.number_of_points() as usize;
    let mut cloud = PointCloud::with_capacity(n_core);
    if refl_spec.is_some() {
        cloud.reflectance = Some(Vec::with_capacity(n_core));
    }
    if amp_spec.is_some() {
        cloud.amplitude = Some(Vec::with_capacity(n_core));
    }
    if dev_spec.is_some() {
        cloud.deviation = Some(Vec::with_capacity(n_core));
    }
    if pw_spec.is_some() {
        cloud.pulse_width = Some(Vec::with_capacity(n_core));
    }

    let mut pd = PointDataBuilder::new().for_header(&header).build();
    let rec_len = pd.record_len();
    let base_rec_len = rec_len - header.point_format().extra_bytes as usize;
    while reader
        .fill_points(READ_CHUNK_SIZE, &mut pd)
        .with_context(|| format!("Read error in {}", core_path.display()))?
        > 0
    {
        let raw = pd.raw_bytes();
        for rec in raw.chunks_exact(rec_len) {
            push_raw_record(
                &mut cloud,
                rec,
                &transforms,
                is_extended,
                base_rec_len,
                refl_spec,
                amp_spec,
                dev_spec,
                pw_spec,
            );
        }
    }
    let core_count = cloud.len();

    if buffer_m > 0.0 && !neighbors.is_empty() {
        let b = header.bounds();
        let bx_min = b.min.x - buffer_m;
        let bx_max = b.max.x + buffer_m;
        let by_min = b.min.y - buffer_m;
        let by_max = b.max.y + buffer_m;

        for nb_path in neighbors {
            let mut nb_reader = Reader::from_path(nb_path)
                .with_context(|| format!("Failed to open neighbor {}", nb_path.display()))?;
            let nb_header = nb_reader.header().clone();
            let nb_specs = parse_extra_dims(&nb_header);
            let nb_refl = find_extra(&nb_specs, &["Reflectance"]);
            let nb_amp = find_extra(&nb_specs, &["Amplitude"]);
            let nb_dev = find_extra(&nb_specs, &["Deviation"]);
            let nb_pw = find_extra(&nb_specs, &["Pulse width", "PulseWidth", "Pulse_Width"]);
            let nb_ext = nb_header.point_format().is_extended;
            let nb_tr = *nb_header.transforms();
            let (ix_min, ix_max) = world_bounds_to_raw_i32(&nb_tr.x, bx_min, bx_max);
            let (iy_min, iy_max) = world_bounds_to_raw_i32(&nb_tr.y, by_min, by_max);

            let mut nb_pd = PointDataBuilder::new().for_header(&nb_header).build();
            let nb_rec_len = nb_pd.record_len();
            let nb_base_len = nb_rec_len - nb_header.point_format().extra_bytes as usize;
            while nb_reader
                .fill_points(READ_CHUNK_SIZE, &mut nb_pd)
                .with_context(|| format!("Read error in neighbor {}", nb_path.display()))?
                > 0
            {
                let raw = nb_pd.raw_bytes();
                for rec in raw.chunks_exact(nb_rec_len) {
                    let rx = i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
                    if rx < ix_min || rx > ix_max {
                        continue;
                    }
                    let ry = i32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]);
                    if ry < iy_min || ry > iy_max {
                        continue;
                    }
                    let wx = nb_tr.x.direct(rx);
                    let wy = nb_tr.y.direct(ry);
                    if wx >= bx_min && wx <= bx_max && wy >= by_min && wy <= by_max {
                        push_raw_record(
                            &mut cloud,
                            rec,
                            &nb_tr,
                            nb_ext,
                            nb_base_len,
                            nb_refl,
                            nb_amp,
                            nb_dev,
                            nb_pw,
                        );
                    }
                }
            }
        }
    }

    Ok((cloud, core_count))
}

/// Write `NoiseProb` (and optionally updated ASPRS Class 7/18) into a copy of `in_path`,
/// preserving the original header, CRS/WKT VLRs, offsets/scales, point format, and extra bytes.
pub fn write_noise_prob_las(
    in_path: &Path,
    out_path: &Path,
    probs: &[f32],
    rough_hag: Option<&[f32]>,
    classify_threshold: Option<f32>,
) -> Result<()> {
    let mut reader = Reader::from_path(in_path)
        .with_context(|| format!("Failed to reopen {} for writing", in_path.display()))?;
    let in_header = reader.header().clone();
    if in_header.number_of_points() as usize != probs.len() {
        bail!(
            "Point count mismatch writing {}: header={}, probs={}",
            in_path.display(),
            in_header.number_of_points(),
            probs.len()
        );
    }

    let existing_specs = parse_extra_dims(&in_header);
    let existing_np = find_extra(&existing_specs, &["NoiseProb"]).cloned();

    let mut builder = Builder::from(in_header.clone());
    // Clear COPC and stale laszip VLRs (las::Writer regenerates a fresh laszip VLR matching the
    // updated extra_bytes length automatically when writing .laz)
    let drop_vlr = |v: &Vlr| {
        v.user_id.eq_ignore_ascii_case("copc") || v.user_id.eq_ignore_ascii_case("laszip encoded")
    };
    builder.vlrs.retain(|v| !drop_vlr(v));
    builder.evlrs.retain(|v| !drop_vlr(v));

    // Determine compression from output file extension
    let out_is_laz = out_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("laz"));
    builder.point_format.is_compressed = out_is_laz;

    let append_offset = if let Some(ref np) = existing_np {
        if np.byte_size != 4 || np.data_type != 9 {
            bail!(
                "Existing NoiseProb dimension in {} is not float32 (type={})",
                in_path.display(),
                np.data_type
            );
        }
        None
    } else {
        let orig_eb = builder.point_format.extra_bytes as usize;
        builder.point_format.extra_bytes = (orig_eb + 4) as u16;
        let rec = make_f32_extra_bytes_record("NoiseProb", "ML noise probability [0,1]");

        if let Some(vlr) = builder.vlrs.iter_mut().find(|v| {
            v.user_id.eq_ignore_ascii_case(EXTRA_BYTES_USER_ID)
                && v.record_id == EXTRA_BYTES_RECORD_ID
        }) {
            vlr.data.extend_from_slice(&rec);
        } else {
            builder.vlrs.push(Vlr {
                user_id: EXTRA_BYTES_USER_ID.to_string(),
                record_id: EXTRA_BYTES_RECORD_ID,
                description: "Extra Bytes".to_string(),
                data: rec.to_vec(),
            });
        }
        Some(orig_eb)
    };

    let out_header = builder
        .into_header()
        .context("Failed to construct output LAS header with NoiseProb VLR")?;

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut writer = Writer::from_path(out_path, out_header.clone())
        .with_context(|| format!("Failed to create output LAS/LAZ {}", out_path.display()))?;

    let mut in_pd = PointDataBuilder::new().for_header(&in_header).build();
    let mut out_pd = PointDataBuilder::new().for_header(&out_header).build();
    let in_rec_len = in_pd.record_len();
    let out_rec_len = out_pd.record_len();
    let in_extra_bytes = in_header.point_format().extra_bytes as usize;
    let base_rec_len = in_rec_len - in_extra_bytes;
    let np_rec_offset = match (&existing_np, append_offset) {
        (Some(np), _) => base_rec_len + np.byte_offset,
        (None, Some(off)) => base_rec_len + off,
        (None, None) => unreachable!(),
    };
    let is_extended = out_header.point_format().is_extended;

    let mut i = 0usize;
    while reader.fill_points(READ_CHUNK_SIZE, &mut in_pd)? > 0 {
        let cnt = in_pd.len();
        let in_bytes = in_pd.raw_bytes();
        let out_bytes = out_pd.resize_for(cnt);

        for k in 0..cnt {
            let src = &in_bytes[k * in_rec_len..(k + 1) * in_rec_len];
            let dst = &mut out_bytes[k * out_rec_len..(k + 1) * out_rec_len];
            dst[..in_rec_len].copy_from_slice(src);

            let p = probs[i];
            dst[np_rec_offset..np_rec_offset + 4].copy_from_slice(&p.to_le_bytes());

            if let Some(thr) = classify_threshold {
                if p >= thr {
                    let hag = rough_hag.map_or(0.0, |h| h[i]);
                    let code = if hag <= 0.0 { 7u8 } else { 18u8 };
                    if is_extended {
                        dst[16] = code;
                    } else {
                        dst[15] = (dst[15] & 0b1110_0000) | (code & 0b0001_1111);
                    }
                }
            }
            i += 1;
        }

        writer.write_points(&out_pd)?;
    }
    writer.close()?;
    Ok(())
}
