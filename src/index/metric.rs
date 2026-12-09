//! Certified lower-bound & guide scalar arc metrics and index identity fingerprints.

use std::io::{self, Read, Write};

use brouter_core::config::RoutingConfig;

use crate::profile::CompiledFastProfile;
use crate::search::kernel_kin::FastKinematicParams;
use crate::types::{DirWayProps, RawLink, RawTile};

/// Identity binding a `.bfidx` file to exact segments, lookup table, profile content, and schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexFingerprint {
    pub schema_version: u32,
    pub lookup_version: i16,
    pub segments_hash: u64,
    pub profile_hash: u64,
}

// Version 2 rounds the standard-model MLD guide cost once per link.
pub const INDEX_SCHEMA_VERSION: u32 = 2;

impl IndexFingerprint {
    pub fn new(lookup_version: i16, segments_hash: u64, profile_hash: u64) -> Self {
        Self {
            schema_version: INDEX_SCHEMA_VERSION,
            lookup_version,
            segments_hash,
            profile_hash,
        }
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.schema_version.to_le_bytes())?;
        w.write_all(&self.lookup_version.to_le_bytes())?;
        w.write_all(&self.segments_hash.to_le_bytes())?;
        w.write_all(&self.profile_hash.to_le_bytes())?;
        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut b4 = [0u8; 4];
        let mut b2 = [0u8; 2];
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b4)?;
        let schema_version = u32::from_le_bytes(b4);
        if schema_version != INDEX_SCHEMA_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported .bfidx schema version {schema_version}"),
            ));
        }
        r.read_exact(&mut b2)?;
        let lookup_version = i16::from_le_bytes(b2);
        r.read_exact(&mut b8)?;
        let segments_hash = u64::from_le_bytes(b8);
        r.read_exact(&mut b8)?;
        let profile_hash = u64::from_le_bytes(b8);
        Ok(Self {
            schema_version,
            lookup_version,
            segments_hash,
            profile_hash,
        })
    }
}

/// Deterministic 64-bit FNV-1a hash helper for profile & segment fingerprinting.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Computes a deterministic fingerprint for a compiled profile (including overrides/lookup version).
/// Never relies on `HashMap` iteration order so `.bfidx` files match across processes.
pub fn fingerprint_profile(profile: &CompiledFastProfile) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let compiled = profile.source_profile();
    mix(&compiled.lookups.lookup_version.to_le_bytes());
    if let Some(mc) = &compiled.model_class {
        mix(mc.as_bytes());
        mix(&[0xfd]);
    }
    for ctx in [&compiled.way, &compiled.node] {
        mix(ctx.context.as_bytes());
        mix(&[0xfc]);
        mix(&(ctx.total_vars as u64).to_le_bytes());
        mix(&(ctx.min_write_idx as u64).to_le_bytes());
        mix(&(ctx.expression_node_count as u64).to_le_bytes());
        for &v in &ctx.initial_global_vars {
            mix(&v.to_bits().to_le_bytes());
        }
        for opt in &ctx.output_var_indices {
            match opt {
                Some(i) => {
                    mix(&[1]);
                    mix(&(*i as u64).to_le_bytes());
                }
                None => mix(&[0]),
            }
        }
        for &used in &ctx.lookup_idx_used {
            mix(&[u8::from(used)]);
        }
        for &(k, v) in &ctx.no_start_ways {
            mix(&(k as u64).to_le_bytes());
            mix(&(v as u64).to_le_bytes());
        }
        let mut vars: Vec<(&str, usize)> = ctx
            .var_names
            .iter()
            .map(|(k, &v)| (k.as_str(), v))
            .collect();
        vars.sort_unstable();
        for (name, idx) in vars {
            mix(name.as_bytes());
            mix(&[0xfe]);
            mix(&(idx as u64).to_le_bytes());
        }
        let exprs = format!("{:?}", ctx.expressions);
        mix(exprs.as_bytes());
        mix(&[0xff]);
    }
    h
}

/// Computes a **certified admissible lower bound** on the `StdModel` cost of traversing a link
/// in direction `is_reverse` (owner tile `raw`, `link`, endpoint coordinates `src_coord`/`dst_coord`).
///
/// Proof (matching `kernel_std::std_section_step`):
/// - For each section `i` of rounded meter length `d_i >= 1`, `eff_cf = u*w_u + c*(1-w_u-w_d) + d*w_d`
///   with `w_u, w_d in [0, 1]`. Over `[0, 1]^2`, the minimum of this affine function is achieved at a
///   corner: `min_cf = min(c, u, d, u + d - c)`.
/// - Elevation surcharges, turn costs, crossing penalties, classifier initial costs, and node costs
///   are nonnegative for certified profiles.
/// - Traffic-backbone arcs (`WAY_FLAG_IS_TRAFFIC_BACKBONE`) can have their section cost waived to 0
///   on the first step (`path.cost == 0`), so their certified lower bound is 0.
/// - We apply a conservative downward rounding factor (`0.9999`) to absorb `f32` rounding differences.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn certified_std_arc_lb(
    raw: &RawTile,
    link: &RawLink,
    wp: &DirWayProps,
    src_lon: i32,
    src_lat: i32,
    dst_lon: i32,
    dst_lat: i32,
    is_reverse: bool,
) -> Option<u32> {
    if wp.cost_factor > 9998.0 {
        return None;
    }
    if wp.is_traffic_backbone() {
        return Some(0);
    }
    let c = f64::from(wp.cost_factor);
    let u = f64::from(wp.eff_uphill_cf);
    let d = f64::from(wp.eff_downhill_cf);
    let min_cf = c.min(u).min(d).min(u + d - c);
    if min_cf <= 0.0 || !min_cf.is_finite() {
        return Some(0);
    }
    let safe_cf = (min_cf * 0.9999).max(0.0);

    let tps = raw.link_transfer_points(link);
    let mut total: u64 = 0;
    let mut lon1 = src_lon;
    let mut lat1 = src_lat;
    let n_sections = tps.len() + 1;
    for s in 0..n_sections {
        let (lon2, lat2) = if s < tps.len() {
            let tp = if is_reverse {
                tps[tps.len() - 1 - s]
            } else {
                tps[s]
            };
            (tp.coord.ilon, tp.coord.ilat)
        } else {
            (dst_lon, dst_lat)
        };
        let dist = raw.distance_rounded(lon1, lat1, lon2, lat2).max(1) as f64;
        // Exact integer truncation lower bound on `(dist_f * eff_cf + 0.5) as i32`.
        let sec_lb = (dist * safe_cf).floor().max(0.0) as u64;
        total = total.saturating_add(sec_lb);
        lon1 = lon2;
        lat1 = lat2;
    }
    Some(total.min(u64::from(u32::MAX / 4)) as u32)
}

/// Computes a realistic **scalar guide cost** for `StdModel` MLD/CRP customization, including
/// base distance cost + steady-state uphill/downhill slope surcharges + static turn geometry
/// along internal transfer points.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn guide_std_arc_cost(
    raw: &RawTile,
    link: &RawLink,
    wp: &DirWayProps,
    src_lon: i32,
    src_lat: i32,
    src_ele: i16,
    dst_lon: i32,
    dst_lat: i32,
    dst_ele: i16,
    is_reverse: bool,
    cfg: &RoutingConfig,
) -> Option<u32> {
    if wp.cost_factor > 9998.0 {
        return None;
    }
    let tps = raw.link_transfer_points(link);
    let mut link_dist = 0.0f64;
    let mut lon1 = src_lon;
    let mut lat1 = src_lat;
    let mut first_valid_ele = src_ele;
    let mut last_valid_ele = src_ele;
    let n_sections = tps.len() + 1;
    let _ = cfg;

    for s in 0..n_sections {
        let (lon2, lat2, raw_ele2) = if s < tps.len() {
            let tp = if is_reverse {
                tps[tps.len() - 1 - s]
            } else {
                tps[s]
            };
            (tp.coord.ilon, tp.coord.ilat, tp.selev)
        } else {
            (dst_lon, dst_lat, dst_ele)
        };
        link_dist += raw.distance_rounded(lon1, lat1, lon2, lat2).max(1) as f64;
        if raw_ele2 != i16::MIN {
            if first_valid_ele == i16::MIN {
                first_valid_ele = raw_ele2;
            }
            last_valid_ele = raw_ele2;
        }
        lon1 = lon2;
        lat1 = lat2;
    }

    // Apply elevation slope surcharge at link granularity so small transfer-point SRTM jitter
    // (absorbed by BRouter's 5 m elevation hysteresis buffer in exact search) does not inflate
    // flat river-valley routes with spurious uphill/downhill penalties.
    let mut total = link_dist * f64::from(wp.cost_factor);
    let dh = if first_valid_ele != i16::MIN && last_valid_ele != i16::MIN {
        f64::from(i32::from(last_valid_ele) - i32::from(first_valid_ele)) * 0.25
    } else {
        0.0
    };
    if dh > 0.0 {
        let dh_u = (1_000_000.0 * dh - link_dist * f64::from(wp.uphill_cutoff_10k)).max(0.0);
        if dh_u > 0.0 {
            let max_s = link_dist * f64::from(wp.uphill_max_slope_10k);
            if wp.uphill_cost_div > 0 {
                total += dh_u.min(max_s) / f64::from(wp.uphill_cost_div);
            }
            if wp.uphill_max_slope_div > 0 {
                total += (dh_u - max_s).max(0.0) / f64::from(wp.uphill_max_slope_div);
            }
            if wp.eff_uphill_cf > wp.cost_factor {
                total += link_dist * f64::from(wp.eff_uphill_cf - wp.cost_factor) * 0.5;
            }
        }
    } else if dh < 0.0 {
        let dh_d = (-1_000_000.0 * dh - link_dist * f64::from(wp.downhill_cutoff_10k)).max(0.0);
        if dh_d > 0.0 {
            let max_s = link_dist * f64::from(wp.downhill_max_slope_10k);
            if wp.downhill_cost_div > 0 {
                total += dh_d.min(max_s) / f64::from(wp.downhill_cost_div);
            }
            if wp.downhill_max_slope_div > 0 {
                total += (dh_d - max_s).max(0.0) / f64::from(wp.downhill_max_slope_div);
            }
            if wp.eff_downhill_cf > wp.cost_factor {
                total += link_dist * f64::from(wp.eff_downhill_cf - wp.cost_factor) * 0.5;
            }
        }
    }

    Some((total.round() as u64).clamp(1, u64::from(u32::MAX / 4)) as u32)
}

/// Computes an approximate **scalar guide cost** for `KinematicModel` MLD/CRP customization
/// using steady-state cruise energy + time cost per section.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn guide_kin_arc_cost(
    raw: &RawTile,
    link: &RawLink,
    wp: &DirWayProps,
    src_lon: i32,
    src_lat: i32,
    src_ele: i16,
    dst_lon: i32,
    dst_lat: i32,
    dst_ele: i16,
    is_reverse: bool,
    fkm: &FastKinematicParams,
) -> Option<u32> {
    if wp.cost_factor > 9998.0 {
        return None;
    }
    let (eff_limit, emax, _) = fkm.speed_energies(wp.max_speed, wp.min_speed);
    if emax <= 0.0 || eff_limit <= 0.1 {
        return None;
    }
    let km = &fkm.inner;
    let tps = raw.link_transfer_points(link);
    let mut total = 0.0f64;
    let mut lon1 = src_lon;
    let mut lat1 = src_lat;
    let mut ele1 = src_ele;
    let n_sections = tps.len() + 1;
    let v = eff_limit;

    for s in 0..n_sections {
        let (lon2, lat2, raw_ele2) = if s < tps.len() {
            let tp = if is_reverse {
                tps[tps.len() - 1 - s]
            } else {
                tps[s]
            };
            (tp.coord.ilon, tp.coord.ilat, tp.selev)
        } else {
            (dst_lon, dst_lat, dst_ele)
        };
        let dist = raw.distance_rounded(lon1, lat1, lon2, lat2).max(1) as f64;
        let ele2 = if raw_ele2 == i16::MIN { ele1 } else { raw_ele2 };
        let dh = if ele1 != i16::MIN && ele2 != i16::MIN {
            f64::from(i32::from(ele2) - i32::from(ele1)) * 0.25
        } else {
            0.0
        };
        let time_s = dist / v;
        let f_air = km.f_air * (1.0 + fkm.tcorr);
        let f_drag = km.f_roll + f_air * v * v;
        // Match `kernel_kin.rs`: gravitational potential energy `m*g*dh` is conservative and
        // subtracted from `dissipated_energy`; only drag, rolling resistance, standby power,
        // and steep downhill braking/recuperation losses contribute to energy cost.
        let fh = dh * km.total_weight * 9.81 / dist;
        let f_recup = (-(f_drag + fh)).max(0.0);
        let ie_recup = dist * f_recup * (1.0 - km.recup_efficiency);
        let eaux = time_s * km.p_standby;
        let dissipated = dist * f_drag + ie_recup - ie_recup.max(eaux) * 0.5 + eaux;
        let way_cost = if fkm.no_cost {
            0.0
        } else {
            dist * f64::from(wp.cost_factor) + 0.5
        };
        let c = (dissipated.max(0.0) + km.pw * time_s) * fkm.inv_cost0 + way_cost;
        total += c.max(1.0);
        lon1 = lon2;
        lat1 = lat2;
        ele1 = ele2;
    }

    Some((total.round() as u64).clamp(1, u64::from(u32::MAX / 4)) as u32)
}
