//! DDS texture loading and conversion for glTF export.

use std::io::Cursor;

use image_dds::image::ExtendedColorType;
use image_dds::image::ImageEncoder;
use image_dds::image::codecs::png::PngEncoder;
use rootcause::Report;
use thiserror::Error;

/// Write `bytes` to `path` atomically: write a unique sibling temp file
/// then rename over `path`. The rename swaps in a FRESH inode, so if
/// `path` is a hardlink (e.g. after the export pipeline's texture dedup,
/// which hardlinks the byte-identical `ship_atlas_detail.dds` across all
/// accessory dirs to reclaim ~20 GB) the OTHER links are left intact
/// rather than being truncated-in-place and aliased. Also crash-safe: a
/// kill mid-write leaves the original file untouched (the partial write is
/// in the temp file). Produces byte-identical output to a plain write.
pub fn atomic_write(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp{}", std::process::id()));
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, bytes)?;
    // std::fs::rename replaces an existing destination atomically on both
    // Windows (MoveFileEx REPLACE_EXISTING) and POSIX.
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

#[derive(Debug, Error)]
pub enum TextureError {
    #[error("failed to parse DDS: {0}")]
    DdsParse(String),
    #[error("failed to decode DDS image: {0}")]
    DdsDecode(String),
    #[error("failed to encode PNG: {0}")]
    PngEncode(String),
    #[error("failed to encode DDS: {0}")]
    DdsEncode(String),
    #[error("io error: {0}")]
    IoError(String),
}

/// Force all alpha values to 255 in an RGBA8 PNG buffer.
/// Re-decodes and re-encodes the PNG. Used for model textures where the DDS alpha
/// channel stores non-opacity data (height, roughness).
pub fn force_png_opaque(png_bytes: &mut Vec<u8>) {
    use image_dds::image::ImageReader;
    let Ok(reader) = ImageReader::new(Cursor::new(&*png_bytes)).with_guessed_format() else {
        return;
    };
    let Ok(img) = reader.decode() else { return };
    let mut rgba = img.into_rgba8();
    for pixel in rgba.pixels_mut() {
        pixel[3] = 255;
    }
    let mut buf = Vec::new();
    if PngEncoder::new(&mut buf)
        .write_image(rgba.as_raw(), rgba.width(), rgba.height(), ExtendedColorType::Rgba8)
        .is_ok()
    {
        *png_bytes = buf;
    }
}

/// Decode DDS bytes to PNG bytes (RGBA8), optionally downsampling to a max size.
///
/// If `max_size` is `Some(n)`, the image is downsampled using box filtering so
/// that neither dimension exceeds `n`. This is a simple but effective way to
/// reduce texture memory for map-scale visualization.
pub fn dds_to_png_resized(dds_bytes: &[u8], max_size: Option<u32>) -> Result<Vec<u8>, Report<TextureError>> {
    let dds = image_dds::ddsfile::Dds::read(&mut Cursor::new(dds_bytes))
        .map_err(|e| Report::new(TextureError::DdsParse(e.to_string())))?;

    let rgba_image =
        image_dds::image_from_dds(&dds, 0).map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;

    let (w, h) = (rgba_image.width(), rgba_image.height());

    // Downsample if needed.
    let (out_w, out_h, pixels) = if let Some(max) = max_size
        && (w > max || h > max)
    {
        let scale = (max as f32 / w as f32).min(max as f32 / h as f32);
        let nw = ((w as f32 * scale) as u32).max(1);
        let nh = ((h as f32 * scale) as u32).max(1);
        let src = rgba_image.as_raw();
        let mut dst = vec![0u8; (nw * nh * 4) as usize];
        // Box filter: average source pixels that map to each destination pixel.
        for dy in 0..nh {
            let sy0 = (dy as f64 * h as f64 / nh as f64) as u32;
            let sy1 = (((dy + 1) as f64 * h as f64 / nh as f64) as u32).min(h);
            for dx in 0..nw {
                let sx0 = (dx as f64 * w as f64 / nw as f64) as u32;
                let sx1 = (((dx + 1) as f64 * w as f64 / nw as f64) as u32).min(w);
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                let mut a = 0u32;
                let mut count = 0u32;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let i = (sy * w + sx) as usize * 4;
                        r += src[i] as u32;
                        g += src[i + 1] as u32;
                        b += src[i + 2] as u32;
                        a += src[i + 3] as u32;
                        count += 1;
                    }
                }
                if count > 0 {
                    let di = (dy * nw + dx) as usize * 4;
                    dst[di] = (r / count) as u8;
                    dst[di + 1] = (g / count) as u8;
                    dst[di + 2] = (b / count) as u8;
                    dst[di + 3] = (a / count) as u8;
                }
            }
        }
        (nw, nh, dst)
    } else {
        (w, h, rgba_image.into_raw())
    };

    let mut png_buf = Vec::new();
    PngEncoder::new(&mut png_buf)
        .write_image(&pixels, out_w, out_h, ExtendedColorType::Rgba8)
        .map_err(|e| Report::new(TextureError::PngEncode(e.to_string())))?;

    Ok(png_buf)
}

/// Bake the terrain lightmap into a spatial shading texture (PNG).
///
/// `lightmap_shadow.dds` is a DEDUPLICATED block atlas (16×16 texels per
/// block), not a spatial image; `lightMapIndirection.dds` (uncompressed
/// BGRA8, one pixel per space block) carries the de-atlas page table:
/// R = atlas block X, G = atlas block Y. Reconstruction registers to the
/// world with no flip relative to the indirection's row order (row → world
/// Z, col → world X; verified against minimap.png — see
/// reference/maps/grounding_2026_07_03/terrain_detail_stack.md).
///
/// Channel model (corroborated, exact shader math still open): R = sun
/// visibility, G = sky visibility / AO. We bake `R×G` as a grayscale
/// brightness multiplier. The value is a LINEAR light factor, so it's
/// sRGB-encoded before writing since glTF samples baseColorTexture as sRGB.
///
/// `texels_per_block` (1..=16) picks output density: 16 = full atlas
/// fidelity (huge — 9216² on Okinawa), 4 = 0.78 m/texel (default), 1 =
/// one texel per 3.125 m block.
///
/// `flip_rows` flips the indirection row order into the terrain-UV frame
/// (terrain rows run min_z→max_z; the indirection rows run the opposite
/// way — see the grounding doc's registration section).
pub fn bake_terrain_lightmap(
    shadow_dds: &[u8],
    indirection_dds: &[u8],
    texels_per_block: u32,
    flip_rows: bool,
) -> Result<Vec<u8>, Report<TextureError>> {
    let d = texels_per_block.clamp(1, 16);

    let shadow = image_dds::ddsfile::Dds::read(&mut Cursor::new(shadow_dds))
        .map_err(|e| Report::new(TextureError::DdsParse(format!("lightmap_shadow: {e}"))))?;
    let shadow =
        image_dds::image_from_dds(&shadow, 0).map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;
    let indirection = image_dds::ddsfile::Dds::read(&mut Cursor::new(indirection_dds))
        .map_err(|e| Report::new(TextureError::DdsParse(format!("lightMapIndirection: {e}"))))?;
    let indirection = image_dds::image_from_dds(&indirection, 0)
        .map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;

    let blocks_x = indirection.width();
    let blocks_y = indirection.height();
    let atlas_blocks_x = shadow.width() / 16;
    let atlas_blocks_y = shadow.height() / 16;
    if blocks_x == 0 || blocks_y == 0 || atlas_blocks_x == 0 || atlas_blocks_y == 0 {
        return Err(Report::new(TextureError::DdsDecode("degenerate lightmap dimensions".to_string())));
    }

    let out_w = blocks_x * d;
    let out_h = blocks_y * d;
    let shadow_raw = shadow.as_raw();
    let ind_raw = indirection.as_raw();
    let mut out = vec![0u8; (out_w * out_h * 4) as usize];

    for by in 0..blocks_y {
        let src_by = if flip_rows { blocks_y - 1 - by } else { by };
        for bx in 0..blocks_x {
            let ind_i = ((src_by * blocks_x + bx) * 4) as usize;
            let ax = (ind_raw[ind_i] as u32).min(atlas_blocks_x - 1);
            let ay = (ind_raw[ind_i + 1] as u32).min(atlas_blocks_y - 1);
            for j in 0..d {
                // Nearest-texel sample within the 16×16 atlas block.
                let ty = (((j as f32 + 0.5) * 16.0 / d as f32) as u32).min(15);
                for i in 0..d {
                    let tx = (((i as f32 + 0.5) * 16.0 / d as f32) as u32).min(15);
                    let si = (((ay * 16 + ty) * shadow.width() + ax * 16 + tx) * 4) as usize;
                    let sun = shadow_raw[si] as f32 / 255.0;
                    let sky = shadow_raw[si + 1] as f32 / 255.0;
                    let linear = sun * sky;
                    // linear → sRGB so the sRGB-decoded sample equals `linear`.
                    let srgb = if linear <= 0.003_130_8 {
                        linear * 12.92
                    } else {
                        1.055 * linear.powf(1.0 / 2.4) - 0.055
                    };
                    let v = (srgb * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    let oi = (((by * d + j) * out_w + bx * d + i) * 4) as usize;
                    out[oi] = v;
                    out[oi + 1] = v;
                    out[oi + 2] = v;
                    out[oi + 3] = 255;
                }
            }
        }
    }

    let mut png_buf = Vec::new();
    PngEncoder::new(&mut png_buf)
        .write_image(&out, out_w, out_h, ExtendedColorType::Rgba8)
        .map_err(|e| Report::new(TextureError::PngEncode(e.to_string())))?;
    Ok(png_buf)
}

/// Decode a single-channel DDS (BC4 / BC7-grayscale / R8) to an 8-bit
/// grayscale PNG, returning `(png_bytes, width, height)`. Only the R channel
/// of the decode is kept — the shoreline SDF pair stores one scalar per
/// texel regardless of its on-disk container format.
pub fn dds_to_gray_png(dds_bytes: &[u8]) -> Result<(Vec<u8>, u32, u32), Report<TextureError>> {
    let dds = image_dds::ddsfile::Dds::read(&mut Cursor::new(dds_bytes))
        .map_err(|e| Report::new(TextureError::DdsParse(e.to_string())))?;
    let rgba =
        image_dds::image_from_dds(&dds, 0).map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;
    let (w, h) = (rgba.width(), rgba.height());
    let gray: Vec<u8> = rgba.as_raw().chunks_exact(4).map(|px| px[0]).collect();
    let mut png_buf = Vec::new();
    PngEncoder::new(&mut png_buf)
        .write_image(&gray, w, h, ExtendedColorType::L8)
        .map_err(|e| Report::new(TextureError::PngEncode(e.to_string())))?;
    Ok((png_buf, w, h))
}

/// Decode DDS bytes to PNG bytes (RGBA8).
pub fn dds_to_png(dds_bytes: &[u8]) -> Result<Vec<u8>, Report<TextureError>> {
    let dds = image_dds::ddsfile::Dds::read(&mut Cursor::new(dds_bytes))
        .map_err(|e| Report::new(TextureError::DdsParse(e.to_string())))?;

    let rgba_image =
        image_dds::image_from_dds(&dds, 0).map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;

    let mut png_buf = Vec::new();
    PngEncoder::new(&mut png_buf)
        .write_image(rgba_image.as_raw(), rgba_image.width(), rgba_image.height(), ExtendedColorType::Rgba8)
        .map_err(|e| Report::new(TextureError::PngEncode(e.to_string())))?;

    Ok(png_buf)
}

/// Decode TGA bytes to PNG bytes (RGBA8), alpha-preserving.
///
/// Map static-decal textures (`maps/decals/**`) ship as `.tga` (uncompressed
/// or RLE) with the decal mask in ALPHA — do not route these through
/// `force_png_opaque`.
pub fn tga_to_png(tga_bytes: &[u8]) -> Result<Vec<u8>, Report<TextureError>> {
    let img = image::load_from_memory_with_format(tga_bytes, image::ImageFormat::Tga)
        .map_err(|e| Report::new(TextureError::DdsDecode(format!("TGA decode: {e}"))))?;
    let rgba = img.to_rgba8();

    let mut png_buf = Vec::new();
    PngEncoder::new(&mut png_buf)
        .write_image(rgba.as_raw(), rgba.width(), rgba.height(), ExtendedColorType::Rgba8)
        .map_err(|e| Report::new(TextureError::PngEncode(e.to_string())))?;

    Ok(png_buf)
}

/// Bake a tiled camouflage tile texture with color scheme replacement.
///
/// The tile texture is a color-indexed mask where R/G/B/Black zones correspond
/// to color1/color2/color3/color0 from the color scheme. This function replaces
/// each zone with the appropriate color and returns the result as PNG.
pub fn bake_tiled_camo_png(tile_dds_bytes: &[u8], colors: &[[f32; 4]; 4]) -> Result<Vec<u8>, Report<TextureError>> {
    let dds = image_dds::ddsfile::Dds::read(&mut Cursor::new(tile_dds_bytes))
        .map_err(|e| Report::new(TextureError::DdsParse(e.to_string())))?;

    let mut rgba_image =
        image_dds::image_from_dds(&dds, 0).map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;

    for pixel in rgba_image.pixels_mut() {
        let [r, g, b, _a] = pixel.0;
        // Determine zone by dominant channel. DXT1 compression may blend
        // edge pixels, but dominant-channel detection handles this well.
        let color = if r > g && r > b && r > 30 {
            &colors[1] // Red zone → color1
        } else if g > r && g > b && g > 30 {
            &colors[2] // Green zone → color2
        } else if b > r && b > g && b > 30 {
            &colors[3] // Blue zone → color3
        } else {
            &colors[0] // Black/dark zone → color0
        };
        // Convert linear float [0,1] to sRGB [0,255]
        pixel.0 = [
            (linear_to_srgb(color[0]) * 255.0) as u8,
            (linear_to_srgb(color[1]) * 255.0) as u8,
            (linear_to_srgb(color[2]) * 255.0) as u8,
            (color[3].clamp(0.0, 1.0) * 255.0) as u8,
        ];
    }

    let mut png_buf = Vec::new();
    PngEncoder::new(&mut png_buf)
        .write_image(rgba_image.as_raw(), rgba_image.width(), rgba_image.height(), ExtendedColorType::Rgba8)
        .map_err(|e| Report::new(TextureError::PngEncode(e.to_string())))?;

    Ok(png_buf)
}

/// Convert a linear-space color component to sRGB.
fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

const TEXTURE_BASE: &str = "content/gameplay/common/camouflage/textures";

/// Load raw DDS bytes from an absolute VFS path.
pub fn load_dds_from_vfs(vfs: &vfs::VfsPath, path: &str) -> Option<Vec<u8>> {
    let mut data = Vec::new();
    let mut file = vfs.join(path).ok()?.open_file().ok()?;
    std::io::Read::read_to_end(&mut file, &mut data).ok()?;
    if data.is_empty() { None } else { Some(data) }
}

/// WG splits the mip pyramid across files: `.dd0` = top mip (e.g. 4096²),
/// `.dd1` = one level down (2048²), `.dd2` = two levels down (1024²),
/// `.dds` = bundled mip tail (≤512²). See CHANGELOG in
/// `tools/toolkit_integration/pbr_textures.md` for the investigation.
pub const DDS_MIP_SUFFIXES: [&str; 4] = [".dd0", ".dd1", ".dd2", ".dds"];

/// Dumps raw WG DDS files (every available mip level) to a sibling
/// directory, preserving the original filenames. Intended for Unity-side
/// Texture Streaming pipelines that want the full mip chain in BC-
/// compressed form rather than the decoded PNG top-mip that glTF sees.
///
/// Usage pattern: every texture-load function takes
/// `Option<&mut RawDdsDumper>`; when set, as soon as the function
/// identifies a VFS path that resolves, it calls
/// `dumper.dump_all_mips(vfs, resolved_path)` to persist every
/// available mip-level file to the dump directory.
pub struct RawDdsDumper {
    dir: std::path::PathBuf,
    /// Deduplication: output filenames already written this session.
    written: std::collections::HashSet<String>,
}

impl RawDdsDumper {
    pub fn new(dir: impl Into<std::path::PathBuf>) -> Self {
        let dir = dir.into();
        let _ = std::fs::create_dir_all(&dir);
        Self { dir, written: std::collections::HashSet::new() }
    }

    /// Given a VFS path that resolved to one mip-level file (e.g. `_a.dd0`),
    /// enumerate and dump every available mip level under the same base
    /// (`.dd0`, `.dd1`, `.dd2`, `.dds`) into the dump directory.
    ///
    /// Writes each file once per session (dedup'd by output filename).
    /// Silently skips suffixes that don't exist in the VFS.
    pub fn dump_all_mips(&mut self, vfs: &vfs::VfsPath, resolved_path: &str) {
        // Strip the mip-level suffix from `resolved_path`. If it doesn't end
        // in a known mip suffix, the caller gave us an unexpected path;
        // skip.
        let stem = match DDS_MIP_SUFFIXES.iter().find_map(|s| resolved_path.strip_suffix(s)) {
            Some(s) => s,
            None => return,
        };

        for suffix in DDS_MIP_SUFFIXES {
            let full_path = format!("{stem}{suffix}");
            let filename = full_path.rsplit_once('/').map(|(_, n)| n.to_string()).unwrap_or(full_path.clone());
            if self.written.contains(&filename) {
                continue;
            }
            if let Some(bytes) = load_dds_from_vfs(vfs, &full_path) {
                let out = self.dir.join(&filename);
                if let Err(e) = atomic_write(&out, &bytes) {
                    eprintln!("  Warning: failed to write raw DDS {}: {e}", out.display());
                }
                self.written.insert(filename.clone());

                // Emit glTF-conformant siblings derived from this mip. WG packs
                // `_n` with B = categorical camo gate (not Z) and `_mg` with
                // non-glTF channel order; the siblings let stock Unity / Three.js
                // / Blender / glTF viewers consume the textures without per-
                // consumer decode logic. See `tools/reference/shared/
                // texture_conventions.md` §Decision.
                self.write_conformant_siblings(&filename, &bytes, suffix);
            }
        }
    }

    /// Write conformant siblings for a just-dumped WG file. Quietly noops
    /// for filenames that don't match the `_n` / `_mg` patterns and for
    /// any per-sibling encode failure (warns to stderr; doesn't abort the
    /// dump — non-conformant siblings are independent of the original
    /// dump succeeding).
    fn write_conformant_siblings(&mut self, filename: &str, bytes: &[u8], mip_suffix: &str) {
        let stem_no_mip = match filename.strip_suffix(mip_suffix) {
            Some(s) => s,
            None => return,
        };

        if let Some(stem) = stem_no_mip.strip_suffix("_n") {
            // Normal map: split into _normal + _nbmask siblings.
            let normal_name = format!("{stem}_normal{mip_suffix}");
            let mask_name = format!("{stem}_nbmask{mip_suffix}");

            let need_normal = !self.written.contains(&normal_name);
            let need_mask = !self.written.contains(&mask_name);
            if !need_normal && !need_mask {
                return;
            }

            match split_wg_normal_dds(bytes) {
                Ok((normal_dds, mask_dds)) => {
                    if need_normal {
                        let out = self.dir.join(&normal_name);
                        if let Err(e) = atomic_write(&out, &normal_dds) {
                            eprintln!("  Warning: failed to write {}: {e}", out.display());
                        } else {
                            self.written.insert(normal_name);
                        }
                    }
                    if need_mask {
                        let out = self.dir.join(&mask_name);
                        if let Err(e) = atomic_write(&out, &mask_dds) {
                            eprintln!("  Warning: failed to write {}: {e}", out.display());
                        } else {
                            self.written.insert(mask_name);
                        }
                    }
                }
                Err(e) => {
                    eprintln!(
                        "  Warning: failed to split WG normal {filename}: {e:?} \
                         (consumer must fall back to raw _n.dd?)"
                    );
                }
            }
        } else if let Some(stem) = stem_no_mip.strip_suffix("_mg") {
            // Metallic-gloss map: split into _mr + _camomask siblings.
            let mr_name = format!("{stem}_mr{mip_suffix}");
            let mask_name = format!("{stem}_camomask{mip_suffix}");

            let need_mr = !self.written.contains(&mr_name);
            let need_mask = !self.written.contains(&mask_name);
            if !need_mr && !need_mask {
                return;
            }

            match split_wg_mg_dds(bytes) {
                Ok((mr_dds, mask_dds)) => {
                    if need_mr {
                        let out = self.dir.join(&mr_name);
                        if let Err(e) = atomic_write(&out, &mr_dds) {
                            eprintln!("  Warning: failed to write {}: {e}", out.display());
                        } else {
                            self.written.insert(mr_name);
                        }
                    }
                    if need_mask {
                        let out = self.dir.join(&mask_name);
                        if let Err(e) = atomic_write(&out, &mask_dds) {
                            eprintln!("  Warning: failed to write {}: {e}", out.display());
                        } else {
                            self.written.insert(mask_name);
                        }
                    }
                }
                Err(e) => {
                    eprintln!(
                        "  Warning: failed to split WG MG {filename}: {e:?} \
                         (consumer must swizzle on bind from raw _mg.dd?)"
                    );
                }
            }
        }
    }
}

/// MFM name suffixes that don't appear in texture filenames.
///
/// E.g. MFM `AGM034_16in50_Mk7_skinned.mfm` → texture `AGM034_16in50_Mk7_camo_01.dds`.
// `_emissive` covers MFMs whose .mfm name carries the emissive variant
// suffix but whose `diffuseMap` references the base `..._a.dds` (no
// emissive infix). Observed on ARP / Azur Lane / HSF crossover skins —
// e.g. ARP Takao Red's `JSC508_..._Deck_house_emissive.mfm` references
// `JSC508_..._Deck_house_a.dds` for the diffuse. Without stripping
// `_emissive`, `load_base_albedo_bytes` searched for
// `..._Deck_house_emissive_a.dds` (doesn't exist) or year-stripped
// variants (don't help) and silently returned `None`, so the variant's
// per-skin Deck_house diffuse never got dumped to disk.
const MFM_STRIP_SUFFIXES: &[&str] = &["_skinned", "_wire", "_dead", "_blaze", "_alpha", "_emissive"];

/// Strip a `_<year>` token (4 ASCII digits surrounded by `_` boundaries)
/// from a stem, preserving anything after.
///
/// Used by [`texture_base_names`] to handle WG's inconsistent year
/// suffixing in camo file names. Returns `None` when no year token is
/// present.
///
/// Examples:
/// - `"ASC017_Baltimore_1944_Bow"` → `"ASC017_Baltimore_Bow"`
/// - `"ASB017_Montana_1945"` → `"ASB017_Montana"` (year at end of string)
/// - `"AGM034_16in50_Mk7"` → `None` (no 4-digit `_NNNN_` token)
fn strip_year_token(stem: &str) -> Option<String> {
    let bytes = stem.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i + 5 <= n {
        if bytes[i] == b'_' && bytes[i + 1..i + 5].iter().all(|b| b.is_ascii_digit()) {
            // Boundary check: at position i+5 must be EOF or another '_'.
            if i + 5 == n || bytes[i + 5] == b'_' {
                let mut out = String::with_capacity(n - 5);
                out.push_str(&stem[..i]);
                out.push_str(&stem[i + 5..]);
                return Some(out);
            }
        }
        i += 1;
    }
    None
}

/// Truncate a stem at the first `_<year>` token, returning the prefix.
///
/// Used by [`texture_base_names`] to handle WG ships that ship one
/// camo file for the whole hull rather than per-part. Returns `None`
/// when no year token is present, and an empty result is treated as
/// no-match by callers.
///
/// Examples:
/// - `"ASC017_Baltimore_1944_Bow"` → `"ASC017_Baltimore"`
/// - `"ASB017_Montana_1945_Deckhouse"` → `"ASB017_Montana"`
/// - `"JSB039_Yamato_1945"` → `"JSB039_Yamato"`
fn truncate_at_year_token(stem: &str) -> Option<String> {
    let bytes = stem.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i + 5 <= n {
        if bytes[i] == b'_' && bytes[i + 1..i + 5].iter().all(|b| b.is_ascii_digit()) {
            if i + 5 == n || bytes[i + 5] == b'_' {
                return Some(stem[..i].to_string());
            }
        }
        i += 1;
    }
    None
}

/// Derive texture base names from an MFM stem.
///
/// Returns the original stem first, then the stem with various WG
/// authoring inconsistencies normalised:
///
/// 1. **`MFM_STRIP_SUFFIXES`** — strips `_skinned`/`_wire`/`_dead`/...
///    so turret-style stems like `AGM034_16in50_Mk7_skinned` resolve
///    via the texture name `AGM034_16in50_Mk7`.
/// 2. **Year-token stripped** — drops a `_<year>` token (4 ASCII
///    digits surrounded by `_` boundaries) anywhere in the stem.
///    Handles ships like Baltimore where WG names camo files
///    `ASC017_Baltimore_camo_01.dd0` even though the MFM stems carry
///    `_1944` (e.g. `ASC017_Baltimore_1944_Bow`).
/// 3. **Truncated at year-token** — produces the prefix before any
///    year token. Handles ships that ship one camo file for the whole
///    hull rather than per-part.
///
/// All variants are tried by the consumers ([`load_texture_bytes`],
/// [`discover_texture_schemes`]); the first to produce a hit wins.
pub fn texture_base_names(mfm_stem: &str) -> Vec<String> {
    let mut names = vec![mfm_stem.to_string()];

    // Add MFM-suffix-stripped variants (operate on the ORIGINAL stem, not
    // on the year-stripped variants, so we don't combinatorially explode).
    for suffix in MFM_STRIP_SUFFIXES {
        if let Some(stripped) = mfm_stem.strip_suffix(suffix)
            && !names.iter().any(|n| n == stripped)
        {
            names.push(stripped.to_string());
        }
    }

    // Year-stripped variant: `ASC017_Baltimore_1944_Bow` →
    // `ASC017_Baltimore_Bow`. Catches WG camos that omit the year.
    if let Some(without_year) = strip_year_token(mfm_stem)
        && !without_year.is_empty()
        && !names.iter().any(|n| n == &without_year)
    {
        names.push(without_year);
    }

    // Truncated-at-year variant: `ASC017_Baltimore_1944_Bow` →
    // `ASC017_Baltimore`. Catches WG camos that ship one file per hull
    // (not per part) under the index-only name.
    if let Some(at_year) = truncate_at_year_token(mfm_stem)
        && !at_year.is_empty()
        && !names.iter().any(|n| n == &at_year)
    {
        names.push(at_year);
    }

    names
}

/// Texture channel suffixes that indicate a multi-channel camo scheme.
///
/// When a scheme is discovered as e.g. `GW_a`, the `_a` suffix means it's the albedo
/// channel of scheme `GW`. The `_mg` and `_mgn` suffixes are metallic/gloss channels.
/// These are stripped during discovery to group channels into a single scheme.
const TEXTURE_CHANNEL_SUFFIXES: &[&str] = &["_a", "_mg", "_mgn"];

/// Load the albedo texture for a given MFM stem and camo scheme from the VFS.
///
/// Given an MFM leaf like `JSB039_Yamato_1945_Hull` and scheme like `GW`,
/// tries multiple naming conventions in order:
/// 1. `{stem}_{scheme}_a.dd0/dds` — explicit albedo channel (e.g. `Hull_GW_a.dds`)
/// 2. `{stem}_{scheme}.dd0/dds` — direct replacement (e.g. `Hull_camo_01.dds`)
///
/// Also tries with known MFM suffixes stripped (e.g. `_skinned`) to handle
/// turret models where the texture name differs from the MFM name.
///
/// Returns `(base_name, dds_bytes)` if found, or `None`.
///
/// If `raw_dds_dumper` is `Some`, also dumps every available mip level of
/// the resolved texture to the dumper's directory as a side effect.
pub fn load_texture_bytes(
    vfs: &vfs::VfsPath,
    mfm_stem: &str,
    scheme: &str,
    raw_dds_dumper: Option<&mut RawDdsDumper>,
) -> Option<(String, Vec<u8>)> {
    for base in texture_base_names(mfm_stem) {
        // Try explicit albedo channel first ({base}_{scheme}_a), then direct ({base}_{scheme}).
        let candidates = [
            format!("{TEXTURE_BASE}/{base}_{scheme}_a.dd0"),
            format!("{TEXTURE_BASE}/{base}_{scheme}_a.dds"),
            format!("{TEXTURE_BASE}/{base}_{scheme}.dd0"),
            format!("{TEXTURE_BASE}/{base}_{scheme}.dds"),
        ];

        for path in &candidates {
            if let Ok(vfs_path) = vfs.join(path)
                && let Ok(mut file) = vfs_path.open_file()
            {
                let mut data = Vec::new();
                if std::io::Read::read_to_end(&mut file, &mut data).is_ok() && !data.is_empty() {
                    if let Some(d) = raw_dds_dumper {
                        d.dump_all_mips(vfs, path);
                    }
                    return Some((base, data));
                }
            }
        }
    }

    None
}

/// Load the base albedo texture for a hull mesh from the VFS.
///
/// The base albedo is the "default" ship appearance — gray/weathered paint without
/// any camouflage applied. Textures live in a `textures/` sibling directory next to
/// the ship folder, e.g.:
/// `content/gameplay/japan/ship/battleship/textures/JSB039_Yamato_1945_Hull_a.dd0`
///
/// Prefers `.dd0` (highest resolution, typically 4096x4096) over `.dds` (low-res
/// 512x512 mip tail). Falls back to searching the MFM's own directory.
///
/// `mfm_full_path` is the full VFS path to the MFM file (e.g. ending in `.mfm`).
/// Returns DDS bytes if found.
///
/// If `raw_dds_dumper` is `Some`, also dumps every available mip level of
/// the resolved texture to the dumper's directory as a side effect.
pub fn load_base_albedo_bytes(
    vfs: &vfs::VfsPath,
    mfm_full_path: &str,
    raw_dds_dumper: Option<&mut RawDdsDumper>,
) -> Option<Vec<u8>> {
    let dir = mfm_full_path.rsplit_once('/')?.0;
    let mfm_filename = mfm_full_path.rsplit_once('/')?.1;
    let stem = mfm_filename.strip_suffix(".mfm")?;

    // The textures/ sibling directory: go up from the ship dir to the species dir,
    // then into textures/. E.g. .../cruiser/JSC010_Mogami_1944/ -> .../cruiser/textures/
    let tex_sibling_dir = dir.rsplit_once('/').map(|(parent, _)| format!("{parent}/textures"));

    // Albedo suffix priority: `_a` (standard PBS), `_od` (TILEDLAND overlay diffuse).
    let albedo_suffixes = ["_a", "_od"];

    // Search directories: textures/ sibling, MFM's dir, and TILED/ subdirectory
    // (underwater TILEDLAND materials store textures in a TILED/ subdirectory).
    let tiled_subdir = format!("{dir}/TILED");

    for base in texture_base_names(stem) {
        // Build candidate paths: prefer dd0 (high-res) over dds (low-res mip tail).
        let mut candidates = Vec::new();
        for suffix in &albedo_suffixes {
            if let Some(tex_dir) = &tex_sibling_dir {
                candidates.push(format!("{tex_dir}/{base}{suffix}.dd0"));
                candidates.push(format!("{tex_dir}/{base}{suffix}.dds"));
            }
            candidates.push(format!("{dir}/{base}{suffix}.dd0"));
            candidates.push(format!("{dir}/{base}{suffix}.dds"));
            candidates.push(format!("{tiled_subdir}/{base}{suffix}.dd0"));
            candidates.push(format!("{tiled_subdir}/{base}{suffix}.dds"));
        }

        for path in &candidates {
            if let Ok(vfs_path) = vfs.join(path)
                && let Ok(mut file) = vfs_path.open_file()
            {
                let mut data = Vec::new();
                if std::io::Read::read_to_end(&mut file, &mut data).is_ok() && !data.is_empty() {
                    if let Some(d) = raw_dds_dumper {
                        d.dump_all_mips(vfs, path);
                    }
                    return Some(data);
                }
            }
        }
    }

    None
}

/// Strip texture channel suffixes (`_a`, `_mg`, `_mgn`) from a raw scheme name.
///
/// E.g. `GW_a` → `GW`, `camo_01` → `camo_01` (no channel suffix).
fn strip_channel_suffix(scheme: &str) -> &str {
    for suffix in TEXTURE_CHANNEL_SUFFIXES {
        if let Some(stripped) = scheme.strip_suffix(suffix)
            && !stripped.is_empty()
        {
            return stripped;
        }
    }
    scheme
}

/// Discover available texture schemes for a set of MFM stems by scanning the VFS.
///
/// Multi-channel schemes (e.g. `GW_a` + `GW_mg`) are grouped into a single scheme
/// name (`GW`). Returns sorted, deduplicated scheme names.
pub fn discover_texture_schemes(vfs: &vfs::VfsPath, mfm_stems: &[String]) -> Vec<String> {
    let mut schemes = std::collections::BTreeSet::new();

    let Ok(tex_dir) = vfs.join(TEXTURE_BASE) else {
        return Vec::new();
    };
    let Ok(entries) = tex_dir.read_dir() else {
        return Vec::new();
    };

    // Collect filenames ending in .dds (base mip level — avoids counting .dd0/.dd1/.dd2 dupes).
    let dds_names: Vec<String> = entries
        .filter_map(|entry| {
            let name = entry.filename();
            if name.ends_with(".dds") { Some(name) } else { None }
        })
        .collect();

    for stem in mfm_stems {
        for base in texture_base_names(stem) {
            let prefix = format!("{base}_");
            for name in &dds_names {
                if let Some(rest) = name.strip_prefix(&prefix)
                    && let Some(raw_scheme) = rest.strip_suffix(".dds")
                    && !raw_scheme.is_empty()
                {
                    let scheme = strip_channel_suffix(raw_scheme);
                    schemes.insert(scheme.to_string());
                }
            }
        }
    }

    schemes.into_iter().collect()
}

// ---------------------------------------------------------------------------
// TILEDLAND terrain texture baking
// ---------------------------------------------------------------------------

use std::collections::HashMap;

use image_dds::SurfaceRgba8;
use image_dds::image::RgbaImage;

use crate::models::assets_bin::PrototypeDatabase;
use crate::models::material;
use crate::models::material::MaterialPrototype;

/// Resolve a texture selfId hash from an MFM property to a VFS path,
/// load the DDS bytes, and return them.
fn load_texture_by_hash(
    vfs: &vfs::VfsPath,
    db: &PrototypeDatabase<'_>,
    self_id_index: &HashMap<u64, usize>,
    texture_hash: u64,
    raw_dds_dumper: Option<&mut RawDdsDumper>,
) -> Option<Vec<u8>> {
    let &path_idx = self_id_index.get(&texture_hash)?;
    let full_path = db.reconstruct_path(path_idx, self_id_index);

    // Try .dd0 (high-res) first, then the path as-is (.dds).
    let dd0_path = if full_path.ends_with(".dds") { Some(full_path.replace(".dds", ".dd0")) } else { None };

    for path in dd0_path.iter().chain(std::iter::once(&full_path)) {
        if let Some(data) = load_dds_from_vfs(vfs, path) {
            if let Some(d) = raw_dds_dumper {
                d.dump_all_mips(vfs, path);
            }
            return Some(data);
        }
    }
    None
}

/// Load the authoritatively-bound albedo-like DDS from a parsed MFM.
///
/// Map props often use generic render-set material names (`PBSLD`,
/// `TILEDLAND_OD_NS`) while the actual diffuse texture is only recoverable
/// from the MFM's texture-hash property bag. Keep `ODMap` last: TILEDLAND
/// materials normally need baking from atlas+blend data, but when that path is
/// unavailable an authored overlay/diffuse map is still a better fallback than
/// a white material.
fn load_mfm_bound_albedo_bytes_from_material(
    mat: &MaterialPrototype,
    vfs: &vfs::VfsPath,
    db: &PrototypeDatabase<'_>,
    self_id_index: &HashMap<u64, usize>,
    mut raw_dds_dumper: Option<&mut RawDdsDumper>,
) -> Option<Vec<u8>> {
    for property in ["diffuseMap", "g_albedoMap", "imageTexture", "ODMap"] {
        if let Some(hash) = mat.get_texture_hash(property) {
            if let Some(bytes) = load_texture_by_hash(vfs, db, self_id_index, hash, raw_dds_dumper.as_deref_mut()) {
                return Some(bytes);
            }
        }
    }
    None
}

/// Load the MFM's explicitly-bound base albedo/diffuse texture.
///
/// This is the preferred path whenever `assets.bin` is available. Filename
/// heuristics in [`load_base_albedo_bytes`] should be treated as a fallback
/// for no-database contexts or older callers that only have an MFM path.
pub fn load_mfm_bound_albedo_bytes(
    vfs: &vfs::VfsPath,
    db: &PrototypeDatabase<'_>,
    self_id_index: &HashMap<u64, usize>,
    mfm_path_id: u64,
    raw_dds_dumper: Option<&mut RawDdsDumper>,
) -> Option<Vec<u8>> {
    let mat = parse_mfm_from_db(db, mfm_path_id)?;
    load_mfm_bound_albedo_bytes_from_material(&mat, vfs, db, self_id_index, raw_dds_dumper)
}

/// Parse an MFM material from assets.bin given its selfId (material_mfm_path_id).
///
/// Returns the parsed material if the MFM is found and parses successfully.
pub fn parse_mfm_from_db(db: &PrototypeDatabase<'_>, mfm_path_id: u64) -> Option<MaterialPrototype> {
    let r2p_value = db.lookup_r2p(mfm_path_id)?;
    let location = db.decode_r2p_value(r2p_value).ok()?;
    if location.blob_index != material::MATERIAL_BLOB_INDEX {
        return None;
    }
    let record_data = db.get_prototype_data(location, material::MATERIAL_ITEM_SIZE).ok()?;
    material::parse_material(record_data).ok()
}

/// Alpha + face-culling state extracted from an MFM material.
///
/// The engine bakes `BlendState`/`DepthStencilState`/`RasterizerState` into
/// the compiled `.fxo` blob — the MFM only carries the *property bag* the
/// shader samples. So we infer the glTF `alphaMode` heuristically from the
/// canonical property names WG uses:
///
/// - `alphaTestEnable=true` + `alphaReference=N` → `alphaMode: MASK`,
///   `alphaCutoff = N/255.0`.
/// - `alphaMul`/`alphaPow` present (no `alphaTestEnable`) → `alphaMode: BLEND`
///   (used by `LNR002_waterfall` etc.; full alpha-blending tuning).
/// - Otherwise → `alphaMode: OPAQUE`.
///
/// `doubleSided` propagates verbatim. This struct is computed at
/// texture-load time and threaded into `MapMesh` / `MapMaterialKey` so the
/// downstream glTF material emission can pick the right `alphaMode`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MfmAlphaState {
    pub alpha_blend: bool,
    pub alpha_cutoff: Option<f32>,
    pub double_sided: bool,
}

/// Extract `MfmAlphaState` from a parsed material.
///
/// Centralised so the same heuristic applies wherever we emit a glTF material
/// from an MFM (`build_map_scene` model meshes; eventually ship-side exports
/// too). The fallback cutoff `0.5` matches WG's typical leaf-card threshold
/// when `alphaReference` is missing.
pub fn read_mfm_alpha_state(mat: &MaterialPrototype) -> MfmAlphaState {
    let alpha_test = mat.get_bool("alphaTestEnable").unwrap_or(false);
    let alpha_cutoff = if alpha_test {
        let r = mat.get_int("alphaReference").unwrap_or(128);
        Some((r as f32 / 255.0).clamp(0.0, 1.0))
    } else {
        None
    };
    // alphaMul/alphaPow are the BLEND tuning knobs WG uses for waterfalls,
    // light shafts, etc. They appear without alphaTestEnable.
    let alpha_blend = !alpha_test && (mat.get_property("alphaMul").is_some() || mat.get_property("alphaPow").is_some());
    MfmAlphaState { alpha_blend, alpha_cutoff, double_sided: mat.get_bool("doubleSided").unwrap_or(false) }
}

/// Check if a material is a TILEDLAND terrain material.
///
/// TILEDLAND materials have `AHArray` (tile atlas), `blendMap`, and `g_tilesIndex`.
pub fn is_tiledland_material(mat: &MaterialPrototype) -> bool {
    mat.get_texture_hash("AHArray").is_some()
        && mat.get_texture_hash("blendMap").is_some()
        && mat.get_vec4("g_tilesIndex").is_some()
}

/// Bake the TILEDLAND composite albedo for an MFM given by path id, when the
/// material IS tiledland. Returns `None` for non-tiledland materials or on
/// parse/bake failure — callers fall back to their regular albedo chain.
///
/// This is the single-model (`export-model`) entry point; the map exporter
/// reaches the same bake through [`load_or_bake_albedo_with_alpha`]. Binding
/// the raw MFM texture instead is WRONG for these materials: it is the tile
/// ATLAS, which samples as striped garbage with mesh UVs (the mesh UV0 is
/// blend-map space).
pub fn bake_tiledland_albedo_for_path_id(
    vfs: &vfs::VfsPath,
    db: &PrototypeDatabase<'_>,
    self_id_index: &HashMap<u64, usize>,
    mfm_path_id: u64,
    max_size: Option<u32>,
) -> Option<Vec<u8>> {
    let mat = parse_mfm_from_db(db, mfm_path_id)?;
    if !is_tiledland_material(&mat) {
        return None;
    }
    bake_tiledland_albedo(&mat, vfs, db, self_id_index, max_size)
}

/// The per-material constants of the TILEDLAND overlay blend, one value per
/// blend channel. The defaults are the shader's own `$Globals` initialisers.
#[derive(Clone, Copy, Debug)]
struct TiledlandOverlay {
    opacity: [f32; 4],
    depth: [f32; 4],
}

impl Default for TiledlandOverlay {
    fn default() -> Self {
        Self { opacity: [0.4; 4], depth: [0.0; 4] }
    }
}

/// `g_gammaCorrection`: the shader linearises the sampled colours with this power.
const TILEDLAND_GAMMA: f32 = 2.2;

/// One pixel of the TILEDLAND albedo, as the `pbs_tiled/landscape_*` pixel
/// shaders compute it (all of them share this part; the MOSS, SAND and SNOW
/// variants differ only in their lighting).
///
/// - `blend`: the blend map's RGB. The fourth layer's weight is what is left,
///   `1 - r - g - b`; the map's alpha is an occlusion term, not a weight.
/// - `tiles`: the four AHArray samples, colour in RGB and height in alpha. The
///   heights sharpen the blend: `w = sat(weight * height)^8`, normalised.
/// - `overlay`: the ODMap colour, laid over the tiles by
///   `sat(h * (2d + 1) - d) * opacity`.
/// - `brightness`: `RNBMap.b`, a multiplier where 0.5 is neutral.
///
/// All inputs and the result are display-encoded, 0..1.
fn tiledland_albedo_pixel(
    blend: [f32; 3],
    tiles: [[f32; 4]; 4],
    overlay: Option<[f32; 3]>,
    params: TiledlandOverlay,
    brightness: f32,
) -> [f32; 3] {
    let weights = [blend[0], blend[1], blend[2], (1.0 - blend[0] - blend[1] - blend[2]).max(0.0)];
    let mut sharp = [0.0f32; 4];
    for i in 0..4 {
        let bias = if i == 3 { 0.01 } else { 0.0 };
        sharp[i] = ((weights[i] * tiles[i][3]).clamp(0.0, 1.0) + bias).powi(8);
    }
    let sum: f32 = sharp.iter().sum();
    for w in &mut sharp {
        *w /= sum;
    }
    let mixed = |per_layer: [f32; 4]| -> f32 { (0..4).map(|i| per_layer[i] * sharp[i]).sum() };

    let height = mixed([tiles[0][3], tiles[1][3], tiles[2][3], tiles[3][3]]);
    let depth = mixed(params.depth);
    let cover = (height * (2.0 * depth + 1.0) - depth).clamp(0.0, 1.0) * mixed(params.opacity);

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let linear = |v: f32| v.powf(TILEDLAND_GAMMA);
        let tile = mixed([linear(tiles[0][c]), linear(tiles[1][c]), linear(tiles[2][c]), linear(tiles[3][c])]);
        let land = overlay.map_or(tile, |o| tile + cover * (linear(o[c]) - tile));
        out[c] = (2.0 * brightness * land).clamp(0.0, 1.0).powf(1.0 / TILEDLAND_GAMMA);
    }
    out
}

/// Bake a TILEDLAND terrain albedo texture from MFM material properties.
///
/// Evaluates the shader's albedo (see [`tiledland_albedo_pixel`]) over the
/// model's UV square:
/// - `AHArray`: texture array atlas (albedo + height), each layer is a tile material
/// - `blendMap`: per-pixel weights of the first three layers
/// - `g_tilesIndex`: vec4 of 4 atlas layer indices (one per blend channel)
/// - `g_tilesScale`: UV tiling scale for atlas sampling. The per-vertex scale of
///   `g_autoScaleTiles` is not known here and is taken as 1.
/// - `ODMap`, `RNBMap`: overlay colour and brightness, both in the mesh UV square
///
/// `addSheenTintColor` is NOT part of the albedo. The MOSS shaders use it only as
/// the colour of a sheen lobe in direct sunlight, weighted by `sheenTint`; mixing
/// it in here painted whole islands one flat lime green.
///
/// Returns PNG bytes of the baked albedo texture at the blend map's resolution.
pub fn bake_tiledland_albedo(
    mat: &MaterialPrototype,
    vfs: &vfs::VfsPath,
    db: &PrototypeDatabase<'_>,
    self_id_index: &HashMap<u64, usize>,
    max_size: Option<u32>,
) -> Option<Vec<u8>> {
    // Extract material properties.
    let ah_hash = mat.get_texture_hash("AHArray")?;
    let blend_hash = mat.get_texture_hash("blendMap")?;
    let tiles_index = mat.get_vec4("g_tilesIndex")?;
    let tiles_scale = mat.get_float("g_tilesScale").unwrap_or(16.0);
    let defaults = TiledlandOverlay::default();
    let params = TiledlandOverlay {
        opacity: mat.get_vec4("g_overlayOpacity").unwrap_or(defaults.opacity),
        depth: mat.get_vec4("g_overlayDepth").unwrap_or(defaults.depth),
    };

    let load_image = |hash: u64| -> Option<RgbaImage> {
        let bytes = load_texture_by_hash(vfs, db, self_id_index, hash, None)?;
        let dds = image_dds::ddsfile::Dds::read(&mut Cursor::new(&bytes)).ok()?;
        image_dds::image_from_dds(&dds, 0).ok()
    };
    let blend_img = load_image(blend_hash)?;
    let overlay_img = mat.get_texture_hash("ODMap").and_then(&load_image);
    let rnb_img = mat.get_texture_hash("RNBMap").and_then(&load_image);

    // Output size: the blend map resolution (typically 512-1024).
    let (out_w, out_h) = blend_img.dimensions();

    // Load the tile atlas (array texture). One output pixel covers many tile
    // texels, so take the mip whose texels are about that size.
    let ah_dds_bytes = load_texture_by_hash(vfs, db, self_id_index, ah_hash, None)?;
    let ah_dds = image_dds::ddsfile::Dds::read(&mut Cursor::new(&ah_dds_bytes)).ok()?;
    let texels_per_pixel = ah_dds.get_width() as f32 * tiles_scale / out_w as f32;
    let mip = (texels_per_pixel.max(1.0).log2().floor() as u32).min(ah_dds.get_num_mipmap_levels().max(1) - 1);
    let mut tile_layers: Vec<RgbaImage> = Vec::with_capacity(4);
    for idx in tiles_index {
        let layer = (idx.max(0.0) as u32).min(ah_dds.get_num_array_layers().max(1) - 1);
        let surface = SurfaceRgba8::decode_layers_mipmaps_dds(&ah_dds, layer..layer + 1, mip..mip + 1).ok()?;
        tile_layers.push(surface.get_image(0, 0, 0)?);
    }

    // Nearest texel of `img` at a UV inside the unit square.
    let sample = |img: &RgbaImage, u: f32, v: f32| -> [f32; 4] {
        let x = ((u * img.width() as f32) as u32).min(img.width() - 1);
        let y = ((v * img.height() as f32) as u32).min(img.height() - 1);
        img.get_pixel(x, y).0.map(|c| c as f32 / 255.0)
    };

    let mut output = RgbaImage::new(out_w, out_h);
    for py in 0..out_h {
        for px in 0..out_w {
            let u = (px as f32 + 0.5) / out_w as f32;
            let v = (py as f32 + 0.5) / out_h as f32;
            let blend = sample(&blend_img, u, v);
            let (tile_u, tile_v) = ((u * tiles_scale).fract(), (v * tiles_scale).fract());
            let tiles = [0, 1, 2, 3].map(|i| sample(&tile_layers[i], tile_u, tile_v));
            let overlay = overlay_img.as_ref().map(|img| {
                let o = sample(img, u, v);
                [o[0], o[1], o[2]]
            });
            let brightness = rnb_img.as_ref().map_or(0.5, |img| sample(img, u, v)[2]);
            let c = tiledland_albedo_pixel([blend[0], blend[1], blend[2]], tiles, overlay, params, brightness);
            let byte = |v: f32| (v * 255.0).round() as u8;
            output.put_pixel(px, py, image_dds::image::Rgba([byte(c[0]), byte(c[1]), byte(c[2]), 255]));
        }
    }

    // Downsample if needed.
    let (final_w, final_h, pixels) = if let Some(max) = max_size
        && (out_w > max || out_h > max)
    {
        let scale = (max as f32 / out_w as f32).min(max as f32 / out_h as f32);
        let nw = ((out_w as f32 * scale) as u32).max(1);
        let nh = ((out_h as f32 * scale) as u32).max(1);
        let src = output.as_raw();
        let mut dst = vec![0u8; (nw * nh * 4) as usize];
        for dy in 0..nh {
            let sy0 = (dy as f64 * out_h as f64 / nh as f64) as u32;
            let sy1 = (((dy + 1) as f64 * out_h as f64 / nh as f64) as u32).min(out_h);
            for dx in 0..nw {
                let sx0 = (dx as f64 * out_w as f64 / nw as f64) as u32;
                let sx1 = (((dx + 1) as f64 * out_w as f64 / nw as f64) as u32).min(out_w);
                let mut ra = 0u32;
                let mut ga = 0u32;
                let mut ba = 0u32;
                let mut count = 0u32;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let i = (sy * out_w + sx) as usize * 4;
                        ra += src[i] as u32;
                        ga += src[i + 1] as u32;
                        ba += src[i + 2] as u32;
                        count += 1;
                    }
                }
                if count > 0 {
                    let di = (dy * nw + dx) as usize * 4;
                    dst[di] = (ra / count) as u8;
                    dst[di + 1] = (ga / count) as u8;
                    dst[di + 2] = (ba / count) as u8;
                    dst[di + 3] = 255;
                }
            }
        }
        (nw, nh, dst)
    } else {
        (out_w, out_h, output.into_raw())
    };

    // Encode to PNG.
    let mut png_buf = Vec::new();
    PngEncoder::new(&mut png_buf).write_image(&pixels, final_w, final_h, ExtendedColorType::Rgba8).ok()?;

    Some(png_buf)
}

// ---------------------------------------------------------------------------
// PBR auxiliary channels (normal / metallicGloss / ambientOcclusion)
// ---------------------------------------------------------------------------

/// PBR auxiliary channels loaded for a material alongside the albedo.
///
/// Each field is `Some(png_bytes)` when the corresponding MFM property
/// (`normalMap`, `metallicGlossMap`, `ambientOcclusionMap`, `detailMap`)
/// resolves to a readable DDS in the VFS.
///
/// **Phase A (current)**: PNG bytes are the raw DDS→PNG conversion with
/// WG's original channel layout — no swizzling to match glTF conventions.
/// Downstream consumers (Unity, Blender shader graphs) need to remap
/// channels themselves. See `tools/toolkit_integration/pbr_textures.md`
/// in the parent repo for the channel-packing plan and the Phase B
/// swizzler that will make these glTF-correct.
#[derive(Default, Debug)]
pub struct PbrChannels {
    /// `normalMap` — tangent-space normal map. WG typically uses BC5/DXN
    /// (XY in RG, B reconstructed), which matches glTF convention.
    pub normal: Option<Vec<u8>>,
    /// `metallicGlossMap` — packed metallic + gloss. glTF expects G=roughness
    /// B=metallic; WG packing differs and passes through raw in Phase A.
    pub metallic_roughness: Option<Vec<u8>>,
    /// `ambientOcclusionMap` — usually R-channel grayscale. Passes through
    /// raw; glTF reads R for occlusion so this path is already correct.
    pub occlusion: Option<Vec<u8>>,
    /// `detailMap` — high-frequency surface-detail normal atlas (the
    /// shared `ship_atlas_detail.dds` used by 67.8% of WG ship materials).
    /// Sampled at a per-material UV scale (typically 32× across the hull
    /// UV) and added to the tangent normal weighted by
    /// `g_detailNormalInfluence` × distance falloff — the engine recipe
    /// at chunk012:71-74 of `PBS_ship_metallic.win.dx11`. Without this
    /// layer ship surfaces look flat compared to in-game (the base
    /// normalMap on hulls carries very little detail; the rivet / plate /
    /// weathering grain comes from the detail map).
    pub detail: Option<Vec<u8>>,
}

/// Per-material scalar parameters that control the detail-map blend.
/// Mirror the corresponding `g_detail*` fields in `PBS_ship_metallic.fx`
/// `$Globals` CB. Read from the same MFM that supplies the texture
/// hashes; default to "no contribution" so a material that omits any
/// field passes through cleanly.
///
/// Engine consumes these in chunk012:43-74 of `PBS_ship_metallic.win.dx11`:
/// `r2.w = saturate(1 - (g_detailFadeDistance / view_dist - vertex.depth/15) / 15)`
/// (the distance falloff), `r7.xyz = r2.w * (g_detailNormalInfluence,
/// g_detailAlbedoInfluence, g_detailGlossInfluence)`, then
/// `tangent_normal_xy += detail.rg_signed * r7.x` and analogous mixes for
/// albedo / gloss.
#[derive(Default, Debug, Clone, Copy)]
pub struct DetailParams {
    /// Per-material normal-blend strength. Typical: 0.40 on hulls + most
    /// accessories; 0.0 for materials that author the detail map but
    /// don't want the normal contribution.
    pub normal_influence: f32,
    /// Per-material albedo-modulation strength. Typical: 0.60 on hulls.
    pub albedo_influence: f32,
    /// Per-material gloss-modulation strength. Typical: 1.0 on hulls.
    pub gloss_influence: f32,
    /// Camera-distance threshold for the falloff curve (metres). At
    /// `view_dist > 15 × fade_distance` the detail contribution is fully
    /// gated off. Typical: 3-5 across the corpus.
    pub fade_distance: f32,
    /// UV tile scale for the detail sample. Typical 32 for hull / large
    /// surfaces, 8 for turret bodies, 2 for small accessories.
    pub scale_u: f32,
    pub scale_v: f32,
}

/// Resolve PBR auxiliary texture hashes from an MFM and load their DDS
/// bytes, converting each to PNG.
///
/// `mfm_path_id` is the MFM's `selfId` hash (i.e. `render_set.material_mfm_path_id`).
/// Returns `PbrChannels::default()` (all `None`) if the MFM can't be parsed
/// or the properties aren't present.
///
/// The `metallicGlossMap` channel is swizzled from WG's packing
/// (R=gloss, G=metallic, B=binary paint mask, A=unused) to the glTF
/// metallicRoughnessTexture convention (R=gloss preserved, G=roughness,
/// B=metallic, A=unused) via [`repack_wg_mg_to_gltf_mr`]. `normalMap`
/// and `ambientOcclusionMap` pass through unchanged (already
/// glTF-compatible).
///
/// Packing authority: ship_camo_material.win.dx11.chunk001 DXBC trace
/// (the camo PS reads `mg.G` for metallic at line 24/26, `mg.R` for
/// the BRDF roughness at lines 43-45, and `mg.B` as the camo paint
/// lerp gate at line 42) + empirical channel histograms on the Montana
/// hull `_mg.dds` (R continuous, G narrow, B binary-score 87.6%). See
/// `reference/topics/camo/wg_camo_shader_reference.md` §"Path A" in
/// the pipeline repo for the engine recipe.
pub fn load_pbr_channels(
    vfs: &vfs::VfsPath,
    db: &PrototypeDatabase<'_>,
    self_id_index: &HashMap<u64, usize>,
    mfm_path_id: u64,
    mut raw_dds_dumper: Option<&mut RawDdsDumper>,
) -> PbrChannels {
    let Some(mat) = parse_mfm_from_db(db, mfm_path_id) else {
        return PbrChannels::default();
    };

    // Closure-local loader — threads the dumper by reborrowing so each
    // property resolution can independently trigger mip dumps.
    let mut load_raw = |property: &str| -> Option<Vec<u8>> {
        let hash = mat.get_texture_hash(property)?;
        let dds = load_texture_by_hash(vfs, db, self_id_index, hash, raw_dds_dumper.as_deref_mut())?;
        dds_to_png(&dds).ok()
    };

    // Normal map: WG packs (R,G) = tangent X,Y but the B channel is a
    // categorical no-camo region marker (not Z). Rewrite B as
    // sqrt(1 - X² - Y²) so the embedded PNG is a glTF-conformant normal
    // map — the original B is preserved on disk via the
    // `_nbmask.dd?` siblings emitted by `RawDdsDumper` (see
    // `tools/reference/shared/texture_conventions.md` §Decision).
    let normal = load_raw("normalMap").and_then(|png| replace_normal_b_with_reconstructed_z_png(&png).ok());
    let occlusion = load_raw("ambientOcclusionMap");
    let metallic_roughness = load_raw("metallicGlossMap").and_then(|png| repack_wg_mg_to_gltf_mr(&png).ok());
    // Detail map: shared high-frequency normal atlas
    // (`ship_atlas_detail.dds`) used by 67.8% of WG ship/character/
    // accessory materials. Passes through raw — channels are standard
    // tangent-space (R=X, G=Y, B=Z) per empirical histograms on the
    // 2048² atlas (all three centred at u8≈128 with std ~0.06).
    // The per-material blend (UV tile scale, normal/albedo/gloss
    // influence, distance falloff) is in [`DetailParams`].
    let detail = load_raw("detailMap");

    PbrChannels { normal, metallic_roughness, occlusion, detail }
}

/// Read the 5 per-material detail-blend scalars from an MFM.
///
/// Returns `None` when the MFM can't be parsed; missing individual
/// fields default to 0 (no contribution). When all 3 influences are 0
/// the detail layer has no visible effect regardless of texture
/// binding — useful as a producer-side gate to skip emitting the
/// detail texture for materials that don't use it.
pub fn load_detail_params(db: &PrototypeDatabase<'_>, mfm_path_id: u64) -> Option<DetailParams> {
    let mat = parse_mfm_from_db(db, mfm_path_id)?;
    Some(DetailParams {
        normal_influence: mat.get_float("g_detailNormalInfluence").unwrap_or(0.0),
        albedo_influence: mat.get_float("g_detailAlbedoInfluence").unwrap_or(0.0),
        gloss_influence: mat.get_float("g_detailGlossInfluence").unwrap_or(0.0),
        fade_distance: mat.get_float("g_detailFadeDistance").unwrap_or(0.0),
        scale_u: mat.get_float("g_detailScaleU").unwrap_or(1.0),
        scale_v: mat.get_float("g_detailScaleV").unwrap_or(1.0),
    })
}

/// Repack WG's `metallicGlossMap` PNG into a glTF-conformant
/// `metallicRoughnessTexture` PNG.
///
/// WG packing (verified 2026-05-17 from the ship_camo_material chunk001
/// DXBC trace + empirical channel histograms on Montana hull
/// `_mg.dds`):
///   R = gloss          (continuous; engine recipe at chunk001:43-45
///                       computes `roughness = 1 - mg.R` for the BRDF)
///   G = metallic       (engine reads `mg.G` for the F0/Lambert split
///                       at chunk001:24-26; can be bimodal or continuous
///                       depending on the material)
///   B = paint mask     (binary 0/255 in WG art convention; the camo
///                       paint lerp gate at chunk001:42, also reused by
///                       `*_emissive.mfm` and Path B's
///                       `useCamoMaskGlobal`)
///   A = unused         (BC1 no-alpha path, always 255)
///
/// **History.** Prior to 2026-05-17 the labels here were R=cavity /
/// B=gloss, taken from the 2026-04-22 Phase B empirical inspection
/// (`pbr_textures.md`). That inspection split channels visually in
/// Blender and called B "gloss-like" without checking the binary-score
/// metric. Subsequent DXBC RE + histograms reversed the R/B labels.
/// The earlier wrong swizzle `out.G = 255 - in.B` consequently emitted
/// `1 - paint_mask` into the roughness slot — painted areas rendered
/// as mirror-smooth and unpainted as matte.
///
/// glTF metallicRoughnessTexture packing (spec):
///   R = unused (or occlusion when using combined ORM)
///   G = roughness (linear; higher = rougher)
///   B = metallic
///   A = unused
///
/// Swizzle:
///   out.R = in.R         (preserve gloss verbatim; harmless since glTF
///                         consumers ignore .R unless using combined
///                         ORM, in which case our separate
///                         `occlusionTexture` slot is the canonical
///                         source)
///   out.G = 255 - in.R   (roughness = 1 - gloss)
///   out.B = in.G         (metallic passes through)
///   out.A = 255
///
/// The paint-mask channel (in.B) is preserved on disk as a separate
/// `_camomask.dd?` BC4 sibling by [`split_wg_mg_dds`]; in-GLB consumers
/// must bind that sibling to recover the engine-faithful camo paint
/// gate.
///
/// The gloss→roughness inversion is *linear* here. The WG shader may
/// apply a `g_legacyGlossRemap` power curve before the inversion; when
/// that property is present the output won't perfectly match in-engine
/// appearance, but the mapping will be qualitatively correct (dielectric
/// vs conductor, smooth vs rough).
pub fn repack_wg_mg_to_gltf_mr(png_bytes: &[u8]) -> Result<Vec<u8>, Report<TextureError>> {
    use image_dds::image::ImageReader;

    let reader = ImageReader::new(Cursor::new(png_bytes))
        .with_guessed_format()
        .map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;
    let img = reader.decode().map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;
    let mut rgba = img.into_rgba8();

    for pixel in rgba.pixels_mut() {
        let [r, g, _b, _a] = pixel.0;
        // R: pass-through gloss (glTF readers that use combined ORM
        //    pack occlusion in R, but our pipeline emits a separate
        //    occlusionTexture, so dedicated consumers can ignore .R).
        // G: roughness = 255 - gloss = 255 - mg.R.
        // B: metallic from WG's G channel.
        // (input .B is the binary paint mask, preserved as a sibling
        //  `_camomask.dd?` by split_wg_mg_dds — NOT consumed here.)
        pixel.0 = [r, 255u8.saturating_sub(r), g, 255];
    }

    let mut out = Vec::new();
    PngEncoder::new(&mut out)
        .write_image(rgba.as_raw(), rgba.width(), rgba.height(), ExtendedColorType::Rgba8)
        .map_err(|e| Report::new(TextureError::PngEncode(e.to_string())))?;
    Ok(out)
}

/// Per-material constants of WG's "legacy PBS" response curve — the
/// transform every `PBS*` pixel shader applies between the raw
/// `metallicGlossMap` channels and the BRDF inputs:
///
/// ```text
///   roughness = 1 − gloss^glossRemap                      (gloss = mg.R, raw sample)
///   metallic  = min(1, (degamma(mg.G) · specMul)^specPow) (degamma = ^2.2 via g_gammaCorrection)
/// ```
///
/// DXBC-proven on build 12506899 (`PBS_landscape_detail.win.dx11.fxo`
/// chunk001 PS: `log/mul/exp` chain on mg.R with `cb0[2].x =
/// g_legacyGlossRemap`; mg.G^`g_gammaCorrection` × `g_legacySpecularMul`
/// raised to `g_legacySpecularPow`, `min 1`, then F0 =
/// `lerp(0.04, chroma·g_legacyAlbedoToSpecular, metallic)`).
///
/// The constants come from the material's `.mfm` property bag when
/// authored (e.g. `LBC020_025.mfm` sets `g_legacySpecularMul = 2.9`),
/// otherwise from the effect's `$Globals` defaults, which differ per
/// shader family (RDEF defaults, same build):
///
/// | family                     | specMul | specPow | glossRemap |
/// |----------------------------|---------|---------|------------|
/// | std `PBS*` (props, misc)   | 3.0     | 4.0     | 0.75       |
/// | `PBS_landscape_detail*`    | **0.0** | 4.0     | 1.5        |
///
/// Landscape materials therefore render **dielectric** (metallic ≡ 0)
/// unless their MFM authors `g_legacySpecularMul` — passing the raw
/// mg.G through as glTF metallic (as the plain conformant repack does)
/// over-lights them badly in stock glTF PBR consumers.
#[derive(Debug, Clone, Copy)]
pub struct LegacyPbsParams {
    pub spec_mul: f32,
    pub spec_pow: f32,
    pub gloss_remap: f32,
}

impl LegacyPbsParams {
    /// `$Globals` defaults of the std `PBS` effect family (props/misc).
    pub const STD_PBS: Self = Self { spec_mul: 3.0, spec_pow: 4.0, gloss_remap: 0.75 };
    /// `$Globals` defaults of the `PBS_landscape_detail` effect family.
    pub const LANDSCAPE_DETAIL: Self = Self { spec_mul: 0.0, spec_pow: 4.0, gloss_remap: 1.5 };
}

/// Resolve a material's legacy-PBS constants: family defaults selected by
/// the render-set material identifier (`PBSLD*` → landscape-detail family,
/// anything else → std PBS), overridden by any `g_legacy*` floats the MFM
/// authors. `mfm_path_id == 0` or an unparseable MFM yields pure family
/// defaults.
pub fn resolve_legacy_pbs_params(
    db: &PrototypeDatabase<'_>,
    mfm_path_id: u64,
    material_identifier: &str,
) -> LegacyPbsParams {
    let mut p = if material_identifier.contains("PBSLD") {
        LegacyPbsParams::LANDSCAPE_DETAIL
    } else {
        LegacyPbsParams::STD_PBS
    };
    if mfm_path_id != 0 {
        if let Some(mat) = parse_mfm_from_db(db, mfm_path_id) {
            if let Some(v) = mat.get_float("g_legacySpecularMul") {
                p.spec_mul = v;
            }
            if let Some(v) = mat.get_float("g_legacySpecularPow") {
                p.spec_pow = v;
            }
            if let Some(v) = mat.get_float("g_legacyGlossRemap") {
                p.gloss_remap = v;
            }
        }
    }
    p
}

/// Evaluate WG's legacy-PBS response into a conformant metallicRoughness
/// PNG (the output of [`repack_wg_mg_to_gltf_mr`]), so the *values* — not
/// just the channel layout — match what the engine feeds its BRDF. Stock
/// glTF PBR consumers can then render the material faithfully with no
/// game-specific knowledge.
///
/// Input channels (conformant repack): R = gloss (raw, preserved),
/// G = 255−R (linear roughness), B = raw mg.G ("metallic" source).
/// Output: R preserved, G = `255·(1 − (R/255)^glossRemap)`,
/// B = `255·min(1, (((B/255)^2.2)·specMul)^specPow)`, A = 255.
///
/// Do NOT apply this to exports whose downstream consumers already
/// implement the legacy-PBS transform in their own shaders (the ship
/// pipeline does) — they would double-apply the curve.
pub fn bake_legacy_pbs_mr(png_bytes: &[u8], params: LegacyPbsParams) -> Result<Vec<u8>, Report<TextureError>> {
    use image_dds::image::ImageReader;

    let reader = ImageReader::new(Cursor::new(png_bytes))
        .with_guessed_format()
        .map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;
    let img = reader.decode().map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;
    let mut rgba = img.into_rgba8();

    // 256-entry LUTs — the transform is per-channel-value.
    let mut rough_lut = [0u8; 256];
    let mut metal_lut = [0u8; 256];
    for v in 0..256usize {
        let x = v as f32 / 255.0;
        let rough = 1.0 - x.powf(params.gloss_remap);
        rough_lut[v] = (rough.clamp(0.0, 1.0) * 255.0).round() as u8;
        let metal = (x.powf(2.2) * params.spec_mul).powf(params.spec_pow).min(1.0);
        metal_lut[v] = (metal.clamp(0.0, 1.0) * 255.0).round() as u8;
    }

    for pixel in rgba.pixels_mut() {
        let [r, _g, b, _a] = pixel.0;
        pixel.0 = [r, rough_lut[r as usize], metal_lut[b as usize], 255];
    }

    let mut out = Vec::new();
    PngEncoder::new(&mut out)
        .write_image(rgba.as_raw(), rgba.width(), rgba.height(), ExtendedColorType::Rgba8)
        .map_err(|e| Report::new(TextureError::PngEncode(e.to_string())))?;
    Ok(out)
}

/// Replace WG's categorical-mask `B` channel in a normal map PNG with the
/// reconstructed Z (`sqrt(1 - X² - Y²)`), so the result is a glTF-conformant
/// tangent-space normal map.
///
/// Why: WG packs (R,G) = (X,Y) in the standard way, but the `B` channel
/// carries a per-pixel "no-camo region" categorical marker (119 = apply
/// camo, 153 = deck-skip, 34 = detail-skip), NOT Z. Standard glTF / Unity
/// `UnpackNormal` paths expect B = Z; if they read WG's B as Z the
/// resulting normals are visually wrong.
///
/// The original B is preserved by the disk-dump path as a sibling
/// `_nbmask.dds` (see [`split_wg_normal_dds`]) so the camo gate has its
/// own input texture independent of the normal map.
///
/// See `tools/reference/shared/texture_conventions.md` §Normal in the
/// pipeline repo for the full convention writeup.
pub fn replace_normal_b_with_reconstructed_z_png(png_bytes: &[u8]) -> Result<Vec<u8>, Report<TextureError>> {
    use image_dds::image::ImageReader;

    let reader = ImageReader::new(Cursor::new(png_bytes))
        .with_guessed_format()
        .map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;
    let img = reader.decode().map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))?;
    let mut rgba = img.into_rgba8();

    for pixel in rgba.pixels_mut() {
        // Decode tangent-space (X, Y) from R, G in [-1, 1].
        let x = (pixel.0[0] as f32 / 255.0) * 2.0 - 1.0;
        let y = (pixel.0[1] as f32 / 255.0) * 2.0 - 1.0;
        // Z = sqrt(1 - X² - Y²); clamp for numeric safety.
        let z = (1.0 - x * x - y * y).max(0.0).sqrt();
        // Re-encode Z to [0, 255].
        let bz = (((z + 1.0) * 0.5 * 255.0).round() as i32).clamp(0, 255) as u8;
        pixel.0[2] = bz;
        pixel.0[3] = 255;
    }

    let mut out = Vec::new();
    PngEncoder::new(&mut out)
        .write_image(rgba.as_raw(), rgba.width(), rgba.height(), ExtendedColorType::Rgba8)
        .map_err(|e| Report::new(TextureError::PngEncode(e.to_string())))?;
    Ok(out)
}

/// Decode a single-mip DDS to RGBA8 (image_dds wrapper).
fn decode_single_mip_dds(dds_bytes: &[u8]) -> Result<image_dds::image::RgbaImage, Report<TextureError>> {
    let dds = image_dds::ddsfile::Dds::read(&mut Cursor::new(dds_bytes))
        .map_err(|e| Report::new(TextureError::DdsParse(e.to_string())))?;
    image_dds::image_from_dds(&dds, 0).map_err(|e| Report::new(TextureError::DdsDecode(e.to_string())))
}

/// Encode an RGBA8 image as a single-mip DDS in the given format.
fn encode_single_mip_dds(
    rgba: &image_dds::image::RgbaImage,
    format: image_dds::ImageFormat,
) -> Result<Vec<u8>, Report<TextureError>> {
    let surface = image_dds::SurfaceRgba8::from_image(rgba);
    let dds = surface
        .encode_dds(format, image_dds::Quality::Fast, image_dds::Mipmaps::Disabled)
        .map_err(|e| Report::new(TextureError::DdsEncode(e.to_string())))?;
    let mut buf = Vec::new();
    dds.write(&mut buf).map_err(|e| Report::new(TextureError::DdsEncode(e.to_string())))?;
    Ok(buf)
}

/// Swizzle a single-mip WG `_mg` DDS into a glTF-conformant `_mr` DDS.
///
/// The pixel-level swizzle is identical to [`repack_wg_mg_to_gltf_mr`]
/// (R gloss pass-through, G = 255 - R (gloss → roughness), B = G
/// (metallic), A = 255). See that function's doc for the full channel
/// derivation. Output format is `BC1RgbaUnorm` to match the WG MG
/// packing (BC1 no-alpha is canonical for `_mg` files; A is always
/// unused).
///
/// Thin wrapper around [`split_wg_mg_dds`] that drops the `_camomask`
/// output. Retained for callers that only need the MR sibling; new
/// callers should prefer [`split_wg_mg_dds`] (it shares the decode
/// cost between the two encodes).
///
/// Single mip — WG splits the mip pyramid across `.dd0` / `.dd1` /
/// `.dd2` / `.dds` files, each carrying one mip level. Callers iterate
/// per-file.
pub fn swizzle_wg_mg_dds_to_mr(dds_bytes: &[u8]) -> Result<Vec<u8>, Report<TextureError>> {
    let (mr, _camomask) = split_wg_mg_dds(dds_bytes)?;
    Ok(mr)
}

/// Split a single-mip WG `_mg` DDS into two glTF-conformant siblings:
///
/// 1. `_mr.dds` — BC1 RGBA, glTF metallicRoughness layout:
///    R = gloss pass-through, G = 255 - input.R (gloss → roughness),
///    B = input.G (metallic), A = 255. Pixel-identical to
///    [`repack_wg_mg_to_gltf_mr`] — see that function's doc for the
///    channel derivation.
/// 2. `_camomask.dds` — BC4 single-channel, original `_mg.B` preserved
///    (the binary paint mask channel that drives the camo exclusion
///    gate at chunk001:42 of `ship_camo_material.fx`).
///
/// The split is the `_mg` analogue of [`split_wg_normal_dds`] (which
/// preserves `_n.B` as `_nbmask.dds`). Both `_nbmask` and `_camomask`
/// expose channels that the glTF conformant siblings would otherwise
/// drop: `_nbmask.B` is the Path B 4-threshold deny list (_n.B);
/// `_camomask.R` is the Path A paint mask (_mg.B). Engine recipe
/// authority: `reference/topics/camo/wg_camo_shader_reference.md`
/// in the pipeline repo.
///
/// Single mip — WG splits the mip pyramid across `.dd0` / `.dd1` /
/// `.dd2` / `.dds` files, each carrying one mip level. Callers iterate
/// per-file.
pub fn split_wg_mg_dds(dds_bytes: &[u8]) -> Result<(Vec<u8> /* mr */, Vec<u8> /* camomask */), Report<TextureError>> {
    let rgba = decode_single_mip_dds(dds_bytes)?;
    let (w, h) = (rgba.width(), rgba.height());

    let mut mr_buf: Vec<u8> = Vec::with_capacity((w * h * 4) as usize);
    let mut camomask_buf: Vec<u8> = Vec::with_capacity((w * h * 4) as usize);

    for pixel in rgba.pixels() {
        let [r, g, b, _a] = pixel.0;
        // glTF MR: R gloss pass-through, G = 255 - input.R (gloss →
        // roughness), B = input.G (metallic), A = 255. See
        // repack_wg_mg_to_gltf_mr doc for the channel derivation.
        mr_buf.extend_from_slice(&[r, 255u8.saturating_sub(r), g, 255]);
        // BC4 mask: encoder reads R only; pad G/B/A to keep the RGBA8
        // surface shape consistent (encoder ignores G/B/A for BC4R).
        // The preserved channel is input.B = WG mg.B (binary paint
        // mask).
        camomask_buf.extend_from_slice(&[b, 0, 0, 255]);
    }

    let mr_img = image_dds::image::RgbaImage::from_raw(w, h, mr_buf)
        .ok_or_else(|| Report::new(TextureError::DdsEncode("mr buf size mismatch".into())))?;
    let camomask_img = image_dds::image::RgbaImage::from_raw(w, h, camomask_buf)
        .ok_or_else(|| Report::new(TextureError::DdsEncode("camomask buf size mismatch".into())))?;

    let mr_dds = encode_single_mip_dds(&mr_img, image_dds::ImageFormat::BC1RgbaUnorm)?;
    let camomask_dds = encode_single_mip_dds(&camomask_img, image_dds::ImageFormat::BC4RUnorm)?;

    Ok((mr_dds, camomask_dds))
}

/// Split a single-mip WG `_n` DDS into two glTF-conformant siblings:
///
/// 1. `_normal.dds` — BC7 with `B := sqrt(1 - X² - Y²)` (reconstructed
///    Z baked in). Standard tangent-space normal map.
/// 2. `_nbmask.dds` — BC4 single-channel, original B preserved (the
///    categorical no-camo region marker that drives the camo gate).
///
/// The split is the disk-side counterpart to
/// [`replace_normal_b_with_reconstructed_z_png`] (which fixes the
/// GLB-embed path). Callers in `RawDdsDumper` invoke this once per
/// mip-level file so the conformant siblings mirror WG's per-mip-file
/// convention.
///
/// See `tools/reference/shared/texture_conventions.md` §Decision in the
/// pipeline repo for the architectural rationale.
pub fn split_wg_normal_dds(
    dds_bytes: &[u8],
) -> Result<(Vec<u8> /* normal */, Vec<u8> /* mask */), Report<TextureError>> {
    let rgba = decode_single_mip_dds(dds_bytes)?;
    let (w, h) = (rgba.width(), rgba.height());

    let mut normal_buf: Vec<u8> = Vec::with_capacity((w * h * 4) as usize);
    let mut mask_buf: Vec<u8> = Vec::with_capacity((w * h * 4) as usize);

    for pixel in rgba.pixels() {
        let [r, g, b, _a] = pixel.0;

        // Reconstructed-Z normal: keep R, G; replace B with z; force A=255.
        let x = (r as f32 / 255.0) * 2.0 - 1.0;
        let y = (g as f32 / 255.0) * 2.0 - 1.0;
        let z = (1.0 - x * x - y * y).max(0.0).sqrt();
        let bz = (((z + 1.0) * 0.5 * 255.0).round() as i32).clamp(0, 255) as u8;
        normal_buf.extend_from_slice(&[r, g, bz, 255]);

        // BC4 mask: encoder reads R only; pad G/B/A to keep the RGBA8
        // surface shape consistent (encoder ignores G/B/A for BC4R).
        mask_buf.extend_from_slice(&[b, 0, 0, 255]);
    }

    let normal_img = image_dds::image::RgbaImage::from_raw(w, h, normal_buf)
        .ok_or_else(|| Report::new(TextureError::DdsEncode("normal buf size mismatch".into())))?;
    let mask_img = image_dds::image::RgbaImage::from_raw(w, h, mask_buf)
        .ok_or_else(|| Report::new(TextureError::DdsEncode("mask buf size mismatch".into())))?;

    let normal_dds = encode_single_mip_dds(&normal_img, image_dds::ImageFormat::BC7RgbaUnorm)?;
    let mask_dds = encode_single_mip_dds(&mask_img, image_dds::ImageFormat::BC4RUnorm)?;

    Ok((normal_dds, mask_dds))
}

/// Try to load a texture for a model mesh, with TILEDLAND baking support.
///
/// Walk an arbitrary directory of WG-pack DDS files (player-authored
/// loose-mod skin packs are the canonical case) and emit glTF-conformant
/// siblings alongside each non-conformant file:
///
///   `<stem>_n.dd?`  → `<stem>_normal.dd?` + `<stem>_nbmask.dd?`
///   `<stem>_mg.dd?` → `<stem>_mr.dd?` + `<stem>_camomask.dd?`
///
/// Other DDS files (`_a`, `_ao`, decorative atlases, etc.) are skipped.
/// The directory walk is non-recursive — callers that need recursion
/// pass each subdirectory separately or use `swizzle_dir_recursive`.
///
/// `output_dir` defaults to `input_dir` (in-place). Returns
/// `(processed, written)`: how many `_n` / `_mg` source files were
/// recognised, and how many sibling files were actually written
/// (existing siblings are skipped — idempotent).
///
/// This is the bulk-disk counterpart to [`RawDdsDumper`]'s
/// per-VFS-extract emit. The toolkit's `--raw-dds-dir` path on
/// `export-ship` / `export-model` already runs the equivalent emit
/// implicitly; the standalone `swizzle-dir` CLI subcommand exposes it
/// for arbitrary directories of pre-extracted DDS bundles (e.g.
/// content-SDK mod folders that bypass the VFS pipeline). See
/// `tools/toolkit_integration/skins_and_camos.md` §4 in the pipeline
/// repo for the loose-mod ingest context.
pub fn swizzle_dir(
    input_dir: &std::path::Path,
    output_dir: Option<&std::path::Path>,
) -> Result<(usize, usize), Report<TextureError>> {
    let output_dir = output_dir.unwrap_or(input_dir);
    let _ = std::fs::create_dir_all(output_dir);

    let mut processed: usize = 0;
    let mut written: usize = 0;

    let entries = std::fs::read_dir(input_dir)
        .map_err(|e| Report::new(TextureError::IoError(format!("read_dir {} failed: {e}", input_dir.display()))))?;

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }

        let filename = match path.file_name().and_then(|n| n.to_str()) {
            Some(s) => s,
            None => continue,
        };

        // Identify the mip-level suffix (`.dd0` / `.dd1` / `.dd2` / `.dds`).
        let mip_suffix = match DDS_MIP_SUFFIXES.iter().find(|s| filename.to_lowercase().ends_with(*s)) {
            Some(s) => *s,
            None => continue,
        };
        let stem_no_mip = &filename[..filename.len() - mip_suffix.len()];

        // Read source bytes.
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("  Warning: failed to read {}: {e}", path.display());
                continue;
            }
        };

        if let Some(stem) = stem_no_mip.strip_suffix("_n") {
            processed += 1;
            let normal_name = format!("{stem}_normal{mip_suffix}");
            let mask_name = format!("{stem}_nbmask{mip_suffix}");
            let normal_out = output_dir.join(&normal_name);
            let mask_out = output_dir.join(&mask_name);
            let need_normal = !normal_out.exists();
            let need_mask = !mask_out.exists();
            if !need_normal && !need_mask {
                continue;
            }
            match split_wg_normal_dds(&bytes) {
                Ok((normal_dds, mask_dds)) => {
                    if need_normal {
                        if let Err(e) = atomic_write(&normal_out, &normal_dds) {
                            eprintln!("  Warning: failed to write {}: {e}", normal_out.display());
                        } else {
                            written += 1;
                        }
                    }
                    if need_mask {
                        if let Err(e) = atomic_write(&mask_out, &mask_dds) {
                            eprintln!("  Warning: failed to write {}: {e}", mask_out.display());
                        } else {
                            written += 1;
                        }
                    }
                }
                Err(e) => {
                    eprintln!("  Warning: failed to split WG normal {filename}: {e:?}");
                }
            }
        } else if let Some(stem) = stem_no_mip.strip_suffix("_mg") {
            processed += 1;
            let mr_name = format!("{stem}_mr{mip_suffix}");
            let mask_name = format!("{stem}_camomask{mip_suffix}");
            let mr_out = output_dir.join(&mr_name);
            let mask_out = output_dir.join(&mask_name);
            let need_mr = !mr_out.exists();
            let need_mask = !mask_out.exists();
            if !need_mr && !need_mask {
                continue;
            }
            match split_wg_mg_dds(&bytes) {
                Ok((mr_dds, mask_dds)) => {
                    if need_mr {
                        if let Err(e) = atomic_write(&mr_out, &mr_dds) {
                            eprintln!("  Warning: failed to write {}: {e}", mr_out.display());
                        } else {
                            written += 1;
                        }
                    }
                    if need_mask {
                        if let Err(e) = atomic_write(&mask_out, &mask_dds) {
                            eprintln!("  Warning: failed to write {}: {e}", mask_out.display());
                        } else {
                            written += 1;
                        }
                    }
                }
                Err(e) => {
                    eprintln!("  Warning: failed to split WG MG {filename}: {e:?}");
                }
            }
        }
    }

    Ok((processed, written))
}

/// Recursive variant of [`swizzle_dir`]. Walks `input_dir` and every
/// subdirectory. When `output_dir` is provided the relative tree is
/// preserved under it; when `None` siblings land in-place beside their
/// originals.
pub fn swizzle_dir_recursive(
    input_dir: &std::path::Path,
    output_dir: Option<&std::path::Path>,
) -> Result<(usize, usize), Report<TextureError>> {
    let mut total_processed: usize = 0;
    let mut total_written: usize = 0;

    // Stack-based walk, deterministic per filesystem order.
    let mut stack = vec![input_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let out_for_dir = output_dir.map(|root| {
            let rel = dir.strip_prefix(input_dir).unwrap_or(std::path::Path::new(""));
            root.join(rel)
        });
        let (p, w) = swizzle_dir(&dir, out_for_dir.as_deref())?;
        total_processed += p;
        total_written += w;
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                }
            }
        }
    }
    Ok((total_processed, total_written))
}

/// If assets.bin is available, first parses the MFM to check if it's a TILEDLAND
/// terrain material. If so, bakes a composite albedo from the tile atlas + blend
/// map (the correct rendering). Otherwise falls back to simple filename-based
/// texture lookup via `load_base_albedo_bytes`.
///
/// Returns PNG bytes if successful.
pub fn load_or_bake_albedo(
    vfs: &vfs::VfsPath,
    mfm_full_path: &str,
    mfm_path_id: u64,
    db: Option<&PrototypeDatabase<'_>>,
    self_id_index: Option<&HashMap<u64, usize>>,
    max_size: Option<u32>,
) -> Option<Vec<u8>> {
    load_or_bake_albedo_with_alpha(vfs, mfm_full_path, mfm_path_id, db, self_id_index, max_size).map(|(png, _)| png)
}

/// Same as [`load_or_bake_albedo`] but also returns the source MFM's alpha
/// state (extracted via [`read_mfm_alpha_state`]).
///
/// Used by `build_map_scene` so per-prim alpha-test / alpha-blend / double-
/// sided flags propagate from the WG material into the emitted glTF
/// material. Returns `(png_bytes, MfmAlphaState)`. When the MFM can't be
/// parsed (e.g. assets.bin not available), alpha state defaults to OPAQUE.
///
/// CAVEAT: the alpha state is read from the MFM property bag, NOT from the
/// compiled `.fxo` shader render state. WG bakes BlendState/DepthState into
/// `.fxo` and only the property bag survives in the MFM. The heuristic
/// `alphaTestEnable + alphaReference → MASK` is empirically the right
/// signal for the foliage-card / fence / decal materials that need it; see
/// `reference/maps/map_extraction_audit_2026_05_21.md` Section D.
pub fn load_or_bake_albedo_with_alpha(
    vfs: &vfs::VfsPath,
    mfm_full_path: &str,
    mfm_path_id: u64,
    db: Option<&PrototypeDatabase<'_>>,
    self_id_index: Option<&HashMap<u64, usize>>,
    max_size: Option<u32>,
) -> Option<(Vec<u8>, MfmAlphaState)> {
    // Parse the MFM once if available so we can both check TILEDLAND and read
    // the alpha state from the same prototype. Without `db`, we fall straight
    // to filename-based lookup with default (OPAQUE) alpha state.
    let parsed_mat = match (db, self_id_index, mfm_path_id) {
        (Some(db), Some(_), p) if p != 0 => parse_mfm_from_db(db, p),
        _ => None,
    };
    let alpha_state = parsed_mat.as_ref().map(read_mfm_alpha_state).unwrap_or_default();

    // Try MFM-based TILEDLAND baking first (terrain materials).
    // This must come before filename-based lookup because _od files exist for
    // TILEDLAND tiles but are overlay maps, not standalone albedo textures.
    if let Some(mat) = &parsed_mat
        && let Some(db) = db
        && let Some(idx) = self_id_index
        && is_tiledland_material(mat)
    {
        eprintln!("  Baking TILEDLAND texture for: {mfm_full_path}");
        if let Some(png) = bake_tiledland_albedo(mat, vfs, db, idx, max_size) {
            return Some((png, alpha_state));
        }
        eprintln!("    Warning: TILEDLAND bake failed, falling back to MFM binding / filename lookup");
    }

    // Prefer the source MFM's explicit texture binding over basename guesses.
    // This fixes map-local props whose MFM stem is not the texture stem
    // (e.g. `OSV055.mfm` -> `diffuseMap=OSV055_Sistov_a.dds`) and TILEDLAND
    // variants whose usable OD map is only reliable via the property hash.
    if let Some(mat) = &parsed_mat
        && let Some(db) = db
        && let Some(idx) = self_id_index
        && let Some(dds_bytes) = load_mfm_bound_albedo_bytes_from_material(mat, vfs, db, idx, None)
    {
        let mut png = dds_to_png_resized(&dds_bytes, max_size).ok()?;
        force_png_opaque(&mut png);
        return Some((png, alpha_state));
    }

    // Fall back to simple filename-based lookup (works for standard PBS materials).
    // Force alpha=255 since model albedo textures often store non-opacity data
    // (height, roughness) in the alpha channel which would cause unwanted transparency.
    let dds_bytes = load_base_albedo_bytes(vfs, mfm_full_path, None)?;
    let mut png = dds_to_png_resized(&dds_bytes, max_size).ok()?;
    force_png_opaque(&mut png);
    Some((png, alpha_state))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode a tiny RGBA PNG for the bake tests.
    fn png_rgba(pixels: &[[u8; 4]], w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let flat: Vec<u8> = pixels.iter().flatten().copied().collect();
        PngEncoder::new(&mut out).write_image(&flat, w, h, ExtendedColorType::Rgba8).unwrap();
        out
    }

    fn decode_rgba(png: &[u8]) -> Vec<[u8; 4]> {
        use image_dds::image::ImageReader;
        let img = ImageReader::new(Cursor::new(png)).with_guessed_format().unwrap().decode().unwrap();
        img.into_rgba8().pixels().map(|p| p.0).collect()
    }

    #[test]
    fn tiledland_fourth_layer_takes_what_the_blend_map_leaves() {
        let tiles = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.5, 0.5, 0.5, 1.0]];
        let params = TiledlandOverlay::default();
        let rest = tiledland_albedo_pixel([0.0; 3], tiles, None, params, 0.5);
        assert!(rest.iter().all(|c| (c - 0.5).abs() < 1e-3), "{rest:?}");
        let first = tiledland_albedo_pixel([1.0, 0.0, 0.0], tiles, None, params, 0.5);
        assert!(first[0] > 0.999 && first[1] < 0.01, "{first:?}");
    }

    #[test]
    fn tiledland_overlay_follows_opacity_and_height() {
        let params = TiledlandOverlay { opacity: [1.0; 4], depth: [0.0; 4] };
        let tile = |height: f32| [[0.2, 0.2, 0.2, height]; 4];
        let red = Some([0.8, 0.0, 0.0]);
        let covered = tiledland_albedo_pixel([1.0, 0.0, 0.0], tile(1.0), red, params, 0.5);
        assert!((covered[0] - 0.8).abs() < 1e-3 && covered[1] < 1e-3, "{covered:?}");
        // The overlay needs height: a hollow keeps the tile.
        let hollow = tiledland_albedo_pixel([1.0, 0.0, 0.0], tile(0.0), red, params, 0.5);
        assert!((hollow[0] - 0.2).abs() < 1e-3, "{hollow:?}");
        // RNBMap.b darkens: a quarter is half the light.
        let dark = tiledland_albedo_pixel([1.0, 0.0, 0.0], tile(0.0), red, params, 0.25);
        assert!((dark[0].powf(2.2) / 0.2f32.powf(2.2) - 0.5).abs() < 1e-3, "{dark:?}");
    }

    #[test]
    fn bake_legacy_pbs_landscape_kills_metallic() {
        // Conformant input pixel modelled on the LNC639 cliff average:
        // R=72 gloss, G=183 (=255−72), B=65 raw metallic source.
        let png = png_rgba(&[[72, 183, 65, 255]], 1, 1);
        let out = decode_rgba(&bake_legacy_pbs_mr(&png, LegacyPbsParams::LANDSCAPE_DETAIL).unwrap());
        let [r, g, b, a] = out[0];
        assert_eq!(r, 72, "gloss channel must be preserved");
        // roughness = 1 − (72/255)^1.5 = 0.85 → 217
        assert_eq!(g, 217);
        // landscape default specMul = 0 → metallic ≡ 0 whatever B says
        assert_eq!(b, 0);
        assert_eq!(a, 255);
    }

    #[test]
    fn bake_legacy_pbs_std_pbs_curve() {
        // std PBS family: metallic = min(1, ((B/255)^2.2 · 3)^4).
        // B=255 → (1·3)^4 clamps to 1; B=128 evaluated below.
        let png = png_rgba(&[[255, 0, 255, 255], [255, 0, 128, 255]], 2, 1);
        let out = decode_rgba(&bake_legacy_pbs_mr(&png, LegacyPbsParams::STD_PBS).unwrap());
        assert_eq!(out[0][2], 255);
        let expect = (((128.0f32 / 255.0).powf(2.2) * 3.0).powf(4.0).min(1.0) * 255.0).round() as u8;
        assert_eq!(out[1][2], expect);
        // gloss=255 → roughness = 1 − 1^0.75 = 0
        assert_eq!(out[0][1], 0);
    }

    #[test]
    fn strip_year_token_middle() {
        // Baltimore: year sits between ship + part.
        assert_eq!(strip_year_token("ASC017_Baltimore_1944_Bow").as_deref(), Some("ASC017_Baltimore_Bow"),);
        // Yamato: year between ship + part.
        assert_eq!(strip_year_token("JSB039_Yamato_1945_Hull").as_deref(), Some("JSB039_Yamato_Hull"),);
    }

    #[test]
    fn strip_year_token_trailing() {
        // Year at the end of the stem (no part suffix).
        assert_eq!(strip_year_token("ASB017_Montana_1945").as_deref(), Some("ASB017_Montana"),);
    }

    #[test]
    fn strip_year_token_no_year() {
        // No 4-digit token in stem.
        assert_eq!(strip_year_token("ASB017_Montana_Deckhouse"), None);
        // 2- and 3-digit numbers must not match (calibers, model codes).
        assert_eq!(strip_year_token("AGM034_16in50_Mk7_skinned"), None);
        assert_eq!(strip_year_token("AGS010_5in38_Mk32_Mod12"), None);
        assert_eq!(strip_year_token("AGM019_8in55_CA68"), None);
    }

    #[test]
    fn strip_year_token_5digit_not_year() {
        // 5-digit number is not a year, must not match.
        assert_eq!(strip_year_token("AB12345_Test"), None);
    }

    #[test]
    fn truncate_at_year_token_basic() {
        assert_eq!(truncate_at_year_token("ASC017_Baltimore_1944_Bow").as_deref(), Some("ASC017_Baltimore"),);
        assert_eq!(truncate_at_year_token("JSB039_Yamato_1945_Hull").as_deref(), Some("JSB039_Yamato"),);
        // Year at end: still produces the prefix.
        assert_eq!(truncate_at_year_token("JSB039_Yamato_1945").as_deref(), Some("JSB039_Yamato"),);
    }

    #[test]
    fn truncate_at_year_token_no_year() {
        assert_eq!(truncate_at_year_token("ASB017_Montana_Deckhouse"), None);
    }

    #[test]
    fn texture_base_names_baltimore_camo_pattern() {
        // The motivating case: WG ships Baltimore's camo as
        // `ASC017_Baltimore_camo_01.dd0` even though the MFM stems
        // carry `_1944`. The candidate list must include the bare
        // index prefix `ASC017_Baltimore` so the camo file is found.
        let names = texture_base_names("ASC017_Baltimore_1944_Bow");
        assert!(
            names.contains(&"ASC017_Baltimore".to_string()),
            "expected ASC017_Baltimore in candidate list, got {names:?}",
        );
        assert!(
            names.contains(&"ASC017_Baltimore_Bow".to_string()),
            "expected ASC017_Baltimore_Bow in candidate list, got {names:?}",
        );
        // Original is always first.
        assert_eq!(names.first().map(String::as_str), Some("ASC017_Baltimore_1944_Bow"));
    }

    #[test]
    fn texture_base_names_montana_passthrough() {
        // Montana has no `_1945` in its texture stems, so the
        // year-strippers don't fire. Original stem stays as the only
        // candidate.
        let names = texture_base_names("ASB017_Montana_Deckhouse");
        assert_eq!(names, vec!["ASB017_Montana_Deckhouse".to_string()]);
    }

    #[test]
    fn texture_base_names_yamato_full() {
        // Yamato's hull MFM carries `_1945`. Year-strip should produce
        // both `JSB039_Yamato_Hull` and `JSB039_Yamato` so any of WG's
        // naming variants resolve.
        let names = texture_base_names("JSB039_Yamato_1945_Hull");
        assert!(names.contains(&"JSB039_Yamato_1945_Hull".to_string()));
        assert!(names.contains(&"JSB039_Yamato_Hull".to_string()));
        assert!(names.contains(&"JSB039_Yamato".to_string()));
    }

    #[test]
    fn texture_base_names_skinned_turret() {
        // Existing _skinned strip still fires for accessory MFMs.
        let names = texture_base_names("AGM034_16in50_Mk7_skinned");
        assert_eq!(names.first().map(String::as_str), Some("AGM034_16in50_Mk7_skinned"));
        assert!(names.contains(&"AGM034_16in50_Mk7".to_string()));
    }

    #[test]
    fn texture_base_names_no_dup_when_year_strip_matches_original() {
        // Pathological: stem with no year shouldn't grow the list.
        let names = texture_base_names("ASC017_Baltimore");
        assert_eq!(names, vec!["ASC017_Baltimore".to_string()]);
    }
}
