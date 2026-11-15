use rootcause::prelude::*;

use pickled::HashableValue;
use serde::Serialize;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use std::fs;
use std::fs::File;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
use std::io::stdout;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Instant;
use thread_local::ThreadLocal;
use vfs::VfsPath;
use vfs::impls::overlay::OverlayFS;
use wowsunpack::data::assets_bin_vfs::AssetsBinVfs;
use wowsunpack::data::assets_bin_vfs::PrototypeType;
use wowsunpack::data::assets_bin_vfs::RecordHash;
use wowsunpack::data::idx;
use wowsunpack::data::idx::VfsEntry;
use wowsunpack::data::idx_vfs::IdxVfs;
use wowsunpack::data::serialization;
use wowsunpack::data::wrappers::mmap::MmapPkgSource;
use wowsunpack::export::gltf_export;
use wowsunpack::game_params::convert::game_params_to_pickle;

use clap::Parser;
use clap::Subcommand;
use clap::ValueEnum;

mod capabilities;
use indicatif::ParallelProgressIterator;
use indicatif::ProgressBar;
use rayon::prelude::*;

/// Utility for interacting with World of Warships game assets
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Game directory. This option can be used instead of pkg_dir / idx_files
    /// and will automatically use the latest version of the game. If none of these
    /// args are provided, the executable's directory is assumed to be the game dir.
    ///
    /// This option will use the latest build of WoWs in the `bin` directory, which
    /// may not necessarily be the latest _playable_ version of the game e.g. when the
    /// game launcher preps an update to the game which has not yet gone live.
    ///
    /// Overrides `--pkg-dir`, `--idx-files`, and `--bin-dir`
    #[clap(short, long)]
    game_dir: Option<PathBuf>,

    /// Directory where pkg files are located. If not provided, this will
    /// default relative to the given idx directory as "../../../../res_packages"
    ///
    /// Ignored if `--game-dir` is specified.
    #[clap(short, long)]
    pkg_dir: Option<PathBuf>,

    /// .idx file(s) or their containing directory.
    ///
    /// Ignored if `--game-dir` is specified.
    #[clap(short, long)]
    idx_files: Vec<PathBuf>,

    /// Write the game files and assets.bin records this command read to a
    /// JSON file (`wowsunpack.deps/v1`). Lets an export record exactly which
    /// inputs it used, so a later game build can be checked against them.
    #[clap(long, global = true)]
    deps_out: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// List files in a directory
    List {
        /// Only show files from assets.bin (not idx/pkg)
        #[clap(long)]
        assets: bool,

        /// Directory name to list
        dir: Option<String>,
    },
    /// Extract files to an output directory
    Extract {
        /// Only extract files from assets.bin (not idx/pkg)
        #[clap(long)]
        assets: bool,

        /// Flatten the file structure when writing files. For example, if the
        /// given output directory is `res` and the target file is `content/GameParams.data`,
        /// the file will normally be written to `res/content/GameParams.data`.
        /// When this flag is set, the file will be written to `res/GameParams.data`
        #[clap(long)]
        flatten: bool,

        /// Do not preserve the matched file path when writing output files. For example,
        /// if `gui/achievements` is passed as a `files` arg and `res_unpacked` is the `out_dir`, it would normally
        /// extract as `res_unpacked/gui/achievements/`. Enabling this option will instead extract as
        /// `res_unpacked/achievements/` -- stripping the matched part which is not part of the filename
        /// or its children.
        #[clap(long)]
        strip_prefix: bool,

        /// Where to extract files to
        #[clap(short, long, default_value = "wowsunpack_extracted")]
        out_dir: PathBuf,

        /// Files to extract. Glob patterns such as `content/**/*.xml` are accepted
        files: Vec<String>,
    },
    /// Write meta information about the game assets to the specified output file.
    /// This may be useful for diffing contents between builds at a glance. Output
    /// data includes file name, size, CRC32, unpacked size, compression info,
    /// and a flag indicating if the file is a directory.
    ///
    /// The output data will always be sorted by filename.
    Metadata {
        #[clap(short, long, default_value_t = MetadataFormat::Plain, value_enum)]
        format: MetadataFormat,

        /// Add `source`, `prototype_type`, `content_hash` and `hash_kind`
        /// fields. assets.bin records get a hash that only changes when the
        /// record's content does, so two builds can be compared record by
        /// record. JSON format only.
        #[clap(long)]
        content_hashes: bool,

        /// A value of "-" will print to stdout
        #[clap(default_value = "-")]
        out_file: PathBuf,
    },
    /// Special command for directly reading the `content/GameParams.data` file,
    /// converting it to JSON, and writing to the specified output file path.
    GameParams {
        /// Don't pretty-print the JSON (may make serialization/deserialization faster)
        #[clap(short, long)]
        ugly: bool,

        /// Dump the full GameParams file. This causes `--id` to be ignored.
        #[clap(short, long)]
        full: bool,

        /// Print the top-level GameParams IDs to stdout.
        #[clap(long)]
        print_ids: bool,

        /// Which GameParams identifier to dump
        #[clap(long, default_value = "")]
        id: String,

        /// Instead of dumping JSON, write one build-stable content hash per
        /// top-level entity to this file (`wowsunpack.gameparams_hashes/v2`).
        /// Fields holding a default value (false, 0, empty) are left out of
        /// the hash, so a field WG adds to every entity doesn't change them.
        /// Two builds' hash files show which entities changed without
        /// writing or parsing the multi-GB full dump.
        #[clap(long)]
        entity_hashes: Option<PathBuf>,

        #[clap(default_value = "GameParams.json")]
        out_file: PathBuf,
    },
    /// Grep files for the given regex. Only prints a binary match.
    Grep {
        /// Only search files from assets.bin (not idx/pkg)
        #[clap(long)]
        assets: bool,

        /// Path filter
        #[clap(long)]
        path: Option<String>,

        /// The pattern to look for
        pattern: String,
    },
    DiffDump {
        out_dir: PathBuf,
    },
    /// Parse and inspect a .geometry model file
    Geometry {
        /// Path to the .geometry file (VFS path by default, disk path with --no-vfs)
        file: PathBuf,

        /// Decode ENCD-compressed vertex/index buffers and print sizes
        #[clap(long)]
        decode: bool,

        /// Write full diagnostic collision-model payload JSON.
        ///
        /// Includes vertices, edge pairs, raw face loops, and diagnostic fan
        /// triangle metadata. The fan triangles are proxy/debug geometry, not
        /// proof of native solver parity.
        #[clap(long)]
        collision_json: Option<PathBuf>,

        /// Read file from disk instead of VFS
        #[clap(long)]
        no_vfs: bool,
    },
    /// Export a ship sub-model to GLB format
    ExportModel {
        /// Path to a .geometry file (VFS path by default, disk path with --no-vfs).
        /// If a matching .visual exists in assets.bin it will be used for material
        /// names, textures, and LOD filtering. Otherwise raw geometry is exported.
        file: PathBuf,

        /// Output file path
        #[arg(short, long, default_value = "output.glb")]
        output: PathBuf,

        /// LOD level (0 = highest detail)
        #[arg(long, default_value = "0")]
        lod: usize,

        /// Skip loading camouflage textures
        #[arg(long)]
        no_textures: bool,

        /// Export the damaged/destroyed hull state (crack geometry instead of patches)
        #[arg(long)]
        damaged: bool,

        /// Bundle every render set in the visual as its own named mesh — all
        /// LODs + both damage variants in a single export. Render-set names
        /// carry LOD/damage classification (e.g. `Bow_lod2Shape`,
        /// `Bow_crack_MidFront_in_lod1Shape`). Ignores `--lod` / `--damaged`.
        #[arg(long)]
        all_render_sets: bool,

        /// Export EVERY authored LOD as its own collapsed mesh under a node
        /// named `LOD<i>` (consumers assemble native LOD groups from the
        /// names + the authored per-LOD extents). Ignores `--lod`; mutually
        /// exclusive with `--all-render-sets`.
        #[arg(long)]
        lod_chain: bool,

        /// If set, write textures as PNG files into this directory and
        /// reference them via URIs in the glTF instead of embedding them
        /// in the GLB's BIN chunk. Directory is created if missing.
        #[arg(long)]
        textures_dir: Option<PathBuf>,

        /// URI prefix prepended to every texture filename in the glTF
        /// (e.g. "textures/"). Default: "textures/". Must include the
        /// trailing slash if a subdirectory is intended. Only used with
        /// `--textures-dir`.
        #[arg(long)]
        textures_uri_prefix: Option<String>,

        /// If set, dump raw WG DDS files (all mip levels — .dd0, .dd1,
        /// .dd2, .dds) to this directory alongside the glTF output,
        /// preserving WG filenames verbatim. Independent of
        /// --textures-dir; both can be set. Enables Unity-side Texture
        /// Streaming with the full mip chain in BC-compressed form.
        #[arg(long)]
        raw_dds_dir: Option<PathBuf>,

        /// If set, write a per-material → per-slot texture-stem mapping
        /// JSON alongside the GLB. Mirrors the `--material-mappings-json`
        /// flag on `export-ship` but for a single sub-model. Lets
        /// downstream consumers (accessory library builder) bind the
        /// right texture per material on multi-mesh accessories
        /// (directors / rangefinders / radar) where one dir contains
        /// textures for several stems.
        #[arg(long)]
        material_mappings_json: Option<PathBuf>,

        /// If set, write the per-asset `.skel_ext` placement candidates
        /// JSON alongside the GLB. Mirrors the
        /// `--skel-ext-candidates-json` flag on `export-ship` but for a
        /// single accessory. Picks up the sibling `<stem>.skel_ext` next
        /// to the input `.geometry` (no-op if absent). Used by the
        /// pipeline to discover accessory-attached miscs (rangefinders,
        /// periscopes, ammo boxes, …) bundled into turrets / secondaries
        /// / directors / catapults / radars at runtime by the WG engine.
        #[arg(long)]
        skel_ext_candidates_json: Option<PathBuf>,

        /// If set, write the model's `.visual` structure as JSON
        /// (`wowsunpack.visual/v1`): the node hierarchy, every render set
        /// (material, MFM, skinned flag, bound nodes) and the authored LOD
        /// table (extent, shadow flag, member render sets), with the
        /// bounding box in the GLB's frame. Render-set names in the GLB do
        /// not encode their LOD reliably (`disc_Shape1` is a LOD-0 set), so
        /// consumers that assemble LOD groups read the table from here.
        /// Written only when a `.visual` is found.
        #[arg(long)]
        visual_json: Option<PathBuf>,

        /// List available camouflage texture schemes, then exit
        #[arg(long)]
        list_textures: bool,

        /// Evaluate WG's legacy-PBS response curve into the emitted
        /// metallicRoughness maps (per-material MFM constants over
        /// shader-family defaults), so stock glTF PBR consumers render
        /// the engine's material response. Leave OFF for exports whose
        /// consumers implement the legacy-PBS transform in their own
        /// shaders (the ship pipeline does) — they would double-apply.
        #[arg(long)]
        bake_legacy_pbs: bool,

        /// Emit the named static node tree (hardpoints) even when the visual
        /// skins no mesh and carries no muzzle locator. Buildings (GameParams
        /// `Building` models, e.g. LYB030) mount guns on static `HP_GUN_*` /
        /// `HP_AIR_*` nodes that the default gates would drop from the GLB.
        #[arg(long)]
        emit_hardpoints: bool,

        /// With `--all-render-sets`: bake the Z-mirror rest frame of
        /// `*_BlendBone`-skinned render sets (`det(BlendBone) < 0`) into their
        /// vertices, flipping their winding to match, and KEEP their skin.
        /// The skinned parts then sit in model space with the static parts and
        /// the node tree at rest, and posed joints move them as the engine
        /// does. For models drawn whole without a placement (aircraft); mount
        /// exports leave it off (their placement corrects the mirror).
        #[arg(long)]
        bake_skin_mirror: bool,

        /// Synthesize ship-convention `Armor` + `Hitboxes` GLB groups from the
        /// `.geometry` `hit_locations` collision model. For shore structures
        /// (GameParams `Building`), which ship no armor BVH / `.splash`: the
        /// collision payload's per-face `field_30` = `(layer<<16)|material_id`
        /// matches GameParams `hull.armor` keys and becomes the per-vertex
        /// `_MATERIAL_ID` (folded to the low 16 bits).
        #[arg(long)]
        collision_hitbox_groups: bool,

        /// Read file from disk instead of VFS
        #[clap(long)]
        no_vfs: bool,
    },
    /// Batch variant of `export-model` — export many sub-models in one
    /// invocation, sharing VFS + assets.bin parsing across all items.
    ///
    /// The per-invocation cost of `export-model` is dominated by parsing
    /// assets.bin (~10 s on current builds); the actual geometry export is
    /// milliseconds. Batching turns an O(N × 10 s) sequential loop into
    /// O(10 s + N × export_time). Useful for building a shared accessory
    /// library across a fleet.
    ///
    /// Input manifest JSON shape:
    /// ```
    /// {
    ///   "shared": {
    ///     "all_render_sets": true,
    ///     "no_textures": false,
    ///     "damaged": false,
    ///     "lod": 0,
    ///     "textures_uri_prefix": "textures/"
    ///   },
    ///   "items": [
    ///     {
    ///       "geometry":     "content/gameplay/usa/misc/AM019_Ventilators_1/AM019_Ventilators_1.geometry",
    ///       "output":       "accessories/usa/misc/AM019_Ventilators_1/AM019_Ventilators_1.glb",
    ///       "textures_dir": "accessories/usa/misc/AM019_Ventilators_1/textures",
    ///       "raw_dds_dir":  "accessories/usa/misc/AM019_Ventilators_1/textures_dds"
    ///     },
    ///     ...
    ///   ]
    /// }
    /// ```
    BatchExportModel {
        /// Path to the manifest JSON describing shared settings and the list
        /// of per-item exports.
        manifest: PathBuf,

        /// Continue on per-item failures (default). When false, the first
        /// failure aborts the batch.
        #[arg(long, default_value = "true", action = clap::ArgAction::Set)]
        keep_going: bool,
    },
    /// Export all sub-models of a ship to a single GLB file.
    /// Each sub-model becomes a separate named object in Blender.
    ExportShip {
        /// Ship name — either a model directory name (e.g. "JSB039_Yamato_1945")
        /// or a translated display name (e.g. "Yamato") for fuzzy lookup
        name: String,

        /// Output file path
        #[arg(short, long, default_value = "output.glb")]
        output: PathBuf,

        /// LOD level (0 = highest detail)
        #[arg(long, default_value = "0")]
        lod: usize,

        /// List available hull upgrades and their components, then exit
        #[arg(long)]
        list_upgrades: bool,

        /// Hull upgrade to use (e.g. "A" for stock, "B" for upgraded).
        /// Accepts a prefix match against upgrade keys.
        #[arg(long)]
        hull: Option<String>,

        /// Skip loading camouflage textures
        #[arg(long)]
        no_textures: bool,

        /// Export the damaged/destroyed hull state (crack geometry instead of patches)
        #[arg(long)]
        damaged: bool,

        /// Bundle every render set in the visual as its own named mesh — all
        /// LODs + both damage variants in a single export. Render-set names
        /// carry LOD/damage classification (e.g. `Bow_lod2Shape`,
        /// `Bow_crack_MidFront_in_lod1Shape`). Ignores `--lod` / `--damaged`.
        /// Useful when you want all variants at once for downstream rendering
        /// (distant-ship LOD swapping, damage-state toggles, etc.).
        #[arg(long)]
        all_render_sets: bool,

        /// Which accessory mounts to embed in the ship GLB.
        ///   embed       = everything (default, legacy behaviour)
        ///   main-only   = Main Battery only (for pipelines that rig main
        ///                 turrets per-ship and use a shared library for
        ///                 secondary / AA / directors / radar / etc.)
        ///   exclude     = no accessory meshes at all; hull + armor only
        #[arg(long, value_enum, default_value = "embed")]
        accessories: CliAccessoryMode,

        /// Optional sidecar-ready placements manifest. When set, writes a JSON
        /// file containing every resolved mount placement (turrets, secondaries,
        /// antiair, torpedoes, accessories) alongside the GLB. Emits regardless
        /// of `--accessories` — hull-only exports still produce the full
        /// placement list so the Unity sidecar can be populated from a single
        /// `export-ship` call.
        ///
        /// Entry shape:
        ///   { instance_id, asset_id, hp_name, scope, category, subcategory,
        ///     species, transform: { matrix: [16 floats, col-major, metres],
        ///     position: [x,y,z] } }
        /// A laser or wave-emitter mount (event ships) also carries `kind`:
        /// phaser_laser, charge_laser, axis_laser or wave.
        ///
        /// A ship with a flight deck or a catapult also gets `air_ops_nodes`:
        ///   { hull: [ { name, parent_section, transform } ],
        ///     catapults: [ { instance_id, asset_id, hp_name, parent_section,
        ///                    hardpoint, nodes: { <node>: transform } } ] }
        /// `hull` holds the deck launchpad nodes (HP_Deck_NN, HP_DeckStart,
        /// HP_LiftOffPoint, HP_DeckLand, HP_DisappearPoint); `nodes` holds
        /// each catapult's HP_Plane_Start / HP_Plane_End and its Rotate_Y or
        /// Translate_Z pivot in the launch pose, on the raw hardpoint.
        #[arg(long)]
        placements_json: Option<PathBuf>,

        /// Optional companion JSON for decorative `.skel_ext` placements
        /// (ventilators, bollards, hatches, fire gear, etc.). Emits every
        /// affine matrix found in the ship's 8 `.skel_ext` files, globally
        /// deduped at 1 cm position. These are UNRESOLVED candidates — no
        /// asset_id; downstream tooling matches against a legacy gmconvert
        /// scan or a cross-ship p0→asset_id database and merges into the
        /// primary placements JSON's `accessories[]` section.
        ///
        /// For a Montana-class ship: ~57k candidates, 8-10 MB compact JSON.
        /// Skip if you don't need decoratives (existing HP_* hardpoints are
        /// fully captured by --placements-json alone).
        #[arg(long)]
        skel_ext_candidates_json: Option<PathBuf>,

        /// If set, write textures as PNG files into this directory and
        /// reference them via URIs in the glTF instead of embedding them
        /// in the GLB's BIN chunk. Intended for shared-library exports
        /// where many ships reference one on-disk copy of each texture.
        /// The directory is created if missing.
        #[arg(long)]
        textures_dir: Option<PathBuf>,

        /// URI prefix prepended to every texture filename in the glTF
        /// (e.g. "textures/"). Default: "textures/". Must include the
        /// trailing slash if a subdirectory is intended. Only used when
        /// `--textures-dir` is set.
        #[arg(long)]
        textures_uri_prefix: Option<String>,

        /// If set, dump raw WG DDS files (all mip levels — .dd0, .dd1,
        /// .dd2, .dds) to this directory alongside the GLB, preserving
        /// WG filenames verbatim. Independent of --textures-dir; both
        /// can be set. Enables Unity-side Texture Streaming with the
        /// full mip chain in BC-compressed form.
        #[arg(long)]
        raw_dds_dir: Option<PathBuf>,

        /// Optional sidecar-ready material → texture-stem mappings.
        /// When set, writes a JSON file alongside the GLB enumerating
        /// every hull material's bound texture references, resolved
        /// authoritatively from the `.mfm` material descriptors.
        ///
        /// Lets downstream pipelines (Unity sidecar bind, skin-pack
        /// ingestion) match material identifiers (e.g. "SHIPMAT_PBS_Bulge")
        /// to DDS stems deterministically — no filename heuristics, no
        /// per-ship hand-curated alias tables.
        ///
        /// Entry shape:
        ///   { material_identifier, sub_model, mfm_stem, mfm_path,
        ///     shader_id, render_set, skinned,
        ///     textures: { <slot>: { stem, channel, vfs_path, hash }, ... } }
        ///
        /// Emitted regardless of --accessories / --textures.
        #[arg(long)]
        material_mappings_json: Option<PathBuf>,

        /// List available camouflage texture schemes, then exit
        #[arg(long)]
        list_textures: bool,

        /// Enable verbose debug output (UV decoding details, etc.)
        #[arg(long)]
        debug: bool,
    },
    /// Export a complete map/space to a single GLB file (models, terrain, water).
    /// Takes a space directory path (e.g. "spaces/16_OC_bees_to_honey") and loads
    /// models.geometry, models.bin, space.bin, space.settings, and terrain.bin from it.
    ExportMap {
        /// Path to a space directory (e.g. "spaces/16_OC_bees_to_honey")
        space_dir: PathBuf,

        /// Output file path
        #[arg(short, long, default_value = "output.glb")]
        output: PathBuf,

        /// LOD level (0 = highest detail)
        #[arg(long, default_value = "0")]
        lod: usize,

        /// Read files from disk instead of VFS
        #[clap(long)]
        no_vfs: bool,

        /// Terrain decimation step (1=full, 4=default, 8=coarse)
        #[arg(long, default_value = "4")]
        terrain_step: u32,

        /// Skip terrain mesh generation
        #[arg(long)]
        no_terrain: bool,

        /// Skip water plane generation
        #[arg(long)]
        no_water: bool,

        /// Skip vegetation (trees/bushes from forest.bin)
        #[arg(long)]
        no_vegetation: bool,

        /// Vegetation grid cell size in meters for decimation. One tree per species
        /// per cell is kept. Larger values = fewer trees. 0 = no decimation.
        #[arg(long, default_value = "0")]
        vegetation_density: f32,

        /// Skip loading model textures
        #[arg(long)]
        no_textures: bool,

        /// Maximum texture dimension (e.g. 512, 1024). Textures larger than this
        /// are downsampled with box filtering. Reduces GLB file size significantly.
        #[arg(long)]
        max_texture_size: Option<u32>,

        /// Baked terrain-lightmap density: output texels per 3.125 m lightmap
        /// block edge (1..=16). 4 ≈ 0.78 m/texel; 16 = full atlas fidelity
        /// (very large on battle maps).
        #[arg(long, default_value = "4")]
        lightmap_density: u32,

        /// Write a map-level collision manifest sidecar.
        ///
        /// The manifest includes obstacle placements, collision-model table
        /// references, raw loader-level vertices/edge pairs/face loops, and
        /// diagnostic fan-triangle metadata. It does not prove native solver
        /// parity for movement, projectile, navigation, or LOS behavior.
        #[arg(long)]
        collision_manifest_json: Option<PathBuf>,
    },
    /// Export a space's static-decal textures as PNGs.
    ///
    /// Parses `space.bin` staticDecals[] (sub-array 5), reads every unique
    /// referenced texture (`maps/decals/**.tga|.dds`) from the VFS, decodes it
    /// alpha-preserving, and writes flattened PNGs plus a
    /// `decal_textures.json` mapping (VFS path -> file name) to the output
    /// directory. Decal placement/records stay in the map GLB scene extras
    /// (and the pipeline's static_decal_manifest.json); this command only
    /// materializes the texture payload those records reference.
    ExportDecals {
        /// Path to a space directory (e.g. "spaces/40_Okinawa")
        space_dir: PathBuf,

        /// Output directory for the PNG store + decal_textures.json
        #[arg(short, long)]
        out_dir: PathBuf,
    },
    /// Inspect armor model geometry and GameParams thickness data for a ship
    Armor {
        /// Ship name — either a model directory name (e.g. "JSB039_Yamato_1945")
        /// or a translated display name (e.g. "Yamato") for fuzzy lookup
        name: String,

        /// Explicit GameParams vehicle id (param name like
        /// `PASC108_Baltimore_1944` or short index like `PASC108`). When set,
        /// the armor map binds to this exact param instead of first-match on
        /// the model directory — needed when several params share one model
        /// dir (a current ship plus a legacy re-release re-skin).
        #[arg(long)]
        vehicle: Option<String>,

        /// Hull upgrade to use (e.g. "A" for stock, "B" for upgraded)
        #[arg(long)]
        hull: Option<String>,

        /// Write the parsed ArmorMap + per-zone aggregation to the given JSON
        /// file (in addition to the human-readable stdout summary). Shape:
        ///   { ship, materials_table: { "<mat_id>": { thickness_mm, layers,
        ///     layer_thickness_mm: { "<layer>": mm }, zones } },
        ///     zones: { "<zone>": { default_thickness_mm, max_thickness_mm,
        ///     plate_count } }, hidden_zones: [...] }.
        ///
        /// A plate's thickness is `layer_thickness_mm[id >> 8]` of
        /// `materials_table[id & 0xFF]`, where `id` is the armor mesh's
        /// per-vertex `_MATERIAL_ID`; `thickness_mm` is the sum over layers.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Dump per-ship ballistic profiles (one entry per loadable shell /
    /// torpedo) plus aggregate ranges. Walks every hull upgrade's mounts +
    /// alternative loadouts, unions the `ammoList` references, and resolves
    /// each to its `Projectile` GameParam — emitting muzzle velocity, mass,
    /// air-drag coefficient, Krupp, fuze threshold/delay, ricochet angles,
    /// alpha damage, HE/SAP penetration, fire chance, and torpedo max range.
    ///
    /// Output JSON shape:
    /// ```text
    /// {
    ///   "schema_version": 1,
    ///   "ship":     { model_dir, display_name, param_index, nation,
    ///                 species, tier },
    ///   "pipeline": { toolkit_version },
    ///   "ranges":   { main_battery_m, secondary_battery_m, torpedo_max_m },
    ///   "shells":   { "<ammo_id>": {
    ///       ammo_type, caliber_mm, mass_kg, muzzle_velocity_mps,
    ///       air_drag_coefficient, krupp, cap, cap_normalize_max_deg,
    ///       fuze_arming_threshold_mm, fuze_delay_s,
    ///       ricochet_min_deg, ricochet_always_deg,
    ///       alpha_damage, alpha_piercing_he_mm, alpha_piercing_cs_mm,
    ///       burn_probability, max_range_m
    ///   }, ... }
    /// }
    /// ```
    ///
    /// Consumed by the Unity sidecar builder to populate `ballistics.shells`.
    /// The per-shot trajectory simulator uses this with the ISA atmospheric
    /// model from `docs/BALLISTICS.md`.
    Ammo {
        /// Ship name — either a model directory name (e.g. "JSB039_Yamato_1945")
        /// or a translated display name (e.g. "Yamato") for fuzzy lookup
        name: String,

        /// Explicit GameParams vehicle id (param name like
        /// `PASC108_Baltimore_1944` or short index like `PASC108`). When set,
        /// the ammo/ranges bind to this exact param instead of first-match on
        /// the model directory — needed when several params share one model
        /// dir (a current ship plus a legacy re-release re-skin).
        #[arg(long)]
        vehicle: Option<String>,

        /// Hull upgrade to use for `ranges` calculation (e.g. "A" for stock,
        /// "B" for upgraded). Shells are always the union across all hulls
        /// — the same shell on hull A and hull B is one entry — but the
        /// detection / battery ranges in `ranges` are per-hull.
        #[arg(long)]
        hull: Option<String>,

        /// Write the per-ship ballistics manifest to this path. Without
        /// `--json`, prints a human-readable summary to stdout.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// One-shot ship ingest for the extraction pipeline: produces the GLB plus
    /// every sidecar (placements, skel_ext candidates, material mappings, armor
    /// JSON, ammo/ballistics JSON) from a SINGLE VFS + GameParams parse.
    ///
    /// Equivalent to running `export-ship` + `armor --json` + `ammo --json`
    /// back-to-back, but loads the 173 MB `assets.bin` + `GameParams.data`
    /// exactly once instead of three times (saves ~13-16 s/ship). The GLB,
    /// placements, skel_ext and material-mappings outputs go through the same
    /// code path as `export-ship`; armor and ammo go through the same code as
    /// `armor`/`ammo`. Outputs are byte-identical to the separate commands
    /// (the GLB itself is non-deterministic run-to-run, as with `export-ship`).
    IngestShip {
        /// Ship name — either a model directory name (e.g. "JSB039_Yamato_1945")
        /// or a translated display name (e.g. "Yamato") for fuzzy lookup
        name: String,

        /// Output GLB file path
        #[arg(short, long, default_value = "output.glb")]
        output: PathBuf,

        /// LOD level (0 = highest detail)
        #[arg(long, default_value = "0")]
        lod: usize,

        /// Hull upgrade to use for the GLB + armor (e.g. "A" for stock, "B" for
        /// upgraded). Accepts a prefix match against upgrade keys. The ammo
        /// `ranges` hull is decoupled — see `--ammo-hull`.
        #[arg(long)]
        hull: Option<String>,

        /// Explicit GameParams vehicle id (param name like
        /// `PASC108_Baltimore_1944` or short index like `PASC108`). When set,
        /// the armor map + mounts + ammo bind to this exact param instead of
        /// first-match on the model directory — needed when several params
        /// share one model dir (a current ship plus a legacy re-release).
        #[arg(long)]
        vehicle: Option<String>,

        /// Skip loading camouflage textures into the GLB
        #[arg(long)]
        no_textures: bool,

        /// Bundle every render set in the visual as its own named mesh (all
        /// LODs + both damage variants). Ignores `--lod`. Same semantics as
        /// `export-ship --all-render-sets`.
        #[arg(long)]
        all_render_sets: bool,

        /// Which accessory mounts to embed in the ship GLB
        /// (embed / main-only / exclude). Same semantics as
        /// `export-ship --accessories`.
        #[arg(long, value_enum, default_value = "embed")]
        accessories: CliAccessoryMode,

        /// Optional sidecar-ready placements manifest (same as
        /// `export-ship --placements-json`).
        #[arg(long)]
        placements_json: Option<PathBuf>,

        /// Optional companion JSON for decorative `.skel_ext` placements
        /// (same as `export-ship --skel-ext-candidates-json`).
        #[arg(long)]
        skel_ext_candidates_json: Option<PathBuf>,

        /// Optional material → texture-stem mappings (same as
        /// `export-ship --material-mappings-json`).
        #[arg(long)]
        material_mappings_json: Option<PathBuf>,

        /// If set, dump raw WG DDS files (all mip levels) to this directory
        /// (same as `export-ship --raw-dds-dir`).
        #[arg(long)]
        raw_dds_dir: Option<PathBuf>,

        /// If set, write textures as PNG files into this directory and
        /// reference them via URIs (same as `export-ship --textures-dir`).
        #[arg(long)]
        textures_dir: Option<PathBuf>,

        /// URI prefix prepended to every texture filename in the glTF
        /// (same as `export-ship --textures-uri-prefix`; default "textures/").
        #[arg(long)]
        textures_uri_prefix: Option<String>,

        /// If set, write the armor materials table + zone aggregation to this
        /// JSON path (same content as `armor --json`).
        #[arg(long)]
        armor_json: Option<PathBuf>,

        /// If set, write the per-ship ballistics manifest to this JSON path
        /// (same content as `ammo --json`).
        #[arg(long)]
        ammo_json: Option<PathBuf>,

        /// Hull upgrade used for the ammo `ranges` section ONLY (decoupled from
        /// `--hull`, which selects the GLB + armor hull). Same semantics as
        /// `ammo --hull`. Defaults to the first hull by sorted name.
        #[arg(long)]
        ammo_hull: Option<String>,
    },
    /// Parse and inspect an assets.bin (PrototypeDatabase) file
    AssetsBin {
        /// Path to the assets.bin file (VFS path by default, disk path with --no-vfs)
        file: PathBuf,

        /// Filter path entries by name substring
        #[clap(long)]
        filter: Option<String>,

        /// Maximum number of path entries to display
        #[clap(long, default_value = "50")]
        max_paths: usize,

        /// Resolve a path suffix to its prototype location and print record info
        #[clap(long)]
        resolve: Option<String>,

        /// Parse and display a VisualPrototype by path suffix
        #[clap(long)]
        parse_visual: Option<String>,

        /// Parse and display a MaterialPrototype by path suffix
        #[clap(long)]
        parse_material: Option<String>,

        /// Read file from disk instead of VFS
        #[clap(long)]
        no_vfs: bool,
    },
    /// Dump UV coordinate statistics for hull meshes of a ship
    DumpUvs {
        /// Ship name
        name: String,

        /// Hull upgrade to use
        #[arg(long)]
        hull: Option<String>,
    },

    /// Walk a directory of WG-pack DDS files and emit glTF-conformant
    /// siblings alongside non-conformant files:
    ///
    ///   `<stem>_n.dd?`  → `<stem>_normal.dd?` + `<stem>_nbmask.dd?`
    ///   `<stem>_mg.dd?` → `<stem>_mr.dd?`
    ///
    /// Use case: player-authored content-SDK skin packs ship raw WG-pack
    /// `_n` / `_mg` channel layouts that don't go through the toolkit's
    /// VFS-extract pipeline (and therefore miss the implicit Phase B
    /// swizzle that `--raw-dds-dir` runs on `export-ship` /
    /// `export-model`). This subcommand exposes the same swizzle pass
    /// for arbitrary directories.
    ///
    /// Idempotent: existing siblings are skipped. Other DDS files
    /// (`_a`, `_ao`, decorative atlases) are untouched.
    SwizzleDir {
        /// Input directory containing WG-pack DDS files.
        #[arg(long)]
        input: PathBuf,

        /// Output directory for the conformant siblings. Defaults to
        /// `<input>` (in-place; siblings land beside the originals).
        #[arg(long)]
        out_dir: Option<PathBuf>,

        /// Walk subdirectories. Without this only the top-level dir is
        /// scanned. Recursive output mirrors the input tree under
        /// `--out-dir` when provided.
        #[arg(long)]
        recursive: bool,
    },
    /// DIAGNOSTIC: dump local + composed-world transforms for a list of
    /// bone names from a `.visual` prototype. Used to verify the
    /// rest-pose offsets that skel_ext consumers must compose.
    ///
    /// Resolves the .visual sibling of the supplied .geometry path
    /// (replacing the trailing `.geometry` extension).
    DumpBones {
        /// Path to a `.geometry` file in the VFS (the .visual sibling
        /// is auto-derived). Example:
        /// `content/gameplay/usa/gun/main/AGM034_16in50_Mk7/AGM034_16in50_Mk7.geometry`
        file: PathBuf,

        /// Bone names to dump. Defaults to a curated list:
        /// "Scene Root", "Root", "Rotate_Y", "Rotate_Y_BlendBone",
        /// "Rotate_X". Multiple --bone flags accepted.
        #[arg(long)]
        bone: Vec<String>,

        /// Print every node in the visual instead of just --bone matches.
        #[arg(long)]
        all: bool,

        /// Write a structured JSON dump of every node to this path
        /// (implies --all). Schema `wows_visual_bones/v1` — consumed
        /// by the pipeline's turret_autorig replacement (no legacy
        /// gamemodels3d.com GLB needed). Suppresses the human-readable
        /// stdout printout when set.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Print a machine-readable description of this `wowsunpack` build:
    /// package version, release tag, git commit, supported contract
    /// versions, feature flags, and JSON schema IDs.
    ///
    /// Downstream pipeline tooling uses this to fail closed when a
    /// required feature is missing. Output is always JSON; the `--json`
    /// flag is accepted for parity with other subcommands and as a
    /// forward-compatible toggle for a future plain-text mode.
    ///
    /// Does not require a game directory or VFS.
    Capabilities {
        /// Emit JSON (the only currently supported output mode).
        #[clap(long)]
        json: bool,
    },
}

#[derive(Debug, Clone, Eq, PartialEq, ValueEnum)]
enum MetadataFormat {
    Plain,
    Json,
    Csv,
}

/// CLI mirror of `wowsunpack::export::ship::AccessoryMode`.
///
/// Kept as its own type so clap derives `--accessories embed|main-only|exclude`
/// with the exact group-filter semantics documented in the library enum.
#[derive(Debug, Clone, Copy, Eq, PartialEq, ValueEnum)]
enum CliAccessoryMode {
    /// Embed every accessory mount (Main Battery + Secondary + AA + ...)
    /// directly in the ship GLB. Default.
    Embed,
    /// Keep only Main Battery mounts embedded. Use when main turrets are
    /// rigged per-ship and everything else comes from a shared library.
    MainOnly,
    /// Emit only hull parts (and their armor) — no accessory meshes.
    Exclude,
}

impl From<CliAccessoryMode> for wowsunpack::export::ship::AccessoryMode {
    fn from(m: CliAccessoryMode) -> Self {
        use wowsunpack::export::ship::AccessoryMode;
        match m {
            CliAccessoryMode::Embed => AccessoryMode::Embed,
            CliAccessoryMode::MainOnly => AccessoryMode::MainOnly,
            CliAccessoryMode::Exclude => AccessoryMode::Exclude,
        }
    }
}

fn load_idx_file(path: PathBuf) -> Result<idx::IdxFile, Report> {
    let file_data = std::fs::read(&path).context("Failed to read idx file")?;
    Ok(idx::parse(&file_data)?)
}

/// Read file data from disk (if `no_vfs`) or from the VFS.
fn read_file_data(path: &Path, no_vfs: bool, vfs: Option<&VfsPath>) -> Result<Vec<u8>, Report> {
    if no_vfs {
        return Ok(std::fs::read(path).context("Failed to read file from disk")?);
    }

    let Some(vfs) = vfs else {
        bail!(
            "No VFS available. Use --game-dir to specify a game install, \
             or --no-vfs to read from disk."
        );
    };

    let vfs_path = path.to_string_lossy().replace('\\', "/");
    let mut data = Vec::new();
    vfs.join(&vfs_path)
        .context("VFS path error")?
        .open_file()
        .context_with(|| format!("File not found in VFS: '{vfs_path}'"))?
        .read_to_end(&mut data)?;
    Ok(data)
}

/// Add entries from an AssetsBinVfs to the IDX file tree so list/extract can see them.
fn add_vfs_entries_to_file_tree(
    assets_vfs: &AssetsBinVfs,
    file_tree: &mut HashMap<String, VfsEntry>,
) -> HashSet<String> {
    let mut assets_bin_paths = HashSet::new();

    // Add directory entries (skip root "/").
    for dir_path in assets_vfs.dirs() {
        if dir_path != "/" {
            let path = dir_path.to_string();
            assets_bin_paths.insert(path.clone());
            file_tree.entry(path).or_insert(VfsEntry::Directory);
        }
    }

    // Add file entries with stub FileInfo/Volume.
    let stub_volume = idx::Volume { volume_id: 0, filename: String::new() };
    for (file_path, size) in assets_vfs.files() {
        let path = file_path.to_string();
        assets_bin_paths.insert(path.clone());
        file_tree.entry(path).or_insert(VfsEntry::File {
            file_info: idx::FileInfo {
                resource_id: 0,
                volume_id: 0,
                offset: 0,
                compression_info: 0,
                size: size as u32,
                crc32: 0,
                unpacked_size: size as u32,
                padding: 0,
            },
            volume: stub_volume.clone(),
        });
    }

    assets_bin_paths
}

fn run_with_args(mut args: Args) -> Result<(), Report> {
    let mut game_dir = PathBuf::from(std::env::args().next().expect("failed to get first arg"))
        .parent()
        .expect("failed to get executable parent dir")
        .to_owned();

    if let Some(game_dir_arg) = args.game_dir.take() {
        game_dir = game_dir_arg;
    }

    let mut game_version = None;

    // Try to set up VFS from game directory / idx files. This is best-effort:
    // if no game dir is provided and no idx files exist, vfs will be None.
    let mut vfs: Option<VfsPath> = None;
    let mut file_tree = HashMap::new();
    let mut assets_bin_paths = HashSet::new();
    let mut record_hashes: HashMap<String, (RecordHash, PrototypeType)> = HashMap::new();

    if args.idx_files.is_empty() {
        let bin_dir = game_dir.join("bin");
        if game_dir.join("WorldOfWarships.exe").exists() {
            let paths = fs::read_dir(&bin_dir).ok();
            if let Some(paths) = paths {
                for path in paths {
                    let Ok(path) = path else { continue };
                    if path.file_type().map(|t| t.is_dir()).unwrap_or(false)
                        && let Ok(version) = path.file_name().to_str().unwrap().parse::<u64>()
                    {
                        match game_version {
                            Some(other_version) => {
                                if other_version < version {
                                    game_version = Some(version);
                                }
                            }
                            None => game_version = Some(version),
                        }
                    }
                }
            }

            if let Some(latest_version) = game_version {
                let latest_version_str = format!("{latest_version}");
                let idx_path = bin_dir.join(latest_version_str.as_str()).join("idx");
                if idx_path.exists() {
                    args.idx_files.push(idx_path);
                }
            }
        }
    }

    if !args.idx_files.is_empty() {
        let resources = Mutex::new(Vec::new());
        let mut paths = Vec::with_capacity(args.idx_files.len());

        for path in args.idx_files {
            if path.is_dir() {
                if let Some(parent) = path.parent()
                    && let Some(stem) = parent.file_stem().and_then(|stem| stem.to_str())
                    && let Some(version) = stem.parse::<u64>().ok()
                {
                    game_version = Some(version);
                }

                for path in fs::read_dir(path)? {
                    let path = path?;
                    if path.file_type()?.is_file() {
                        paths.push(path.path());
                    }
                }
            } else {
                paths.push(path);
            }
        }

        let packages_dir =
            args.pkg_dir.or_else(|| Some(paths[0].parent()?.parent()?.parent()?.parent()?.join("res_packages")));

        paths.into_par_iter().try_for_each(|path| {
            resources.lock().unwrap().push(load_idx_file(path)?);

            Ok::<(), Report>(())
        })?;

        let idx_files = resources.into_inner().unwrap();
        file_tree = idx::build_file_tree(&idx_files);

        // Build VFS for commands that need to read file contents
        if let Some(pkg_dir) = packages_dir.as_ref() {
            let pkg_source = MmapPkgSource::new(pkg_dir);
            let idx_vfs = IdxVfs::new(pkg_source, &idx_files);
            let pkg_vfs = VfsPath::new(idx_vfs);

            // Try to load assets.bin from the PKG VFS and overlay it.
            let mut assets_bin_data = Vec::new();
            let assets_loaded = pkg_vfs
                .join("content/assets.bin")
                .and_then(|p| p.open_file())
                .and_then(|mut f| {
                    f.read_to_end(&mut assets_bin_data)?;
                    Ok(())
                })
                .is_ok();

            if assets_loaded {
                match AssetsBinVfs::new(assets_bin_data) {
                    Ok(assets_vfs) => {
                        // Add assets.bin entries to the file_tree so list/extract can find them.
                        assets_bin_paths = add_vfs_entries_to_file_tree(&assets_vfs, &mut file_tree);

                        if wowsunpack::data::deps::is_enabled() {
                            let _ = DEPS_PROTOTYPE_PATHS.set(assets_vfs.prototype_paths());
                        }
                        if matches!(args.command, Commands::Metadata { content_hashes: true, .. }) {
                            record_hashes = compute_record_hashes(&assets_vfs);
                        }

                        let assets_layer = VfsPath::new(assets_vfs);
                        let overlay = OverlayFS::new(&[assets_layer, pkg_vfs]);
                        vfs = Some(VfsPath::new(overlay));
                    }
                    Err(e) => {
                        eprintln!("Warning: failed to parse assets.bin for overlay VFS: {e}");
                        vfs = Some(pkg_vfs);
                    }
                }
            } else {
                vfs = Some(pkg_vfs);
            }
        }
    }

    if let Some(version) = game_version {
        let _ = DEPS_GAME_VERSION.set(version);
    }

    match args.command {
        Commands::Extract { assets, flatten, files, out_dir, strip_prefix } => {
            let Some(vfs) = &vfs else {
                bail!("Package file loader is unavailable. Check that the pkg_dir exists.");
            };

            let globs = files
                .iter()
                .map(|file_name| glob::Pattern::new(file_name).expect("invalid glob pattern"))
                .collect::<Vec<_>>();

            let files_written = AtomicUsize::new(0);

            // Collect matching entries
            let matching: Vec<(&str, &VfsEntry)> = file_tree
                .iter()
                .filter(|(path, entry)| {
                    // When --assets is set, only include files from assets.bin.
                    if assets && !assets_bin_paths.contains(path.as_str()) {
                        return false;
                    }
                    let path_str = path.as_str();
                    let mut matches = false;
                    for glob in &globs {
                        if glob.matches(path_str) {
                            matches = true;
                            break;
                        }
                    }
                    if !matches {
                        return false;
                    }
                    // Skip directories when flattening
                    if flatten && matches!(entry, VfsEntry::Directory) {
                        return false;
                    }
                    true
                })
                .map(|(p, e)| (p.as_str(), e))
                .collect();

            for (path, entry) in &matching {
                match entry {
                    VfsEntry::File { .. } => {
                        let mut file_data = Vec::new();
                        vfs.join(path)
                            .context("VFS path error")?
                            .open_file()
                            .context_with(|| format!("Failed to open {path}"))?
                            .read_to_end(&mut file_data)?;

                        let out_path = if flatten {
                            let file_name = path.rsplit('/').next().unwrap_or(path);
                            out_dir.join(file_name)
                        } else if strip_prefix {
                            // Strip the matched prefix, keep only the last component
                            let file_name = path.rsplit('/').next().unwrap_or(path);
                            out_dir.join(file_name)
                        } else {
                            out_dir.join(path.trim_start_matches('/').replace('/', std::path::MAIN_SEPARATOR_STR))
                        };

                        if let Some(parent) = out_path.parent() {
                            fs::create_dir_all(parent)?;
                        }
                        fs::write(&out_path, &file_data)?;
                        files_written.fetch_add(1, Ordering::Relaxed);
                    }
                    VfsEntry::Directory => {
                        // For directories, extract all children recursively
                        let prefix = if path.is_empty() { String::new() } else { format!("{}/", path) };

                        for (child_path, child_entry) in &file_tree {
                            if !child_path.starts_with(&prefix) {
                                continue;
                            }
                            if matches!(child_entry, VfsEntry::Directory) {
                                continue;
                            }

                            let mut file_data = Vec::new();
                            vfs.join(child_path.as_str())
                                .context("VFS path error")?
                                .open_file()
                                .context_with(|| format!("Failed to open {child_path}"))?
                                .read_to_end(&mut file_data)?;

                            let relative = if strip_prefix {
                                // Strip the matched part
                                child_path.strip_prefix(&prefix).unwrap_or(child_path.as_str())
                            } else {
                                child_path.as_str()
                            };

                            let out_path = out_dir
                                .join(relative.trim_start_matches('/').replace('/', std::path::MAIN_SEPARATOR_STR));
                            if let Some(parent) = out_path.parent() {
                                fs::create_dir_all(parent)?;
                            }
                            fs::write(&out_path, &file_data)?;
                            files_written.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            println!("Wrote {} files", files_written.load(Ordering::Relaxed));
        }
        Commands::Metadata { format, out_file, content_hashes } => {
            let mut data = serialization::tree_to_serialized_files(&file_tree);
            if content_hashes {
                if !matches!(format, MetadataFormat::Json) {
                    bail!("--content-hashes needs --format json");
                }
                for file in data.iter_mut() {
                    if file.is_directory() {
                        continue;
                    }
                    if let Some((hash, proto_type)) = record_hashes.get(file.path()) {
                        file.source = Some("assets_bin");
                        file.prototype_type = Some(proto_type.name());
                        file.content_hash = Some(hash.hex());
                        file.hash_kind = Some(hash.kind.name());
                    } else if assets_bin_paths.contains(file.path()) {
                        file.source = Some("assets_bin");
                    } else {
                        file.source = Some("pkg");
                    }
                }
            }
            let out_file =
                if out_file.to_str().unwrap() != "-" { Some(BufWriter::new(File::create(out_file)?)) } else { None };
            // TODO: use dynamic dispatch with Box<T>
            match format {
                MetadataFormat::Json => {
                    if let Some(out_file) = out_file {
                        serde_json::to_writer(out_file, &data)?;
                    } else {
                        let stdout = stdout().lock();

                        serde_json::to_writer(stdout, &data)?;
                    }
                }
                MetadataFormat::Csv => {
                    if let Some(out_file) = out_file {
                        let mut writer = csv::Writer::from_writer(out_file);

                        for record in data {
                            writer.serialize(record)?;
                        }
                    } else {
                        let mut writer = csv::Writer::from_writer(stdout().lock());

                        for record in data {
                            writer.serialize(record)?;
                        }
                    };
                }
                MetadataFormat::Plain => {
                    if let Some(out_file) = out_file {
                        let mut writer = out_file;

                        for record in data {
                            writeln!(&mut writer, "{}", record.path())?;
                        }
                    } else {
                        let mut writer = stdout().lock();

                        for record in data {
                            writeln!(&mut writer, "{}", record.path())?;
                        }
                    };
                }
            };
        }
        Commands::GameParams { out_file, ugly, id, print_ids: ids, full, entity_hashes } => {
            let Some(vfs) = &vfs else {
                bail!("Package file loader is unavailable. Check that the pkg_dir exists.");
            };

            let pickle = load_game_params(vfs)?;

            if let Some(hashes_out) = entity_hashes {
                let count = write_gameparams_entity_hashes(&pickle, &hashes_out, game_version)?;
                println!("GameParams entity hashes ({count}) written to {hashes_out:?}");
                return Ok(());
            }

            fn print_ids(params_dict: &BTreeMap<pickled::HashableValue, pickled::Value>) {
                for key in params_dict.keys() {
                    if let HashableValue::String(s) = key {
                        let s = s.inner();
                        if s.is_empty() {
                            println!("(empty string)");
                        } else {
                            println!("{s}");
                        }
                    } else {
                        println!("Non-string Key: {key:?}")
                    }
                }
            }

            let params_dict = if !full {
                match pickle {
                    pickled::Value::Dict(params_dict) => {
                        if ids {
                            print_ids(&params_dict.inner());
                            return Ok(());
                        }

                        let params_dict = params_dict.inner();
                        let Some(dict) = params_dict.get(&HashableValue::String(id.clone().into())) else {
                            bail!("Could not find GameParams ID {id:?}");
                        };

                        dict.clone()
                    }
                    pickled::Value::Tuple(params_tuple) => {
                        if ids {
                            println!("GameParams format does not have IDs");

                            return Ok(());
                        }
                        params_tuple.inner().first().expect("params_list has no items?").clone()
                    }
                    pickled::Value::List(params_list) => {
                        if ids {
                            println!("GameParams format does not have IDs");

                            return Ok(());
                        }
                        params_list.inner().first().expect("params_list has no items?").clone()
                    }
                    _ => {
                        panic!("Unexpected GameParams root element type");
                    }
                }
            } else {
                pickle
            };

            let writer = BufWriter::new(File::create(&out_file)?);
            if ugly {
                let mut serializer = serde_json::Serializer::new(writer);
                params_dict.serialize(&mut serializer)?;
            } else {
                let mut serializer = serde_json::Serializer::pretty(writer);
                params_dict.serialize(&mut serializer)?;
            }

            println!("GameParams written to {out_file:?}");
        }
        Commands::List { assets, dir } => {
            for (path, entry) in &file_tree {
                let matches = dir.as_ref().map(|dir| path.starts_with(dir.as_str())).unwrap_or(true);
                if !matches {
                    continue;
                }

                let from_assets_bin = assets_bin_paths.contains(path.as_str());
                if assets && !from_assets_bin {
                    continue;
                }
                match entry {
                    VfsEntry::File { file_info, .. } => {
                        let tag = if from_assets_bin { "A" } else { "F" };
                        println!("({tag}) {} {} bytes", path, file_info.unpacked_size);
                    }
                    VfsEntry::Directory => {
                        let tag = if from_assets_bin { "A" } else { "D" };
                        println!("({tag}) {path}");
                    }
                }
            }
        }
        Commands::Grep { assets, pattern, path } => {
            let Some(vfs) = &vfs else {
                bail!("Package file loader is unavailable. Check that the pkg_dir exists.");
            };

            let regex = regex::bytes::Regex::new(pattern.as_str())?;

            let glob = path.map(|glob| glob::Pattern::new(glob.as_str()).expect("invalid glob pattern"));

            let files: Vec<(&String, &VfsEntry)> = file_tree
                .iter()
                .filter(|(path, _)| if assets { assets_bin_paths.contains(path.as_str()) } else { true })
                .collect();

            let buffer = ThreadLocal::<RefCell<Vec<u8>>>::new();

            let bar = ProgressBar::new(files.len() as u64);

            files.into_par_iter().progress_with(bar.clone()).for_each(|(path, entry)| {
                if let Some(glob) = &glob
                    && !glob.matches(path.as_str())
                {
                    return;
                }

                if matches!(entry, VfsEntry::Directory) {
                    return;
                }

                let file_info = match entry {
                    VfsEntry::File { file_info, .. } => file_info,
                    _ => return,
                };

                let buffer = buffer.get_or_default();
                let mut buffer = buffer.borrow_mut();

                buffer.clear();

                let bytes_needed = (file_info.unpacked_size as usize).saturating_sub(buffer.capacity());
                if bytes_needed > 0 {
                    buffer.reserve(bytes_needed);
                }

                let Ok(mut file) = vfs.join(path.as_str()).and_then(|p| p.open_file()) else {
                    return;
                };

                if file.read_to_end(&mut buffer).is_err() {
                    return;
                }

                if let Some(matched) = regex.find(buffer.as_slice()) {
                    if let Ok(data) = std::str::from_utf8(matched.as_bytes()) {
                        bar.println(format!("{path} matched: {data}"));
                    } else {
                        bar.println(format!("{path} matched"));
                    }
                }

                // Avoid retaining huge allocations from large files (e.g. GameParams).
                const MAX_RETAINED: usize = 4 * 1024 * 1024;
                if buffer.capacity() > MAX_RETAINED {
                    *buffer = Vec::new();
                }
            });
        }
        Commands::DiffDump { out_dir } => {
            let Some(vfs) = &vfs else {
                bail!("Package file loader is unavailable. Check that the pkg_dir exists.");
            };

            let game_version = game_version.expect("could not determine latest game version");
            std::fs::write(out_dir.join("version.txt"), game_version.to_string())?;

            let file_info_path = out_dir.join("pkg_files");

            // Dump file info
            for file in serialization::tree_to_serialized_files(&file_tree) {
                let file_path_on_disk = file_info_path.join(file.path().replace('/', std::path::MAIN_SEPARATOR_STR));
                let mut dest = file_path_on_disk;
                let mut new_name = dest.file_name().expect("file has no name?").to_os_string();
                new_name.push(".txt");
                dest.set_file_name(new_name);

                if file.is_directory() {
                    continue;
                }

                std::fs::create_dir_all(dest.parent().expect("file has no parent?"))
                    .expect("failed to create parent dir");

                let out_file =
                    BufWriter::new(std::fs::File::create(dest).expect("failed to create file metadata file"));
                serde_json::to_writer_pretty(out_file, &file).expect("failed to serialize file metadata");
            }

            let game_params_path = out_dir.join("game_params");

            // Dump params info
            let pickle = load_game_params(vfs)?;

            // Dump the base params first
            let base_path = game_params_path.join("base");

            let handle_params_from_listish = |params: &pickled::Value| -> Result<(), Report> {
                let Some(params) = value_to_dict(params.clone()) else {
                    bail!("Params are not a dictionary");
                };

                for (key, value) in params.iter() {
                    let key_str: std::borrow::Cow<'_, str> = key.to_string_key().expect("key is not stringable");

                    dump_param(&key_str, value, base_path.to_owned());
                }

                Ok(())
            };

            match pickle {
                pickled::Value::Dict(params_dict) => {
                    let params_dict = params_dict.inner();

                    let base_data = params_dict
                        .get(&HashableValue::String("".to_string().into()))
                        .expect("failed to find base GameParams");

                    let base_data = value_to_dict(base_data.clone()).expect("params are not a dictionary");

                    for (key, value) in base_data.iter() {
                        let key = key.to_string_key().expect("key is not stringable");

                        dump_param(key.as_ref(), value, base_path.to_owned());
                    }

                    for (region, params) in params_dict
                        .iter()
                        .filter(|(key, _value)| key.string_ref().map(|s| !s.inner().is_empty()).unwrap_or_default())
                    {
                        let Some(params) = value_to_dict(params.clone()) else {
                            continue;
                        };

                        let region_key = region.to_string_key().expect("could not convert region to string");
                        let region_path = game_params_path.join(region_key.as_ref());

                        for (key, value) in params.iter() {
                            let key_str = key.to_string_key().expect("key is not stringable");

                            dump_param(&key_str, value, region_path.to_owned());
                        }
                    }
                }
                pickled::Value::Tuple(params_tuple) => {
                    handle_params_from_listish(
                        params_tuple.inner().first().expect("params tuple does not have any items?"),
                    )?;
                }
                pickled::Value::List(params_list) => {
                    let params = params_list.inner();
                    let params = params.first().expect("params list does not have any items?");

                    handle_params_from_listish(params)?;
                }
                _ => {
                    panic!("Unexpected GameParams root element type");
                }
            };
        }
        Commands::Geometry { file, decode, collision_json, no_vfs } => {
            let file_data = read_file_data(&file, no_vfs, vfs.as_ref())?;
            run_geometry(&file_data, &file.to_string_lossy(), decode, collision_json.as_deref())?;
        }
        Commands::ExportModel {
            file,
            output,
            lod,
            no_textures,
            damaged,
            all_render_sets,
            lod_chain,
            textures_dir,
            textures_uri_prefix,
            raw_dds_dir,
            material_mappings_json,
            skel_ext_candidates_json,
            visual_json,
            list_textures,
            bake_legacy_pbs,
            emit_hardpoints,
            bake_skin_mirror,
            collision_hitbox_groups,
            no_vfs,
        } => {
            run_export_model(&ExportModelParams {
                file: &file,
                output: &output,
                lod,
                no_textures,
                damaged,
                all_render_sets,
                lod_chain,
                textures_dir: textures_dir.as_deref(),
                textures_uri_prefix: textures_uri_prefix.as_deref(),
                raw_dds_dir: raw_dds_dir.as_deref(),
                material_mappings_json: material_mappings_json.as_deref(),
                skel_ext_candidates_json: skel_ext_candidates_json.as_deref(),
                visual_json: visual_json.as_deref(),
                list_textures,
                bake_legacy_pbs,
                emit_hardpoints,
                bake_skin_mirror,
                collision_hitbox_groups,
                no_vfs,
                vfs: vfs.as_ref(),
            })?;
        }
        Commands::BatchExportModel { manifest, keep_going } => {
            let Some(vfs) = vfs.as_ref() else {
                bail!("VFS required for batch-export-model. Use --game-dir to specify a game install.");
            };
            run_batch_export_model(&manifest, keep_going, vfs)?;
        }
        Commands::ExportShip {
            name,
            output,
            lod,
            list_upgrades,
            hull,
            no_textures,
            damaged,
            all_render_sets,
            accessories,
            placements_json,
            skel_ext_candidates_json,
            textures_dir,
            textures_uri_prefix,
            raw_dds_dir,
            material_mappings_json,
            list_textures,
            debug,
        } => {
            let Some(vfs) = &vfs else {
                bail!("VFS required for export-ship. Use --game-dir to specify a game install.");
            };

            run_export_ship(
                vfs,
                &name,
                &output,
                lod,
                &game_dir,
                game_version,
                list_upgrades,
                hull.as_deref(),
                no_textures,
                damaged,
                all_render_sets,
                accessories.into(),
                placements_json.as_deref(),
                skel_ext_candidates_json.as_deref(),
                textures_dir.as_deref(),
                textures_uri_prefix.as_deref(),
                raw_dds_dir.as_deref(),
                material_mappings_json.as_deref(),
                list_textures,
                debug,
            )?;
        }
        Commands::ExportMap {
            space_dir,
            output,
            lod,
            no_vfs,
            terrain_step,
            no_terrain,
            no_water,
            no_vegetation,
            vegetation_density,
            no_textures,
            max_texture_size,
            lightmap_density,
            collision_manifest_json,
        } => {
            run_export_map(
                &space_dir,
                &output,
                lod,
                no_vfs,
                vfs.as_ref(),
                terrain_step,
                no_terrain,
                no_water,
                no_vegetation,
                vegetation_density,
                no_textures,
                max_texture_size,
                lightmap_density,
                collision_manifest_json.as_deref(),
            )?;
        }
        Commands::ExportDecals { space_dir, out_dir } => {
            let Some(vfs) = &vfs else {
                bail!("VFS required for decal export. Use --game-dir to specify a game install.");
            };

            run_export_decals(&space_dir, &out_dir, vfs)?;
        }
        Commands::Armor { name, vehicle, hull, json } => {
            let Some(vfs) = &vfs else {
                bail!("VFS required for armor inspection. Use --game-dir to specify a game install.");
            };

            run_armor(vfs, &name, &game_dir, game_version, hull.as_deref(), json.as_deref(), vehicle.as_deref())?;
        }
        Commands::Ammo { name, vehicle, hull, json } => {
            let Some(vfs) = &vfs else {
                bail!("VFS required for ammo inspection. Use --game-dir to specify a game install.");
            };

            run_ammo(vfs, &name, &game_dir, game_version, hull.as_deref(), json.as_deref(), vehicle.as_deref())?;
        }
        Commands::IngestShip {
            name,
            output,
            lod,
            hull,
            no_textures,
            all_render_sets,
            accessories,
            placements_json,
            skel_ext_candidates_json,
            material_mappings_json,
            raw_dds_dir,
            textures_dir,
            textures_uri_prefix,
            armor_json,
            ammo_json,
            ammo_hull,
            vehicle,
        } => {
            let Some(vfs) = &vfs else {
                bail!("VFS required for ingest-ship. Use --game-dir to specify a game install.");
            };

            run_ingest_ship(
                vfs,
                &name,
                &output,
                lod,
                &game_dir,
                game_version,
                hull.as_deref(),
                no_textures,
                all_render_sets,
                accessories.into(),
                placements_json.as_deref(),
                skel_ext_candidates_json.as_deref(),
                material_mappings_json.as_deref(),
                raw_dds_dir.as_deref(),
                textures_dir.as_deref(),
                textures_uri_prefix.as_deref(),
                armor_json.as_deref(),
                ammo_json.as_deref(),
                ammo_hull.as_deref(),
                vehicle.as_deref(),
            )?;
        }
        Commands::DumpUvs { name, hull } => {
            let Some(vfs) = &vfs else {
                bail!("VFS required. Use --game-dir to specify a game install.");
            };
            run_dump_uvs(vfs, &name, &game_dir, game_version, hull.as_deref())?;
        }
        Commands::AssetsBin { file, filter, max_paths, resolve, parse_visual, parse_material, no_vfs } => {
            let file_data = read_file_data(&file, no_vfs, vfs.as_ref())?;
            run_assets_bin(
                &file_data,
                &file.to_string_lossy(),
                filter.as_deref(),
                max_paths,
                resolve.as_deref(),
                parse_visual.as_deref(),
                parse_material.as_deref(),
            )?;
        }
        Commands::DumpBones { file, bone, all, json } => {
            let Some(vfs) = &vfs else {
                bail!("VFS required for dump-bones. Use --game-dir to specify a game install.");
            };
            run_dump_bones(vfs, &file, &bone, all, json.as_deref())?;
        }
        Commands::SwizzleDir { input, out_dir, recursive } => {
            // No VFS required — this is a pure on-disk transformation.
            if !input.is_dir() {
                bail!("input path is not a directory: {}", input.display());
            }
            let result = if recursive {
                wowsunpack::export::texture::swizzle_dir_recursive(&input, out_dir.as_deref())
            } else {
                wowsunpack::export::texture::swizzle_dir(&input, out_dir.as_deref())
            };
            match result {
                Ok((processed, written)) => {
                    println!(
                        "swizzle-dir: processed {processed} WG-pack source file(s), \
                         wrote {written} conformant sibling(s){}",
                        if let Some(o) = &out_dir { format!(" → {}", o.display()) } else { String::new() }
                    );
                }
                Err(e) => bail!("swizzle-dir failed: {e:?}"),
            }
        }
        Commands::Capabilities { .. } => {
            // Dispatched directly from `main()` before `run_with_args` is
            // called, so this branch is normally unreachable. Handle it
            // defensively anyway (e.g. if a future caller invokes
            // `run_with_args` with a pre-parsed Capabilities request).
            handle_capabilities()?;
        }
    }

    Ok(())
}

fn param_path(stem: &str, param: &pickled::Value, mut base: PathBuf) -> Option<PathBuf> {
    let value = param.dict_ref()?;
    let value = value.inner();
    let type_info = value.get(&HashableValue::String("typeinfo".to_string().into()))?;
    let type_info = type_info.dict_ref()?.inner();

    let (nation, species, typ) = (
        type_info.get(&HashableValue::String("nation".to_string().into()))?,
        type_info.get(&HashableValue::String("species".to_string().into()))?,
        type_info.get(&HashableValue::String("type".to_string().into()))?,
    );
    if let pickled::Value::String(typ) = typ {
        base = base.join(typ.inner().as_str());
    }
    if let pickled::Value::String(nation) = nation {
        base = base.join(nation.inner().as_str());
    }
    if let pickled::Value::String(species) = species {
        base = base.join(species.inner().as_str());
    }
    base = base.join(format!("{stem}.json"));

    Some(base)
}

fn dump_param(file_stem: &str, value: &pickled::Value, mut out_path: PathBuf) -> Option<()> {
    out_path = param_path(file_stem, value, out_path)?;

    // Dump this file
    let parent = out_path.parent().expect("no parent dir?");
    std::fs::create_dir_all(parent).expect("failed to create parent dir");

    let file = BufWriter::new(std::fs::File::create(out_path).expect("failed to create output file"));

    let mut serializer = serde_json::Serializer::pretty(file);
    value.serialize(&mut serializer).expect("failed to serialize data");

    None
}

fn value_to_dict(value: pickled::Value) -> Option<std::collections::BTreeMap<pickled::HashableValue, pickled::Value>> {
    match value {
        pickled::Value::Dict(d) => Some(d.into_raw_or_cloned()),
        pickled::Value::Object(o) => {
            let inner = o.inner();
            let dict_obj = inner.as_any().downcast_ref::<pickled::object::DictObject>()?;
            Some(dict_obj.state().clone())
        }
        _ => None,
    }
}

fn load_game_params(vfs: &VfsPath) -> Result<pickled::Value, Report> {
    let mut game_params_data: Vec<u8> = Vec::new();
    vfs.join("content/GameParams.data")
        .context("VFS path error")?
        .open_file()
        .context("Could not find GameParams.data in WoWs package")?
        .read_to_end(&mut game_params_data)
        .context("Failed to read GameParams")?;

    let pickle = game_params_to_pickle(game_params_data).context("Failed to deserialize GameParams")?;

    Ok(pickle)
}

fn run_geometry(file_data: &[u8], name: &str, decode: bool, collision_json: Option<&Path>) -> Result<(), Report> {
    use wowsunpack::models::geometry;

    let geom = geometry::parse_geometry(file_data)?;

    println!("=== .geometry file: {} ===", name);
    println!("File size: {} bytes", file_data.len());
    println!();

    println!("Vertices mappings: {}", geom.vertices_mapping.len());
    for (i, m) in geom.vertices_mapping.iter().enumerate() {
        println!(
            "  [{i}] id=0x{:08X} buf={} offset={} count={} texelDensity=0x{:04X}",
            m.mapping_id, m.merged_buffer_index, m.items_offset, m.items_count, m.packed_texel_density
        );
    }
    println!();

    println!("Indices mappings: {}", geom.indices_mapping.len());
    for (i, m) in geom.indices_mapping.iter().enumerate() {
        println!(
            "  [{i}] id=0x{:08X} buf={} offset={} count={} texelDensity=0x{:04X}",
            m.mapping_id, m.merged_buffer_index, m.items_offset, m.items_count, m.packed_texel_density
        );
    }
    println!();

    println!("Merged vertices: {}", geom.merged_vertices.len());
    for (i, v) in geom.merged_vertices.iter().enumerate() {
        let encoding = match &v.data {
            geometry::VertexData::Encoded { element_count, .. } => {
                format!("ENCD ({element_count} elements)")
            }
            geometry::VertexData::Raw(_) => "raw".to_string(),
        };
        println!(
            "  [{i}] format=\"{}\" size={} stride={} skinned={} bumped={} encoding={}",
            v.format_name, v.size_in_bytes, v.stride_in_bytes, v.is_skinned, v.is_bumped, encoding
        );

        if decode {
            match v.data.decode() {
                Ok(decoded) => println!("    -> decoded {} bytes of vertex data", decoded.len()),
                Err(e) => println!("    -> decode error: {e:?}"),
            }
        }
    }
    println!();

    println!("Merged indices: {}", geom.merged_indices.len());
    for (i, idx) in geom.merged_indices.iter().enumerate() {
        let encoding = match &idx.data {
            geometry::IndexData::Encoded { element_count, .. } => {
                format!("ENCD ({element_count} elements)")
            }
            geometry::IndexData::Raw(_) => "raw".to_string(),
        };
        println!("  [{i}] size={} indexSize={} encoding={}", idx.size_in_bytes, idx.index_size, encoding);

        if decode {
            match idx.data.decode() {
                Ok(decoded) => println!("    -> decoded {} bytes of index data", decoded.len()),
                Err(e) => println!("    -> decode error: {e:?}"),
            }
        }
    }
    println!();

    println!("Collision models: {}", geom.collision_models.len());
    for (i, cm) in geom.collision_models.iter().enumerate() {
        println!(
            "  [{i}] name=\"{}\" size={} cmData=[0x{:X},0x{:X}) relptr={}",
            cm.name,
            cm.size_in_bytes,
            cm.segment_offset,
            cm.segment_end_offset,
            cm.data_relptr
        );
        if decode {
            match geometry::parse_collision_model_data(cm.data) {
                Ok(parsed) => {
                    let stats = parsed.stats();
                    println!(
                        "    -> magic=0x{:08X} objects={} vertices={} edgePairs={} faces={} faceIndices={} debugFanTris={} nativeTriCandidates={} zeroFaces={} maxFaceIndices={}",
                        parsed.magic,
                        stats.object_count,
                        stats.vertex_count,
                        stats.edge_pair_count,
                        stats.face_count,
                        stats.face_index_count,
                        stats.debug_fan_triangle_count,
                        stats.native_postload_triangle_candidate_count,
                        stats.face_with_vertex_zero_count,
                        stats.max_face_index_count
                    );
                }
                Err(e) => println!("    -> cmData parse error: {e:?}"),
            }
        }
    }
    println!();

    println!("Armor models: {}", geom.armor_models.len());
    for (i, am) in geom.armor_models.iter().enumerate() {
        println!("  [{i}] name=\"{}\" triangles={}", am.name, am.triangles.len());
    }

    if let Some(path) = collision_json {
        write_collision_json(&geom, name, path)?;
        println!("Collision JSON written to {}", path.display());
    }

    Ok(())
}

fn write_collision_json(
    geom: &wowsunpack::models::geometry::MergedGeometry<'_>,
    source_name: &str,
    out_path: &Path,
) -> Result<(), Report> {
    use serde_json::json;
    use wowsunpack::models::geometry;

    let mut models = Vec::with_capacity(geom.collision_models.len());
    let mut parse_error_count = 0usize;

    for (model_index, model) in geom.collision_models.iter().enumerate() {
        let magic_at_start = model
            .data
            .get(0..4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("four-byte magic slice")));

        match geometry::parse_collision_model_data(model.data) {
            Ok(parsed) => {
                let stats = parsed.stats();
                let mut objects = Vec::with_capacity(parsed.objects.len());
                for (object_index, object) in parsed.objects.iter().enumerate() {
                    let mut faces = Vec::with_capacity(object.faces.len());
                    for (face_index, face) in object.faces.iter().enumerate() {
                        faces.push(json!({
                            "index": face_index,
                            "index_count": face.vertex_indices.len(),
                            "vertex_indices": &face.vertex_indices,
                            "edge_pair_indices": &face.edge_pair_indices,
                            "field_30": face.field_30,
                            "contains_vertex_zero": face.contains_vertex_zero(),
                            "native_postload_triangle_candidate": face.native_postload_triangle_candidate(),
                            "debug_fan_triangles": face.debug_fan_triangles(),
                        }));
                    }
                    objects.push(json!({
                        "index": object_index,
                        "vertex_count": object.vertices.len(),
                        "edge_pair_count": object.edge_pairs.len(),
                        "face_count": object.faces.len(),
                        "debug_fan_triangle_count": object
                            .faces
                            .iter()
                            .map(|face| face.debug_fan_triangle_count())
                            .sum::<usize>(),
                        "native_postload_triangle_candidate_count": object
                            .faces
                            .iter()
                            .map(|face| face.native_postload_triangle_count())
                            .sum::<usize>(),
                        "vertices": &object.vertices,
                        "edge_pairs": &object.edge_pairs,
                        "faces": faces,
                    }));
                }

                models.push(json!({
                    "index": model_index,
                    "name": model.name.as_str(),
                    "size_in_bytes": model.size_in_bytes,
                    "descriptor_offset": model.descriptor_offset,
                    "descriptor_offset_hex": format!("0x{:X}", model.descriptor_offset),
                    "cm_data_offset": model.segment_offset,
                    "cm_data_offset_hex": format!("0x{:X}", model.segment_offset),
                    "cm_data_end_offset": model.segment_end_offset,
                    "cm_data_end_offset_hex": format!("0x{:X}", model.segment_end_offset),
                    "cm_data_relptr": model.data_relptr,
                    "magic": parsed.magic,
                    "magic_hex": format!("0x{:08X}", parsed.magic),
                    "consumed_bytes": parsed.consumed_bytes,
                    "stats": {
                        "object_count": stats.object_count,
                        "vertex_count": stats.vertex_count,
                        "edge_pair_count": stats.edge_pair_count,
                        "face_count": stats.face_count,
                        "face_index_count": stats.face_index_count,
                        "face_with_vertex_zero_count": stats.face_with_vertex_zero_count,
                        "debug_fan_triangle_count": stats.debug_fan_triangle_count,
                        "native_postload_triangle_candidate_count": stats.native_postload_triangle_candidate_count,
                        "max_face_index_count": stats.max_face_index_count,
                    },
                    "objects": objects,
                }));
            }
            Err(error) => {
                parse_error_count += 1;
                models.push(json!({
                    "index": model_index,
                    "name": model.name.as_str(),
                    "size_in_bytes": model.size_in_bytes,
                    "descriptor_offset": model.descriptor_offset,
                    "descriptor_offset_hex": format!("0x{:X}", model.descriptor_offset),
                    "cm_data_offset": model.segment_offset,
                    "cm_data_offset_hex": format!("0x{:X}", model.segment_offset),
                    "cm_data_end_offset": model.segment_end_offset,
                    "cm_data_end_offset_hex": format!("0x{:X}", model.segment_end_offset),
                    "cm_data_relptr": model.data_relptr,
                    "magic": magic_at_start,
                    "magic_hex": magic_at_start.map(|magic| format!("0x{magic:08X}")),
                    "parse_error": error.to_string(),
                }));
            }
        }
    }

    let manifest = json!({
        "schema": "wows.geometry.collision_models.v1",
        "source": source_name,
        "collision_model_count": geom.collision_models.len(),
        "parse_error_count": parse_error_count,
        "notes": [
            "vertices, edge_pairs, and face loops are direct loader-level cmData records",
            "debug_fan_triangles triangulate each face loop as a simple fan for visualization",
            "native_postload_triangle_candidate mirrors the observed no-zero face condition in FUN_1403d9ea0",
            "this manifest does not prove movement, projectile, navigation, LOS, or broad-phase solver parity",
            "hit_locations face field_30 = (layer<<16)|material_id armor key, numerically matching GameParams hull.armor keys (verified LYB011 vs PCBA001 Building entry)"
        ],
        "models": models,
    });

    if out_path == Path::new("-") {
        serde_json::to_writer_pretty(stdout(), &manifest)?;
    } else {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(out_path)?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &manifest)?;
        writer.write_all(b"\n")?;
    }

    Ok(())
}

fn run_assets_bin(
    file_data: &[u8],
    name: &str,
    filter: Option<&str>,
    max_paths: usize,
    resolve: Option<&str>,
    parse_visual: Option<&str>,
    parse_material: Option<&str>,
) -> Result<(), Report> {
    use wowsunpack::models::assets_bin;
    use wowsunpack::models::material;
    use wowsunpack::models::visual;

    let db = assets_bin::parse_assets_bin(file_data)?;

    // If --resolve is given, do a targeted lookup instead of the full dump.
    if let Some(path_suffix) = resolve {
        let self_id_index = db.build_self_id_index();
        let (location, full_path) = db.resolve_path(path_suffix, &self_id_index)?;

        println!("Resolved: {full_path}");
        println!("  blob_index={}, record_index={}", location.blob_index, location.record_index);
        let blob = &db.databases[location.blob_index];
        println!(
            "  blob: magic=0x{:08X}, record_count={}, size={}",
            blob.prototype_magic, blob.record_count, blob.size
        );

        // Print the first 64 bytes of the record as hex
        let item_sizes: &[usize] = &[0x78, 0x70, 0x20, 0x28, 0x70, 0x10, 0x18, 0x10, 0x10, 0x10];
        if location.blob_index < item_sizes.len() {
            let item_size = item_sizes[location.blob_index];
            match db.get_prototype_data(location, item_size) {
                Ok(data) => {
                    let show_len = item_size.min(data.len()).min(128);
                    println!("  item_size=0x{item_size:X} ({item_size} bytes)");
                    println!("  record hex ({show_len} bytes):");
                    for row in 0..show_len.div_ceil(16) {
                        let start = row * 16;
                        let end = (start + 16).min(show_len);
                        let hex: String =
                            data[start..end].iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(" ");
                        println!("    +0x{start:02X}: {hex}");
                    }
                }
                Err(e) => println!("  error reading prototype data: {e}"),
            }
        }

        return Ok(());
    }

    // --parse-visual: resolve path, extract record, parse and print VisualPrototype
    if let Some(path_suffix) = parse_visual {
        let self_id_index = db.build_self_id_index();
        let (location, full_path) = db.resolve_path(path_suffix, &self_id_index)?;

        if location.blob_index != 1 {
            bail!("Path '{}' resolved to blob {} (not VisualPrototype blob 1)", path_suffix, location.blob_index);
        }

        let record_data =
            db.get_prototype_data(location, visual::VISUAL_ITEM_SIZE).context("Failed to get visual prototype data")?;

        let vp = visual::parse_visual(record_data).context("Failed to parse VisualPrototype")?;

        println!("=== VisualPrototype: {full_path} ===");
        println!("  blob_index={}, record_index={}", location.blob_index, location.record_index);
        vp.print_summary(&db);

        return Ok(());
    }

    // --parse-material: resolve path, extract record, parse and print MaterialPrototype
    if let Some(path_suffix) = parse_material {
        let self_id_index = db.build_self_id_index();
        let (location, full_path) = db.resolve_path(path_suffix, &self_id_index)?;

        if location.blob_index != material::MATERIAL_BLOB_INDEX {
            bail!(
                "Path '{}' resolved to blob {} (not MaterialPrototype blob {})",
                path_suffix,
                location.blob_index,
                material::MATERIAL_BLOB_INDEX
            );
        }

        let record_data = db
            .get_prototype_data(location, material::MATERIAL_ITEM_SIZE)
            .context("Failed to get material prototype data")?;

        let mat = material::parse_material(record_data).context("Failed to parse MaterialPrototype")?;

        let prop_names = material::build_property_name_table();
        println!("=== MaterialPrototype: {full_path} ===");
        println!("  blob_index={}, record_index={}", location.blob_index, location.record_index);
        mat.print_summary(&prop_names);

        return Ok(());
    }

    println!("=== assets.bin (PrototypeDatabase): {} ===", name);
    println!("File size: {} bytes", file_data.len());
    println!();

    println!("Header:");
    println!("  magic:        0x{:08X}", db.header.magic);
    println!("  version:      0x{:08X}", db.header.version);
    println!("  checksum:     0x{:08X}", db.header.checksum);
    println!("  architecture: 0x{:04X}", db.header.architecture);
    println!("  endianness:   0x{:04X}", db.header.endianness);
    println!();

    println!("Strings:");
    println!(
        "  offsetsMap: capacity={}, buckets={} bytes, values={} bytes",
        db.strings.offsets_map.capacity,
        db.strings.offsets_map.buckets.len(),
        db.strings.offsets_map.values.len()
    );
    println!("  string data: {} bytes", db.strings.string_data.len());
    // Show a few sample strings
    let mut sample_count = 0;
    let mut pos = 0;
    while pos < db.strings.string_data.len() && sample_count < 5 {
        if db.strings.string_data[pos] == 0 {
            pos += 1;
            continue;
        }
        if let Some(s) = db.strings.get_string(pos as u32)
            && !s.is_empty()
        {
            println!("    [offset={pos}] \"{s}\"");
            pos += s.len() + 1;
            sample_count += 1;
            continue;
        }
        pos += 1;
    }
    println!();

    println!("ResourceToPrototypeMap:");
    println!(
        "  capacity={}, buckets={} bytes, values={} bytes",
        db.resource_to_prototype_map.capacity,
        db.resource_to_prototype_map.buckets.len(),
        db.resource_to_prototype_map.values.len()
    );
    println!();

    println!("PathsStorage: {} entries", db.paths_storage.len());
    let mut shown = 0;
    for entry in &db.paths_storage {
        let matches = filter.map(|f| entry.name.contains(f)).unwrap_or(true);
        if !matches {
            continue;
        }
        println!("  selfId=0x{:016X} parentId=0x{:016X} name=\"{}\"", entry.self_id, entry.parent_id, entry.name);
        shown += 1;
        if shown >= max_paths {
            let remaining = if let Some(f) = filter {
                db.paths_storage.iter().filter(|e| e.name.contains(f)).count() - shown
            } else {
                db.paths_storage.len() - shown
            };
            if remaining > 0 {
                println!("  ... and {remaining} more (use --max-paths to show more)");
            }
            break;
        }
    }
    println!();

    println!("Databases: {} entries", db.databases.len());
    for (i, entry) in db.databases.iter().enumerate() {
        println!(
            "  [{i}] magic=0x{:08X} checksum=0x{:08X} records={} size={} bytes",
            entry.prototype_magic, entry.prototype_checksum, entry.record_count, entry.size
        );
    }

    Ok(())
}

struct ExportModelParams<'a> {
    file: &'a Path,
    output: &'a Path,
    lod: usize,
    no_textures: bool,
    damaged: bool,
    all_render_sets: bool,
    lod_chain: bool,
    textures_dir: Option<&'a Path>,
    textures_uri_prefix: Option<&'a str>,
    raw_dds_dir: Option<&'a Path>,
    material_mappings_json: Option<&'a Path>,
    skel_ext_candidates_json: Option<&'a Path>,
    visual_json: Option<&'a Path>,
    list_textures: bool,
    bake_legacy_pbs: bool,
    emit_hardpoints: bool,
    bake_skin_mirror: bool,
    collision_hitbox_groups: bool,
    no_vfs: bool,
    vfs: Option<&'a VfsPath>,
}

fn run_export_model(params: &ExportModelParams<'_>) -> Result<(), Report> {
    let ExportModelParams {
        file,
        output,
        lod,
        no_textures,
        damaged,
        all_render_sets,
        lod_chain,
        textures_dir,
        textures_uri_prefix,
        raw_dds_dir,
        material_mappings_json,
        skel_ext_candidates_json,
        visual_json,
        list_textures,
        bake_legacy_pbs,
        emit_hardpoints,
        bake_skin_mirror,
        collision_hitbox_groups,
        no_vfs,
        vfs,
    } = *params;
    use wowsunpack::models::assets_bin;

    // 1. Load assets.bin (if available via VFS). Stored in a locally-owned
    //    Vec<u8> so the PrototypeDatabase can borrow from it.
    let assets_bin_data: Option<Vec<u8>> = if let Some(vfs) = vfs { load_assets_bin(vfs).ok() } else { None };
    let db = assets_bin_data.as_deref().map(assets_bin::parse_assets_bin).transpose()?;

    export_one_model(
        file,
        output,
        lod,
        no_textures,
        damaged,
        all_render_sets,
        lod_chain,
        textures_dir,
        textures_uri_prefix,
        raw_dds_dir,
        material_mappings_json,
        skel_ext_candidates_json,
        visual_json,
        list_textures,
        bake_legacy_pbs,
        emit_hardpoints,
        bake_skin_mirror,
        collision_hitbox_groups,
        no_vfs,
        vfs,
        db.as_ref(),
        /* verbose: */ true,
    )
}

/// Read the full `content/assets.bin` blob out of the VFS into memory.
fn load_assets_bin(vfs: &VfsPath) -> Result<Vec<u8>, Report> {
    let mut buf = Vec::new();
    vfs.join("content/assets.bin")
        .context("VFS path error")?
        .open_file()
        .context("Could not find content/assets.bin in VFS")?
        .read_to_end(&mut buf)?;
    Ok(buf)
}

/// Inner export routine shared by the single-model and batch commands.
///
/// Takes a pre-parsed `PrototypeDatabase` so the caller can amortize the
/// assets.bin parse cost across many invocations.
#[allow(clippy::too_many_arguments)]
fn export_one_model(
    file: &Path,
    output: &Path,
    lod: usize,
    no_textures: bool,
    damaged: bool,
    all_render_sets: bool,
    lod_chain: bool,
    textures_dir: Option<&Path>,
    textures_uri_prefix: Option<&str>,
    raw_dds_dir: Option<&Path>,
    material_mappings_json: Option<&Path>,
    skel_ext_candidates_json: Option<&Path>,
    visual_json: Option<&Path>,
    list_textures: bool,
    bake_legacy_pbs: bool,
    emit_hardpoints: bool,
    bake_skin_mirror: bool,
    collision_hitbox_groups: bool,
    no_vfs: bool,
    vfs: Option<&VfsPath>,
    db: Option<&wowsunpack::models::assets_bin::PrototypeDatabase<'_>>,
    verbose: bool,
) -> Result<(), Report> {
    use wowsunpack::export::gltf_export;
    use wowsunpack::export::ship::build_texture_set;
    use wowsunpack::export::ship::collect_mfm_info;
    use wowsunpack::export::texture;
    use wowsunpack::models::geometry;
    use wowsunpack::models::visual;

    // 1. Load geometry file (from disk or VFS).
    let geom_data = read_file_data(file, no_vfs, vfs)?;
    let geom = geometry::parse_geometry(&geom_data).context("Failed to parse geometry")?;

    let file_str = file.to_string_lossy();
    if verbose {
        println!("Geometry: {file_str}");
        println!(
            "  {} vertex buffers, {} index buffers, {} vertices mappings, {} indices mappings",
            geom.merged_vertices.len(),
            geom.merged_indices.len(),
            geom.vertices_mapping.len(),
            geom.indices_mapping.len(),
        );
    }

    // 2. Try to find a matching .visual (requires VFS + assets.bin).
    //    Derive the visual suffix by replacing .geometry with .visual in the filename.
    let visual_suffix = file_str.strip_suffix(".geometry").map(|stem| format!("{stem}.visual"));

    let resolved_visual = if let (Some(db), Some(vis_suffix)) = (db, &visual_suffix) {
        let self_id_index = db.build_self_id_index();
        match db.resolve_path(vis_suffix, &self_id_index) {
            Ok((vis_location, vis_full_path)) if vis_location.blob_index == 1 => {
                let vis_data = db
                    .get_prototype_data(vis_location, visual::VISUAL_ITEM_SIZE)
                    .context("Failed to get visual prototype data")?;
                let vp = visual::parse_visual(vis_data).context("Failed to parse VisualPrototype")?;
                if verbose {
                    println!("Visual: {vis_full_path}");
                    println!(
                        "  {} render sets, {} LODs, {} nodes",
                        vp.render_sets.len(),
                        vp.lods.len(),
                        vp.nodes.name_ids.len()
                    );
                }
                Some(vp)
            }
            _ => None,
        }
    } else {
        None
    };

    // 3. If we have a visual, use the full export pipeline.
    if let (Some(vp), Some(db), Some(vfs)) = (&resolved_visual, db, vfs) {
        if list_textures {
            let mfm_infos = collect_mfm_info(vp, db);
            let stems: Vec<String> = mfm_infos.iter().map(|i| i.stem.clone()).collect();
            let schemes = texture::discover_texture_schemes(vfs, &stems);
            if schemes.is_empty() {
                println!("No camouflage textures found for this model.");
            } else {
                println!("Available camouflage schemes:");
                for scheme in &schemes {
                    println!("  {scheme}");
                }
            }
            return Ok(());
        }

        // DDS dump is a side effect of `build_texture_set`. Run the loader
        // if EITHER the caller wants textures in the GLB or they requested
        // a raw-DDS dump for Unity streaming. When only raw_dds_dir is set
        // (Unity-authoritative pipelines that skip PNG generation), we
        // still populate the TextureSet, then discard it so nothing lands
        // in the GLB.
        let load_textures = !no_textures || raw_dds_dir.is_some();
        let texture_set = if load_textures {
            let mfm_infos = collect_mfm_info(vp, db);
            let mut tex_set = build_texture_set(&mfm_infos, vfs, db, raw_dds_dir);
            if bake_legacy_pbs && !no_textures {
                wowsunpack::export::ship::bake_legacy_pbs_into_texture_set(&mut tex_set, &mfm_infos, db);
            }
            if no_textures { gltf_export::TextureSet::empty() } else { tex_set }
        } else {
            gltf_export::TextureSet::empty()
        };

        let mut tex_out = match textures_dir {
            Some(dir) => gltf_export::TextureOutput::external(dir, textures_uri_prefix.unwrap_or("textures/")),
            None => gltf_export::TextureOutput::Embedded,
        };
        if let Some(parent) = output.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let mut out_file = std::fs::File::create(output).context("Failed to create output file")?;

        // Per-mount splash hitboxes: the model's sibling `.splash` (if any)
        // carries named AABBs — the secondary/AA/torpedo per-gun hit volumes the
        // engine loads via SplashMeshGun. Main-turret barbette boxes live in the
        // hull `.splash` instead, so this is empty for most accessories. Optional:
        // a missing or unparseable `.splash` yields no Hitboxes group (no error).
        let hitboxes: Vec<gltf_export::Hitbox> = file_str
            .strip_suffix(".geometry")
            .map(|stem| format!("{stem}.splash"))
            .and_then(|sp| read_file_data(Path::new(&sp), no_vfs, Some(vfs)).ok())
            .and_then(|bytes| geometry::parse_splash_file(&bytes).ok())
            .map(|boxes| boxes.iter().map(gltf_export::hitbox_from_splash).collect())
            .unwrap_or_default();

        gltf_export::export_glb(
            vp,
            &geom,
            db,
            lod,
            &texture_set,
            damaged,
            all_render_sets,
            lod_chain,
            &hitboxes,
            emit_hardpoints,
            bake_skin_mirror,
            collision_hitbox_groups,
            &mut tex_out,
            &mut out_file,
        )
        .context("Failed to export GLB")?;

        // Material mappings JSON — per-material → per-slot stem table.
        // Sub-model name defaults to the geometry stem (which equals the
        // .model dir name in WG content layout).
        if let Some(mm_path) = material_mappings_json {
            let geom_stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let visual_path_str = visual_suffix.as_deref().unwrap_or("");
            if let Some(parent) = mm_path.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            wowsunpack::export::ship::write_model_material_mappings_json(
                vp,
                db,
                &file_str,
                visual_path_str,
                &geom_stem,
                mm_path,
            )?;
            if verbose {
                println!("  material mappings: {}", mm_path.display());
            }
        }

        // Skel_ext candidates JSON — accessory-attached misc placements.
        //
        // For an accessory at `<dir>/<stem>.geometry`, the sibling
        // `<stem>.skel_ext` carries Mesh-Placement records describing
        // miscs that the WG runtime composes onto this asset (rangefinder
        // on a turret roof, periscope on a director housing, ammunition
        // boxes around a gun, etc.). Most decorative accessories don't
        // carry one — silent no-op when absent.
        //
        // The model_dir for the toolkit's `find_skel_ext_paths` is the
        // accessory stem itself (e.g. "AGM034_16in50_Mk7"). The needle
        // form `/AGM034_16in50_Mk7/` matches the sibling skel_ext under
        // `content/gameplay/usa/gun/main/AGM034_16in50_Mk7/...`.
        if let Some(sx_path) = skel_ext_candidates_json {
            let geom_stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let self_id_index = db.build_self_id_index();
            let paths = wowsunpack::export::ship::find_skel_ext_paths(db, &self_id_index, &geom_stem);
            let files = wowsunpack::export::ship::load_skel_ext_files(vfs, &paths)?;
            if let Some(parent) = sx_path.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            // Pass the asset's visual + strings so the writer can
            // compose each placement's parent-bone rest pose into the
            // emitted matrix (schema_version=2). Without this, the
            // writer falls back to legacy (schema_version=1) emit
            // and consumers must reconstruct bone composition + the
            // post-multiplied Ry(180°) themselves. See
            // `tools/reference/investigations/skel_ext_transform_deepdive_handoff.md`
            // for the full derivation.
            wowsunpack::export::ship::write_skel_ext_candidates_json(
                &files,
                &wowsunpack::export::ship::SkelExtSubject::Model { stem: &geom_stem, display_name: None },
                sx_path,
                Some((vp, &db.strings)),
            )?;
            if verbose {
                if files.is_empty() {
                    println!("  skel_ext candidates: {} (empty — no sibling .skel_ext)", sx_path.display());
                } else {
                    println!(
                        "  skel_ext candidates: {} ({} segment file{})",
                        sx_path.display(),
                        files.len(),
                        if files.len() == 1 { "" } else { "s" }
                    );
                }
            }
        }

        // Visual JSON — node hierarchy, render sets and the authored LOD
        // table of the `.visual` the GLB was built from.
        if let Some(vj_path) = visual_json {
            let geom_stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            if let Some(parent) = vj_path.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            wowsunpack::export::ship::write_model_visual_json(
                vp,
                db,
                &file_str,
                visual_suffix.as_deref().unwrap_or(""),
                &geom_stem,
                vj_path,
            )?;
            if verbose {
                println!("  visual json: {}", vj_path.display());
            }
        }
    } else {
        // 4. Fallback: raw geometry export (no visual available).
        if list_textures {
            println!("No visual found; texture listing not available for raw geometry export.");
            return Ok(());
        }
        if verbose {
            println!("No matching .visual found; exporting raw geometry.");
        }

        if let Some(parent) = output.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let mut out_file = std::fs::File::create(output).context("Failed to create output file")?;
        gltf_export::export_geometry_raw(&geom, &mut out_file).context("Failed to export raw geometry GLB")?;
    }

    if verbose {
        let file_size = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
        println!("Exported to {} ({} bytes)", output.display(), file_size);
    }

    Ok(())
}

// ─── Batch export ────────────────────────────────────────────────────────────

#[derive(serde::Deserialize)]
struct BatchSharedOptions {
    #[serde(default)]
    all_render_sets: bool,
    #[serde(default)]
    lod_chain: bool,
    #[serde(default)]
    no_textures: bool,
    #[serde(default)]
    damaged: bool,
    #[serde(default)]
    lod: usize,
    #[serde(default)]
    textures_uri_prefix: Option<String>,
    /// Evaluate WG's legacy-PBS response curve into the emitted
    /// metallicRoughness maps (see the `export-model --bake-legacy-pbs`
    /// flag). For batches consumed by stock glTF PBR renderers.
    #[serde(default)]
    bake_legacy_pbs: bool,
    /// Emit named static node trees (see `export-model --emit-hardpoints`).
    #[serde(default)]
    emit_hardpoints: bool,
    /// Bake Z-mirror skins into model space, keeping the skin (see
    /// `export-model --bake-skin-mirror`).
    #[serde(default)]
    bake_skin_mirror: bool,
    /// Synthesize Armor/Hitboxes groups from the `hit_locations` collision
    /// model (see `export-model --collision-hitbox-groups`).
    #[serde(default)]
    collision_hitbox_groups: bool,
}

#[derive(serde::Deserialize)]
struct BatchItem {
    geometry: PathBuf,
    output: PathBuf,
    #[serde(default)]
    textures_dir: Option<PathBuf>,
    #[serde(default)]
    raw_dds_dir: Option<PathBuf>,
    #[serde(default)]
    material_mappings_json: Option<PathBuf>,
    #[serde(default)]
    skel_ext_candidates_json: Option<PathBuf>,
    /// Write the model's `.visual` structure (see `export-model --visual-json`).
    #[serde(default)]
    visual_json: Option<PathBuf>,
}

#[derive(serde::Deserialize)]
struct BatchManifest {
    #[serde(default)]
    shared: BatchSharedOptions,
    items: Vec<BatchItem>,
}

impl Default for BatchSharedOptions {
    fn default() -> Self {
        Self {
            all_render_sets: false,
            lod_chain: false,
            no_textures: false,
            damaged: false,
            lod: 0,
            textures_uri_prefix: None,
            bake_legacy_pbs: false,
            emit_hardpoints: false,
            bake_skin_mirror: false,
            collision_hitbox_groups: false,
        }
    }
}

fn run_batch_export_model(manifest_path: &Path, keep_going: bool, vfs: &VfsPath) -> Result<(), Report> {
    use std::time::Instant;
    use wowsunpack::models::assets_bin;

    let t_start = Instant::now();

    // Parse manifest.
    let manifest_text = std::fs::read_to_string(manifest_path)
        .context_with(|| format!("Failed to read manifest: {}", manifest_path.display()))?;
    let manifest: BatchManifest =
        serde_json::from_str(&manifest_text).map_err(|e| rootcause::report!("Failed to parse manifest JSON: {e}"))?;

    println!("batch-export-model: {} items from {}", manifest.items.len(), manifest_path.display());

    // Load + parse assets.bin once — this is the dominant cost we're amortizing.
    let t_bin = Instant::now();
    let assets_bin_data = load_assets_bin(vfs).context("Failed to load content/assets.bin")?;
    let db = assets_bin::parse_assets_bin(&assets_bin_data).context("Failed to parse assets.bin")?;
    println!("assets.bin parsed in {:.2}s", t_bin.elapsed().as_secs_f64());

    // Process each item. Print one line per item — no more verbose per-export
    // output since we'd spam for N items.
    let shared = &manifest.shared;
    let tex_prefix = shared.textures_uri_prefix.as_deref();
    let total = manifest.items.len();
    let mut built = 0usize;
    let mut failed = 0usize;
    let mut first_errors: Vec<String> = Vec::new();

    for (i, item) in manifest.items.iter().enumerate() {
        let res = export_one_model(
            &item.geometry,
            &item.output,
            shared.lod,
            shared.no_textures,
            shared.damaged,
            shared.all_render_sets,
            shared.lod_chain,
            item.textures_dir.as_deref(),
            tex_prefix,
            item.raw_dds_dir.as_deref(),
            item.material_mappings_json.as_deref(),
            item.skel_ext_candidates_json.as_deref(),
            item.visual_json.as_deref(),
            /* list_textures: */ false,
            shared.bake_legacy_pbs,
            shared.emit_hardpoints,
            shared.bake_skin_mirror,
            shared.collision_hitbox_groups,
            /* no_vfs: */ false,
            Some(vfs),
            Some(&db),
            /* verbose: */ false,
        );

        let label = item
            .geometry
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| item.geometry.display().to_string());

        match res {
            Ok(()) => {
                built += 1;
                println!("  [{:>4}/{}] {} built", i + 1, total, label);
            }
            Err(e) => {
                failed += 1;
                let msg = format!("{}: {}", label, e);
                if first_errors.len() < 5 {
                    first_errors.push(msg.clone());
                }
                println!("  [{:>4}/{}] {} FAIL: {}", i + 1, total, label, e);
                if !keep_going {
                    bail!("batch aborted (keep_going=false) at item {}: {}", i + 1, e);
                }
            }
        }
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    println!(
        "\nbatch done: built={} failed={} total={} in {:.1}s ({:.2}s/item)",
        built,
        failed,
        total,
        elapsed,
        if total > 0 { elapsed / total as f64 } else { 0.0 }
    );
    if !first_errors.is_empty() {
        println!("first errors:");
        for e in &first_errors {
            println!("  {e}");
        }
    }

    Ok(())
}

/// Parse space.settings XML to extract world-space bounds + chunk size.
///
/// The `<bounds>` element has chunk coordinates; world units are
/// `min * chunkSize`, `(max + 1) * chunkSize`. Returns the chunk size too
/// (the terrain grid's own bounds derive from it — see the terrain
/// registration note at the call site).
fn parse_space_bounds(xml: &str) -> Option<(gltf_export::SpaceBounds, f32)> {
    let doc = roxmltree::Document::parse(xml).ok()?;
    let bounds = doc.descendants().find(|n| n.has_tag_name("bounds"))?;

    // Two serializations ship: attribute form (`<bounds minX="-9" .../>`,
    // e.g. 40_Okinawa) and child-element form (`<bounds><minX> -7 </minX>`,
    // e.g. the operations spaces). Both MUST parse — the old attribute-only
    // reader silently fell back to ±1000 defaults on element-form maps,
    // stretching terrain/water/tint registration (s07_Advance: real extent
    // ±700 → published 43% oversized).
    let field = |name: &str| -> Option<f32> {
        if let Some(a) = bounds.attribute(name) {
            return a.trim().parse().ok();
        }
        bounds
            .children()
            .find(|c| c.has_tag_name(name))
            .and_then(|c| c.text())
            .and_then(|t| t.trim().parse().ok())
    };

    // Chunk edge length in metres; `<chunkSize>` when present, else 100.
    let chunk = doc
        .descendants()
        .find(|n| n.has_tag_name("chunkSize"))
        .and_then(|c| c.text())
        .and_then(|t| t.trim().parse::<f32>().ok())
        .unwrap_or(100.0);

    let min_x = field("minX")?;
    let max_x = field("maxX")?;
    let min_y = field("minY")?; // row axis → world Z
    let max_y = field("maxY")?;

    Some((
        gltf_export::SpaceBounds {
            min_x: min_x * chunk,
            max_x: (max_x + 1.0) * chunk,
            min_z: min_y * chunk,
            max_z: (max_y + 1.0) * chunk,
        },
        chunk,
    ))
}

/// Parse every `<Weather>` block from `space.ubersettings` into a JSON array
/// for scene extras.
///
/// Weather blocks are keyed by their `user_name` attribute (weather PRESET
/// names — Cloudy / Evening / Storm / …, matched by the `_Name` suffix of
/// `weathers*.xml` `<param>` entries); the first block carries no attribute
/// and is the base/default. Counts are variable (3–6 per map) — the older
/// "4 fog blocks = morning/noon/evening/night" reading was wrong. Each block
/// carries its own Fog, Wind, Sun, SunDisk, SkyDome, PBS (IBL cubemapsPath +
/// packed SH), and HDR Environment sections. See
/// reference/maps/grounding_2026_07_03/weather_sky_tod.md.
fn parse_weather_blocks(xml: &str) -> Option<serde_json::Value> {
    use serde_json::Value;
    let doc = roxmltree::Document::parse(xml).ok()?;

    // Collect a section's leaf `<key><value>` pairs (inside its <settings>
    // child when present). Values parse as f32 / [f32; N] / raw string.
    fn leaves(node: roxmltree::Node) -> serde_json::Map<String, Value> {
        let mut out = serde_json::Map::new();
        let scope = node.children().find(|c| c.has_tag_name("settings")).unwrap_or(node);
        for child in scope.children().filter(|c| c.is_element()) {
            let Some(value) = child.children().find(|n| n.has_tag_name("value")) else {
                continue;
            };
            let Some(text) = value.text() else {
                continue;
            };
            let text = text.trim();
            if text.is_empty() || text == "null" {
                continue;
            }
            let parts: Vec<&str> = text.split_whitespace().collect();
            let nums: Vec<f32> = parts.iter().filter_map(|s| s.parse().ok()).collect();
            let v = if !nums.is_empty() && nums.len() == parts.len() {
                if nums.len() == 1 { serde_json::json!(nums[0]) } else { serde_json::json!(nums) }
            } else {
                serde_json::json!(text)
            };
            out.insert(child.tag_name().name().to_string(), v);
        }
        out
    }

    let mut weathers = Vec::new();
    for w in doc.descendants().filter(|n| n.has_tag_name("Weather")) {
        let name = w.attribute("user_name").unwrap_or("Default").to_string();
        let mut obj = serde_json::Map::new();
        obj.insert("name".to_string(), serde_json::json!(name));
        let section = |tag: &str| w.descendants().find(|n| n.has_tag_name(tag));
        for (key, tag) in [
            ("fog", "Fog"),
            ("wind", "Wind"),
            ("sun", "Sun"),
            ("sun_disk", "SunDisk"),
            ("sky_dome", "SkyDome"),
            ("pbs", "PBS"),
            ("spherical_harmonics", "SphericalHarmonics"),
            ("hdr_environment", "Environment"),
            ("forest", "Forest"),
        ] {
            if let Some(node) = section(tag) {
                let map = leaves(node);
                if !map.is_empty() {
                    obj.insert(key.to_string(), Value::Object(map));
                }
            }
        }
        weathers.push(Value::Object(obj));
    }
    if weathers.is_empty() { None } else { Some(Value::Array(weathers)) }
}

/// Parse the `<forestTintMap>` binding from `space.ubersettings`
/// (`<General><settings>`). Returns `None` when unset or authored "null".
fn parse_forest_tint_map_path(xml: &str) -> Option<String> {
    let doc = roxmltree::Document::parse(xml).ok()?;
    let node = doc.descendants().find(|n| n.has_tag_name("forestTintMap"))?;
    let value = node.descendants().find(|n| n.has_tag_name("value"))?;
    let path = value.text()?.trim();
    if path.is_empty() || path == "null" { None } else { Some(path.to_string()) }
}

/// Parse the `<Shoreline>` block scalars from `space.ubersettings` XML
/// (base weather block — the first `<Shoreline>` in document order). These
/// map 1:1 onto the engine's `shoreline*` shader constants; `maxShoreDist`
/// is in metres.
fn parse_shoreline_params(xml: &str) -> Vec<(String, f32)> {
    let Ok(doc) = roxmltree::Document::parse(xml) else {
        return Vec::new();
    };
    let Some(block) = doc.descendants().find(|n| n.has_tag_name("Shoreline")) else {
        return Vec::new();
    };
    let scope = block.children().find(|c| c.has_tag_name("settings")).unwrap_or(block);
    let mut params = Vec::new();
    for child in scope.children().filter(|c| c.is_element()) {
        let Some(value) = child.children().find(|n| n.has_tag_name("value")) else {
            continue;
        };
        if let Some(v) = value.text().and_then(|t| t.trim().parse::<f32>().ok()) {
            params.push((child.tag_name().name().to_string(), v));
        }
    }
    params
}

/// Parse atmospheric fog + farPlane from space.ubersettings XML.
///
/// space.ubersettings stores 4+ Fog blocks for the time-of-day rotation
/// (typically morning / noon / evening / night). For static export we just
/// take the first one — engineers can pick a different ToD in a later
/// follow-up.
///
/// `farPlane` is global (single `<value>` inside `<General><settings>`).
/// Fog params live nested under `<*><Fog><settings>` with one `<value>`
/// element per parameter; we read `fogColor` (4× f32), `fogDensity` (f32),
/// `fogNearDistance` (f32).
fn parse_space_fog(xml: &str) -> Option<gltf_export::SpaceFog> {
    let doc = roxmltree::Document::parse(xml).ok()?;
    let scalar = |tag: &str| -> Option<f32> {
        let node = doc.descendants().find(|n| n.has_tag_name(tag))?;
        let value = node.descendants().find(|n| n.has_tag_name("value"))?;
        value.text()?.trim().parse().ok()
    };
    let vec4 = |tag: &str| -> Option<[f32; 4]> {
        let node = doc.descendants().find(|n| n.has_tag_name(tag))?;
        let value = node.descendants().find(|n| n.has_tag_name("value"))?;
        let parts: Vec<f32> = value.text()?.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if parts.len() < 4 { None } else { Some([parts[0], parts[1], parts[2], parts[3]]) }
    };

    let far_plane = scalar("farPlane").unwrap_or(5000.0);
    // Take the first fogColor / fogDensity occurrence (the morning ToD block).
    let fog_color = vec4("fogColor")?;
    let fog_density = scalar("fogDensity")?;
    let fog_near_distance = scalar("fogNearDistance").unwrap_or(0.0);

    Some(gltf_export::SpaceFog { fog_color, fog_density, fog_near_distance, far_plane })
}

#[allow(clippy::too_many_arguments)]
/// Flatten a decal-texture VFS path into a store file name.
///
/// `maps/decals/40_Okinawa/40_Okinawa_LA_01_n.tga` -> `40_Okinawa_LA_01_n.png`
/// `maps/decals/Dock/a.dds` -> `Dock__a.png`
///
/// The common `maps/decals/` prefix is stripped; remaining separators become
/// `__` so distinct VFS dirs cannot collide. The WG channel suffix (`_n`,
/// `_mg`, `_alpha_a`) stays at the END of the stem so suffix-driven import
/// rules in consumers keep working.
fn decal_store_file_name(vfs_path: &str) -> String {
    let norm = vfs_path.replace('\\', "/");
    let trimmed = norm.strip_prefix("maps/decals/").unwrap_or(&norm);
    let stem = match trimmed.rsplit_once('.') {
        Some((s, _ext)) => s,
        None => trimmed,
    };
    format!("{}.png", stem.replace('/', "__"))
}

fn run_export_decals(space_dir: &Path, out_dir: &Path, vfs: &VfsPath) -> Result<(), Report> {
    use wowsunpack::export::texture;
    use wowsunpack::models::merged_models;

    let dir_str = space_dir.to_string_lossy().replace('\\', "/");
    let space_name = dir_str.rsplit('/').next().unwrap_or(&dir_str).to_string();
    println!("Space: {dir_str}");

    let space_bin_path = PathBuf::from(format!("{dir_str}/space.bin"));
    let data = read_file_data(&space_bin_path, false, Some(vfs)).context("Failed to load space.bin")?;
    let space = merged_models::parse_space_instances(&data).context("Failed to parse space.bin")?;
    println!("  {} static decals", space.static_decals.len());

    // Unique referenced texture paths across all records/slots.
    let mut paths: Vec<String> = space
        .static_decals
        .iter()
        .flat_map(|d| d.texture_paths.iter())
        .filter_map(|p| p.as_deref())
        .filter(|p| !p.is_empty())
        .map(|p| p.to_string())
        .collect();
    paths.sort();
    paths.dedup();

    std::fs::create_dir_all(out_dir).context("Failed to create output directory")?;

    let mut textures = serde_json::Map::new();
    let mut sources = serde_json::Map::new();
    let mut errors = serde_json::Map::new();
    for path in &paths {
        let file_name = decal_store_file_name(path);
        let result: Result<(Vec<u8>, String), String> = (|| {
            // space.bin stores AUTHORING-time references (typically `.tga`);
            // the shipped client carries build-time DDS conversions with the
            // WG split mip chain (`.dd0` = top mip … `.dds` = mip tail).
            // Resolve highest-resolution-first, falling back to the stored
            // path verbatim for anything packed unconverted.
            let stem = match path.rsplit_once('.') {
                Some((s, _)) => s.to_string(),
                None => path.clone(),
            };
            let mut candidates: Vec<String> =
                texture::DDS_MIP_SUFFIXES.iter().map(|suf| format!("{stem}{suf}")).collect();
            if !candidates.iter().any(|c| c == path) {
                candidates.push(path.clone());
            }
            let mut last_decode_err: Option<String> = None;
            for cand in &candidates {
                let Some(bytes) = texture::load_dds_from_vfs(vfs, cand) else { continue };
                let decoded = if cand.to_ascii_lowercase().ends_with(".tga") {
                    texture::tga_to_png(&bytes).map_err(|e| e.to_string())
                } else {
                    texture::dds_to_png(&bytes).map_err(|e| e.to_string())
                };
                match decoded {
                    Ok(png) => return Ok((png, cand.clone())),
                    Err(e) => {
                        // A corrupt candidate (e.g. truncated .dd0) shouldn't
                        // sink the texture — a lower-mip sibling may decode.
                        eprintln!("Warning: {cand}: decode failed ({e}); trying next candidate");
                        last_decode_err = Some(format!("{cand}: {e}"));
                    }
                }
            }
            match last_decode_err {
                Some(e) => Err(format!("all candidates failed to decode; last: {e}")),
                None => Err(format!("no VFS candidate found (tried {})", candidates.join(", "))),
            }
        })();
        match result {
            Ok((png, source)) => {
                texture::atomic_write(&out_dir.join(&file_name), &png)
                    .context_with(|| format!("Failed to write {file_name}"))?;
                textures.insert(path.clone(), serde_json::Value::String(file_name));
                sources.insert(path.clone(), serde_json::Value::String(source));
            }
            Err(msg) => {
                eprintln!("Warning: {path}: {msg}");
                errors.insert(path.clone(), serde_json::Value::String(msg));
            }
        }
    }

    let (texture_count, error_count) = (textures.len(), errors.len());
    // Distinct output files can be fewer than mapping entries: the same
    // texture is often referenced under both `.tga` and `.dds` authoring
    // extensions and flattens to one store file (verified same source).
    let file_count = {
        let mut files: Vec<&str> = textures.values().filter_map(|v| v.as_str()).collect();
        files.sort_unstable();
        files.dedup();
        files.len()
    };
    let doc = serde_json::json!({
        "schema": "wows.map.decal_textures.v1",
        "space": space_name,
        "decal_count": space.static_decals.len(),
        "texture_count": texture_count,
        "file_count": file_count,
        "textures": textures,
        "sources": sources,
        "errors": errors,
    });
    let json_path = out_dir.join("decal_textures.json");
    texture::atomic_write(&json_path, serde_json::to_string_pretty(&doc)?.as_bytes())
        .context("Failed to write decal_textures.json")?;

    println!("  {texture_count} textures written, {error_count} errors -> {}", out_dir.display());
    Ok(())
}

fn run_export_map(
    space_dir: &Path,
    output: &Path,
    lod: usize,
    no_vfs: bool,
    vfs: Option<&VfsPath>,
    terrain_step: u32,
    no_terrain: bool,
    no_water: bool,
    no_vegetation: bool,
    vegetation_density: f32,
    no_textures: bool,
    max_texture_size: Option<u32>,
    lightmap_density: u32,
    collision_manifest_json: Option<&Path>,
) -> Result<(), Report> {
    use wowsunpack::export::gltf_export;
    use wowsunpack::export::texture;
    use wowsunpack::models::assets_bin;
    use wowsunpack::models::forest;
    use wowsunpack::models::geometry;
    use wowsunpack::models::merged_models;
    use wowsunpack::models::speedtree;
    use wowsunpack::models::terrain;

    /// Join a directory path with a filename, handling both VFS and disk paths.
    fn space_file(dir: &Path, name: &str, no_vfs: bool) -> PathBuf {
        if no_vfs {
            dir.join(name)
        } else {
            let s = dir.to_string_lossy().replace('\\', "/");
            PathBuf::from(format!("{s}/{name}"))
        }
    }

    let dir_str = space_dir.to_string_lossy();
    println!("Space: {dir_str}");

    // 1. Load models.geometry.
    let geom_path = space_file(space_dir, "models.geometry", no_vfs);
    let geom_data = read_file_data(&geom_path, no_vfs, vfs).context("Failed to load models.geometry")?;
    let geom = geometry::parse_geometry(&geom_data).context("Failed to parse geometry")?;

    println!(
        "  {} vertex buffers, {} index buffers, {} vertices mappings, {} indices mappings",
        geom.merged_vertices.len(),
        geom.merged_indices.len(),
        geom.vertices_mapping.len(),
        geom.indices_mapping.len(),
    );

    // 2. Load models.bin.
    let models_bin_path = space_file(space_dir, "models.bin", no_vfs);
    let models_bin_data = read_file_data(&models_bin_path, no_vfs, vfs).context("Failed to load models.bin")?;

    let merged = merged_models::parse_merged_models(&models_bin_data).context("Failed to parse models.bin")?;

    println!("  {} model prototypes, {} skeletons", merged.models.len(), merged.skeletons.len());

    // 3. Load space.bin for instance transforms.
    let space_bin_path = space_file(space_dir, "space.bin", no_vfs);

    let space = match read_file_data(&space_bin_path, no_vfs, vfs) {
        Ok(data) => match merged_models::parse_space_instances(&data) {
            Ok(s) => {
                println!("  {} instances (space.bin layout {})", s.instances.len(), s.layout.label());
                Some(s)
            }
            Err(e) => {
                eprintln!("Warning: could not parse space.bin: {e}");
                None
            }
        },
        Err(_) => {
            eprintln!("Warning: space.bin not found; models will be placed at origin.");
            None
        }
    };

    // 4. Optionally load assets.bin for string resolution (VFS only).
    let assets_bin_data = if let Some(vfs) = vfs {
        let result: Result<Vec<u8>, Report> = (|| {
            let mut buf = Vec::new();
            vfs.join("content/assets.bin")
                .context("VFS path error")?
                .open_file()
                .context("Could not find content/assets.bin in VFS")?
                .read_to_end(&mut buf)?;
            Ok(buf)
        })();
        match result {
            Ok(data) => Some(data),
            Err(_) => {
                eprintln!("Warning: could not load assets.bin; material names will be hex IDs.");
                None
            }
        }
    } else {
        None
    };

    let db = assets_bin_data.as_deref().map(assets_bin::parse_assets_bin).transpose()?;

    // 5. Load space.settings for world bounds + chunk size.
    let (bounds, chunk_size) = {
        let settings_path = space_file(space_dir, "space.settings", no_vfs);
        match read_file_data(&settings_path, no_vfs, vfs) {
            Ok(data) => {
                let xml = String::from_utf8_lossy(&data);
                match parse_space_bounds(&xml) {
                    Some((b, chunk)) => {
                        println!("Space bounds: X [{}, {}], Z [{}, {}] (chunk {chunk} m)", b.min_x, b.max_x, b.min_z, b.max_z);
                        (b, chunk)
                    }
                    None => {
                        eprintln!("Warning: could not parse bounds from space.settings; using defaults.");
                        (gltf_export::SpaceBounds { min_x: -1000.0, max_x: 1000.0, min_z: -1000.0, max_z: 1000.0 }, 100.0)
                    }
                }
            }
            Err(_) => {
                eprintln!("Warning: space.settings not found; using default bounds.");
                (gltf_export::SpaceBounds { min_x: -1000.0, max_x: 1000.0, min_z: -1000.0, max_z: 1000.0 }, 100.0)
            }
        }
    };

    // 6. Load space.ubersettings for terrain lightmap path + fog params.
    // The XML is large (~140 KB on battle maps) so we cache the parsed
    // string and pull both fields from it. lightmap_path needs textures
    // + terrain enabled; fog is unconditionally useful for the consumer.
    let uber_xml: Option<String> = {
        let uber_path = space_file(space_dir, "space.ubersettings", no_vfs);
        read_file_data(&uber_path, no_vfs, vfs).ok().map(|d| String::from_utf8_lossy(&d).into_owned())
    };
    // The lightmap is shipped as a per-map pair: the dedup block atlas
    // (`lightmap_shadow.dds`) + its page table (`lightMapIndirection.dds`).
    // Both live in the space dir; ubersettings also names them, but the
    // filenames are fixed in practice — load directly.
    let (lightmap_shadow_dds, lightmap_indirection_dds) = if !no_textures && !no_terrain {
        let shadow = read_file_data(&space_file(space_dir, "lightmap_shadow.dds", no_vfs), no_vfs, vfs).ok();
        let indirection =
            read_file_data(&space_file(space_dir, "lightMapIndirection.dds", no_vfs), no_vfs, vfs).ok();
        if shadow.is_none() || indirection.is_none() {
            eprintln!("  Terrain lightmap pair not found; terrain renders untextured.");
        }
        (shadow, indirection)
    } else {
        (None, None)
    };
    let fog = uber_xml.as_deref().and_then(parse_space_fog);
    if let Some(f) = &fog {
        eprintln!(
            "  Fog: color={:?} density={} near={} farPlane={}",
            f.fog_color, f.fog_density, f.fog_near_distance, f.far_plane
        );
    }

    // 7. Load terrain.bin if terrain is enabled.
    let terrain_data = if !no_terrain {
        let terrain_path = space_file(space_dir, "terrain.bin", no_vfs);
        match read_file_data(&terrain_path, no_vfs, vfs) {
            Ok(data) => match terrain::parse_terrain(&data) {
                Ok(t) => {
                    println!(
                        "Terrain: {}×{} uniform poles ({} chunks/axis, block edge {})",
                        t.width, t.height, t.chunks_per_axis, t.chunk_grid_edge
                    );
                    if t.minmax_mismatches != 0 {
                        eprintln!(
                            "Warning: {} terrain chunk(s) failed the authored min/max cross-check — format drift?",
                            t.minmax_mismatches
                        );
                    }
                    Some(t)
                }
                Err(e) => {
                    eprintln!("Warning: could not parse terrain.bin: {e}");
                    None
                }
            },
            Err(_) => {
                eprintln!("Warning: terrain.bin not found; skipping terrain mesh.");
                None
            }
        }
    } else {
        None
    };

    // Terrain registration bounds: the terrain chunk grid is SELF-CENTERED
    // (engine indexes its chunk table by signed coord + chunks/2), so its
    // extent is ±(chunks/2 × chunkSize). Usually equal to the space bounds,
    // but some maps pad the terrain a chunk-ring wider (s02/s13: 20-chunk
    // terrain over an 18-chunk space) — registering with space bounds
    // would stretch the grid.
    let terrain_bounds = terrain_data.as_ref().map(|t| {
        let half = t.chunks_per_axis as f32 * 0.5 * chunk_size;
        let tb = gltf_export::SpaceBounds { min_x: -half, max_x: half, min_z: -half, max_z: half };
        if (tb.min_x - bounds.min_x).abs() > 0.5 || (tb.max_x - bounds.max_x).abs() > 0.5 {
            println!(
                "  Terrain grid bounds X/Z [{}, {}] differ from space bounds (padding ring).",
                tb.min_x, tb.max_x
            );
        }
        tb
    });

    // 7b. Raw heightfield sidecar: the GLB terrain mesh is decimated and
    // clipped to above-sea geometry for viewing; the sidecar preserves the
    // full-resolution grid — bathymetry included — for native consumers
    // (heightfield collision, water-depth fields, custom LOD).
    let terrain_heightmap: Option<gltf_export::TerrainHeightmapData> = terrain_data.as_ref().and_then(|t| {
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for &h in &t.heightmap {
            min_h = min_h.min(h);
            max_h = max_h.max(h);
        }
        if !min_h.is_finite() || !max_h.is_finite() {
            eprintln!("Warning: terrain heightmap has no finite samples; skipping raw sidecar");
            return None;
        }
        let span = (max_h - min_h).max(f32::EPSILON);
        let mut raw = Vec::with_capacity(t.heightmap.len() * 2);
        for &h in &t.heightmap {
            let v = (((h - min_h) / span) * 65535.0).round().clamp(0.0, 65535.0) as u16;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let out_dir = output.parent().unwrap_or_else(|| Path::new("."));
        let file = "terrain_heightmap.r16".to_string();
        if let Err(e) = std::fs::write(out_dir.join(&file), &raw) {
            eprintln!("Warning: failed to write {file}: {e}");
            return None;
        }
        println!("  Terrain heightmap sidecar: {}×{} u16, range [{min_h:.2}, {max_h:.2}] m", t.width, t.height);

        // Baked sun×sky lightmap as a PNG sidecar (it is also embedded in
        // the GLB): native consumers that skip the GLB still need the only
        // shading data the terrain has. flip_rows=true matches the GLB
        // bake, so PNG rows land in the heightmap grid frame (row 0 =
        // min_z).
        let lightmap_file = match (&lightmap_shadow_dds, &lightmap_indirection_dds) {
            (Some(shadow), Some(indirection)) => {
                match texture::bake_terrain_lightmap(shadow, indirection, lightmap_density, true) {
                    Ok(png) => {
                        let name = "terrain_lightmap.png".to_string();
                        match std::fs::write(out_dir.join(&name), &png) {
                            Ok(()) => {
                                println!("  Terrain lightmap sidecar: {name} ({} bytes)", png.len());
                                Some(name)
                            }
                            Err(e) => {
                                eprintln!("Warning: failed to write {name}: {e}");
                                None
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("Warning: terrain lightmap sidecar bake failed: {e}");
                        None
                    }
                }
            }
            _ => None,
        };

        Some(gltf_export::TerrainHeightmapData {
            file,
            width: t.width,
            height: t.height,
            min_height: min_h,
            max_height: max_h,
            bounds: terrain_bounds.clone().unwrap_or_else(|| bounds.clone()),
            lightmap_file,
        })
    });

    // 7c. Build map environment config.
    let sea_level = 0.0f32;
    let terrain_cfg = terrain_data.as_ref().map(|t| gltf_export::TerrainConfig {
        terrain: t,
        bounds: terrain_bounds.as_ref().unwrap_or(&bounds),
        step: terrain_step,
        sea_level,
        lightmap_shadow_dds: lightmap_shadow_dds.clone(),
        lightmap_indirection_dds: lightmap_indirection_dds.clone(),
        lightmap_texels_per_block: lightmap_density,
    });
    let water_cfg = if !no_water { Some(gltf_export::WaterConfig { bounds: &bounds, sea_level }) } else { None };
    let env = gltf_export::MapEnvironment { terrain: terrain_cfg, water: water_cfg };

    // 8. Load vegetation from forest.bin + stsdk files.
    let vegetation_data = if !no_vegetation {
        let forest_path = space_file(space_dir, "forest.bin", no_vfs);
        match read_file_data(&forest_path, no_vfs, vfs) {
            Ok(data) => match forest::parse_forest(&data) {
                Ok(forest_data) => {
                    let layer_counts: Vec<String> = forest::LAYER_NAMES
                        .iter()
                        .zip(forest_data.layers.iter())
                        .map(|(n, l)| format!("{n}={}", l.len()))
                        .collect();
                    println!("  Forest: {} species, layers: {}", forest_data.species.len(), layer_counts.join(" "));

                    let mut species_list = Vec::new();
                    for species_path in &forest_data.species {
                        // Load stsdk file for this species.
                        let stsdk_result: Option<gltf_export::VegetationSpecies> = (|| {
                            let stsdk_data = read_file_data(&PathBuf::from(species_path), no_vfs, vfs).ok()?;
                            let mesh = speedtree::parse_stsdk(&stsdk_data).ok()?;

                            // Derive albedo texture path: replace .stsdk with _spt_a.dds
                            let albedo_png = if !no_textures {
                                let base = species_path.trim_end_matches(".stsdk");
                                // Try _spt_a.dds first, then _spt_a.dd0
                                let tex_path = format!("{base}_spt_a.dds");
                                let tex_data = read_file_data(&PathBuf::from(&tex_path), no_vfs, vfs)
                                    .or_else(|_| {
                                        let dd0_path = format!("{base}_spt_a.dd0");
                                        read_file_data(&PathBuf::from(&dd0_path), no_vfs, vfs)
                                    })
                                    .ok()?;
                                texture::dds_to_png_resized(&tex_data, max_texture_size).ok()
                            } else {
                                None
                            };

                            Some(gltf_export::VegetationSpecies { mesh, albedo_png })
                        })();

                        match stsdk_result {
                            Some(species) => species_list.push(species),
                            None => {
                                eprintln!("  Warning: failed to load vegetation species: {species_path}");
                                // Push empty placeholder to keep indices aligned
                                species_list.push(gltf_export::VegetationSpecies {
                                    mesh: speedtree::SpeedTreeMesh {
                                        positions: Vec::new(),
                                        normals: Vec::new(),
                                        uvs: Vec::new(),
                                        indices: Vec::new(),
                                    },
                                    albedo_png: None,
                                });
                            }
                        }
                    }

                    let layers: [Vec<(usize, [f32; 5])>; 4] = forest_data.layers.map(|layer| {
                        layer
                            .iter()
                            .map(|inst| (inst.species_index, [inst.x, inst.y, inst.z, inst.yaw, inst.scale]))
                            .collect()
                    });

                    Some(gltf_export::VegetationData { species: species_list, layers })
                }
                Err(e) => {
                    eprintln!("Warning: could not parse forest.bin: {e}");
                    None
                }
            },
            Err(_) => {
                eprintln!("Warning: forest.bin not found; skipping vegetation.");
                None
            }
        }
    } else {
        None
    };

    // 8b. Shoreline SDF pair: decode to grayscale PNG sidecars next to the
    // GLB + emit sampling metadata in scene extras. Shipped on 27/82 maps
    // (one map capitalizes the filenames); the engine gates its shore-foam
    // pass on the pair's presence, so absence is normal.
    let shoreline: Option<gltf_export::ShorelineData> = (|| {
        let load_either = |lower: &str, upper: &str| {
            read_file_data(&space_file(space_dir, lower, no_vfs), no_vfs, vfs)
                .or_else(|_| read_file_data(&space_file(space_dir, upper, no_vfs), no_vfs, vfs))
                .ok()
        };
        let dist_dds = load_either("sdf_dist.dds", "Sdf_dist.dds")?;
        let dir_dds = load_either("sdf_dir.dds", "Sdf_dir.dds")?;
        let (dist_png, w, h) = match texture::dds_to_gray_png(&dist_dds) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("Warning: sdf_dist decode failed: {e}");
                return None;
            }
        };
        let (dir_png, dw, dh) = match texture::dds_to_gray_png(&dir_dds) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("Warning: sdf_dir decode failed: {e}");
                return None;
            }
        };
        if (dw, dh) != (w, h) {
            eprintln!("Warning: sdf pair dimension mismatch ({w}x{h} vs {dw}x{dh}); skipping");
            return None;
        }
        let out_dir = output.parent().unwrap_or_else(|| Path::new("."));
        let dist_file = "sdf_dist.png".to_string();
        let dir_file = "sdf_dir.png".to_string();
        if let Err(e) = std::fs::write(out_dir.join(&dist_file), &dist_png) {
            eprintln!("Warning: failed to write {dist_file}: {e}");
            return None;
        }
        if let Err(e) = std::fs::write(out_dir.join(&dir_file), &dir_png) {
            eprintln!("Warning: failed to write {dir_file}: {e}");
            return None;
        }
        let params = uber_xml.as_deref().map(parse_shoreline_params).unwrap_or_default();
        println!("  Shoreline SDF: {w}x{h} pair decoded ({} params)", params.len());
        Some(gltf_export::ShorelineData { dist_file, dir_file, width: w, height: h, params })
    })();

    // 8c. Vegetation tint map: binding authority is ubersettings
    // <forestTintMap> (a path, or "null" on ~10 maps whose vegetation
    // renders untinted) — NOT file presence. Decode to PNG and embed; the
    // `vegetation_tint` scene extras name it by texture index.
    let vegetation_tint_png: Option<Vec<u8>> = if !no_textures && !no_vegetation {
        uber_xml
            .as_deref()
            .and_then(parse_forest_tint_map_path)
            .and_then(|path| {
                let leaf = path.rsplit('/').next().unwrap_or(&path).to_string();
                read_file_data(&space_file(space_dir, &leaf, no_vfs), no_vfs, vfs).ok()
            })
            .and_then(|dds| match texture::dds_to_png(&dds) {
                Ok(png) => {
                    println!("  Vegetation tint map decoded");
                    Some(png)
                }
                Err(e) => {
                    eprintln!("Warning: forest_tintmap decode failed: {e}");
                    None
                }
            })
    } else {
        None
    };

    // 8d. Vegetation sidecars for native consumers: species mesh blob +
    // per-layer instance blobs + manifest (+ the decoded tint map as a
    // PNG). The map GLB embeds the same data as EXT_mesh_gpu_instancing
    // nodes; standalone consumers rebuild meshes/instancing at runtime
    // from these instead of parsing the GLB. All coordinates are the
    // map-GLB frame (x = BW x, z = −BW z, y up), native BW units.
    if let Some(veg) = &vegetation_data {
        let out_dir = output.parent().unwrap_or_else(|| Path::new("."));
        let mut mesh_blob: Vec<u8> = Vec::new();
        let mut species_entries: Vec<serde_json::Value> = Vec::new();
        let mut has_mesh: Vec<bool> = Vec::with_capacity(veg.species.len());
        for (sp_idx, sp) in veg.species.iter().enumerate() {
            if sp.mesh.positions.is_empty() || sp.mesh.indices.is_empty() {
                species_entries.push(serde_json::Value::Null);
                has_mesh.push(false);
                continue;
            }
            has_mesh.push(true);
            let positions_offset = mesh_blob.len();
            for p in &sp.mesh.positions {
                for v in p {
                    mesh_blob.extend_from_slice(&v.to_le_bytes());
                }
            }
            let normals_offset = mesh_blob.len();
            for n in &sp.mesh.normals {
                for v in n {
                    mesh_blob.extend_from_slice(&v.to_le_bytes());
                }
            }
            let uvs_offset = mesh_blob.len();
            for uv in &sp.mesh.uvs {
                for v in uv {
                    mesh_blob.extend_from_slice(&v.to_le_bytes());
                }
            }
            let indices_offset = mesh_blob.len();
            for i in &sp.mesh.indices {
                mesh_blob.extend_from_slice(&i.to_le_bytes());
            }

            // GENERATED LOD chain (schema v3): the map-species `.stsdk`
            // files ship a single mesh (draw_count == 1; VB+IB fill the
            // file — probed across the corpus 2026-07-04), so coarser
            // levels are produced here with meshopt quadric
            // simplification. Each LOD is only an extra INDEX range into
            // the same vertex arrays. Foliage cards are collapse-resistant
            // (every leaf-quad edge is a border), so targets are modest
            // and a level is dropped when it fails to shrink ≥10% —
            // consumers must treat `lods` as best-effort (possibly empty).
            let mut lods: Vec<serde_json::Value> = Vec::new();
            {
                let mut prev_count = sp.mesh.indices.len();
                for &(fraction, target_error) in &[(0.35f32, 0.30f32), (0.12f32, 0.60f32)] {
                    let target = (((sp.mesh.indices.len() as f32 * fraction) as usize) / 3 * 3).max(96);
                    if target >= prev_count {
                        break;
                    }
                    let mut dst = vec![0u32; sp.mesh.indices.len()];
                    let n = meshopt_rs::simplify::simplify(
                        &mut dst,
                        &sp.mesh.indices,
                        &sp.mesh.positions,
                        target,
                        target_error,
                    );
                    if n == 0 || n >= prev_count * 9 / 10 {
                        break;
                    }
                    let lod_offset = mesh_blob.len();
                    for i in &dst[..n] {
                        mesh_blob.extend_from_slice(&i.to_le_bytes());
                    }
                    lods.push(serde_json::json!({"indices_offset": lod_offset, "index_count": n}));
                    prev_count = n;
                }
            }

            let albedo_file = sp.albedo_png.as_ref().map(|png| {
                let name = format!("veg_albedo_{sp_idx}.png");
                if let Err(e) = std::fs::write(out_dir.join(&name), png) {
                    eprintln!("Warning: failed to write {name}: {e}");
                }
                name
            });
            if !lods.is_empty() {
                let counts: Vec<String> = lods.iter().map(|l| l["index_count"].to_string()).collect();
                println!(
                    "  Vegetation LODs: species {sp_idx} {} -> [{}] indices",
                    sp.mesh.indices.len(),
                    counts.join(", "),
                );
            }
            species_entries.push(serde_json::json!({
                "index": sp_idx,
                "vertex_count": sp.mesh.positions.len(),
                "index_count": sp.mesh.indices.len(),
                "positions_offset": positions_offset,
                "normals_offset": normals_offset,
                "uvs_offset": uvs_offset,
                "indices_offset": indices_offset,
                "lods": lods,
                "albedo_file": albedo_file,
            }));
        }

        // Per-layer instance blobs: f32le (x, y, −BW z, yaw, scale) —
        // 20-byte records sorted by species; per-species (start, count)
        // ranges live in the manifest. Positions are map-GLB frame; yaw is
        // already conjugated into it (map yaw = −BW yaw; S·R_y·S identity),
        // radians about +Y; scale = per-tree uniform multiplier.
        // Instances of mesh-less species are dropped (mirrors the GLB path).
        let layer_entries: Vec<serde_json::Value> = veg
            .layers
            .iter()
            .enumerate()
            .map(|(li, layer)| {
                let mut per_species: Vec<Vec<[f32; 5]>> = vec![Vec::new(); veg.species.len()];
                for &(sp, [x, y, z, yaw, scale]) in layer {
                    if has_mesh.get(sp).copied().unwrap_or(false) {
                        per_species[sp].push([x, y, -z, -yaw, scale]);
                    }
                }
                let mut blob: Vec<u8> = Vec::new();
                let mut ranges: Vec<serde_json::Value> = Vec::new();
                let mut cursor = 0usize;
                for (sp, list) in per_species.iter().enumerate() {
                    if list.is_empty() {
                        continue;
                    }
                    ranges.push(serde_json::json!({"species": sp, "start": cursor, "count": list.len()}));
                    for p in list {
                        for v in p {
                            blob.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    cursor += list.len();
                }
                let file = format!("forest_layer{li}.bin");
                if let Err(e) = std::fs::write(out_dir.join(&file), &blob) {
                    eprintln!("Warning: failed to write {file}: {e}");
                }
                serde_json::json!({
                    "name": forest::LAYER_NAMES[li],
                    "file": file,
                    "count": cursor,
                    "ranges": ranges,
                })
            })
            .collect();

        let tint = vegetation_tint_png.as_ref().map(|png| {
            let name = "vegetation_tintmap.png".to_string();
            if let Err(e) = std::fs::write(out_dir.join(&name), png) {
                eprintln!("Warning: failed to write {name}: {e}");
            }
            serde_json::json!({
                "file": name,
                // World-XZ mapping over `bounds` in the BW frame:
                //   u = (x − min_x) / span_x
                //   v = (max_z − z_bw) / span_z   [minimap / North-up]
                "v_origin": "max_z",
                "bounds": {
                    "min_x": bounds.min_x,
                    "max_x": bounds.max_x,
                    "min_z": bounds.min_z,
                    "max_z": bounds.max_z,
                },
            })
        });

        if let Err(e) = std::fs::write(out_dir.join("vegetation_meshes.bin"), &mesh_blob) {
            eprintln!("Warning: failed to write vegetation_meshes.bin: {e}");
        }
        let manifest = serde_json::json!({
            "schema": "wows_map_vegetation/v3",
            "frame": "map-GLB frame: x = BW x, z = -BW z, y up; native BW units (apply the consumer's BW->metre ruler)",
            "record": "f32le x, y, z, yaw, scale (20 bytes): yaw = radians about +Y in the map frame (already conjugated from BW; DXBC-proven per-tree rotation), scale = uniform per-tree multiplier (~0.57-1.59). v1 records were 12-byte positions only.",
            "lod_semantics": "species.lods = GENERATED coarser index ranges into the SAME vertex arrays (meshopt simplify; the source .stsdk ships one mesh). Best-effort — may be empty; entry order = decreasing detail.",
            "meshes_file": "vegetation_meshes.bin",
            "species": species_entries,
            "layers": layer_entries,
            "layer_semantics": "Primary/Underwater = near ring; *Rare = far-density companions drawn INSTEAD of their base layer beyond a swap distance, never additively",
            "tint": tint,
        });
        match serde_json::to_vec_pretty(&manifest) {
            Ok(bytes) => match std::fs::write(out_dir.join("vegetation_manifest.json"), bytes) {
                Ok(()) => println!(
                    "  Vegetation sidecars: {} species, mesh blob {} KiB",
                    has_mesh.iter().filter(|&&b| b).count(),
                    mesh_blob.len() / 1024,
                ),
                Err(e) => eprintln!("Warning: failed to write vegetation_manifest.json: {e}"),
            },
            Err(e) => eprintln!("Warning: vegetation manifest serialize failed: {e}"),
        }
    }

    // 9. Build the format-agnostic MapScene.
    let vfs_for_textures = if no_textures { None } else { vfs };
    let scene = gltf_export::build_map_scene(&gltf_export::BuildMapSceneParams {
        merged: &merged,
        geometry: &geom,
        space: space.as_ref(),
        db: db.as_ref(),
        lod,
        vfs: vfs_for_textures,
        env: &env,
        bounds: bounds.clone(),
        fog: fog.clone(),
        max_texture_size,
        vegetation: vegetation_data.as_ref(),
        vegetation_density,
        shoreline,
        terrain_heightmap,
        weathers: uber_xml.as_deref().and_then(parse_weather_blocks),
        vegetation_tint_png,
    })
    .context("Failed to build map scene")?;

    // 9b. Prototype-list sidecar: the unique models this map's instances
    // reference, keyed by VFS path — drives standalone `batch-export-model`
    // runs that build a shared (cross-map) prototype library.
    if !scene.prototypes.is_empty() {
        let out_dir = output.parent().unwrap_or_else(|| Path::new("."));
        let doc = serde_json::json!({
            "schema": "wows_map_model_prototypes/v1",
            "space": dir_str,
            "prototype_count": scene.prototypes.len(),
            "prototypes": scene.prototypes.iter().map(|p| serde_json::json!({
                "name": p.name,
                "model_path": p.model_path,
                "local_mesh": p.name.is_none().then(|| format!("local_{}", p.model_index)),
                "instance_count": p.instance_count,
                "landscape_instance_count": p.landscape_instance_count,
                "underwater_model": p.underwater_model,
                "abovewater_model": p.abovewater_model,
            })).collect::<Vec<_>>(),
        });
        let path = out_dir.join("map_model_prototypes.json");
        match serde_json::to_vec_pretty(&doc) {
            Ok(bytes) => match std::fs::write(&path, bytes) {
                Ok(()) => println!("  Prototype sidecar: {} unique models", scene.prototypes.len()),
                Err(e) => eprintln!("Warning: failed to write map_model_prototypes.json: {e}"),
            },
            Err(e) => eprintln!("Warning: prototype sidecar serialize failed: {e}"),
        }
    }

    // 9c. Standalone GLBs for MAP-LOCAL prototypes (vri == 0 — meshes exist
    // only inside this map's models.bin, so `batch-export-model` can't reach
    // them). Written per used prototype to `map_local/<space>/local_<index>.glb`,
    // in the map frame (native units, no ×15 bake) so the instance
    // manifest's matrices place them verbatim; instance extras carry the
    // matching `local_mesh` key. The <space> subdir is deliberate even
    // though the output dir is already per-map: local_<i> indices are
    // PER-MAP (local_5 on two maps = two different meshes), so a consumer
    // merging several maps' map_local/ trees into one library folder must
    // never flatten them — nesting here makes the safe copy the lazy one.
    {
        let local_indices: Vec<usize> =
            scene.prototypes.iter().filter(|p| p.name.is_none()).map(|p| p.model_index).collect();
        if !local_indices.is_empty() {
            let out_dir = output.parent().unwrap_or_else(|| Path::new("."));
            let space_stem = dir_str.rsplit(['/', '\\']).next().unwrap_or("space").to_string();
            let local_dir = out_dir.join("map_local").join(&space_stem);
            if let Err(e) = std::fs::create_dir_all(&local_dir) {
                eprintln!("Warning: failed to create map_local/{space_stem}/: {e}");
            } else {
                // One shared texture store per map: every GLB references
                // `textures/texture_<idx>.png` siblings instead of
                // embedding a private copy (cross-GLB dedup + lets the
                // consumer's texture import pipeline cap/compress them).
                let mut tex_store =
                    gltf_export::MapLocalTextureStore::new(local_dir.join("textures"), "textures/");
                let (mut written, mut failed, mut bytes_total) = (0usize, 0usize, 0u64);
                for &model_index in &local_indices {
                    let path = local_dir.join(format!("local_{model_index}.glb"));
                    let result = std::fs::File::create(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|mut f| {
                            gltf_export::export_map_local_prototype_glb(&scene, model_index, &mut tex_store, &mut f)
                                .map_err(|e| e.to_string())
                        });
                    match result {
                        Ok(()) => {
                            written += 1;
                            bytes_total += std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                        }
                        Err(e) => {
                            failed += 1;
                            eprintln!("Warning: map-local prototype {model_index}: {e}");
                        }
                    }
                }
                println!(
                    "  Map-local prototypes: {written}/{} GLBs under map_local/{space_stem}/ ({} KiB){}",
                    local_indices.len(),
                    bytes_total / 1024,
                    if failed > 0 { format!(", {failed} FAILED") } else { String::new() },
                );
            }
        }
    }

    if let Some(path) = collision_manifest_json {
        let mut file = std::fs::File::create(path).context("Failed to create collision manifest JSON")?;
        gltf_export::write_map_collision_manifest_json(&scene, &geom, &dir_str, &mut file)
            .context("Failed to write collision manifest JSON")?;
        let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("Collision manifest written to {} ({} bytes)", path.display(), file_size);
    }

    // 9. Export to GLB.
    let mut out_file = std::fs::File::create(output).context("Failed to create output file")?;
    gltf_export::export_map_scene_glb(&scene, &mut out_file).context("Failed to export map scene GLB")?;

    let file_size = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    println!("Exported to {} ({} bytes)", output.display(), file_size);

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn run_export_ship(
    vfs: &VfsPath,
    name: &str,
    output: &Path,
    lod: usize,
    game_dir: &Path,
    game_version: Option<u64>,
    list_upgrades: bool,
    hull_selection: Option<&str>,
    no_textures: bool,
    damaged: bool,
    all_render_sets: bool,
    accessory_mode: wowsunpack::export::ship::AccessoryMode,
    placements_json: Option<&Path>,
    skel_ext_candidates_json: Option<&Path>,
    textures_dir: Option<&Path>,
    textures_uri_prefix: Option<&str>,
    raw_dds_dir: Option<&Path>,
    material_mappings_json: Option<&Path>,
    list_textures: bool,
    debug: bool,
) -> Result<(), Report> {
    use wowsunpack::export::ship::ShipAssets;
    use wowsunpack::export::ship::ShipExportOptions;

    let assets = ShipAssets::load(vfs)?;

    // Load translations if available.
    if let Some(version) = game_version {
        let mo_path = wowsunpack::game_data::translations_path(game_dir, version as u32);
        if let Ok(data) = std::fs::read(&mo_path)
            && let Ok(catalog) = gettext::Catalog::parse(&*data)
        {
            assets.set_translations(catalog);
        }
    }

    if list_upgrades {
        let upgrades = assets.list_hull_upgrades(name)?;
        if upgrades.is_empty() {
            println!("No hull upgrades found for '{name}'.");
        } else {
            println!("Hull upgrades for '{name}':");
            for (i, upgrade) in upgrades.iter().enumerate() {
                println!("  [{}] {}", i + 1, upgrade.name);
                for (ct, comp, mount_count) in &upgrade.components {
                    if comp != "(none)" {
                        println!("      {ct}: {comp} ({mount_count} mounts)");
                    } else {
                        println!("      {ct}: (none)");
                    }
                }
            }
        }
        return Ok(());
    }

    if list_textures {
        let schemes = assets.list_texture_schemes(name)?;
        if schemes.is_empty() {
            println!("No camouflage textures found for this ship.");
        } else {
            println!("Available camouflage schemes:");
            for scheme in &schemes {
                println!("  {scheme}");
            }
        }
        return Ok(());
    }

    let options = ShipExportOptions {
        lod,
        hull: hull_selection.map(|s| s.to_string()),
        textures: !no_textures,
        damaged,
        all_render_sets,
        accessory_mode,
        placements_json_path: placements_json.map(|p| p.to_path_buf()),
        textures_dir: textures_dir.map(|p| p.to_path_buf()),
        textures_uri_prefix: textures_uri_prefix.map(|s| s.to_string()).unwrap_or_else(|| "textures/".to_string()),
        raw_dds_dir: raw_dds_dir.map(|p| p.to_path_buf()),
        material_mappings_json_path: material_mappings_json.map(|p| p.to_path_buf()),
        ..Default::default()
    };
    let ctx = assets.load_ship(name, &options)?;

    println!(
        "Found {} hull parts, {} mounts ({} unique turrets)",
        ctx.hull_part_names().len(),
        ctx.mount_count(),
        ctx.unique_turret_count()
    );

    let has_armor = ctx.armor_map().is_some() || ctx.hull_splash_bytes().is_some();

    wowsunpack::export::set_debug(debug);
    let mut file = std::fs::File::create(output).context("Failed to create output file")?;
    ctx.export_glb(&mut file)?;

    let file_size = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    println!("Exported to {} ({} bytes)", output.display(), file_size);

    // Placements manifest is emitted regardless of --accessories mode so a
    // hull-only GLB can still drive a complete sidecar.
    if let Some(path) = placements_json {
        ctx.write_placements_json(path)?;
        let json_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("Placements manifest → {} ({} bytes)", path.display(), json_size);
    }

    // Optional skel_ext candidate dump. Emits every affine matrix from the
    // ship's 8 `.skel_ext` files as unresolved placement candidates.
    if let Some(path) = skel_ext_candidates_json {
        ctx.write_skel_ext_candidates_json(path)?;
        let json_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("Skel-ext candidates → {} ({} bytes)", path.display(), json_size);
    }

    // Optional material → texture-stem mappings. Walks each hull-part
    // visual's render sets and resolves the bound texture VFS paths via
    // the .mfm material descriptors. Replaces sidecar-side filename
    // heuristics with deterministic data.
    if let Some(path) = material_mappings_json {
        ctx.write_material_mappings_json(path)?;
        let json_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("Material mappings → {} ({} bytes)", path.display(), json_size);
    }

    if has_armor {
        print_armor_legend();
    }

    Ok(())
}

/// One-shot pipeline ingest: build the GLB + every sidecar (placements,
/// skel_ext candidates, material mappings, armor JSON, ammo JSON) from a SINGLE
/// `ShipAssets::load` (one VFS + GameParams parse).
///
/// The GLB / placements / skel_ext / material-mappings emit goes through the
/// exact same `ShipExportOptions` + `ctx` calls as [`run_export_ship`], so
/// those outputs are produced by an identical code path. Armor and ammo reuse
/// the SAME `ctx` (no second `load_ship` / `find_ship`):
///   - `armor.armor_map()` / `hull_geom_bytes()` / `turret_geom_bytes()` are
///     populated by `load_ship_inner` UNCONDITIONALLY (independent of
///     `accessory_mode` / `textures` — those only gate `export_glb`), so the
///     armor JSON is byte-identical regardless of the GLB's accessory/texture
///     options.
///   - the ammo manifest is driven by `emit_ammo_json(metadata, ctx.info(),
///     ammo_hull, ...)` — a pure split of [`run_ammo`].
#[allow(clippy::too_many_arguments)]
fn run_ingest_ship(
    vfs: &VfsPath,
    name: &str,
    output: &Path,
    lod: usize,
    game_dir: &Path,
    game_version: Option<u64>,
    hull_selection: Option<&str>,
    no_textures: bool,
    all_render_sets: bool,
    accessory_mode: wowsunpack::export::ship::AccessoryMode,
    placements_json: Option<&Path>,
    skel_ext_candidates_json: Option<&Path>,
    material_mappings_json: Option<&Path>,
    raw_dds_dir: Option<&Path>,
    textures_dir: Option<&Path>,
    textures_uri_prefix: Option<&str>,
    armor_json: Option<&Path>,
    ammo_json: Option<&Path>,
    ammo_hull: Option<&str>,
    vehicle_id: Option<&str>,
) -> Result<(), Report> {
    use wowsunpack::export::ship::ShipAssets;
    use wowsunpack::export::ship::ShipExportOptions;

    let assets = ShipAssets::load(vfs)?;

    // Load translations if available (same block as run_export_ship / run_ammo).
    if let Some(version) = game_version {
        let mo_path = wowsunpack::game_data::translations_path(game_dir, version as u32);
        if let Ok(data) = std::fs::read(&mo_path)
            && let Ok(catalog) = gettext::Catalog::parse(&*data)
        {
            assets.set_translations(catalog);
        }
    }

    // Build ShipExportOptions EXACTLY like run_export_ship so the GLB /
    // placements / skel_ext / material-mappings go through an identical path.
    // `damaged` defaults to false (matching `export-ship` without `--damaged`).
    let options = ShipExportOptions {
        lod,
        hull: hull_selection.map(|s| s.to_string()),
        textures: !no_textures,
        damaged: false,
        all_render_sets,
        accessory_mode,
        placements_json_path: placements_json.map(|p| p.to_path_buf()),
        textures_dir: textures_dir.map(|p| p.to_path_buf()),
        textures_uri_prefix: textures_uri_prefix.map(|s| s.to_string()).unwrap_or_else(|| "textures/".to_string()),
        raw_dds_dir: raw_dds_dir.map(|p| p.to_path_buf()),
        material_mappings_json_path: material_mappings_json.map(|p| p.to_path_buf()),
        ..Default::default()
    };
    let ctx = match vehicle_id {
        Some(vid) => assets.load_ship_by_vehicle_id(vid, &options)?,
        None => assets.load_ship(name, &options)?,
    };

    println!(
        "Found {} hull parts, {} mounts ({} unique turrets)",
        ctx.hull_part_names().len(),
        ctx.mount_count(),
        ctx.unique_turret_count()
    );

    let has_armor = ctx.armor_map().is_some() || ctx.hull_splash_bytes().is_some();

    // `debug` is always false here (ingest-ship has no --debug flag, matching
    // `export-ship` without --debug).
    wowsunpack::export::set_debug(false);
    let mut file = std::fs::File::create(output).context("Failed to create output file")?;
    ctx.export_glb(&mut file)?;

    let file_size = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    println!("Exported to {} ({} bytes)", output.display(), file_size);

    // --- Same sidecar emit as run_export_ship @placements/skel/mm ---
    if let Some(path) = placements_json {
        ctx.write_placements_json(path)?;
        let json_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("Placements manifest → {} ({} bytes)", path.display(), json_size);
    }

    if let Some(path) = skel_ext_candidates_json {
        ctx.write_skel_ext_candidates_json(path)?;
        let json_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("Skel-ext candidates → {} ({} bytes)", path.display(), json_size);
    }

    if let Some(path) = material_mappings_json {
        ctx.write_material_mappings_json(path)?;
        let json_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("Material mappings → {} ({} bytes)", path.display(), json_size);
    }

    if has_armor {
        print_armor_legend();
    }

    // --- Armor JSON: reuse THIS ctx, same call as run_armor. ---
    if let Some(path) = armor_json {
        write_armor_materials_json(&ctx, path)?;
        let sz = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("Armor materials table → {} ({} bytes)", path.display(), sz);
    }

    // --- Ammo JSON: reuse ctx.info() + metadata, same path as run_ammo. ---
    if ammo_json.is_some() {
        emit_ammo_json(assets.metadata(), ctx.info(), ammo_hull, ammo_json, vehicle_id)?;
    }

    Ok(())
}

fn print_armor_legend() {
    use wowsunpack::export::gltf_export;

    println!();
    println!("Armor thickness color scale:");
    println!("     0    mm  light gray (no assigned thickness)");
    for entry in gltf_export::armor_color_legend() {
        println!("  {:>4}–{:>4} mm  {}", entry.min_mm as u32, entry.max_mm as u32, entry.color_name);
    }
}

fn run_armor(
    vfs: &VfsPath,
    name: &str,
    game_dir: &Path,
    game_version: Option<u64>,
    hull_selection: Option<&str>,
    json_path: Option<&Path>,
    vehicle_id: Option<&str>,
) -> Result<(), Report> {
    use wowsunpack::export::ship::ShipAssets;
    use wowsunpack::export::ship::ShipExportOptions;
    use wowsunpack::models::geometry;

    let assets = ShipAssets::load(vfs)?;

    // Load translations if available.
    if let Some(version) = game_version {
        let mo_path = wowsunpack::game_data::translations_path(game_dir, version as u32);
        if let Ok(data) = std::fs::read(&mo_path)
            && let Ok(catalog) = gettext::Catalog::parse(&*data)
        {
            assets.set_translations(catalog);
        }
    }

    let options =
        ShipExportOptions { hull: hull_selection.map(|s| s.to_string()), textures: false, ..Default::default() };
    let ctx = match vehicle_id {
        Some(vid) => assets.load_ship_by_vehicle_id(vid, &options)?,
        None => assets.load_ship(name, &options)?,
    };
    let info = ctx.info();
    println!("Ship: {} ({})", info.display_name.as_deref().unwrap_or("?"), info.model_dir);

    let armor_map = ctx.armor_map();

    use wowsunpack::export::gltf_export::collision_material_name;
    use wowsunpack::export::gltf_export::zone_from_material_name;

    // Helper to print armor layer info for materials found in a geometry.
    fn print_armor_layers(
        geom_mat_ids: &std::collections::BTreeSet<u8>,
        amap: &std::collections::HashMap<u32, std::collections::BTreeMap<u32, f32>>,
    ) {
        let mut matched = 0usize;
        for &mid in geom_mat_ids {
            if let Some(layers_map) = amap.get(&(mid as u32)) {
                let layers: Vec<f32> = layers_map.values().copied().collect();
                let total: f32 = layers.iter().sum();
                if total > 0.0 {
                    matched += 1;
                    let mat_name = collision_material_name(mid);
                    let zone = zone_from_material_name(mat_name);
                    let hidden = matches!(zone, "Hull" | "SteeringGear" | "Default");
                    let tag = if hidden { "  [HIDDEN]" } else { "" };
                    let idx_str: Vec<String> = layers_map.iter().map(|(k, v)| format!("mi{k}={v:.0}")).collect();
                    if layers.len() == 1 {
                        println!(
                            "      mat {:>3} ({:<20}) = {:>6.1} mm  [{}]{}",
                            mid,
                            mat_name,
                            total,
                            idx_str.join(", "),
                            tag,
                        );
                    } else {
                        let layer_str: Vec<String> = layers.iter().map(|v| format!("{v:.0}")).collect();
                        println!(
                            "      mat {:>3} ({:<20}) = {:>6.1} mm  (layers: [{}])  [{}]{}",
                            mid,
                            mat_name,
                            total,
                            layer_str.join(", "),
                            idx_str.join(", "),
                            tag,
                        );
                    }
                }
            }
        }
        if matched == 0 {
            println!("      (no GameParams thickness entries for these materials)");
        }
    }

    // Parse geometry for each hull part to inspect armor models.
    let mut armor_model_count = 0u32;
    let mut total_tris = 0usize;

    for (part_name, geom_bytes) in ctx.hull_part_names().iter().zip(ctx.hull_geom_bytes()) {
        let geom = geometry::parse_geometry(geom_bytes)?;

        if geom.armor_models.is_empty() {
            continue;
        }

        println!("\nHull part: {part_name}");
        for am in &geom.armor_models {
            armor_model_count += 1;
            total_tris += am.triangles.len();

            // Compute bounding box and collect material IDs.
            let mut bmin = [f32::MAX; 3];
            let mut bmax = [f32::MIN; 3];
            let mut geom_mat_ids = std::collections::BTreeSet::new();
            for tri in &am.triangles {
                geom_mat_ids.insert(tri.material_id);
                for v in &tri.vertices {
                    for i in 0..3 {
                        bmin[i] = bmin[i].min(v[i]);
                        bmax[i] = bmax[i].max(v[i]);
                    }
                }
            }

            println!("  Armor model: \"{}\"", am.name);
            println!("    Triangles: {}", am.triangles.len());
            println!(
                "    Bounding box: ({:.2}, {:.2}, {:.2}) to ({:.2}, {:.2}, {:.2})",
                bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
            );
            println!("    Materials: {:?}", geom_mat_ids.iter().collect::<Vec<_>>());

            if let Some(amap) = armor_map {
                println!("    GameParams thickness:");
                print_armor_layers(&geom_mat_ids, amap);
            } else {
                println!("    GameParams: no armor data available");
            }

            // Print per-layer bounding boxes for multi-layer materials.
            {
                // Group triangles by (material_id, layer_index) -> (count, bbox_min, bbox_max)
                #[allow(clippy::type_complexity)]
                let mut layer_groups: std::collections::BTreeMap<
                    (u8, u8),
                    (usize, [f32; 3], [f32; 3]),
                > = Default::default();
                for tri in &am.triangles {
                    let key = (tri.material_id, tri.layer_index);
                    let entry = layer_groups.entry(key).or_insert((0, [f32::MAX; 3], [f32::MIN; 3]));
                    entry.0 += 1; // triangle count
                    for v in &tri.vertices {
                        for (i, &coord) in v.iter().enumerate() {
                            entry.1[i] = entry.1[i].min(coord);
                            entry.2[i] = entry.2[i].max(coord);
                        }
                    }
                }

                // Only print if there are any multi-layer materials
                let multi_layer_mats: std::collections::BTreeSet<u8> = layer_groups
                    .keys()
                    .map(|(mid, _)| *mid)
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .filter(|mid| layer_groups.keys().filter(|(m, _)| m == mid).count() > 1)
                    .collect();

                if !multi_layer_mats.is_empty() {
                    println!("    Per-layer spatial extent (multi-layer materials):");
                    for &mid in &multi_layer_mats {
                        let mat_name = collision_material_name(mid);
                        for (&(m, layer), &(count, ref lmin, ref lmax)) in &layer_groups {
                            if m != mid {
                                continue;
                            }
                            println!(
                                "      mat {:>3} layer {} ({:<20}): {:>4} tris, Y [{:.2} .. {:.2}], Z [{:.2} .. {:.2}]",
                                mid, layer, mat_name, count, lmin[1], lmax[1], lmin[2], lmax[2],
                            );
                        }
                    }
                }
            }
        }
    }

    // Turret armor models.
    let turret_names = ctx.turret_model_names();
    for (turret_name, geom_bytes) in turret_names.iter().zip(ctx.turret_geom_bytes()) {
        let geom = geometry::parse_geometry(geom_bytes)?;

        if geom.armor_models.is_empty() {
            continue;
        }

        println!("\nTurret model: {turret_name}");
        for am in &geom.armor_models {
            armor_model_count += 1;
            total_tris += am.triangles.len();

            let mut bmin = [f32::MAX; 3];
            let mut bmax = [f32::MIN; 3];
            let mut geom_mat_ids = std::collections::BTreeSet::new();
            for tri in &am.triangles {
                geom_mat_ids.insert(tri.material_id);
                for v in &tri.vertices {
                    for i in 0..3 {
                        bmin[i] = bmin[i].min(v[i]);
                        bmax[i] = bmax[i].max(v[i]);
                    }
                }
            }

            println!("  Armor model: \"{}\"", am.name);
            println!("    Triangles: {}", am.triangles.len());
            println!(
                "    Bounding box: ({:.2}, {:.2}, {:.2}) to ({:.2}, {:.2}, {:.2})",
                bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2]
            );
            println!("    Materials: {:?}", geom_mat_ids.iter().collect::<Vec<_>>());

            if let Some(amap) = armor_map {
                println!("    GameParams thickness:");
                print_armor_layers(&geom_mat_ids, amap);
            }
        }
    }

    // Zone classification by collision material ID.
    {
        use wowsunpack::export::gltf_export::zone_from_material_name;
        println!("\nZone classification (by collision material):");

        let mut zone_counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        let all_geom_bytes: Vec<&[u8]> = ctx.hull_geom_bytes().into_iter().chain(ctx.turret_geom_bytes()).collect();
        for geom_bytes in &all_geom_bytes {
            if let Ok(geom) = geometry::parse_geometry(geom_bytes) {
                for am in &geom.armor_models {
                    for tri in &am.triangles {
                        let mat_name = collision_material_name(tri.material_id);
                        let zone = zone_from_material_name(mat_name).to_string();
                        *zone_counts.entry(zone).or_default() += 1;
                    }
                }
            }
        }
        for (zone, count) in &zone_counts {
            println!("  {:>20}: {:>5} triangles", zone, count);
        }
    }

    // Summary.
    if let Some(amap) = armor_map {
        let total_materials = amap.len();
        let multi_layer = amap.values().filter(|v| v.len() > 1).count();
        println!(
            "\nSummary: {} armor triangles across {} model(s), GameParams: {} materials ({} multi-layer)",
            total_tris, armor_model_count, total_materials, multi_layer
        );
    } else {
        println!("\nSummary: {} armor triangles across {} model(s), no GameParams data", total_tris, armor_model_count);
    }

    println!("\nTurret armor triangle materials:");
    let interactive = ctx.interactive_armor_meshes()?;
    for mesh in &interactive {
        if mesh.transform.is_none() {
            continue; // skip hull
        }
        // Key by (material_id, model_index) to show per-layer thickness.
        let mut mat_summary: std::collections::BTreeMap<(u8, u32, String), (usize, f32)> = Default::default();
        for ti in &mesh.triangle_info {
            let entry = mat_summary
                .entry((ti.material_id, ti.model_index, ti.material_name.clone()))
                .or_insert((0, ti.thickness_mm));
            entry.0 += 1;
        }
        println!("  {}:", mesh.name);
        for ((mid, layer, mname), (count, thickness)) in &mat_summary {
            println!("    mat {:>3} layer {} ({:<24}) x{:<4} = {:>6.1} mm", mid, layer, mname, count, thickness);
        }
    }

    if let Some(json_path) = json_path {
        write_armor_materials_json(&ctx, json_path)?;
        let sz = std::fs::metadata(json_path).map(|m| m.len()).unwrap_or(0);
        println!("\nArmor materials table → {} ({} bytes)", json_path.display(), sz);
    }

    Ok(())
}

/// Emit the parsed `ArmorMap` + geometry-derived zone aggregation as JSON for
/// sidecar consumption. Shape mirrors the `armor.*` section documented in
/// `tools/toolkit_integration/ARCHITECTURE.md` §"Primary: sidecar
/// `armor.materials_table`".
fn write_armor_materials_json(ctx: &wowsunpack::export::ship::ShipModelContext, path: &Path) -> Result<(), Report> {
    use serde_json::json;
    use wowsunpack::export::gltf_export::collision_material_name;
    use wowsunpack::export::gltf_export::zone_from_material_name;
    use wowsunpack::models::geometry;

    // --- Zone aggregation: walk every armor triangle, group by zone. ---
    //
    // Per-zone: count plates (triangles treated as plates here — one zone can
    // have thousands; consumer cares about triangle-based default thickness,
    // not literal plate-count accuracy), track max + default (mode) thickness.
    #[derive(Default)]
    struct ZoneAccum {
        /// ((material_id, layer_index) → triangle count) for default-thickness mode.
        mat_counts: std::collections::HashMap<(u32, u32), usize>,
        /// max observed per-triangle (own-layer) thickness.
        max_thickness_mm: f32,
        plate_count: usize,
    }
    let armor_map = ctx.armor_map();
    // A triangle's plate thickness is its own layer's value: each layer of a
    // multi-layer material covers a different region of the hull, so the
    // layers are never stacked on one triangle.
    let layer_thickness = |mat_id: u32, layer: u32| -> f32 {
        armor_map.and_then(|m| m.get(&mat_id)).and_then(|layers| layers.get(&layer)).copied().unwrap_or(0.0)
    };
    let mut zones: std::collections::BTreeMap<String, ZoneAccum> = std::collections::BTreeMap::new();
    // Per-material: which zones it appears in.
    let mut mat_to_zones: std::collections::HashMap<u32, std::collections::BTreeSet<String>> =
        std::collections::HashMap::new();
    // Material ids actually referenced by geometry.
    let mut mat_seen: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();

    let all_geom_bytes: Vec<&[u8]> = ctx.hull_geom_bytes().into_iter().chain(ctx.turret_geom_bytes()).collect();
    for geom_bytes in &all_geom_bytes {
        let Ok(geom) = geometry::parse_geometry(geom_bytes) else {
            continue;
        };
        for am in &geom.armor_models {
            for tri in &am.triangles {
                let mat_id = tri.material_id as u32;
                let layer = tri.layer_index as u32;
                let mat_name = collision_material_name(tri.material_id);
                let zone = zone_from_material_name(mat_name).to_string();

                mat_seen.insert(mat_id);
                mat_to_zones.entry(mat_id).or_default().insert(zone.clone());

                let thickness = layer_thickness(mat_id, layer);

                let acc = zones.entry(zone).or_default();
                acc.plate_count += 1;
                *acc.mat_counts.entry((mat_id, layer)).or_insert(0) += 1;
                if thickness > acc.max_thickness_mm {
                    acc.max_thickness_mm = thickness;
                }
            }
        }
    }

    // --- materials_table: id → { thickness_mm, layers, layer_thickness_mm, zones }. ---
    //
    // Include every id the geometry actually references AND every id the
    // armor map carries (some materials may be unused in the current hull
    // but still part of the table, e.g. turret-scoped materials).
    //
    // `layer_thickness_mm` is the per-plate value: `{"<layer_index>": mm}`,
    // keyed by the 1-based layer that the per-vertex `_MATERIAL_ID` packs as
    // `(layer << 8) | material_id`. Zero-mm layers are kept so a lookup for
    // such a plate yields 0 rather than falling back. `thickness_mm` (the sum
    // of `layers`) and `layers` (values in ascending layer order) are kept for
    // older readers; the sum is NOT the thickness of any one plate.
    let mut materials_table = serde_json::Map::new();
    let material_ids: std::collections::BTreeSet<u32> = {
        let mut set = mat_seen.clone();
        if let Some(map) = armor_map {
            for &id in map.keys() {
                set.insert(id);
            }
        }
        set
    };
    for mat_id in &material_ids {
        let layers: Vec<f32> = armor_map
            .and_then(|m| m.get(mat_id))
            .map(|layers_map| layers_map.values().copied().collect())
            .unwrap_or_default();
        // `layers.iter().sum()` on an empty iterator yields `-0.0`, which
        // serialises as "-0.0" — ugly for sidecar diffs. Collapse to +0.0.
        let thickness_mm: f32 = if layers.is_empty() { 0.0 } else { layers.iter().sum() };
        let layer_thickness_mm: serde_json::Map<String, serde_json::Value> = armor_map
            .and_then(|m| m.get(mat_id))
            .map(|layers_map| layers_map.iter().map(|(layer, &mm)| (layer.to_string(), json!(mm))).collect())
            .unwrap_or_default();
        let zones_list: Vec<String> = mat_to_zones.get(mat_id).map(|s| s.iter().cloned().collect()).unwrap_or_default();

        materials_table.insert(
            mat_id.to_string(),
            json!({
                "thickness_mm":       thickness_mm,
                "layers":             layers,
                "layer_thickness_mm": layer_thickness_mm,
                "zones":              zones_list,
            }),
        );
    }

    // --- zones: default_thickness_mm (mode over triangles of their own-layer
    // thickness), max_thickness_mm, plate_count. ---
    let mut zones_out = serde_json::Map::new();
    for (zone, acc) in &zones {
        // "default" thickness = the thickness most common across the zone's
        // triangles, with each triangle voting once for its own layer's
        // thickness. Several (material, layer) plates may share the same
        // thickness; their triangle counts add together so the dominant
        // thickness wins regardless of how WG split the material slots.
        //
        // Tiebreak: when two thicknesses have the same triangle count, pick
        // the heavier. The "default" value is most useful as a conservative
        // damage-calc default — biasing toward heavier armor on a tie
        // matches that intent and makes the result deterministic regardless
        // of HashMap iteration order. (Pre-fix this site picked the
        // most-triangle MATERIAL via `acc.mat_counts.iter().max_by_key(c)`,
        // which depends on `HashMap` iteration order on ties — non-
        // deterministic across runs of the same input.)
        //
        // Quantise thickness to micrometres for the map key so float equality
        // is well-defined; thickness is always positive finite mm so this is
        // safe and round-trip exact for the values we ever see.
        let mut by_thickness: std::collections::HashMap<u32, (f32, usize)> = std::collections::HashMap::new();
        for (&(mat_id, layer), &count) in &acc.mat_counts {
            let thickness = layer_thickness(mat_id, layer);
            let key = (thickness * 1000.0).round() as u32;
            let entry = by_thickness.entry(key).or_insert((thickness, 0));
            entry.1 += count;
        }
        let default_thickness_mm = by_thickness
            .values()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)))
            .map(|(t, _)| *t)
            .unwrap_or(0.0);

        zones_out.insert(
            zone.clone(),
            json!({
                "default_thickness_mm": default_thickness_mm,
                "max_thickness_mm":     acc.max_thickness_mm,
                "plate_count":          acc.plate_count,
            }),
        );
    }

    // --- Hidden zones: matches `print_armor_layers` tagging logic above. ---
    let hidden_zones: Vec<&str> = vec!["Hull", "SteeringGear", "Default"];

    let info = ctx.info();
    let manifest = json!({
        "ship": {
            "model_dir":    info.model_dir,
            "display_name": info.display_name,
        },
        "materials_table": materials_table,
        "zones":           zones_out,
        "hidden_zones":    hidden_zones,
    });

    let file = std::fs::File::create(path).context_with(|| format!("Failed to create {}", path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, &manifest)
        .map_err(|e| rootcause::report!("Failed to serialize armor JSON: {e}"))?;
    writer.write_all(b"\n").ok();
    Ok(())
}

/// `wowsunpack ammo` — emit per-ship ballistic profiles (one entry per
/// loadable shell / torpedo) plus aggregate ranges. See the `Commands::Ammo`
/// docstring for the JSON shape.
///
/// Implementation: walks the `Vehicle.config_data.hull_upgrades` map; for each
/// hull config, unions every mount's `ammo_list` (across `mounts_by_type` and
/// `alternative_mounts`); also folds in the ship-level
/// `main_battery_ammo` / `torpedo_ammo` aggregates that the GameParams
/// provider already collects across `_Hull` and `_Artillery` upgrades.
fn run_ammo(
    vfs: &VfsPath,
    name: &str,
    game_dir: &Path,
    game_version: Option<u64>,
    hull_selection: Option<&str>,
    json_path: Option<&Path>,
    vehicle_id: Option<&str>,
) -> Result<(), Report> {
    use wowsunpack::export::ship::ShipAssets;

    let assets = ShipAssets::load(vfs)?;

    if let Some(version) = game_version {
        let mo_path = wowsunpack::game_data::translations_path(game_dir, version as u32);
        if let Ok(data) = std::fs::read(&mo_path)
            && let Ok(catalog) = gettext::Catalog::parse(&*data)
        {
            assets.set_translations(catalog);
        }
    }

    let info = assets.find_ship(name)?;
    let metadata = assets.metadata();

    emit_ammo_json(metadata, &info, hull_selection, json_path, vehicle_id)
}

/// Resolve every loadable shell / torpedo for a ship and emit the ballistics
/// manifest (and stdout summary). Split out of [`run_ammo`] so a single
/// VFS + GameParams parse (e.g. `ingest-ship`) can drive this without a second
/// `ShipAssets::load`. The behavior is identical to the standalone `ammo`
/// subcommand: same BTreeSet ordering, same serde_json insertion order, same
/// `Warning: ... skipping` prints, byte-identical JSON.
fn emit_ammo_json(
    metadata: &wowsunpack::game_params::provider::GameMetadataProvider,
    info: &wowsunpack::export::ship::ShipInfo,
    hull_selection: Option<&str>,
    json_path: Option<&Path>,
    vehicle_override: Option<&str>,
) -> Result<(), Report> {
    use std::collections::BTreeSet;
    use wowsunpack::game_params::types::GameParamProvider;
    use wowsunpack::game_params::types::Vehicle;

    // Resolve the Vehicle. With `--vehicle`, bind to that exact param (param
    // name or short index); otherwise locate by model_dir (matches what
    // `load_ship` does internally). The explicit form disambiguates ships
    // whose model directory is shared by several params (a current ship + a
    // legacy re-release), where the model_dir search would first-match the
    // wrong one. `param` is held so the `&Vehicle` borrow stays valid.
    let param = if let Some(vid) = vehicle_override {
        metadata
            .game_param_by_name(vid)
            .or_else(|| metadata.game_param_by_index(vid))
            .ok_or_else(|| rootcause::report!("--vehicle {:?} not found in GameParams", vid))?
    } else {
        metadata
            .params()
            .iter()
            .find(|p| {
                p.vehicle()
                    .map(|v| v.model_path().map(|mp| mp.contains(&info.model_dir)).unwrap_or(false))
                    .unwrap_or(false)
            })
            .cloned()
            .ok_or_else(|| rootcause::report!("No Vehicle found for ship '{}'.", info.model_dir))?
    };
    let vehicle: &Vehicle =
        param.vehicle().ok_or_else(|| rootcause::report!("No Vehicle component for ship '{}'.", info.model_dir))?;

    let config_data = vehicle.config_data().ok_or_else(|| {
        rootcause::report!(
            "Ship '{}' has no parsed ShipConfigData (no _Hull upgrades?). Cannot emit ballistics.",
            info.model_dir
        )
    })?;

    // --- Collect every distinct ammo ID this ship can ever fire. ---
    //
    // BTreeSet: deterministic JSON output regardless of HashMap order.
    let mut ammo_ids: BTreeSet<String> = BTreeSet::new();
    for n in &config_data.main_battery_ammo {
        ammo_ids.insert(n.clone());
    }
    for n in &config_data.torpedo_ammo {
        ammo_ids.insert(n.clone());
    }
    for hull_config in config_data.hull_upgrades.values() {
        for mp in hull_config.all_mount_points() {
            for ammo in mp.ammo_list() {
                ammo_ids.insert(ammo.clone());
            }
        }
        for cm in hull_config.alternative_mounts.values() {
            for mp in cm.mounts() {
                for ammo in mp.ammo_list() {
                    ammo_ids.insert(ammo.clone());
                }
            }
        }
    }

    // --- Resolve each ammo ID → Projectile and build the shell entry. ---
    let mut shells = serde_json::Map::new();
    let mut torpedo_max_m: Option<f32> = None;

    for ammo_id in &ammo_ids {
        let Some(param) = metadata.game_param_by_name(ammo_id) else {
            eprintln!("Warning: ammo '{ammo_id}' not found in GameParams; skipping.");
            continue;
        };
        let Some(proj) = param.projectile() else {
            eprintln!("Warning: '{ammo_id}' is not a Projectile; skipping.");
            continue;
        };

        let caliber_mm = proj.bullet_diametr().map(|d| d * 1000.0);
        let max_range_m = proj.max_dist().map(|d| d.to_meters().value());

        // Track torpedo max range across all torp ammos for the ranges section.
        if proj.ammo_type().eq_ignore_ascii_case("Torpedo")
            && let Some(m) = max_range_m
        {
            torpedo_max_m = Some(torpedo_max_m.map_or(m, |prev| prev.max(m)));
        }

        let entry = serde_json::json!({
            "ammo_type":                proj.ammo_type(),
            "caliber_mm":               caliber_mm,
            "mass_kg":                  proj.bullet_mass(),
            "muzzle_velocity_mps":      proj.bullet_speed(),
            "air_drag_coefficient":     proj.bullet_air_drag(),
            "krupp":                    proj.bullet_krupp(),
            "cap":                      proj.bullet_cap(),
            "cap_normalize_max_deg":    proj.bullet_cap_normalize_max_angle(),
            "fuze_arming_threshold_mm": proj.bullet_detonator_threshold(),
            "fuze_delay_s":             proj.bullet_detonator(),
            "ricochet_min_deg":         proj.bullet_ricochet_at(),
            "ricochet_always_deg":      proj.bullet_always_ricochet_at(),
            "alpha_damage":             proj.alpha_damage(),
            "alpha_piercing_he_mm":     proj.alpha_piercing_he(),
            "alpha_piercing_cs_mm":     proj.alpha_piercing_cs(),
            "burn_probability":         proj.burn_prob(),
            "max_range_m":              max_range_m,
        });
        shells.insert(ammo_id.clone(), entry);
    }

    // --- Per-hull ranges: pick the named hull upgrade or fall back to the first. ---
    //
    // Substring match on the upgrade name to mirror `select_hull_mount_points`'s
    // tolerance (so `--hull B` finds `PJUH911_Yamato_1944` etc.).
    let hull_config = if let Some(sel) = hull_selection {
        let needle = sel.to_lowercase();
        config_data
            .hull_upgrades
            .iter()
            .find(|(k, _)| k.to_lowercase().contains(&needle))
            .map(|(_, v)| v)
            .or_else(|| config_data.hull_upgrades.values().next())
    } else {
        // Pick the first by sorted name for determinism (matches
        // `select_hull_mount_points`'s sort).
        let mut sorted: Vec<_> = config_data.hull_upgrades.iter().collect();
        sorted.sort_by_key(|(k, _)| (*k).clone());
        sorted.first().map(|(_, v)| *v)
    };
    let main_battery_m = config_data.main_battery_m.map(|m| m.value());
    let secondary_battery_m = config_data.secondary_battery_m.map(|m| m.value());
    let detection_km = hull_config.map(|hc| hc.detection_km.value());
    let air_detection_km = hull_config.map(|hc| hc.air_detection_km.value());

    let toolkit_version = env!("CARGO_PKG_VERSION");
    let manifest = serde_json::json!({
        "schema_version": 1,
        "ship": {
            "model_dir":    &info.model_dir,
            "display_name": &info.display_name,
            "param_index":  &info.param_index,
            "nation":       &info.nation,
            "species":      &info.species,
            "tier":         info.tier,
        },
        "pipeline": {
            "toolkit_version": toolkit_version,
        },
        "ranges": {
            "main_battery_m":      main_battery_m,
            "secondary_battery_m": secondary_battery_m,
            "torpedo_max_m":       torpedo_max_m,
            "detection_km":        detection_km,
            "air_detection_km":    air_detection_km,
        },
        "shells": shells,
    });

    // Stdout summary regardless of --json (matches `armor` UX).
    println!("Ship: {} ({})", info.display_name.as_deref().unwrap_or("?"), info.model_dir);
    println!("Shells: {}", manifest["shells"].as_object().map(|m| m.len()).unwrap_or(0));
    if let Some(m) = main_battery_m {
        println!("  Main battery range: {:.0} m", m);
    }
    if let Some(m) = secondary_battery_m {
        println!("  Secondary battery range: {:.0} m", m);
    }
    if let Some(m) = torpedo_max_m {
        println!("  Torpedo max range: {:.0} m", m);
    }
    if let Some(km) = detection_km {
        println!("  Sea detection: {:.2} km", km);
    }
    for (ammo_id, entry) in manifest["shells"].as_object().unwrap_or(&serde_json::Map::new()) {
        let ammo_type = entry.get("ammo_type").and_then(|v| v.as_str()).unwrap_or("?");
        let caliber = entry
            .get("caliber_mm")
            .and_then(|v| v.as_f64())
            .map(|c| format!("{:.0}mm", c))
            .unwrap_or_else(|| "?".to_string());
        let mass = entry
            .get("mass_kg")
            .and_then(|v| v.as_f64())
            .map(|m| format!("{:.1}kg", m))
            .unwrap_or_else(|| "?".to_string());
        let speed = entry
            .get("muzzle_velocity_mps")
            .and_then(|v| v.as_f64())
            .map(|s| format!("{:.0}m/s", s))
            .unwrap_or_else(|| "?".to_string());
        println!("  {ammo_id:30} {ammo_type:8} {caliber:8} {mass:10} {speed}");
    }

    if let Some(path) = json_path {
        let file = std::fs::File::create(path).context_with(|| format!("Failed to create {}", path.display()))?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &manifest)
            .map_err(|e| rootcause::report!("Failed to serialize ammo JSON: {e}"))?;
        writer.write_all(b"\n").ok();
        let sz = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("\nBallistics manifest → {} ({} bytes)", path.display(), sz);
    }

    Ok(())
}

/// `(blob_index, record_index)` -> assets.bin paths, captured while the VFS is
/// set up so `--deps-out` can name prototype records read by index.
static DEPS_PROTOTYPE_PATHS: std::sync::OnceLock<HashMap<(usize, usize), Vec<String>>> = std::sync::OnceLock::new();
/// Build number the command ran against, for `--deps-out`.
static DEPS_GAME_VERSION: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

#[derive(Serialize)]
struct GameParamsHashes {
    schema: &'static str,
    build: Option<u64>,
    /// Top-level entity id -> 16-hex-digit hash of its JSON form.
    entities: BTreeMap<String, String>,
}

/// Drop dict entries whose value is "unset": null, false, 0, "", [], or a
/// dict that is empty once pruned. List elements are kept (position
/// matters), but dicts inside them are pruned too.
///
/// Updates routinely add a field to every entity of a type with a default
/// value (build 13357625 added `isKillTagEnabled: false` to all 1260
/// Exteriors). Without pruning, each such addition changes every entity's
/// hash and hides the handful of real edits.
fn prune_unset(value: &mut serde_json::Value) -> bool {
    use serde_json::Value;
    match value {
        Value::Object(map) => {
            map.retain(|_, v| !prune_unset(v));
            map.is_empty()
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                prune_unset(item);
            }
            items.is_empty()
        }
        Value::Null => true,
        Value::Bool(b) => !*b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
    }
}

/// Hash every top-level GameParams entity (see `game-params --entity-hashes`).
///
/// The root is `{realm: {entity_id: entity}}`. Entities in the default realm
/// (`""`) are keyed by id; any other realm prefixes `<realm>:`. Each entity
/// is converted to JSON, pruned of unset fields (see [`prune_unset`]), and
/// hashed with FNV-1a 64. JSON objects have sorted keys, so the hash is the
/// same every run. Adding or removing a field that holds a default value
/// doesn't change the hash; any other edit does.
fn write_gameparams_entity_hashes(
    pickle: &pickled::Value,
    out: &Path,
    game_version: Option<u64>,
) -> Result<usize, Report> {
    let pickled::Value::Dict(root) = pickle else {
        bail!("Unexpected GameParams root element type");
    };
    let root = root.inner();
    // `pickled::Value` isn't `Sync`, so this runs on one thread (~seconds).
    let mut hashed: BTreeMap<String, String> = BTreeMap::new();
    let mut bytes = Vec::new();
    for (realm, value) in root.iter() {
        let realm = match realm {
            HashableValue::String(s) => s.inner().to_string(),
            other => format!("{other:?}"),
        };
        let pickled::Value::Dict(inner) = value else {
            continue;
        };
        for (key, entity) in inner.inner().iter() {
            let HashableValue::String(id) = key else {
                continue;
            };
            let id = id.inner().to_string();
            let name = if realm.is_empty() { id } else { format!("{realm}:{id}") };
            let mut json = serde_json::to_value(entity)?;
            prune_unset(&mut json);
            bytes.clear();
            serde_json::to_writer(&mut bytes, &json)?;
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in &bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            hashed.insert(name, format!("{h:016x}"));
        }
    }
    let count = hashed.len();
    let doc = GameParamsHashes {
        schema: "wowsunpack.gameparams_hashes/v2",
        build: game_version,
        entities: hashed,
    };
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    serde_json::to_writer(BufWriter::new(File::create(out)?), &doc)?;
    Ok(count)
}

/// Content hashes for every assets.bin record, keyed by VFS path.
fn compute_record_hashes(assets_vfs: &AssetsBinVfs) -> HashMap<String, (RecordHash, PrototypeType)> {
    let entries: Vec<(&str, PrototypeType)> = assets_vfs.files_with_type().map(|(p, _, t)| (p, t)).collect();
    entries
        .par_iter()
        .filter_map(|(path, proto_type)| {
            assets_vfs.content_hash(path).map(|hash| (path.to_string(), (hash, *proto_type)))
        })
        .collect()
}

#[derive(Serialize)]
struct DepsFile {
    schema: &'static str,
    build: Option<u64>,
    /// VFS files read from the game packages.
    files: Vec<String>,
    /// assets.bin records read, by path, whether opened through the VFS or
    /// looked up in a parsed prototype database.
    records: Vec<String>,
}

/// Write what the command read (see `--deps-out`).
fn write_deps(path: &Path) -> Result<(), Report> {
    wowsunpack::data::deps::disable();
    let state = wowsunpack::data::deps::take();
    let proto_paths = DEPS_PROTOTYPE_PATHS.get();
    let assets_paths: HashSet<&str> =
        proto_paths.map(|m| m.values().flatten().map(String::as_str).collect()).unwrap_or_default();

    let mut files = std::collections::BTreeSet::new();
    let mut records = std::collections::BTreeSet::new();
    for file in state.files {
        // Every command opens assets.bin to build the VFS; its records are
        // listed individually instead.
        if file.eq_ignore_ascii_case("/content/assets.bin") {
            continue;
        }
        if assets_paths.contains(file.as_str()) {
            records.insert(file);
        } else {
            files.insert(file);
        }
    }
    if let Some(proto_paths) = proto_paths {
        for key in state.prototypes {
            if let Some(paths) = proto_paths.get(&key) {
                records.extend(paths.iter().cloned());
            }
        }
    }

    let out = DepsFile {
        schema: "wowsunpack.deps/v1",
        build: DEPS_GAME_VERSION.get().copied(),
        files: files.into_iter().collect(),
        records: records.into_iter().collect(),
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    serde_json::to_writer(BufWriter::new(File::create(&tmp)?), &out)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn main() -> Result<(), Report> {
    // Pre-parse so the metadata-only `capabilities` subcommand can
    // short-circuit before the game-data setup and the "Finished in"
    // timing line in `run()`. That keeps stdout pure JSON so consumers
    // can pipe the output straight into a parser.
    let args = Args::parse();
    if let Commands::Capabilities { json: _ } = &args.command {
        return handle_capabilities();
    }

    let timestamp = Instant::now();

    let mut args = args;
    let deps_out = args.deps_out.take();
    if deps_out.is_some() {
        wowsunpack::data::deps::enable();
    }

    run_with_args(args)?;

    if let Some(path) = deps_out {
        write_deps(&path)?;
    }

    println!("Finished in {} seconds", (Instant::now() - timestamp).as_secs_f32());

    Ok(())
}

/// Print the capability descriptor as pretty-printed JSON. Always emits
/// JSON regardless of `--json` — the flag is reserved for a future
/// plain-text mode and exists today for parity with sibling commands.
fn handle_capabilities() -> Result<(), Report> {
    let caps = capabilities::build();
    let rendered =
        serde_json::to_string_pretty(&caps).map_err(|e| rootcause::report!("Failed to serialize capabilities: {e}"))?;
    println!("{rendered}");
    Ok(())
}

/// DIAGNOSTIC: dump local + composed-world matrices for a list of bone
/// names (or every node) from a `.visual`. Used to verify rest-pose
/// offsets that skel_ext consumers must compose.
fn run_dump_bones(
    vfs: &VfsPath,
    file: &Path,
    bones: &[String],
    all: bool,
    json_out: Option<&Path>,
) -> Result<(), Report> {
    use wowsunpack::models::assets_bin;
    use wowsunpack::models::visual;

    // Load assets.bin out of the VFS (owns the buffer; db borrows from it).
    let assets_bin_data = load_assets_bin(vfs)?;
    let db = assets_bin::parse_assets_bin(&assets_bin_data)?;

    // Derive .visual sibling path.
    let file_str = file.to_string_lossy().to_string();
    let visual_suffix = match file_str.strip_suffix(".geometry") {
        Some(stem) => format!("{stem}.visual"),
        None => bail!("Path must end with .geometry: {}", file_str),
    };

    let self_id_index = db.build_self_id_index();
    let (vis_location, vis_full_path) = db.resolve_path(&visual_suffix, &self_id_index)?;
    if vis_location.blob_index != 1 {
        bail!("Path {} resolved to blob {} (not VisualPrototype blob 1)", visual_suffix, vis_location.blob_index);
    }
    let vis_data =
        db.get_prototype_data(vis_location, visual::VISUAL_ITEM_SIZE).context("Failed to get visual prototype data")?;
    let vp = visual::parse_visual(vis_data).context("Failed to parse VisualPrototype")?;

    let strings = &db.strings;

    // Resolve names of every node up-front so we can print bone trees.
    let names: Vec<String> =
        vp.nodes.name_ids.iter().map(|&id| strings.get_string_by_id(id).unwrap_or("<unknown>").to_string()).collect();

    // JSON output path: structured, machine-consumable. Used by
    // tools/ship/turret_autorig.py (replaces the legacy
    // gamemodels3d.com hardpoint-tree walker). Suppresses the
    // human-readable stdout to keep capture simple.
    if let Some(json_path) = json_out {
        let asset_id = vis_full_path.rsplit('/').next().and_then(|f| f.strip_suffix(".visual")).unwrap_or("");
        let mut nodes_json = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            let parent = vp.nodes.parent_ids[i];
            let local = vp.nodes.matrices[i].0;
            let world = vp.find_hardpoint_transform(name, strings).unwrap_or(local);
            let (parent_idx, parent_name): (serde_json::Value, serde_json::Value) =
                if parent == 0xFFFF || (parent as usize) >= names.len() {
                    (serde_json::Value::Null, serde_json::Value::Null)
                } else {
                    (serde_json::Value::from(parent as u64), serde_json::Value::from(names[parent as usize].clone()))
                };
            nodes_json.push(serde_json::json!({
                "idx": i,
                "name": name,
                "parent_idx": parent_idx,
                "parent_name": parent_name,
                "local_matrix": local.to_vec(),
                "world_translation": [world[12], world[13], world[14]],
            }));
        }
        let doc = serde_json::json!({
            "schema": "wows_visual_bones/v1",
            "asset_id": asset_id,
            "source_visual": vis_full_path,
            "node_count": names.len(),
            "nodes": nodes_json,
        });
        if let Some(parent) = json_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).context("creating parent dir for --json output")?;
            }
        }
        std::fs::write(json_path, serde_json::to_string_pretty(&doc)?).context("writing --json output")?;
        println!("dump-bones: wrote {} ({} nodes)", json_path.display(), names.len());
        return Ok(());
    }

    println!("=== VisualPrototype: {vis_full_path} ===");
    println!("  Nodes: {}", vp.nodes.name_ids.len());

    let print_node = |i: usize, name: &str| {
        let parent = vp.nodes.parent_ids[i];
        let local = vp.nodes.matrices[i].0;
        let world = vp.find_hardpoint_transform(name, strings).unwrap_or(local);
        let parent_name = if parent == 0xFFFF || (parent as usize) >= names.len() {
            "(none)".to_string()
        } else {
            names[parent as usize].clone()
        };
        println!("  --- node[{}] \"{}\" (parent: {}) ---", i, name, parent_name);
        println!("  local (column-major, last col = translation):");
        for col in 0..4 {
            let row: Vec<String> = (0..4).map(|r| format!("{:>10.5}", local[col * 4 + r])).collect();
            println!("    [col {}] {}", col, row.join("  "));
        }
        println!("  composed-to-root translation: ({:.5}, {:.5}, {:.5})", world[12], world[13], world[14]);
    };

    if all {
        for (i, name) in names.iter().enumerate() {
            print_node(i, name);
        }
        return Ok(());
    }

    let target_bones: Vec<String> = if bones.is_empty() {
        vec!["Scene Root".into(), "Root".into(), "Rotate_Y".into(), "Rotate_Y_BlendBone".into(), "Rotate_X".into()]
    } else {
        bones.to_vec()
    };

    for b in &target_bones {
        match vp.find_node_index_by_name(b, strings) {
            Some(idx) => print_node(idx as usize, b),
            None => println!("  --- bone \"{}\": NOT FOUND ---", b),
        }
    }

    Ok(())
}

fn run_dump_uvs(
    vfs: &VfsPath,
    name: &str,
    _game_dir: &Path,
    _game_version: Option<u64>,
    _hull_selection: Option<&str>,
) -> Result<(), Report> {
    use wowsunpack::models::geometry;
    use wowsunpack::models::vertex_format;

    // Try to find and extract .geometry files matching the name from VFS.
    let mut geom_files: Vec<(String, Vec<u8>)> = Vec::new();

    // Instead of walking VFS (slow), try direct path construction.
    // The user provides a directory name like "JSB001_Kawachi_1912".
    // Geometry files are at content/gameplay/{nation}/ship/{type}/{name}/{name}_{part}.geometry
    // But we do not know nation/type. Just search for the name in known locations.
    let nations = [
        "japan",
        "usa",
        "germany",
        "uk",
        "france",
        "ussr",
        "italy",
        "pan_america",
        "pan_asia",
        "europe",
        "netherlands",
        "spain",
        "commonwealth",
    ];
    let ship_types = ["battleship", "cruiser", "destroyer", "aircarrier", "submarine"];
    let parts = ["", "_Bow", "_MidFront", "_MidBack", "_Stern"];

    for nation in &nations {
        for stype in &ship_types {
            for part in &parts {
                let path = format!("content/gameplay/{nation}/ship/{stype}/{name}/{name}{part}.geometry");
                if let Ok(file_path) = vfs.join(&path)
                    && let Ok(mut f) = file_path.open_file()
                {
                    let mut data = Vec::new();
                    if f.read_to_end(&mut data).is_ok() && !data.is_empty() {
                        geom_files.push((path, data));
                    }
                }
            }
        }
    }

    if geom_files.is_empty() {
        bail!(
            "No .geometry files found for '{}'. Try using the full model directory name (e.g. JSB001_Kawachi_1912).",
            name
        );
    }

    println!(
        "Found {} geometry files for '{}':
",
        geom_files.len(),
        name
    );

    for (path, data) in &geom_files {
        println!("=== {} ({} bytes) ===", path, data.len());

        let geom = match geometry::parse_geometry(data) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("  Failed to parse: {}", e);
                continue;
            }
        };

        println!("  Vertex buffers: {}  Index buffers: {}", geom.merged_vertices.len(), geom.merged_indices.len());
        println!("  Vertex mappings: {}  Index mappings: {}", geom.vertices_mapping.len(), geom.indices_mapping.len());
        for (mi, vm) in geom.vertices_mapping.iter().enumerate() {
            println!(
                "    vert_mapping[{}]: id={} buf={} offset={} count={}",
                mi, vm.mapping_id, vm.merged_buffer_index, vm.items_offset, vm.items_count
            );
        }
        for (mi, im) in geom.indices_mapping.iter().enumerate() {
            println!(
                "    idx_mapping[{}]: id={} buf={} offset={} count={}",
                mi, im.mapping_id, im.merged_buffer_index, im.items_offset, im.items_count
            );
        }
        // Check ALL index ranges against vertex buffers
        // Decode index buffer(s) and check max index vs total vertex count
        for (bi, ibuf) in geom.merged_indices.iter().enumerate() {
            let decoded_i = match ibuf.data.decode() {
                Ok(d) => d,
                Err(_) => continue,
            };
            let idx_size = ibuf.index_size as usize;
            let total_indices = decoded_i.len() / idx_size;
            let max_idx: u32 = match idx_size {
                2 => decoded_i.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).max().unwrap_or(0),
                4 => decoded_i.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).max().unwrap_or(0),
                _ => continue,
            };
            println!("    Index buf {}: {} indices, max_idx={}", bi, total_indices, max_idx);
            // Check each index mapping range
            for im in geom.indices_mapping.iter().filter(|m| m.merged_buffer_index as usize == bi) {
                let idx_start = im.items_offset as usize * idx_size;
                let idx_end = idx_start + im.items_count as usize * idx_size;
                if idx_end > decoded_i.len() {
                    continue;
                }
                let idx_slice = &decoded_i[idx_start..idx_end];
                let max_i: u32 = match idx_size {
                    2 => idx_slice.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).max().unwrap_or(0),
                    4 => idx_slice
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .max()
                        .unwrap_or(0),
                    _ => continue,
                };
                let min_i: u32 = match idx_size {
                    2 => idx_slice.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).min().unwrap_or(0),
                    4 => idx_slice
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .min()
                        .unwrap_or(0),
                    _ => continue,
                };
                println!(
                    "      idx_map id={}: offset={} count={} idx_range=[{}, {}]",
                    im.mapping_id, im.items_offset, im.items_count, min_i, max_i
                );
            }
        }
        // For each vertex mapping, show which vertex ranges exist
        for vbuf_idx in 0..geom.merged_vertices.len() {
            let vbuf = &geom.merged_vertices[vbuf_idx];
            let decoded_v = match vbuf.data.decode() {
                Ok(d) => d,
                Err(_) => continue,
            };
            let stride = vbuf.stride_in_bytes as usize;
            let total_verts = decoded_v.len() / stride;
            println!("    Vertex buf {}: {} total verts (format={})", vbuf_idx, total_verts, vbuf.format_name);
            for vm in geom.vertices_mapping.iter().filter(|m| m.merged_buffer_index as usize == vbuf_idx) {
                println!(
                    "      vert_map id={}: offset={} count={} range=[{}, {})",
                    vm.mapping_id,
                    vm.items_offset,
                    vm.items_count,
                    vm.items_offset,
                    vm.items_offset + vm.items_count
                );
            }
        }

        for (buf_idx, vert_proto) in geom.merged_vertices.iter().enumerate() {
            let format = vertex_format::parse_vertex_format(&vert_proto.format_name);
            let stride = vert_proto.stride_in_bytes as usize;

            let uv_attr = format.attributes.iter().find(|a| a.semantic == vertex_format::AttributeSemantic::TexCoord0);
            let uv_attr = match uv_attr {
                Some(a) => a,
                None => {
                    println!("  Buffer {}: format='{}' stride={} (no UV)", buf_idx, vert_proto.format_name, stride);
                    continue;
                }
            };

            let decoded = match vert_proto.data.decode() {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("  Buffer {}: decode error: {}", buf_idx, e);
                    continue;
                }
            };

            let count = decoded.len() / stride;
            println!(
                "  Buffer {}: format='{}' stride={} vertices={} uv_offset={}",
                buf_idx, vert_proto.format_name, stride, count, uv_attr.offset
            );

            if count == 0 {
                continue;
            }

            let mut f16_u_min = f32::MAX;
            let mut f16_u_max = f32::MIN;
            let mut f16_v_min = f32::MAX;
            let mut f16_v_max = f32::MIN;
            let mut sn_u_min = f32::MAX;
            let mut sn_u_max = f32::MIN;
            let mut sn_v_min = f32::MAX;
            let mut sn_v_max = f32::MIN;

            let sample_count = count.min(15);
            let mut samples = Vec::new();

            for i in 0..count {
                let off = i * stride + uv_attr.offset;
                if off + 4 > decoded.len() {
                    break;
                }
                let raw = &decoded[off..off + 4];
                let u_bits = u16::from_le_bytes([raw[0], raw[1]]);
                let v_bits = u16::from_le_bytes([raw[2], raw[3]]);

                let u_f16 = half::f16::from_bits(u_bits).to_f32();
                let v_f16 = half::f16::from_bits(v_bits).to_f32();
                f16_u_min = f16_u_min.min(u_f16);
                f16_u_max = f16_u_max.max(u_f16);
                f16_v_min = f16_v_min.min(v_f16);
                f16_v_max = f16_v_max.max(v_f16);

                let u_sn = (u_bits as i16) as f32 / 32767.0;
                let v_sn = (v_bits as i16) as f32 / 32767.0;
                sn_u_min = sn_u_min.min(u_sn);
                sn_u_max = sn_u_max.max(u_sn);
                sn_v_min = sn_v_min.min(v_sn);
                sn_v_max = sn_v_max.max(v_sn);

                if i < sample_count {
                    samples.push((i, u_bits, v_bits, u_f16, v_f16, u_sn, v_sn));
                }
            }

            println!(
                "    float16 range:  u=[{:.6}, {:.6}] v=[{:.6}, {:.6}]  span=({:.4}, {:.4})",
                f16_u_min,
                f16_u_max,
                f16_v_min,
                f16_v_max,
                f16_u_max - f16_u_min,
                f16_v_max - f16_v_min
            );
            println!(
                "    snorm16 range:  u=[{:.6}, {:.6}] v=[{:.6}, {:.6}]  span=({:.4}, {:.4})",
                sn_u_min,
                sn_u_max,
                sn_v_min,
                sn_v_max,
                sn_u_max - sn_u_min,
                sn_v_max - sn_v_min
            );

            println!("    Samples:");
            println!(
                "    {:>5}  {:>6} {:>6}  {:>10} {:>10}  {:>10} {:>10}",
                "idx", "u_raw", "v_raw", "f16_u", "f16_v", "sn16_u", "sn16_v"
            );
            for &(i, ub, vb, uf, vf, us, vs) in &samples {
                println!(
                    "    {:>5}  0x{:04X} 0x{:04X}  {:>10.6} {:>10.6}  {:>10.6} {:>10.6}",
                    i, ub, vb, uf, vf, us, vs
                );
            }
            // Also dump first 5 vertices with BOTH position and UV
            let pos_attr = format.attributes.iter().find(|a| a.semantic == vertex_format::AttributeSemantic::Position);
            if let Some(pa) = pos_attr {
                println!("    Position+UV correlation (first 10 verts):");
                for i in 0..count.min(10) {
                    let poff = i * stride + pa.offset;
                    let uoff = i * stride + uv_attr.offset;
                    if poff + 12 > decoded.len() || uoff + 4 > decoded.len() {
                        break;
                    }
                    let x = f32::from_le_bytes(decoded[poff..poff + 4].try_into().unwrap());
                    let y = f32::from_le_bytes(decoded[poff + 4..poff + 8].try_into().unwrap());
                    let z = f32::from_le_bytes(decoded[poff + 8..poff + 12].try_into().unwrap());
                    let raw = &decoded[uoff..uoff + 4];
                    let u_bits = u16::from_le_bytes([raw[0], raw[1]]);
                    let v_bits = u16::from_le_bytes([raw[2], raw[3]]);
                    let u = half::f16::from_bits(u_bits).to_f32();
                    let v = half::f16::from_bits(v_bits).to_f32();
                    println!("      v[{}]: pos=({:.2}, {:.2}, {:.2}) uv=({:.6}, {:.6})", i, x, y, z, u, v);
                }
                println!();
            }
        }
    }

    Ok(())
}
