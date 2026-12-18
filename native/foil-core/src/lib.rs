#![forbid(unsafe_code)]

mod fast_hash;
pub mod bvh;
pub mod mesh;
pub mod pack;
pub mod parameterize;
pub mod segment;
pub mod visibility;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshInput {
    pub positions: Vec<[f64; 3]>,
    pub faces: Vec<[usize; 3]>,
    #[serde(default)]
    pub forced_seams: Vec<[usize; 2]>,
    #[serde(default)]
    pub face_groups: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UvOutput {
    pub positions: Vec<[f64; 3]>,
    pub uvs: Vec<[f64; 2]>,
    pub face_positions: Vec<[usize; 3]>,
    pub face_uvs: Vec<[usize; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnwrapConfig {
    /// Gutter between islands, in texels of `resolution`. The packer caps it at 16 cells of
    /// its 1024 grid, which is 16 texels at 1024 and 2 texels at 128.
    pub margin_px: usize,
    /// Texture size the atlas is meant for. Packing always runs on a 1024 grid; this only
    /// converts `margin_px` so the gutter holds at the size you bake at.
    pub resolution: usize,
    pub sd_limit: f64,
    pub rays_per_edge: usize,
    pub max_split_depth: usize,
    #[serde(default)]
    pub fast_mode: bool,
    /// Treat vertices at exactly the same place as one vertex. Turn it off to keep every
    /// repeated vertex as a border.
    #[serde(default = "default_weld_positions")]
    pub weld_positions: bool,
}

fn default_weld_positions() -> bool {
    true
}

impl Default for UnwrapConfig {
    fn default() -> Self {
        Self {
            margin_px: 4,
            resolution: 1024,
            sd_limit: 4.2,
            rays_per_edge: 24,
            max_split_depth: 4,
            fast_mode: false,
            weld_positions: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnwrapStats {
    pub chart_count: usize,
    pub pack_scale: f64,
    pub runtime_ms: f64,
    pub edge_count: usize,
    pub split_count: usize,
    #[serde(default)]
    pub prep_ms: f64,
    #[serde(default)]
    pub visibility_ms: f64,
    #[serde(default)]
    pub segment_ms: f64,
    #[serde(default)]
    pub parameterize_ms: f64,
    #[serde(default)]
    pub pack_ms: f64,
}

#[cfg(not(target_arch = "wasm32"))]
struct StageTimer(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl StageTimer {
    fn start() -> Self {
        Self(std::time::Instant::now())
    }
    fn elapsed_ms_and_reset(&mut self) -> f64 {
        let now = std::time::Instant::now();
        let elapsed = (now - self.0).as_secs_f64() * 1000.0;
        self.0 = now;
        elapsed
    }
}

#[cfg(target_arch = "wasm32")]
struct StageTimer;

#[cfg(target_arch = "wasm32")]
impl StageTimer {
    fn start() -> Self {
        Self
    }
    fn elapsed_ms_and_reset(&mut self) -> f64 {
        0.0
    }
}

/// Rejects input the pipeline cannot handle, with a message that names the offending element.
fn validate_input(input: &MeshInput) -> Result<(), String> {
    let vertex_count = input.positions.len();
    for (vertex_index, position) in input.positions.iter().enumerate() {
        if !position.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(format!(
                "Vertex {vertex_index} has a NaN or infinite coordinate; pass finite positions"
            ));
        }
    }
    for (face_index, face) in input.faces.iter().enumerate() {
        if face.iter().any(|&vertex_index| vertex_index >= vertex_count) {
            return Err(format!(
                "Face {face_index} references a vertex outside 0..{vertex_count}"
            ));
        }
    }
    for (seam_index, seam) in input.forced_seams.iter().enumerate() {
        if seam.iter().any(|&vertex_index| vertex_index >= vertex_count) {
            return Err(format!(
                "Forced seam {seam_index} references a vertex outside 0..{vertex_count}"
            ));
        }
    }
    Ok(())
}

/// Returns a copy of the input moved to the origin and scaled so the farthest used vertex sits
/// at distance 1 from the bounding-box centre.
///
/// The pipeline has absolute tolerances (ray offsets, degenerate-area cutoffs), so without this
/// the same shape in millimetres and in metres gets different seams. UVs do not depend on the
/// size of the mesh, so the caller's positions go back into the output unchanged.
fn normalize_to_unit_size(input: &MeshInput) -> MeshInput {
    let mut lowest = [f64::INFINITY; 3];
    let mut highest = [f64::NEG_INFINITY; 3];
    for face in &input.faces {
        for &vertex_index in face {
            let position = input.positions[vertex_index];
            for axis in 0..3 {
                lowest[axis] = lowest[axis].min(position[axis]);
                highest[axis] = highest[axis].max(position[axis]);
            }
        }
    }
    let centre = [
        0.5 * lowest[0] + 0.5 * highest[0],
        0.5 * lowest[1] + 0.5 * highest[1],
        0.5 * lowest[2] + 0.5 * highest[2],
    ];
    let half_extent = (0..3)
        .map(|axis| 0.5 * highest[axis] - 0.5 * lowest[axis])
        .fold(0.0_f64, f64::max);
    if !(half_extent > 0.0 && half_extent.is_finite()) {
        return input.clone();
    }

    // Dividing by the half extent first keeps the distance below sqrt(3), so it cannot overflow.
    let to_box = |position: [f64; 3]| -> [f64; 3] {
        [
            (position[0] - centre[0]) / half_extent,
            (position[1] - centre[1]) / half_extent,
            (position[2] - centre[2]) / half_extent,
        ]
    };
    let mut farthest_sq = 0.0_f64;
    for face in &input.faces {
        for &vertex_index in face {
            farthest_sq = farthest_sq.max(mesh::norm_sq3(to_box(input.positions[vertex_index])));
        }
    }
    let farthest = farthest_sq.sqrt();
    if !(farthest > 0.0 && farthest.is_finite()) {
        return input.clone();
    }

    let mut normalized = input.clone();
    for position in &mut normalized.positions {
        let boxed = to_box(*position);
        *position = [boxed[0] / farthest, boxed[1] / farthest, boxed[2] / farthest];
    }
    normalized
}

/// Returns a copy of the input where vertices at exactly the same place share one index.
///
/// Exported meshes often repeat a vertex once per normal or per old UV island. Without welding
/// every repeat reads as an open border, so a model can fall apart into one chart per polygon.
/// A face that would collapse (two corners at one place) keeps its own vertices.
fn weld_coincident_positions(input: &MeshInput) -> MeshInput {
    let mut index_by_position: std::collections::HashMap<[u64; 3], usize> =
        std::collections::HashMap::with_capacity(input.positions.len());
    let mut welded_positions: Vec<[f64; 3]> = Vec::with_capacity(input.positions.len());
    let mut welded_index = Vec::with_capacity(input.positions.len());
    for position in &input.positions {
        // Adding 0.0 turns -0.0 into 0.0, so the two compare as one place.
        let key = [
            (position[0] + 0.0).to_bits(),
            (position[1] + 0.0).to_bits(),
            (position[2] + 0.0).to_bits(),
        ];
        let next_index = welded_positions.len();
        let index = *index_by_position.entry(key).or_insert(next_index);
        if index == next_index {
            welded_positions.push(*position);
        }
        welded_index.push(index);
    }
    if welded_positions.len() == input.positions.len() {
        return input.clone();
    }

    let mut welded_faces = Vec::with_capacity(input.faces.len());
    for face in &input.faces {
        let welded_face = [welded_index[face[0]], welded_index[face[1]], welded_index[face[2]]];
        let collapses = welded_face[0] == welded_face[1]
            || welded_face[1] == welded_face[2]
            || welded_face[0] == welded_face[2];
        if collapses {
            let first_private = welded_positions.len();
            for &vertex_index in face {
                welded_positions.push(input.positions[vertex_index]);
            }
            welded_faces.push([first_private, first_private + 1, first_private + 2]);
        } else {
            welded_faces.push(welded_face);
        }
    }
    let welded_seams = input
        .forced_seams
        .iter()
        .map(|seam| [welded_index[seam[0]], welded_index[seam[1]]])
        .collect();

    MeshInput {
        positions: welded_positions,
        faces: welded_faces,
        forced_seams: welded_seams,
        face_groups: input.face_groups.clone(),
    }
}

pub fn unwrap_and_pack(
    input: &MeshInput,
    config: &UnwrapConfig,
) -> Result<(UvOutput, UnwrapStats), String> {
    if input.positions.is_empty() || input.faces.is_empty() {
        return Err("Input mesh has no vertices or faces".to_string());
    }
    validate_input(input)?;

    let mut timer = StageTimer::start();
    // Weld on the input coordinates: scaling can round two distinct places to one.
    let pipeline_input = if config.weld_positions {
        normalize_to_unit_size(&weld_coincident_positions(input))
    } else {
        normalize_to_unit_size(input)
    };
    let prepared = mesh::PreparedMesh::from_input(&pipeline_input);
    let prep_ms = timer.elapsed_ms_and_reset();

    let effective_rays = if config.fast_mode {
        config.rays_per_edge.min(12)
    } else {
        config.rays_per_edge
    };
    let edge_visibilities = visibility::compute_edge_visibility(&prepared, effective_rays);
    let cut_costs = visibility::compute_cut_costs(&prepared, &edge_visibilities);
    let visibility_ms = timer.elapsed_ms_and_reset();

    let initial_charts = segment::build_disk_charts(&prepared, &cut_costs);
    let segment_ms = timer.elapsed_ms_and_reset();

    let (parameterized_charts, split_count) =
        parameterize::parameterize_charts(&prepared, initial_charts, &cut_costs, config);
    let parameterize_ms = timer.elapsed_ms_and_reset();

    let chart_count = parameterized_charts.len();
    let (mut uv_output, pack_scale) = pack::pack_charts(&prepared, parameterized_charts, config);
    uv_output.positions.clone_from(&input.positions);
    uv_output.face_positions.clone_from(&input.faces);
    let pack_ms = timer.elapsed_ms_and_reset();

    Ok((
        uv_output,
        UnwrapStats {
            chart_count,
            pack_scale,
            runtime_ms: 0.0,
            edge_count: prepared.edges.len(),
            split_count,
            prep_ms,
            visibility_ms,
            segment_ms,
            parameterize_ms,
            pack_ms,
        },
    ))
}
