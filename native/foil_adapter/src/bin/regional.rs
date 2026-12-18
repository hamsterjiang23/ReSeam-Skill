//! Expose Foil's cut costs on the same indexed mesh used for parameterization.
//! Unlike the comparison CLI, a region may never weld distinct original IDs.
use foil_core::{
    mesh::{parse_obj_str, PreparedMesh}, pack, parameterize, segment, visibility, MeshInput, UnwrapConfig,
};
use serde_json::{json, Value};
use std::{env, fs, path::PathBuf, time::Instant};

// Mirror foil-core 0ab1d816's private normalize_to_unit_size. Only vertices
// referenced by these faces contribute to the bounds and radius.
fn normalized(input: &MeshInput) -> MeshInput {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &v in input.faces.iter().flatten() {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(input.positions[v][axis]);
            hi[axis] = hi[axis].max(input.positions[v][axis]);
        }
    }
    let half = (0..3).map(|a| 0.5*hi[a] - 0.5*lo[a]).fold(0f64, f64::max);
    if !(half > 0.0 && half.is_finite()) {
        return input.clone();
    }
    let mut output = input.clone();
    for p in &mut output.positions {
        for a in 0..3 {
            p[a] = (p[a] - (0.5*lo[a]+0.5*hi[a])) / half;
        }
    }
    let radius = input.faces.iter().flatten().map(|&v| {
        let [x,y,z] = output.positions[v];
        x*x+y*y+z*z
    }).fold(0f64, f64::max).sqrt();
    if !(radius > 0.0 && radius.is_finite()) {
        return input.clone();
    }
    for p in output.positions.iter_mut().flatten() {
        *p /= radius;
    }
    output
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(env::args_os().nth(1).ok_or("expected a working directory")?);
    let mut input = parse_obj_str(&fs::read_to_string(dir.join("input.obj"))?)?;
    let settings: Value = serde_json::from_slice(&fs::read(dir.join("settings.json"))?)?;
    let config: UnwrapConfig = serde_json::from_value(settings["config"].clone())?;
    if config.weld_positions || config.fast_mode {
        return Err("regional requires weld_positions=false, fast_mode=false".into());
    }
    input.forced_seams = serde_json::from_value(settings["forced_seams"].clone())?;
    input.face_groups = serde_json::from_value(settings["face_groups"].clone())?;
    if input.faces.is_empty()
        || input.face_groups.len() != input.faces.len()
        || input.positions.iter().flatten().any(|v| !v.is_finite())
        || input.faces.iter().flatten().chain(input.forced_seams.iter().flatten()).any(|&v| v>=input.positions.len()) {
        return Err("invalid indexed region".into());
    }
    let start = Instant::now();
    let mesh = PreparedMesh::from_input(&normalized(&input));
    let vis = visibility::compute_edge_visibility(&mesh, config.rays_per_edge);
    let costs = visibility::compute_cut_costs(&mesh, &vis);
    let rows: Vec<_> = mesh.edges.iter().enumerate().map(|(i,e)| {
        let a = mesh.manifold_to_original[e.vertex_a];
        let b = mesh.manifold_to_original[e.vertex_b];
        json!({
            "edge":[a.min(b),a.max(b)], "visibility":vis[i], "cost":costs[i],
            "dihedral_deg":e.signed_dihedral_deg, "unit_length":e.length,
            "forced":e.is_forced_seam, "protected":e.is_locked_interior,
            "boundary":e.is_boundary, "face_pair":e.face_pair
        })
    }).collect();
    fs::write(dir.join("scores.json"), serde_json::to_vec(&rows)?)?;
    let charts = match settings["strategy"].as_str() {
        Some("standard") => segment::build_disk_charts(&mesh, &costs),
        // ReSeam option: the caller has already identified this region.
        // Skip the crease/normal-cone partition, retain Foil's disk cutting,
        // stretch / intersection splitting and packing.
        Some("part_disk") => segment::cut_group_to_disks(
            &mesh, &(0..input.faces.len()).collect::<Vec<_>>(), &costs, 0
        ),
        _ => return Err("unknown segmentation strategy".into()),
    };
    let initial = charts.len();
    let (solved, splits) = parameterize::parameterize_charts(&mesh, charts, &costs, &config);
    let count = solved.len();
    let (mut result, scale) = pack::pack_charts(&mesh, solved, &config);
    result.positions = input.positions;
    result.face_positions = input.faces;
    let stats = json!({"initial_charts":initial, "chart_count":count, "pack_scale":scale,
        "edge_count":rows.len(), "split_count":splits, "elapsed_seconds":start.elapsed().as_secs_f64()});
    fs::write(dir.join("raw.json"),serde_json::to_vec(&result)?)?;
    fs::write(dir.join("stats.json"),serde_json::to_vec_pretty(&stats)?)?;
    Ok(())
}
