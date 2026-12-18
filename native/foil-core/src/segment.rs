use std::cmp::Ordering;
use crate::fast_hash::{HashMap, HashSet};
use std::collections::{BinaryHeap, VecDeque};

use crate::mesh::{add3, dot3, norm_sq3, scale3, PreparedMesh};

#[derive(Debug, Clone)]
pub struct ChartDisk {
    pub global_faces: Vec<usize>,
    pub local_positions: Vec<[f64; 3]>,
    pub local_faces: Vec<[usize; 3]>,
    pub local_to_global_vert: Vec<usize>,
    pub boundary_loop: Vec<usize>,
    pub local_edge_cut_costs: HashMap<(usize, usize), f64>,
}

#[derive(Clone, Copy)]
struct HeapItem {
    cost: f64,
    vertex: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.vertex == other.vertex
    }
}
impl Eq for HeapItem {}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.vertex.cmp(&other.vertex))
    }
}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(size: usize) -> Self {
        Self {
            parent: (0..size).collect(),
        }
    }
    fn find(&mut self, mut node: usize) -> usize {
        while self.parent[node] != node {
            self.parent[node] = self.parent[self.parent[node]];
            node = self.parent[node];
        }
        node
    }
    fn union(&mut self, first: usize, second: usize) -> bool {
        let root_a = self.find(first);
        let root_b = self.find(second);
        if root_a == root_b {
            return false;
        }
        self.parent[root_b] = root_a;
        true
    }
}

fn compute_manifold_bilateral_normals(mesh: &PreparedMesh) -> (Vec<[f64; 3]>, Vec<bool>) {
    let face_count = mesh.faces.len();
    let mut is_interior_manifold = vec![false; face_count];

    for face_index in 0..face_count {
        if mesh.face_areas[face_index] <= 1e-12 {
            continue;
        }
        let mut clean_manifold = true;
        for corner_index in 0..3 {
            let edge_index = mesh.face_edge_indices[face_index][corner_index];
            let edge = &mesh.edges[edge_index];
            if mesh.face_neighbors[face_index][corner_index].is_none()
                || edge.is_boundary
                || edge.is_non_manifold
                || edge.is_forced_seam
            {
                clean_manifold = false;
                break;
            }
        }
        is_interior_manifold[face_index] = clean_manifold;
    }

    let mut smoothed_normals = mesh.face_normals.clone();
    let sigma_rad = 32.0_f64.to_radians();
    let max_blend_cos = 62.0_f64.to_radians().cos();

    for _pass in 0..2 {
        let mut next_normals = smoothed_normals.clone();
        for face_index in 0..face_count {
            if !is_interior_manifold[face_index] {
                continue;
            }
            let center_normal = smoothed_normals[face_index];
            let mut accum = scale3(center_normal, mesh.face_areas[face_index]);

            for corner_index in 0..3 {
                if let Some(neighbor_index) = mesh.face_neighbors[face_index][corner_index] {
                    if !is_interior_manifold[neighbor_index] {
                        continue;
                    }
                    let neighbor_normal = smoothed_normals[neighbor_index];
                    let cosine = dot3(center_normal, neighbor_normal).clamp(-1.0, 1.0);
                    if cosine >= max_blend_cos {
                        let angle_rad = cosine.acos();
                        let ratio = angle_rad / sigma_rad;
                        let range_weight = (-0.5 * ratio * ratio).exp();
                        let weight = mesh.face_areas[neighbor_index] * range_weight;
                        accum = add3(accum, scale3(neighbor_normal, weight));
                    }
                }
            }

            let accum_norm_sq = norm_sq3(accum);
            if accum_norm_sq > 1e-16 {
                next_normals[face_index] = scale3(accum, 1.0 / accum_norm_sq.sqrt());
            }
        }
        smoothed_normals = next_normals;
    }

    (smoothed_normals, is_interior_manifold)
}

#[inline]
fn effective_crease_deg(
    mesh: &PreparedMesh,
    smoothed_normals: &[[f64; 3]],
    is_interior_manifold: &[bool],
    face_a: usize,
    face_b: usize,
    edge_id: usize,
) -> f64 {
    if is_interior_manifold[face_a] && is_interior_manifold[face_b] {
        dot3(smoothed_normals[face_a], smoothed_normals[face_b])
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    } else {
        mesh.edges[edge_id].signed_dihedral_deg.abs()
    }
}

pub fn build_disk_charts(mesh: &PreparedMesh, cut_costs: &[f64]) -> Vec<ChartDisk> {
    let face_count = mesh.faces.len();
    let (smoothed_normals, is_interior_manifold) = compute_manifold_bilateral_normals(mesh);
    let mut visited = vec![false; face_count];
    let mut raw_groups: Vec<Vec<usize>> = Vec::new();

    // Step 1: Pre-segment along strong hard creases (>= 42 deg).
    // For CAD-like components (with >= 6% sharp edges), also break extreme normal-cone bends (> 92 deg).
    for seed in 0..face_count {
        if visited[seed] {
            continue;
        }
        let mut comp_faces = Vec::new();
        let mut queue = VecDeque::new();
        visited[seed] = true;
        queue.push_back(seed);
        let mut sharp_count = 0usize;
        let mut interior_count = 0usize;

        while let Some(face_id) = queue.pop_front() {
            comp_faces.push(face_id);
            for corner in 0..3 {
                let edge_id = mesh.face_edge_indices[face_id][corner];
                if let Some(neighbor) = mesh.face_neighbors[face_id][corner] {
                    interior_count += 1;
                    if !mesh.edges[edge_id].is_locked_interior
                        && (mesh.edges[edge_id].is_forced_seam
                            || effective_crease_deg(
                                mesh,
                                &smoothed_normals,
                                &is_interior_manifold,
                                face_id,
                                neighbor,
                                edge_id,
                            ) >= 42.0)
                    {
                        sharp_count += 1;
                        continue;
                    }
                    if !visited[neighbor] {
                        visited[neighbor] = true;
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        let is_cad_like = interior_count > 0 && (sharp_count as f64 / interior_count as f64) >= 0.06;
        if is_cad_like && comp_faces.len() > 24 {
            let sub_groups = split_by_normal_cone(
                mesh,
                &comp_faces,
                92.0_f64.to_radians().cos(),
                &smoothed_normals,
                &is_interior_manifold,
            );
            raw_groups.extend(sub_groups);
        } else {
            raw_groups.push(comp_faces);
        }
    }

    let mut charts = Vec::new();
    for group in raw_groups {
        let mut group_disks = cut_group_to_disks(mesh, &group, cut_costs, 0);
        charts.append(&mut group_disks);
    }
    charts
}

fn split_by_normal_cone(
    mesh: &PreparedMesh,
    group: &[usize],
    min_cos: f64,
    smoothed_normals: &[[f64; 3]],
    is_interior_manifold: &[bool],
) -> Vec<Vec<usize>> {
    let group_set: HashSet<usize> = group.iter().copied().collect();
    let mut visited: HashSet<usize> = HashSet::with_capacity_and_hasher(group.len(), Default::default());
    let mut ordered = group.to_vec();
    ordered.sort_by(|&a_id, &b_id| {
        mesh.face_areas[b_id]
            .partial_cmp(&mesh.face_areas[a_id])
            .unwrap_or(Ordering::Equal)
    });

    let mut result = Vec::new();
    for seed in ordered {
        if visited.contains(&seed) {
            continue;
        }
        let seed_normal = smoothed_normals[seed];
        let mut sub = Vec::new();
        let mut queue = VecDeque::new();
        visited.insert(seed);
        queue.push_back(seed);
        while let Some(face_id) = queue.pop_front() {
            sub.push(face_id);
            for corner in 0..3 {
                let edge_id = mesh.face_edge_indices[face_id][corner];
                if let Some(neighbor) = mesh.face_neighbors[face_id][corner] {
                    let is_locked = mesh.edges[edge_id].is_locked_interior;
                    if !is_locked
                        && (mesh.edges[edge_id].is_forced_seam
                            || effective_crease_deg(
                                mesh,
                                smoothed_normals,
                                is_interior_manifold,
                                face_id,
                                neighbor,
                                edge_id,
                            ) >= 42.0)
                    {
                        continue;
                    }
                    if group_set.contains(&neighbor)
                        && !visited.contains(&neighbor)
                        && (is_locked || dot3(smoothed_normals[neighbor], seed_normal) >= min_cos)
                    {
                        visited.insert(neighbor);
                        queue.push_back(neighbor);
                    }
                }
            }
        }
        result.push(sub);
    }
    result
}

pub fn cut_group_to_disks(
    mesh: &PreparedMesh,
    group_faces: &[usize],
    cut_costs: &[f64],
    depth: usize,
) -> Vec<ChartDisk> {
    if group_faces.is_empty() {
        return Vec::new();
    }
    let group_set: HashSet<usize> = group_faces.iter().copied().collect();
    let mut seen: HashSet<usize> = HashSet::with_capacity_and_hasher(group_faces.len(), Default::default());
    let mut components: Vec<Vec<usize>> = Vec::new();

    for &seed in group_faces {
        if seen.contains(&seed) {
            continue;
        }
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        seen.insert(seed);
        queue.push_back(seed);
        while let Some(face_id) = queue.pop_front() {
            comp.push(face_id);
            for corner in 0..3 {
                if let Some(neighbor) = mesh.face_neighbors[face_id][corner] {
                    if group_set.contains(&neighbor) && !seen.contains(&neighbor) {
                        seen.insert(neighbor);
                        queue.push_back(neighbor);
                    }
                }
            }
        }
        components.push(comp);
    }

    let mut out = Vec::new();
    for comp in components {
        if let Some(disk) = make_single_disk_or_split(mesh, &comp, cut_costs, depth) {
            out.extend(disk);
        }
    }
    out
}

fn make_single_disk_or_split(
    mesh: &PreparedMesh,
    comp_faces: &[usize],
    cut_costs: &[f64],
    depth: usize,
) -> Option<Vec<ChartDisk>> {
    if comp_faces.is_empty() {
        return None;
    }
    if comp_faces.len() == 1 {
        let face_id = comp_faces[0];
        let global_tri = mesh.faces[face_id];
        let local_positions = vec![
            mesh.positions[global_tri[0]],
            mesh.positions[global_tri[1]],
            mesh.positions[global_tri[2]],
        ];
        return Some(vec![ChartDisk {
            global_faces: vec![face_id],
            local_positions,
            local_faces: vec![[0, 1, 2]],
            local_to_global_vert: global_tri.to_vec(),
            boundary_loop: vec![0, 1, 2],
            local_edge_cut_costs: HashMap::default(),
        }]);
    }

    let mut face_to_local: HashMap<usize, usize> = HashMap::with_capacity_and_hasher(comp_faces.len(), Default::default());
    for (local_id, &global_face) in comp_faces.iter().enumerate() {
        face_to_local.insert(global_face, local_id);
    }

    // Collect chart-internal edges (both faces in comp_faces) and chart boundary edges.
    let mut interior_edges: Vec<(usize, usize, usize, f64)> = Vec::new();
    let mut interior_edge_set: HashSet<usize> = HashSet::default();
    let mut forced_cut_edges: Vec<usize> = Vec::new();
    let mut pinned_verts: HashSet<usize> = HashSet::default();

    for (local_f, &global_f) in comp_faces.iter().enumerate() {
        for corner in 0..3 {
            let edge_id = mesh.face_edge_indices[global_f][corner];
            let edge = &mesh.edges[edge_id];
            if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                if let Some(&neighbor_local) = face_to_local.get(&neighbor) {
                    if local_f < neighbor_local {
                        if edge.is_forced_seam {
                            forced_cut_edges.push(edge_id);
                            pinned_verts.insert(edge.vertex_a);
                            pinned_verts.insert(edge.vertex_b);
                        } else {
                            interior_edges.push((edge_id, local_f, neighbor_local, cut_costs[edge_id]));
                            interior_edge_set.insert(edge_id);
                        }
                    }
                    continue;
                }
            }
            pinned_verts.insert(edge.vertex_a);
            pinned_verts.insert(edge.vertex_b);
        }
    }

    // Dual Maximum Spanning Tree: keep high-cost edges uncut, put low-cost edges into cut-graph.
    interior_edges.sort_by(|first, second| {
        second.3.partial_cmp(&first.3).unwrap_or(Ordering::Equal)
    });
    let mut dsu = DisjointSet::new(comp_faces.len());
    let mut cut_edge_ids: HashSet<usize> = HashSet::default();
    for &(edge_id, face_a, face_b, _) in &interior_edges {
        if !dsu.union(face_a, face_b) {
            cut_edge_ids.insert(edge_id);
        }
    }
    for edge_id in forced_cut_edges {
        cut_edge_ids.insert(edge_id);
    }

    // If the component is completely closed (no boundary vertices), seed a short low-cost slit
    // on the lowest-visibility/cheapest edge path and pin its two endpoints so pruning preserves it.
    if pinned_verts.is_empty() && !interior_edges.is_empty() {
        let mut cheap_adj: HashMap<usize, Vec<(usize, usize)>> = HashMap::default();
        for &(edge_id, _, _, _) in &interior_edges {
            let edge = &mesh.edges[edge_id];
            cheap_adj.entry(edge.vertex_a).or_default().push((edge.vertex_b, edge_id));
            cheap_adj.entry(edge.vertex_b).or_default().push((edge.vertex_a, edge_id));
        }

        // Start from the cheapest interior edge and extend a short low-cost slit (~4-8 edges).
        let cheapest = *interior_edges.last().unwrap();
        let seed_edge = cheapest.0;
        let mut slit_edges = vec![seed_edge];
        let mut end_a = mesh.edges[seed_edge].vertex_a;
        let mut end_b = mesh.edges[seed_edge].vertex_b;
        let mut used_verts: HashSet<usize> = [end_a, end_b].into_iter().collect();
        let target_slit_edges = (comp_faces.len() as f64).sqrt().round().clamp(4.0, 22.0) as usize;

        for step in 1..target_slit_edges {
            let tip = if step % 2 == 1 { end_a } else { end_b };
            let mut best_next: Option<(usize, usize, f64)> = None;
            if let Some(nbrs) = cheap_adj.get(&tip) {
                for &(nxt_v, eid) in nbrs {
                    if !used_verts.contains(&nxt_v) {
                        let cost = cut_costs[eid] / mesh.edges[eid].length.max(1e-6);
                        if best_next.is_none_or(|b| cost < b.2) {
                            best_next = Some((nxt_v, eid, cost));
                        }
                    }
                }
            }
            if let Some((nxt_v, eid, _)) = best_next {
                used_verts.insert(nxt_v);
                slit_edges.push(eid);
                cut_edge_ids.insert(eid);
                if step % 2 == 1 {
                    end_a = nxt_v;
                } else {
                    end_b = nxt_v;
                }
            } else {
                break;
            }
        }
        pinned_verts.insert(end_a);
        pinned_verts.insert(end_b);
        for eid in slit_edges {
            cut_edge_ids.insert(eid);
        }
    }

    // Prune leaf vertices of cut-graph that are not pinned.
    loop {
        let mut degree: HashMap<usize, Vec<usize>> = HashMap::default();
        for &eid in &cut_edge_ids {
            let edge = &mesh.edges[eid];
            degree.entry(edge.vertex_a).or_default().push(eid);
            degree.entry(edge.vertex_b).or_default().push(eid);
        }
        let mut to_remove = Vec::new();
        for (vert, eids) in &degree {
            if !pinned_verts.contains(vert) && eids.len() == 1 {
                to_remove.push(eids[0]);
            }
        }
        if to_remove.is_empty() {
            break;
        }
        for eid in to_remove {
            cut_edge_ids.remove(&eid);
        }
    }

    // Stitch boundary loops or break residual non-disk topology iteratively.
    for _iter in 0..24 {
        let built = materialize_cut_chart(mesh, comp_faces, &face_to_local, &cut_edge_ids, cut_costs);
        match built {
            MaterializedChart::Disk(disk) => return Some(vec![disk]),
            MaterializedChart::Disconnected => {
                // Splitting occurred along cuts: recursively convert sub-components to disks.
                return Some(split_by_cut_edges_and_recurse(
                    mesh,
                    comp_faces,
                    &face_to_local,
                    &cut_edge_ids,
                    cut_costs,
                    depth + 1,
                ));
            }
            MaterializedChart::NeedsExtraCuts(extra_edges) => {
                let mut added = false;
                for eid in extra_edges {
                    if interior_edge_set.contains(&eid) && cut_edge_ids.insert(eid) {
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
        }
    }

    // Safe fallback if a bizarre degenerate component could not converge: split faces in half via BFS.
    if depth < 8 && comp_faces.len() >= 2 {
        let (half_a, half_b) = split_faces_bfs(mesh, comp_faces, &face_to_local);
        let mut combined = Vec::new();
        if let Some(mut left) = make_single_disk_or_split(mesh, &half_a, cut_costs, depth + 1) {
            combined.append(&mut left);
        }
        if let Some(mut right) = make_single_disk_or_split(mesh, &half_b, cut_costs, depth + 1) {
            combined.append(&mut right);
        }
        return Some(combined);
    }

    None
}

enum MaterializedChart {
    Disk(ChartDisk),
    Disconnected,
    NeedsExtraCuts(Vec<usize>),
}

fn materialize_cut_chart(
    mesh: &PreparedMesh,
    comp_faces: &[usize],
    face_to_local: &HashMap<usize, usize>,
    cut_edge_ids: &HashSet<usize>,
    cut_costs: &[f64],
) -> MaterializedChart {
    let face_count = comp_faces.len();

    // First verify that `comp_faces` stays connected when crossing non-cut interior edges.
    let mut visited = vec![false; face_count];
    let mut queue = VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);
    let mut reached = 0usize;
    while let Some(local_f) = queue.pop_front() {
        reached += 1;
        let global_f = comp_faces[local_f];
        for corner in 0..3 {
            let eid = mesh.face_edge_indices[global_f][corner];
            if cut_edge_ids.contains(&eid) {
                continue;
            }
            if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                if let Some(&n_local) = face_to_local.get(&neighbor) {
                    if !visited[n_local] {
                        visited[n_local] = true;
                        queue.push_back(n_local);
                    }
                }
            }
        }
    }
    if reached != face_count {
        return MaterializedChart::Disconnected;
    }

    // Union corners across non-cut interior edges to form local chart vertices.
    let corner_count = face_count * 3;
    let mut corner_dsu = DisjointSet::new(corner_count);
    for (local_f, &global_f) in comp_faces.iter().enumerate() {
        for corner in 0..3 {
            let eid = mesh.face_edge_indices[global_f][corner];
            if cut_edge_ids.contains(&eid) {
                continue;
            }
            let Some(neighbor) = mesh.face_neighbors[global_f][corner] else {
                continue;
            };
            let Some(&n_local) = face_to_local.get(&neighbor) else {
                continue;
            };
            if local_f >= n_local {
                continue;
            }
            let va = mesh.faces[global_f][corner];
            let vb = mesh.faces[global_f][(corner + 1) % 3];
            for n_corner in 0..3 {
                let na = mesh.faces[neighbor][n_corner];
                let nb = mesh.faces[neighbor][(n_corner + 1) % 3];
                if na == va && nb == vb {
                    corner_dsu.union(local_f * 3 + corner, n_local * 3 + n_corner);
                    corner_dsu.union(local_f * 3 + (corner + 1) % 3, n_local * 3 + (n_corner + 1) % 3);
                    break;
                } else if na == vb && nb == va {
                    corner_dsu.union(local_f * 3 + corner, n_local * 3 + (n_corner + 1) % 3);
                    corner_dsu.union(local_f * 3 + (corner + 1) % 3, n_local * 3 + n_corner);
                    break;
                }
            }
        }
    }

    let mut root_to_local_vert: HashMap<usize, usize> = HashMap::default();
    let mut local_positions = Vec::new();
    let mut local_to_global_vert = Vec::new();
    let mut local_faces = Vec::with_capacity(face_count);

    for (local_f, &global_f) in comp_faces.iter().enumerate() {
        let mut tri = [0usize; 3];
        for corner in 0..3 {
            let root = corner_dsu.find(local_f * 3 + corner);
            let local_v = if let Some(&existing) = root_to_local_vert.get(&root) {
                existing
            } else {
                let next_v = local_positions.len();
                let global_v = mesh.faces[global_f][corner];
                local_positions.push(mesh.positions[global_v]);
                local_to_global_vert.push(global_v);
                root_to_local_vert.insert(root, next_v);
                next_v
            };
            tri[corner] = local_v;
        }
        local_faces.push(tri);
    }

    // Build boundary half-edges and edge count on the materialized chart.
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::default();
    let mut edge_global_id: HashMap<(usize, usize), usize> = HashMap::default();
    let mut local_edge_cut_costs: HashMap<(usize, usize), f64> = HashMap::default();
    let mut directed_half_edges: HashMap<(usize, usize), usize> = HashMap::default();

    for (local_f, tri) in local_faces.iter().enumerate() {
        let global_f = comp_faces[local_f];
        for corner in 0..3 {
            let va = tri[corner];
            let vb = tri[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            *edge_counts.entry(key).or_default() += 1;
            let global_eid = mesh.face_edge_indices[global_f][corner];
            edge_global_id.insert(key, global_eid);
            local_edge_cut_costs.insert(key, cut_costs[global_eid]);
            *directed_half_edges.entry((va, vb)).or_default() += 1;
        }
    }

    let vert_count = local_positions.len();
    let edge_count = edge_counts.len();
    let euler = vert_count as isize - edge_count as isize + face_count as isize;

    // Boundary directed edges: (va -> vb) where edge_counts[(min,max)] == 1.
    let mut boundary_next: HashMap<usize, Vec<usize>> = HashMap::default();
    let mut boundary_edge_count = 0usize;
    for tri in &local_faces {
        for corner in 0..3 {
            let va = tri[corner];
            let vb = tri[(corner + 1) % 3];
            let key = if va <= vb { (va, vb) } else { (vb, va) };
            if edge_counts.get(&key).copied().unwrap_or(0) == 1 {
                boundary_next.entry(va).or_default().push(vb);
                boundary_edge_count += 1;
            }
        }
    }

    if boundary_edge_count == 0 {
        // Still closed: pick cheapest interior edge in the chart to cut open.
        if let Some((&(va, vb), &global_eid)) = edge_global_id
            .iter()
            .min_by(|(ka, _), (kb, _)| {
                let cost_a = local_edge_cut_costs.get(ka).copied().unwrap_or(1.0);
                let cost_b = local_edge_cut_costs.get(kb).copied().unwrap_or(1.0);
                let _ = (va_check(ka), va_check(kb));
                cost_a.partial_cmp(&cost_b).unwrap_or(Ordering::Equal)
            })
        {
            let _ = (va, vb);
            return MaterializedChart::NeedsExtraCuts(vec![global_eid]);
        }
    }

    // Check for boundary pinch vertices (out-degree > 1) -> split at interior edge incident to pinch.
    for (&vert, outs) in &boundary_next {
        if outs.len() > 1 {
            let mut best_unlocked: Option<(usize, f64)> = None;
            let mut best_fallback: Option<(usize, f64)> = None;
            for (&(va, vb), &global_eid) in &edge_global_id {
                if (va == vert || vb == vert) && edge_counts.get(&(va, vb)).copied().unwrap_or(0) == 2 {
                    let cost = cut_costs[global_eid];
                    if !mesh.edges[global_eid].is_locked_interior {
                        if best_unlocked.is_none_or(|best| cost < best.1) {
                            best_unlocked = Some((global_eid, cost));
                        }
                    } else if best_fallback.is_none_or(|best| cost < best.1) {
                        best_fallback = Some((global_eid, cost));
                    }
                }
            }
            if let Some((eid, _)) = best_unlocked.or(best_fallback) {
                return MaterializedChart::NeedsExtraCuts(vec![eid]);
            }
        }
    }

    // Trace all boundary loops cleanly.
    let mut visited_bnd: HashSet<usize> = HashSet::default();
    let mut loops: Vec<Vec<usize>> = Vec::new();
    let mut start_verts: Vec<usize> = boundary_next.keys().copied().collect();
    start_verts.sort_unstable();

    for start in start_verts {
        if visited_bnd.contains(&start) {
            continue;
        }
        let mut loop_verts = Vec::new();
        let mut current = start;
        while !visited_bnd.contains(&current) {
            visited_bnd.insert(current);
            loop_verts.push(current);
            if let Some(nxts) = boundary_next.get(&current) {
                current = nxts[0];
            } else {
                break;
            }
        }
        if loop_verts.len() >= 3 {
            loops.push(loop_verts);
        }
    }

    if loops.len() == 1 && euler == 1 {
        return MaterializedChart::Disk(ChartDisk {
            global_faces: comp_faces.to_vec(),
            local_positions,
            local_faces,
            local_to_global_vert,
            boundary_loop: loops.into_iter().next().unwrap(),
            local_edge_cut_costs,
        });
    }

    // Multiple boundary loops: connect loop 0 to any other loop via shortest cut-cost path on interior edges.
    if loops.len() > 1 {
        let mut loop0_set: HashSet<usize> = loops[0].iter().copied().collect();
        let mut other_set: HashSet<usize> = HashSet::default();
        for other_loop in &loops[1..] {
            other_set.extend(other_loop.iter().copied());
        }

        let mut adj: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); vert_count];
        for (&(va, vb), &global_eid) in &edge_global_id {
            if edge_counts.get(&(va, vb)).copied().unwrap_or(0) == 2 {
                let cost = cut_costs[global_eid].max(1e-8);
                adj[va].push((vb, global_eid, cost));
                adj[vb].push((va, global_eid, cost));
            }
        }

        let mut dist = vec![f64::INFINITY; vert_count];
        let mut prev_edge: Vec<Option<(usize, usize)>> = vec![None; vert_count];
        let mut heap = BinaryHeap::new();
        for &src in &loop0_set {
            dist[src] = 0.0;
            heap.push(HeapItem { cost: 0.0, vertex: src });
        }

        let mut target_hit: Option<usize> = None;
        while let Some(HeapItem { cost, vertex }) = heap.pop() {
            if cost > dist[vertex] {
                continue;
            }
            if other_set.contains(&vertex) {
                target_hit = Some(vertex);
                break;
            }
            for &(nxt, global_eid, w) in &adj[vertex] {
                let next_cost = cost + w;
                if next_cost < dist[nxt] {
                    dist[nxt] = next_cost;
                    prev_edge[nxt] = Some((vertex, global_eid));
                    heap.push(HeapItem {
                        cost: next_cost,
                        vertex: nxt,
                    });
                }
            }
        }
        let _ = &mut loop0_set;
        if let Some(mut cur) = target_hit {
            let mut path_edges = Vec::new();
            while let Some((parent, eid)) = prev_edge[cur] {
                path_edges.push(eid);
                cur = parent;
            }
            if !path_edges.is_empty() {
                return MaterializedChart::NeedsExtraCuts(path_edges);
            }
        }
    }

    // Residual higher-genus / non-disk edge case: cut cheapest unlocked interior edge first.
    if let Some((&_, &global_eid)) = edge_global_id
        .iter()
        .filter(|(key, &eid)| {
            edge_counts.get(key).copied().unwrap_or(0) == 2 && !mesh.edges[eid].is_locked_interior
        })
        .min_by(|(ka, _), (kb, _)| {
            let cost_a = local_edge_cut_costs.get(ka).copied().unwrap_or(1.0);
            let cost_b = local_edge_cut_costs.get(kb).copied().unwrap_or(1.0);
            cost_a.partial_cmp(&cost_b).unwrap_or(Ordering::Equal)
        })
        .or_else(|| {
            edge_global_id
                .iter()
                .filter(|(key, _)| edge_counts.get(key).copied().unwrap_or(0) == 2)
                .min_by(|(ka, _), (kb, _)| {
                    let cost_a = local_edge_cut_costs.get(ka).copied().unwrap_or(1.0);
                    let cost_b = local_edge_cut_costs.get(kb).copied().unwrap_or(1.0);
                    cost_a.partial_cmp(&cost_b).unwrap_or(Ordering::Equal)
                })
        })
    {
        return MaterializedChart::NeedsExtraCuts(vec![global_eid]);
    }

    MaterializedChart::Disconnected
}

#[inline]
fn va_check(pair: &(usize, usize)) -> usize {
    pair.0
}

fn split_by_cut_edges_and_recurse(
    mesh: &PreparedMesh,
    comp_faces: &[usize],
    face_to_local: &HashMap<usize, usize>,
    cut_edge_ids: &HashSet<usize>,
    cut_costs: &[f64],
    depth: usize,
) -> Vec<ChartDisk> {
    let face_count = comp_faces.len();
    let mut visited = vec![false; face_count];
    let mut sub_groups: Vec<Vec<usize>> = Vec::new();
    for seed in 0..face_count {
        if visited[seed] {
            continue;
        }
        let mut sub = Vec::new();
        let mut queue = VecDeque::new();
        visited[seed] = true;
        queue.push_back(seed);
        while let Some(local_f) = queue.pop_front() {
            let global_f = comp_faces[local_f];
            sub.push(global_f);
            for corner in 0..3 {
                let eid = mesh.face_edge_indices[global_f][corner];
                if cut_edge_ids.contains(&eid) {
                    continue;
                }
                if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                    if let Some(&n_local) = face_to_local.get(&neighbor) {
                        if !visited[n_local] {
                            visited[n_local] = true;
                            queue.push_back(n_local);
                        }
                    }
                }
            }
        }
        sub_groups.push(sub);
    }

    let mut out = Vec::new();
    for sub in sub_groups {
        out.extend(cut_group_to_disks(mesh, &sub, cut_costs, depth));
    }
    out
}

pub fn split_faces_bfs(
    mesh: &PreparedMesh,
    comp_faces: &[usize],
    face_to_local: &HashMap<usize, usize>,
) -> (Vec<usize>, Vec<usize>) {
    let mut group_to_locals: HashMap<u32, Vec<usize>> = HashMap::with_capacity_and_hasher(comp_faces.len(), Default::default());
    for (local_f, &global_f) in comp_faces.iter().enumerate() {
        group_to_locals
            .entry(mesh.face_groups[global_f])
            .or_default()
            .push(local_f);
    }

    let target = comp_faces.len() / 2;
    let mut visited = vec![false; comp_faces.len()];
    let mut queue = VecDeque::new();
    let seed_group = mesh.face_groups[comp_faces[0]];
    if let Some(members) = group_to_locals.get(&seed_group) {
        for &member_local in members {
            visited[member_local] = true;
            queue.push_back(member_local);
        }
    }
    let mut half_a = Vec::with_capacity(target);

    while let Some(local_f) = queue.pop_front() {
        let global_f = comp_faces[local_f];
        half_a.push(global_f);
        if half_a.len() >= target && queue.is_empty() {
            break;
        }
        for corner in 0..3 {
            if let Some(neighbor) = mesh.face_neighbors[global_f][corner] {
                if let Some(&n_local) = face_to_local.get(&neighbor) {
                    if !visited[n_local] {
                        let neighbor_group = mesh.face_groups[neighbor];
                        if let Some(members) = group_to_locals.get(&neighbor_group) {
                            for &member_local in members {
                                if !visited[member_local] {
                                    visited[member_local] = true;
                                    queue.push_back(member_local);
                                }
                            }
                        }
                    }
                }
            }
        }
        if half_a.len() >= target {
            // Keep remaining faces only if they share a polygon group already started in half_a.
            let started_groups: HashSet<u32> =
                half_a.iter().map(|&fid| mesh.face_groups[fid]).collect();
            while let Some(extra_local) = queue.pop_front() {
                let extra_global = comp_faces[extra_local];
                if started_groups.contains(&mesh.face_groups[extra_global]) {
                    half_a.push(extra_global);
                }
            }
            break;
        }
    }

    let half_a_set: HashSet<usize> = half_a.iter().copied().collect();
    let half_b: Vec<usize> = comp_faces
        .iter()
        .copied()
        .filter(|fid| !half_a_set.contains(fid))
        .collect();
    (half_a, half_b)
}
