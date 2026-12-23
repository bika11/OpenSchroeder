//! Gravity-aligned 2D polygon closure and watertight 2.5D room extrusion (Spec 0005 §2.2).

use serde::{Deserialize, Serialize};

use crate::types::{DspError, Vec3};

/// 2D point in the gravity-aligned horizontal floor plane `(x, z)` in meters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f64,
    pub z: f64,
}

impl Point2D {
    pub const fn new(x: f64, z: f64) -> Self {
        Self { x, z }
    }

    pub fn dist(&self, other: &Self) -> f64 {
        let dx = self.x - other.x;
        let dz = self.z - other.z;
        (dx * dx + dz * dz).sqrt()
    }
}

/// Gravity-aligned 2D wall segment projected onto the floor plane `(x, z)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WallSegment2D {
    pub start: Point2D,
    pub end: Point2D,
    pub material: Option<String>,
}

impl WallSegment2D {
    pub fn new(start: Point2D, end: Point2D) -> Self {
        Self {
            start,
            end,
            material: None,
        }
    }

    pub fn with_material(start: Point2D, end: Point2D, material: impl Into<String>) -> Self {
        Self {
            start,
            end,
            material: Some(material.into()),
        }
    }

    pub fn length(&self) -> f64 {
        self.start.dist(&self.end)
    }
}

/// Closed simple 2D room floorplan with CCW winding and vertical bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Floorplan2D {
    pub vertices: Vec<Point2D>,
    pub signed_area_m2: f64,
    pub area_m2: f64,
    pub perimeter_m: f64,
    pub y_floor: f64,
    pub y_ceil: f64,
    pub is_ccw: bool,
    pub is_simple: bool,
    pub is_watertight: bool,
}

/// Watertight triangulated 2.5D room prism extruded from a [`Floorplan2D`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoomPrism3D {
    pub vertices: Vec<Vec3>,
    /// Triangle indices `(i0, i1, i2)` with outward-facing winding.
    pub triangles: Vec<[usize; 3]>,
    pub volume_m3: f64,
    pub euler_characteristic: i64,
    pub is_manifold_watertight: bool,
}

impl Floorplan2D {
    /// Ceiling-to-floor room height in meters.
    pub fn height_m(&self) -> f64 {
        (self.y_ceil - self.y_floor).max(0.0)
    }

    /// Extruded interior room volume in cubic meters.
    pub fn volume_m3(&self) -> f64 {
        self.area_m2 * self.height_m()
    }

    /// Total vertical wall surface area in square meters.
    pub fn wall_area_m2(&self) -> f64 {
        self.perimeter_m * self.height_m()
    }

    /// Total closed surface area (floor + ceiling + walls) in square meters.
    pub fn surface_area_m2(&self) -> f64 {
        2.0 * self.area_m2 + self.wall_area_m2()
    }

    /// Ray-casting point-in-polygon test in the `(x, z)` plane.
    pub fn contains_point(&self, p: Point2D) -> bool {
        let n = self.vertices.len();
        if n < 3 {
            return false;
        }
        let mut inside = false;
        let mut j = n - 1;
        for i in 0..n {
            let vi = self.vertices[i];
            let vj = self.vertices[j];
            let intersects = ((vi.z > p.z) != (vj.z > p.z))
                && (p.x < (vj.x - vi.x) * (p.z - vi.z) / (vj.z - vi.z) + vi.x);
            if intersects {
                inside = !inside;
            }
            j = i;
        }
        inside
    }

    /// Extrude this simple CCW floorplan into a watertight triangulated 3D prism.
    ///
    /// Uses ear-clipping triangulation for floor and ceiling caps so arbitrary
    /// concave polygons (e.g. L-shapes) remain strictly manifold and watertight.
    pub fn extrude_prism(&self) -> Result<RoomPrism3D, DspError> {
        let n = self.vertices.len();
        if !self.is_simple || !self.is_watertight || n < 3 {
            return Err(DspError::InvalidInput(
                "floorplan must be simple and watertight before extrusion".into(),
            ));
        }
        if self.y_ceil <= self.y_floor {
            return Err(DspError::InvalidInput(
                "y_ceil must be strictly greater than y_floor".into(),
            ));
        }

        let cap_tris = ear_clip_triangulate(&self.vertices)?;
        let mut vertices = Vec::with_capacity(2 * n);
        for v in &self.vertices {
            vertices.push(Vec3::new(v.x, self.y_floor, v.z));
        }
        for v in &self.vertices {
            vertices.push(Vec3::new(v.x, self.y_ceil, v.z));
        }

        let mut triangles = Vec::with_capacity(2 * cap_tris.len() + 2 * n);
        // Floor cap (normal -Y, boundary edges (j, i) opposite to wall (i, j))
        for &[a, b, c] in &cap_tris {
            triangles.push([a, c, b]);
        }
        // Ceiling cap (normal +Y, boundary edges (n+i, n+j) opposite to wall (n+j, n+i))
        for &[a, b, c] in &cap_tris {
            triangles.push([n + a, n + b, n + c]);
        }
        // Vertical walls
        for i in 0..n {
            let j = (i + 1) % n;
            triangles.push([i, j, n + j]);
            triangles.push([i, n + j, n + i]);
        }

        let (euler, manifold) = check_watertight_manifold(vertices.len(), &triangles);
        Ok(RoomPrism3D {
            vertices,
            triangles,
            volume_m3: self.volume_m3(),
            euler_characteristic: euler,
            is_manifold_watertight: manifold,
        })
    }
}

/// Signed area via shoelace formula (positive for CCW in `(x, z)`).
pub fn polygon_signed_area(verts: &[Point2D]) -> f64 {
    let n = verts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let j = (i + 1) % n;
        sum += verts[i].x * verts[j].z - verts[j].x * verts[i].z;
    }
    0.5 * sum
}

/// Orientation cross product `(b - a) × (c - a)`.
#[inline]
fn orient2d(a: Point2D, b: Point2D, c: Point2D) -> f64 {
    (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x)
}

/// Whether point `p` lies on closed segment `[a, b]` (assuming collinearity).
#[inline]
fn on_segment(a: Point2D, b: Point2D, p: Point2D, eps: f64) -> bool {
    p.x >= a.x.min(b.x) - eps
        && p.x <= a.x.max(b.x) + eps
        && p.z >= a.z.min(b.z) - eps
        && p.z <= a.z.max(b.z) + eps
}

/// Proper or touching intersection test between closed segments `[a, b]` and `[c, d]`.
fn segments_intersect(a: Point2D, b: Point2D, c: Point2D, d: Point2D, eps: f64) -> bool {
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);

    if ((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps))
        && ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))
    {
        return true;
    }
    if o1.abs() <= eps && on_segment(a, b, c, eps) {
        return true;
    }
    if o2.abs() <= eps && on_segment(a, b, d, eps) {
        return true;
    }
    if o3.abs() <= eps && on_segment(c, d, a, eps) {
        return true;
    }
    if o4.abs() <= eps && on_segment(c, d, b, eps) {
        return true;
    }
    false
}

/// Check that a polygon ring has no self-intersections between non-adjacent edges.
pub fn is_simple_polygon(verts: &[Point2D]) -> bool {
    let n = verts.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let i_next = (i + 1) % n;
        for j in (i + 1)..n {
            let j_next = (j + 1) % n;
            // Skip identical or adjacent edges.
            if i == j || i_next == j || j_next == i {
                continue;
            }
            if segments_intersect(verts[i], verts[i_next], verts[j], verts[j_next], 1e-9) {
                return false;
            }
        }
    }
    true
}

/// Check manifoldness (every directed edge appears once, opposite edge exists)
/// and Euler characteristic `V - E + F == 2`.
fn check_watertight_manifold(n_verts: usize, tris: &[[usize; 3]]) -> (i64, bool) {
    use std::collections::HashMap;
    let mut dir_counts: HashMap<(usize, usize), usize> = HashMap::new();
    for &[a, b, c] in tris {
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            if u == v {
                return (0, false);
            }
            *dir_counts.entry((u, v)).or_insert(0) += 1;
        }
    }
    let manifold = dir_counts
        .iter()
        .all(|(&(u, v), &cnt)| cnt == 1 && dir_counts.get(&(v, u)).copied() == Some(1));
    let n_edges = dir_counts.len() / 2;
    let euler = n_verts as i64 - n_edges as i64 + tris.len() as i64;
    (euler, manifold && euler == 2)
}

/// Point-in-triangle check for CCW triangle `(a, b, c)`.
fn point_in_triangle_ccw(p: Point2D, a: Point2D, b: Point2D, c: Point2D) -> bool {
    let eps = 1e-12;
    orient2d(a, b, p) >= -eps && orient2d(b, c, p) >= -eps && orient2d(c, a, p) >= -eps
}

/// Ear-clipping triangulation for a simple CCW 2D polygon.
fn ear_clip_triangulate(verts: &[Point2D]) -> Result<Vec<[usize; 3]>, DspError> {
    let n = verts.len();
    if n < 3 {
        return Err(DspError::InvalidInput("need >= 3 vertices to triangulate".into()));
    }
    let mut indices: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = n * n + 10;

    while indices.len() > 3 {
        if guard == 0 {
            return Err(DspError::SolverFailed(
                "ear-clipping triangulation failed to converge".into(),
            ));
        }
        guard -= 1;

        let m = indices.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = indices[(i + m - 1) % m];
            let curr = indices[i];
            let next = indices[(i + 1) % m];
            let a = verts[prev];
            let b = verts[curr];
            let c = verts[next];
            if orient2d(a, b, c) <= 1e-12 {
                continue;
            }
            let any_inside = indices.iter().any(|&k| {
                k != prev && k != curr && k != next && point_in_triangle_ccw(verts[k], a, b, c)
            });
            if !any_inside {
                tris.push([prev, curr, next]);
                indices.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            return Err(DspError::SolverFailed(
                "no valid ear found in polygon triangulation".into(),
            ));
        }
    }
    tris.push([indices[0], indices[1], indices[2]]);
    Ok(tris)
}

/// Build a closed, simple, CCW watertight shoebox, L-shaped, or polygonal floorplan
/// from unordered/unoriented gravity-aligned 2D wall segments.
///
/// Uses a default ceiling height of `2.7 m` (`y_floor = 0.0, y_ceil = 2.7`).
pub fn build_watertight_shoebox_or_l_polygon(
    wall_segments: &[WallSegment2D],
) -> Result<Floorplan2D, DspError> {
    build_watertight_floorplan_with_height(wall_segments, 0.0, 2.7, 0.05)
}

/// Parameterized variant specifying floor/ceiling heights and endpoint snap tolerance.
pub fn build_watertight_floorplan_with_height(
    wall_segments: &[WallSegment2D],
    y_floor: f64,
    y_ceil: f64,
    snap_tol_m: f64,
) -> Result<Floorplan2D, DspError> {
    if wall_segments.len() < 3 {
        return Err(DspError::InvalidInput(
            "at least 3 wall segments are required to close a floorplan".into(),
        ));
    }
    if !y_floor.is_finite() || !y_ceil.is_finite() || y_ceil <= y_floor {
        return Err(DspError::InvalidInput(
            "invalid floor/ceiling heights".into(),
        ));
    }

    // 1. Cluster endpoints within `snap_tol_m` (default 5 cm voxel tolerance).
    let mut clusters: Vec<(f64, f64, usize)> = Vec::new();
    let mut find_or_insert = |p: Point2D| -> Result<usize, DspError> {
        if !p.x.is_finite() || !p.z.is_finite() {
            return Err(DspError::InvalidInput("non-finite wall endpoint".into()));
        }
        let mut best: Option<(usize, f64)> = None;
        for (idx, &(sx, sz, cnt)) in clusters.iter().enumerate() {
            let cx = sx / cnt as f64;
            let cz = sz / cnt as f64;
            let d = ((p.x - cx).powi(2) + (p.z - cz).powi(2)).sqrt();
            if d <= snap_tol_m && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((idx, d));
            }
        }
        if let Some((idx, _)) = best {
            clusters[idx].0 += p.x;
            clusters[idx].1 += p.z;
            clusters[idx].2 += 1;
            Ok(idx)
        } else {
            let idx = clusters.len();
            clusters.push((p.x, p.z, 1));
            Ok(idx)
        }
    };

    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(wall_segments.len());
    for seg in wall_segments {
        let u = find_or_insert(seg.start)?;
        let v = find_or_insert(seg.end)?;
        if u != v {
            edges.push((u, v));
        }
    }

    let nodes: Vec<Point2D> = clusters
        .into_iter()
        .map(|(sx, sz, cnt)| Point2D::new(sx / cnt as f64, sz / cnt as f64))
        .collect();

    if nodes.len() < 3 || edges.len() < 3 {
        return Err(DspError::InvalidInput(
            "degenerate wall graph after endpoint snapping".into(),
        ));
    }

    // 2. Build undirected adjacency list and verify closed 2-manifold ring.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for &(u, v) in &edges {
        if !adj[u].contains(&v) {
            adj[u].push(v);
        }
        if !adj[v].contains(&u) {
            adj[v].push(u);
        }
    }

    for (u, nbrs) in adj.iter().enumerate() {
        if nbrs.len() != 2 {
            return Err(DspError::InvalidInput(format!(
                "non-closed or non-manifold wall vertex {u} (degree {})",
                nbrs.len()
            )));
        }
    }

    // 3. Traverse the single cycle.
    let mut ordered = Vec::with_capacity(nodes.len());
    let mut prev = usize::MAX;
    let mut curr = 0_usize;
    for _ in 0..nodes.len() {
        ordered.push(nodes[curr]);
        let next = if adj[curr][0] != prev {
            adj[curr][0]
        } else {
            adj[curr][1]
        };
        prev = curr;
        curr = next;
        if curr == 0 {
            break;
        }
    }
    if curr != 0 || ordered.len() != nodes.len() {
        return Err(DspError::InvalidInput(
            "wall segments form multiple disconnected loops".into(),
        ));
    }

    // 4. Remove collinear intermediate vertices.
    let mut cleaned = Vec::with_capacity(ordered.len());
    let m = ordered.len();
    for i in 0..m {
        let a = ordered[(i + m - 1) % m];
        let b = ordered[i];
        let c = ordered[(i + 1) % m];
        if orient2d(a, b, c).abs() > 1e-8 {
            cleaned.push(b);
        }
    }
    if cleaned.len() < 3 {
        return Err(DspError::InvalidInput(
            "floorplan collapsed to fewer than 3 non-collinear vertices".into(),
        ));
    }

    // 5. Normalize to CCW winding via shoelace signed area.
    let mut signed_area = polygon_signed_area(&cleaned);
    if signed_area.abs() < 1e-6 {
        return Err(DspError::InvalidInput("floorplan has zero area".into()));
    }
    if signed_area < 0.0 {
        cleaned.reverse();
        signed_area = -signed_area;
    }

    // 6. Validate simplicity.
    let is_simple = is_simple_polygon(&cleaned);
    if !is_simple {
        return Err(DspError::InvalidInput(
            "closed floorplan is self-intersecting".into(),
        ));
    }

    let mut perimeter = 0.0_f64;
    for i in 0..cleaned.len() {
        let j = (i + 1) % cleaned.len();
        perimeter += cleaned[i].dist(&cleaned[j]);
    }

    Ok(Floorplan2D {
        vertices: cleaned,
        signed_area_m2: signed_area,
        area_m2: signed_area.abs(),
        perimeter_m: perimeter,
        y_floor,
        y_ceil,
        is_ccw: true,
        is_simple,
        is_watertight: true,
    })
}
