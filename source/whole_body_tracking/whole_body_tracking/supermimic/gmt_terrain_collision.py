"""Exact box collision decomposition of the stepped terrain's authored mesh.

MuJoCo mesh contacts use a convex hull. A single concave staircase mesh is
therefore unsuitable, even if its rendered mesh and ray-cast image look right.
These boxes preserve the actual horizontal treads and vertical risers.
"""

import numpy as np


def stepped_mesh_boxes(mesh):
    """Extract and merge rectangular treads from the actual generated mesh.

    Returns [N,6] bounds (xmin,ymin,zmin,xmax,ymax,zmax). Every XY cell belongs
    to exactly one box. No terrain is regenerated from a second random seed.
    Only axis-aligned rectangular, two-triangle treads are accepted; unknown
    geometry fails explicitly instead of producing an approximate collider.
    """
    triangles = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.face_normals)
    top = triangles[normals[:, 2] > 1 - 1e-8]
    if not len(top):
        raise ValueError("Stepped terrain has no upward-facing horizontal treads")
    lower, upper = top.min(axis=1), top.max(axis=1)
    if not np.allclose(lower[:, 2], upper[:, 2], atol=1e-8, rtol=0):
        raise ValueError("Stepped terrain treads must be horizontal")
    width = upper[:, 0] - lower[:, 0]
    depth = upper[:, 1] - lower[:, 1]
    area = np.linalg.norm(np.cross(top[:, 1] - top[:, 0], top[:, 2] - top[:, 0]), axis=-1) / 2
    if np.any(width <= 0) or np.any(depth <= 0) or not np.allclose(area, width * depth / 2, atol=1e-8, rtol=1e-7):
        raise ValueError("Each tread must consist of the two triangles of an axis-aligned rectangle")
    rectangles = np.column_stack((lower[:, :2], upper[:, :2], lower[:, 2]))
    rectangles, counts = np.unique(np.round(rectangles, 9), axis=0, return_counts=True)
    if np.any(counts != 2):
        raise ValueError("Tread triangles must occur in rectangular pairs")
    x = np.unique(rectangles[:, [0, 2]])
    y = np.unique(rectangles[:, [1, 3]])
    heights = np.full((len(y) - 1, len(x) - 1), np.nan)
    for x0, y0, x1, y1, z in rectangles:
        ix0, ix1 = np.searchsorted(x, (x0, x1))
        iy0, iy1 = np.searchsorted(y, (y0, y1))
        region = heights[iy0:iy1, ix0:ix1]
        if np.any(np.isfinite(region)):
            raise ValueError("Stepped terrain contains overlapping top surfaces")
        region[:] = z
    if not np.isfinite(heights).all():
        raise ValueError("Stepped terrain has an uncovered XY region")
    # Greedy rectangles merge constant-height neighbors, dramatically reducing
    # the number of MuJoCo geoms for flat tiles, stairs and square stair rings.
    used = np.zeros_like(heights, dtype=bool)
    bottom = float(mesh.bounds[0, 2])
    if bottom >= float(heights.min()):
        bottom = float(heights.min()) - 0.5
    boxes = []
    for row in range(len(y) - 1):
        for column in range(len(x) - 1):
            if used[row, column]:
                continue
            z = heights[row, column]
            end_x = column + 1
            while end_x < len(x) - 1 and not used[row, end_x] and heights[row, end_x] == z:
                end_x += 1
            end_y = row + 1
            while (
                end_y < len(y) - 1 and np.all(~used[end_y, column:end_x]) and np.all(heights[end_y, column:end_x] == z)
            ):
                end_y += 1
            used[row:end_y, column:end_x] = True
            boxes.append((x[column], y[row], bottom, x[end_x], y[end_y], z))
    return np.asarray(boxes, dtype=np.float64)


def author_box_colliders(stage, parent_path, boxes, material_path=None):
    """Author real USD Cube collision primitives, hidden from visual rendering."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    parent = UsdGeom.Xform.Define(stage, parent_path)
    parent.CreatePurposeAttr(UsdGeom.Tokens.guide)
    material = UsdShade.Material(stage.GetPrimAtPath(material_path)) if material_path else None
    for index, bounds in enumerate(boxes):
        lower, upper = bounds[:3], bounds[3:]
        if np.any(upper <= lower):
            raise ValueError("Terrain collider boxes must have strictly positive dimensions")
        cube = UsdGeom.Cube.Define(stage, f"{parent_path}/step_{index:05d}")
        cube.CreateSizeAttr(2.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*((lower + upper) / 2)))
        cube.AddScaleOp().Set(Gf.Vec3f(*((upper - lower) / 2)))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
        if material and material.GetPrim().IsValid():
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material, materialPurpose="physics")
