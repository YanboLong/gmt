"""IsaacLab scene-to-height-map adapter; outside the shared differentiable MDP."""

import math

import torch


@torch.no_grad()
def rasterize_scene(map_type, terrain, resolution=0.025, chunk_size=65536):
    """Rasterize the retained physics mesh once using vertical Warp rays."""
    from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

    if not hasattr(terrain, "supermimic_mesh") or terrain.terrain_origins is None:
        raise ValueError("TerrainMap requires SuperMimicTerrainImporter with generated terrain origins")
    mesh = terrain.supermimic_mesh
    device = terrain.device
    origins = torch.as_tensor(terrain.terrain_origins, device=device, dtype=torch.float32).flatten(0, 1)
    sx, sy = terrain.cfg.terrain_generator.size
    # One common spacing preserves a single precise coordinate convention.
    nx, ny = round(sx / resolution), round(sy / resolution)
    if not math.isclose(nx * resolution, sx) or not math.isclose(ny * resolution, sy):
        raise ValueError("Terrain tile size must be divisible by height-map resolution")
    y, x = torch.meshgrid(
        torch.linspace(-sy / 2, sy / 2, ny + 1, device=device),
        torch.linspace(-sx / 2, sx / 2, nx + 1, device=device),
        indexing="ij",
    )
    local = torch.stack((x, y), -1).reshape(-1, 2)
    wp_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=device)
    results = []
    ray_height = float(mesh.bounds[1, 2]) + 2.0
    max_distance = ray_height - float(mesh.bounds[0, 2]) + 2.0
    for origin in origins:
        values = []
        for start in range(0, len(local), chunk_size):
            xy = local[start : start + chunk_size] + origin[:2]
            ray_start = torch.cat((xy, xy.new_full((len(xy), 1), ray_height)), -1)
            ray_direction = torch.zeros_like(ray_start)
            ray_direction[:, 2] = -1
            hits = raycast_mesh(ray_start, ray_direction, mesh=wp_mesh, max_dist=max_distance)[0]
            values.append(hits[:, 2] - origin[2])
        values = torch.cat(values).view(ny + 1, nx + 1)
        if not torch.isfinite(values).all():
            raise RuntimeError("Generated terrain contains holes in the map footprint")
        results.append(values)
    return map_type(torch.stack(results), (-sx / 2, -sy / 2), resolution, origins)
