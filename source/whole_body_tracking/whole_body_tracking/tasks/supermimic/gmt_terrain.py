"""Keep new-task MuJoCo contacts consistent with depth/GT stair geometry."""

from whole_body_tracking.supermimic.gmt_terrain_collision import author_box_colliders, stepped_mesh_boxes

from .terrain_importer import SuperMimicTerrainImporter


class GmtSuperMimicTerrainImporter(SuperMimicTerrainImporter):
    def import_mesh(self, name, mesh):
        super().import_mesh(name, mesh)
        if name != "terrain":
            return
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import UsdPhysics

        stage = get_current_stage()
        path = f"{self.cfg.prim_path}/{name}"
        visual_mesh = stage.GetPrimAtPath(f"{path}/mesh")
        # The original mesh remains the ray-camera target and the GT-map source.
        # Its concave geometry must never be a native MuJoCo mesh collider.
        UsdPhysics.CollisionAPI(visual_mesh).CreateCollisionEnabledAttr(False)
        self.gmt_collision_boxes = stepped_mesh_boxes(self.supermimic_mesh)
        self.gmt_collision_representation = "exact_rectangular_tread_boxes_v1"
        author_box_colliders(stage, f"{path}/collision_boxes", self.gmt_collision_boxes, f"{path}/physicsMaterial")
        print(f"[SuperMimic-gmt] Exact terrain collision: {len(self.gmt_collision_boxes)} box primitives")
