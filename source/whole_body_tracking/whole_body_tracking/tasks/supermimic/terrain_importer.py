"""Terrain runtime classes, imported after the simulation runtime starts."""

from isaaclab.terrains import TerrainImporter


class SuperMimicTerrainImporter(TerrainImporter):
    """Retain the physics geometry for world-model terrain queries."""

    def import_mesh(self, name, mesh):
        if name == "terrain":
            self.supermimic_mesh = mesh.copy()
        return super().import_mesh(name, mesh)
