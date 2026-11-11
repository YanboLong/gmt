import os
from pathlib import Path

# Conveniences to other module directories via relative paths
ASSET_DIR = os.path.abspath(os.path.dirname(__file__))

# Each physical model has one explicit source and one simulation entry point.
# Keep the passive subtree intact: its relative file names and bytes are part
# of the checkpoint contract.
A3U_ASSET_DIR = Path(ASSET_DIR) / "a3_ultra_description"
A3U_PASSIVE_ASSET_DIR = A3U_ASSET_DIR / "passive"
A3U_PASSIVE_MJCF = A3U_PASSIVE_ASSET_DIR / "mjcf/a3u_29dof.xml"
A3U_PASSIVE_USD = A3U_PASSIVE_ASSET_DIR / "usd/a3u_29dof_mjcf/a3u_29dof.usda"
A3U_RIGID_ASSET_DIR = A3U_ASSET_DIR / "rigid"
A3U_RIGID_MJCF = A3U_RIGID_ASSET_DIR / "mjcf/a3u_29dof.xml"
A3U_RIGID_URDF = A3U_RIGID_ASSET_DIR / "urdf/a3u_29dof.urdf"
A3U_RIGID_USD = A3U_RIGID_ASSET_DIR / "usd/a3u_29dof.usd"
A3U_SENSOR_URDF = A3U_ASSET_DIR / "metadata/sensors.urdf"
