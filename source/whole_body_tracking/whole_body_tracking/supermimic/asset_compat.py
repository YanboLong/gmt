"""Exact asset revisions that preserve the native MuJoCo physics contract."""

# 2026-10-30: move invalid instance-level material targets to the assembled
# robot's Geometry scope. The bundled MJCF is unchanged; all 482 numeric arrays
# in the Newton-imported native MuJoCo model compare exactly before/after.
# Accept only this known repair when loading an older checkpoint. Arbitrary
# asset changes and every other robot/observation contract field remain strict.
PASSIVE_MATERIAL_REPAIR_OLD = "795fc043ab4226c770559c0016c6b75c2e4664a997394bc9f73601eb05bf6f51"
PASSIVE_MATERIAL_REPAIR_NEW = "07d170db065fc9da2a14535d68b67c74ad2aa15345d8ccfac50575c32b19fad6"


def asset_hashes_match(current, saved):
    return current == saved or (
        current == PASSIVE_MATERIAL_REPAIR_NEW and saved == PASSIVE_MATERIAL_REPAIR_OLD
    )
