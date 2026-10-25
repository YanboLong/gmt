# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# ruff: noqa: SIM102, SIM108

"""MuJoCo-Warp 3.11 convex CCD with per-thread temporary storage.

Derived from mujoco_warp._src.collision_convex (Apache-2.0). The collision
algorithm, grid-stride scheduling, contact capacities, EPA iteration count,
and overflow checks are unchanged. Only scratch indexing/lifetimes differ:
non-heightfield kernels process candidates sequentially per CUDA thread, so
EPA/multicontact arrays need one row per launched thread, not per candidate.
Heightfields retain the upstream implementation and allocation scheme.
"""

import warp as wp
from mujoco_warp._src.collision_convex import (
    _CCD_MIN_BLOCKS,
    _ccd_grid_size,
)
from mujoco_warp._src.collision_convex import (
    convex_narrowphase as upstream_convex_narrowphase,
)
from mujoco_warp._src.collision_core import (
    Geom,
    contact_margin_gap,
    contact_material_params,
    geom_collision_pair_from_types,
    write_contact,
)
from mujoco_warp._src.collision_gjk import epa_phase, gjk_phase, multicontact
from mujoco_warp._src.math import make_frame, upper_trid_index
from mujoco_warp._src.types import (
    MJ_MAX_EPAFACES,
    MJ_MAX_EPAHORIZON,
    DisableBit,
    GeomType,
    OverflowType,
    mat43,
    vec5,
)
from mujoco_warp._src.warp_util import cache_kernel, event_scope

wp.set_module_options({"enable_backward": False})


# cache_kernel keys by function NAME, not module. Keep a unique name so an
# upstream kernel can never be reused with our smaller scratch allocation.
@cache_kernel
def gmt_ccd_kernel_builder(
    geomtype1: int,
    geomtype2: int,
    gjk_iterations: int,
    epa_iterations: int,
    use_multiccd: bool,
    geomgeomid: int,
    block_dim: int,
    warn_overflow: bool,
):
    """Kernel builder for non-heightfield CCD collisions (no hfield args)."""

    @wp.func
    def eval_ccd_write_contact(
        scratch_id: int,
        # Model:
        opt_ccd_tolerance: wp.array[float],
        geom_condim: wp.array[int],
        geom_priority: wp.array[int],
        geom_solmix: wp.array2d[float],
        geom_solref: wp.array2d[wp.vec2],
        geom_solimp: wp.array2d[vec5],
        geom_friction: wp.array2d[wp.vec3],
        pair_dim: wp.array[int],
        pair_solref: wp.array2d[wp.vec2],
        pair_solreffriction: wp.array2d[wp.vec2],
        pair_solimp: wp.array2d[vec5],
        pair_friction: wp.array2d[vec5],
        # Data in:
        naconmax_in: int,
        naccdmax_in: int,
        # In:
        epa_vert_in: wp.array2d[wp.vec3],
        epa_vert_index_in: wp.array2d[int],
        epa_face_in: wp.array2d[int],
        epa_pr_in: wp.array2d[wp.vec3],
        epa_norm2_in: wp.array2d[float],
        epa_horizon_in: wp.array2d[int],
        multiccd_polygon_in: wp.array2d[wp.vec3],
        multiccd_clipped_in: wp.array2d[wp.vec3],
        multiccd_pnormal_in: wp.array2d[wp.vec3],
        multiccd_pdist_in: wp.array2d[float],
        multiccd_idx1_in: wp.array2d[int],
        multiccd_idx2_in: wp.array2d[int],
        multiccd_n1_in: wp.array2d[wp.vec3],
        multiccd_n2_in: wp.array2d[wp.vec3],
        multiccd_endvert_in: wp.array2d[wp.vec3],
        multiccd_face1_in: wp.array2d[wp.vec3],
        multiccd_face2_in: wp.array2d[wp.vec3],
        geom1: Geom,
        geom2: Geom,
        geoms: wp.vec2i,
        worldid: int,
        nccd_in: wp.array[int],
        margin: float,
        gap: float,
        pairid: wp.vec2i,
        # Data out:
        contact_dist_out: wp.array[float],
        contact_pos_out: wp.array[wp.vec3],
        contact_frame_out: wp.array[wp.mat33],
        contact_includemargin_out: wp.array[float],
        contact_friction_out: wp.array[vec5],
        contact_solref_out: wp.array[wp.vec2],
        contact_solreffriction_out: wp.array[wp.vec2],
        contact_solimp_out: wp.array[vec5],
        contact_dim_out: wp.array[int],
        contact_geom_out: wp.array[wp.vec2i],
        contact_efc_address_out: wp.array2d[int],
        contact_worldid_out: wp.array[int],
        contact_type_out: wp.array[int],
        contact_geomcollisionid_out: wp.array[int],
        nacon_out: wp.array[int],
        overflow_out: wp.array[int],
    ):
        geom1.margin = margin
        geom2.margin = margin
        tolerance = opt_ccd_tolerance[worldid % opt_ccd_tolerance.shape[0]]
        is_collision_sensor = pairid[1] >= 0
        if is_collision_sensor:
            cutoff = 1.0e32
        else:
            cutoff = gap
        needs_epa, dist, ncollision, w1, w2, gjk_result, geom1, geom2 = gjk_phase(
            tolerance,
            cutoff,
            gjk_iterations,
            geom1,
            geom2,
            geomtype1,
            geomtype2,
            geom1.pos,
            geom2.pos,
        )

        ccdid = -1
        multiccd_idx = -1

        if needs_epa:
            ccdid = wp.atomic_add(nccd_in, geomgeomid, 1)
            if ccdid >= naccdmax_in:
                if wp.static(warn_overflow):
                    wp.printf("CCD overflow - please increase naccdmax to %u\n", ccdid)
                wp.atomic_or(overflow_out, worldid, OverflowType.CCD)
                return
            dist, ncollision, w1, w2, multiccd_idx = epa_phase(
                tolerance,
                epa_iterations,
                gjk_result,
                geom1,
                geom2,
                geomtype1,
                geomtype2,
                epa_vert_in[scratch_id],
                epa_vert_index_in[scratch_id],
                epa_face_in[scratch_id],
                epa_pr_in[scratch_id],
                epa_norm2_in[scratch_id],
                epa_horizon_in[scratch_id],
                wp.static(warn_overflow),
                worldid,
                overflow_out,
            )

        if dist >= gap and not is_collision_sensor:
            return

        # CCD operates on margin-inflated shapes (support() inflates each geom by
        # 0.5 * margin).  The returned dist is therefore relative to the inflated
        # geometry.  Correct back to the true surface-to-surface distance so that
        # the constraint pipeline (pos = dist - includemargin) works consistently
        # with the primitive narrowphase, which reports un-inflated distances.
        dist += margin

        witness1 = mat43()
        witness2 = mat43()
        witness1[0] = w1
        witness2[0] = w2

        if wp.static(
            (use_multiccd or (geomtype1 == GeomType.BOX and geomtype2 == GeomType.BOX))
            and (geomtype1 == GeomType.BOX or geomtype1 == GeomType.MESH)
            and (geomtype2 == GeomType.BOX or geomtype2 == GeomType.MESH)
        ):
            if wp.static(geomtype1 == GeomType.MESH):
                # verify that geom1 mesh data is present for multicontact
                if geom1.mesh_polyadr < 0:
                    multiccd_idx = -1

            if wp.static(geomtype2 == GeomType.MESH):
                # verify that geom2 mesh data is present for multicontact
                if geom2.mesh_polyadr < 0:
                    multiccd_idx = -1

            if multiccd_idx > -1:
                ncollision, witness1, witness2 = multicontact(
                    multiccd_polygon_in[scratch_id],
                    multiccd_clipped_in[scratch_id],
                    multiccd_pnormal_in[scratch_id],
                    multiccd_pdist_in[scratch_id],
                    multiccd_idx1_in[scratch_id],
                    multiccd_idx2_in[scratch_id],
                    multiccd_n1_in[scratch_id],
                    multiccd_n2_in[scratch_id],
                    multiccd_endvert_in[scratch_id],
                    multiccd_face1_in[scratch_id],
                    multiccd_face2_in[scratch_id],
                    epa_vert_in[scratch_id],
                    epa_vert_index_in[scratch_id],
                    epa_face_in[scratch_id, multiccd_idx],
                    w1,
                    w2,
                    geom1,
                    geom2,
                    geomtype1,
                    geomtype2,
                )

        condim, friction, solref, solreffriction, solimp = contact_material_params(
            geom_condim,
            geom_priority,
            geom_solmix,
            geom_solref,
            geom_solimp,
            geom_friction,
            pair_dim,
            pair_solref,
            pair_solreffriction,
            pair_solimp,
            pair_friction,
            geoms,
            pairid[0],
            worldid,
        )

        frame = make_frame(witness1[0] - witness2[0])
        if is_collision_sensor:
            frame *= -1.0
            geoms = wp.vec2i(geoms[1], geoms[0])

        for i in range(ncollision):
            write_contact(
                naconmax_in,
                i,
                dist,
                0.5 * (witness1[i] + witness2[i]),
                frame,
                margin,
                gap,
                condim,
                friction,
                solref,
                solreffriction,
                solimp,
                geoms,
                pairid,
                worldid,
                contact_dist_out,
                contact_pos_out,
                contact_frame_out,
                contact_includemargin_out,
                contact_friction_out,
                contact_solref_out,
                contact_solreffriction_out,
                contact_solimp_out,
                contact_dim_out,
                contact_geom_out,
                contact_efc_address_out,
                contact_worldid_out,
                contact_type_out,
                contact_geomcollisionid_out,
                nacon_out,
            )

    # runs convex collision on a set of geom pairs to recover contact info (non-heightfield)
    @wp.kernel(module="unique", enable_backward=False, launch_bounds=(block_dim, _CCD_MIN_BLOCKS))
    def ccd_kernel(
        # Model:
        opt_ccd_tolerance: wp.array[float],
        geom_type: wp.array[int],
        geom_condim: wp.array[int],
        geom_dataid: wp.array2d[int],
        geom_priority: wp.array[int],
        geom_solmix: wp.array2d[float],
        geom_solref: wp.array2d[wp.vec2],
        geom_solimp: wp.array2d[vec5],
        geom_size: wp.array2d[wp.vec3],
        geom_friction: wp.array2d[wp.vec3],
        geom_margin: wp.array2d[float],
        geom_gap: wp.array2d[float],
        mesh_vertadr: wp.array[int],
        mesh_vertnum: wp.array[int],
        mesh_graphadr: wp.array[int],
        mesh_vert: wp.array[wp.vec3],
        mesh_graph: wp.array[int],
        mesh_polynum: wp.array[int],
        mesh_polyadr: wp.array[int],
        mesh_polynormal: wp.array[wp.vec3],
        mesh_polyvertadr: wp.array[int],
        mesh_polyvertnum: wp.array[int],
        mesh_polyvert: wp.array[int],
        mesh_polymapadr: wp.array[int],
        mesh_polymapnum: wp.array[int],
        mesh_polymap: wp.array[int],
        pair_dim: wp.array[int],
        pair_solref: wp.array2d[wp.vec2],
        pair_solreffriction: wp.array2d[wp.vec2],
        pair_solimp: wp.array2d[vec5],
        pair_margin: wp.array2d[float],
        pair_gap: wp.array2d[float],
        pair_friction: wp.array2d[vec5],
        # Data in:
        geom_xpos_in: wp.array2d[wp.vec3],
        geom_xmat_in: wp.array2d[wp.mat33],
        naconmax_in: int,
        naccdmax_in: int,
        ncollision_in: wp.array[int],
        # In:
        grid_stride_in: int,
        collision_pair_in: wp.array[wp.vec2i],
        collision_pairid_in: wp.array[wp.vec2i],
        collision_worldid_in: wp.array[int],
        epa_vert_in: wp.array2d[wp.vec3],
        epa_vert_index_in: wp.array2d[int],
        epa_face_in: wp.array2d[int],
        epa_pr_in: wp.array2d[wp.vec3],
        epa_norm2_in: wp.array2d[float],
        epa_horizon_in: wp.array2d[int],
        multiccd_polygon_in: wp.array2d[wp.vec3],
        multiccd_clipped_in: wp.array2d[wp.vec3],
        multiccd_pnormal_in: wp.array2d[wp.vec3],
        multiccd_pdist_in: wp.array2d[float],
        multiccd_idx1_in: wp.array2d[int],
        multiccd_idx2_in: wp.array2d[int],
        multiccd_n1_in: wp.array2d[wp.vec3],
        multiccd_n2_in: wp.array2d[wp.vec3],
        multiccd_endvert_in: wp.array2d[wp.vec3],
        multiccd_face1_in: wp.array2d[wp.vec3],
        multiccd_face2_in: wp.array2d[wp.vec3],
        nccd_in: wp.array[int],
        # Data out:
        contact_dist_out: wp.array[float],
        contact_pos_out: wp.array[wp.vec3],
        contact_frame_out: wp.array[wp.mat33],
        contact_includemargin_out: wp.array[float],
        contact_friction_out: wp.array[vec5],
        contact_solref_out: wp.array[wp.vec2],
        contact_solreffriction_out: wp.array[wp.vec2],
        contact_solimp_out: wp.array[vec5],
        contact_dim_out: wp.array[int],
        contact_geom_out: wp.array[wp.vec2i],
        contact_efc_address_out: wp.array2d[int],
        contact_worldid_out: wp.array[int],
        contact_type_out: wp.array[int],
        contact_geomcollisionid_out: wp.array[int],
        nacon_out: wp.array[int],
        # Data out:
        overflow_out: wp.array[int],
    ):
        tid = wp.tid()
        for collisionid in range(tid, ncollision_in[0], grid_stride_in):
            geoms = collision_pair_in[collisionid]
            g1 = geoms[0]
            g2 = geoms[1]

            if geom_type[g1] != geomtype1 or geom_type[g2] != geomtype2:
                continue

            worldid = collision_worldid_in[collisionid]
            pairid = collision_pairid_in[collisionid]
            margin, gap = contact_margin_gap(
                geom_margin,
                geom_gap,
                pair_margin,
                pair_gap,
                geoms,
                pairid[0],
                worldid,
            )

            geom1, geom2 = geom_collision_pair_from_types(
                geom_dataid,
                geom_size,
                mesh_vertadr,
                mesh_vertnum,
                mesh_graphadr,
                mesh_vert,
                mesh_graph,
                mesh_polynum,
                mesh_polyadr,
                mesh_polynormal,
                mesh_polyvertadr,
                mesh_polyvertnum,
                mesh_polyvert,
                mesh_polymapadr,
                mesh_polymapnum,
                mesh_polymap,
                geom_xpos_in,
                geom_xmat_in,
                geomtype1,
                geomtype2,
                geoms,
                worldid,
            )

            eval_ccd_write_contact(
                tid,
                opt_ccd_tolerance,
                geom_condim,
                geom_priority,
                geom_solmix,
                geom_solref,
                geom_solimp,
                geom_friction,
                pair_dim,
                pair_solref,
                pair_solreffriction,
                pair_solimp,
                pair_friction,
                naconmax_in,
                naccdmax_in,
                epa_vert_in,
                epa_vert_index_in,
                epa_face_in,
                epa_pr_in,
                epa_norm2_in,
                epa_horizon_in,
                multiccd_polygon_in,
                multiccd_clipped_in,
                multiccd_pnormal_in,
                multiccd_pdist_in,
                multiccd_idx1_in,
                multiccd_idx2_in,
                multiccd_n1_in,
                multiccd_n2_in,
                multiccd_endvert_in,
                multiccd_face1_in,
                multiccd_face2_in,
                geom1,
                geom2,
                geoms,
                worldid,
                nccd_in,
                margin,
                gap,
                pairid,
                contact_dist_out,
                contact_pos_out,
                contact_frame_out,
                contact_includemargin_out,
                contact_friction_out,
                contact_solref_out,
                contact_solreffriction_out,
                contact_solimp_out,
                contact_dim_out,
                contact_geom_out,
                contact_efc_address_out,
                contact_worldid_out,
                contact_type_out,
                contact_geomcollisionid_out,
                nacon_out,
                overflow_out,
            )

    return ccd_kernel


@event_scope
def convex_narrowphase(m, d, ctx, collision_table):
    """Runs narrowphase collision detection for convex geom pairs.

    This function handles collision detection for pairs of convex geometries that were
    identified during the broadphase. It uses the Gilbert-Johnson-Keerthi (GJK) algorithm to
    determine the distance between shapes and the Expanding Polytope Algorithm (EPA) to find
    the penetration depth and contact normal for colliding pairs.

    The convex geom types handled by this function are `SPHERE`, `CAPSULE`, `ELLIPSOID`, `CYLINDER`,
    `BOX`, `MESH`, `HFIELD`.

    To optimize performance, this function dynamically builds and launches a specialized
    kernel for each type of convex collision pair present in the model, avoiding unnecessary
    computations for non-existent pair types.
    """

    def _pair_count(p1: int, p2: int):
        idx = upper_trid_index(len(GeomType), p1, p2)
        return m.geom_pair_type_count[idx], idx

    ncollision = sum(_pair_count(g[0].value, g[1].value)[0] for g in collision_table)
    # no convex collisions, early return

    if ncollision == 0:
        return

    # compute nmaxpolygon and nmaxmeshdeg given the geom pairs for the model
    nboxbox, _ = _pair_count(GeomType.BOX.value, GeomType.BOX.value)
    if (GeomType.BOX, GeomType.BOX) not in collision_table:
        nboxbox = 0
    nboxmesh, _ = _pair_count(GeomType.BOX.value, GeomType.MESH.value)
    nmeshmesh, _ = _pair_count(GeomType.MESH.value, GeomType.MESH.value)

    epa_iterations = 16 if nboxbox == ncollision else m.opt.ccd_iterations

    # set to true to enable multiccd
    use_multiccd = m.opt.disableflags & DisableBit.MULTICCD == 0

    # need at least 4 (square sides) if there's a box collision needing multiccd
    nmaxpolygon = 4 if nboxbox > 0 else 0
    nmaxmeshdeg = 3 if nboxbox > 0 else 0

    # need to allocate more memory if there's meshes
    if use_multiccd and nmeshmesh + nboxmesh > 0:
        minval = 4 if nboxmesh else nmaxpolygon
        nmaxpolygon = max(m.nmaxpolygon, minval)
        nmaxmeshdeg = max(m.nmaxmeshdeg, 3)

    # Heightfield CCD has a different loop and scratch lifetime. Keep its
    # complete upstream path until it has a separately validated optimization.
    if any(GeomType.HFIELD in pair and _pair_count(pair[0].value, pair[1].value)[0] for pair in collision_table):
        return upstream_convex_narrowphase(m, d, ctx, collision_table)

    kernels = []
    for g1, g2 in collision_table:
        count, geomgeomid = _pair_count(g1.value, g2.value)
        if count:
            kernel = gmt_ccd_kernel_builder(
                g1.value,
                g2.value,
                m.opt.ccd_iterations,
                epa_iterations,
                use_multiccd,
                geomgeomid,
                m.block_dim.convex_ccd,
                bool(m.opt.warn_overflow),
            )
            grid = _ccd_grid_size(kernel, d.naconmax, d.ncollision.device)
            kernels.append((kernel, grid))
    scratch_rows = max(grid for _, grid in kernels)

    # ccd collider count
    nccd = wp.zeros(len(GeomType) * (len(GeomType) + 1) // 2, dtype=int)

    # epa_vert: vertices in EPA polytope
    epa_vert = wp.empty(shape=(scratch_rows, 10 + 2 * epa_iterations), dtype=wp.vec3)
    # epa_vert_index: vertex indices in EPA polytope
    epa_vert_index = wp.empty(shape=(scratch_rows, 10 + 2 * epa_iterations), dtype=int)
    # epa_face: faces of polytope represented by three indices
    epa_face = wp.empty(shape=(scratch_rows, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=int)
    # epa_pr: projection of origin on polytope faces
    epa_pr = wp.empty(shape=(scratch_rows, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=wp.vec3)
    # epa_norm2: epa_pr * epa_pr
    epa_norm2 = wp.empty(shape=(scratch_rows, 6 + MJ_MAX_EPAFACES * epa_iterations), dtype=float)
    # epa_horizon: index pair (i j) of edges on horizon
    epa_horizon = wp.empty(shape=(scratch_rows, MJ_MAX_EPAHORIZON), dtype=int)

    # Contact outputs
    contact_outputs = [
        d.contact.dist,
        d.contact.pos,
        d.contact.frame,
        d.contact.includemargin,
        d.contact.friction,
        d.contact.solref,
        d.contact.solreffriction,
        d.contact.solimp,
        d.contact.dim,
        d.contact.geom,
        d.contact.efc_address,
        d.contact.worldid,
        d.contact.type,
        d.contact.geomcollisionid,
        d.nacon,
    ]

    # Allocate multiccd arrays only for non-heightfield collisions
    # multiccd_polygon: clipped contact surface
    multiccd_polygon = wp.empty(shape=(scratch_rows, 2 * nmaxpolygon), dtype=wp.vec3)
    # multiccd_clipped: clipped contact surface (intermediate)
    multiccd_clipped = wp.empty(shape=(scratch_rows, 2 * nmaxpolygon), dtype=wp.vec3)
    # multiccd_pnormal: plane normal of clipping polygon
    multiccd_pnormal = wp.empty(shape=(scratch_rows, nmaxpolygon), dtype=wp.vec3)
    # multiccd_pdist: plane distance of clipping polygon
    multiccd_pdist = wp.empty(shape=(scratch_rows, nmaxpolygon), dtype=float)
    # multiccd_idx1: list of normal index candidates for Geom 1
    multiccd_idx1 = wp.empty(shape=(scratch_rows, nmaxmeshdeg), dtype=int)
    # multiccd_idx2: list of normal index candidates for Geom 2
    multiccd_idx2 = wp.empty(shape=(scratch_rows, nmaxmeshdeg), dtype=int)
    # multiccd_n1: list of normal candidates for Geom 1
    multiccd_n1 = wp.empty(shape=(scratch_rows, nmaxmeshdeg), dtype=wp.vec3)
    # multiccd_n2: list of normal candidates for Geom 1
    multiccd_n2 = wp.empty(shape=(scratch_rows, nmaxmeshdeg), dtype=wp.vec3)
    # multiccd_endvert: list of edge vertices candidates
    multiccd_endvert = wp.empty(shape=(scratch_rows, nmaxmeshdeg), dtype=wp.vec3)
    # multiccd_face1: contact face
    multiccd_face1 = wp.empty(shape=(scratch_rows, nmaxpolygon), dtype=wp.vec3)
    # multiccd_face2: contact face
    multiccd_face2 = wp.empty(shape=(scratch_rows, nmaxpolygon), dtype=wp.vec3)

    # Each type runs on the same stream and reuses the scratch allocation.
    for ccd_k, ccd_grid in kernels:
        wp.launch(
            ccd_k,
            dim=ccd_grid,
            block_dim=m.block_dim.convex_ccd,
            inputs=[
                m.opt.ccd_tolerance,
                m.geom_type,
                m.geom_condim,
                m.geom_dataid,
                m.geom_priority,
                m.geom_solmix,
                m.geom_solref,
                m.geom_solimp,
                m.geom_size,
                m.geom_friction,
                m.geom_margin,
                m.geom_gap,
                m.mesh_vertadr,
                m.mesh_vertnum,
                m.mesh_graphadr,
                m.mesh_vert,
                m.mesh_graph,
                m.mesh_polynum,
                m.mesh_polyadr,
                m.mesh_polynormal,
                m.mesh_polyvertadr,
                m.mesh_polyvertnum,
                m.mesh_polyvert,
                m.mesh_polymapadr,
                m.mesh_polymapnum,
                m.mesh_polymap,
                m.pair_dim,
                m.pair_solref,
                m.pair_solreffriction,
                m.pair_solimp,
                m.pair_margin,
                m.pair_gap,
                m.pair_friction,
                d.geom_xpos,
                d.geom_xmat,
                d.naconmax,
                d.naccdmax,
                d.ncollision,
                ccd_grid,
                ctx.collision_pair,
                ctx.collision_pairid,
                ctx.collision_worldid,
                epa_vert,
                epa_vert_index,
                epa_face,
                epa_pr,
                epa_norm2,
                epa_horizon,
                multiccd_polygon,
                multiccd_clipped,
                multiccd_pnormal,
                multiccd_pdist,
                multiccd_idx1,
                multiccd_idx2,
                multiccd_n1,
                multiccd_n2,
                multiccd_endvert,
                multiccd_face1,
                multiccd_face2,
                nccd,
            ],
            outputs=contact_outputs + [d.overflow],
        )
