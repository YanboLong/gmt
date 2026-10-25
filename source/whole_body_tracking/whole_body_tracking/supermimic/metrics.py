"""Names and units for diagnostics; these do not change rewards or termination rules."""

TRACKING_METRICS = (
    "error_anchor_pos", "error_anchor_xy", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
    "error_body_pos", "error_body_rot", "error_body_pos_global", "error_body_rot_global",
    "error_body_lin_vel", "error_body_ang_vel", "error_joint_pos", "error_joint_vel",
    "error_joint_pos_rms", "error_joint_vel_rms", "mpjpe",
)
EPISODE_METRICS = {
    "ep_error_anchor_xy": "error_anchor_xy",
    "ep_error_anchor_rot": "error_anchor_rot",
    "ep_error_body_pos": "error_body_pos",
    "ep_error_body_rot": "error_body_rot",
    "ep_error_joint_pos_rms": "error_joint_pos_rms",
}
TERMINATION_METRICS = ("time_out", "clip_end", "fallen", "root_height", "root_tilt", "external_reset", "out_of_terrain")
SAMPLING_METRICS = (
    "sampling_entropy", "sampling_top1_prob", "sampling_top1_bin", "motion_sampling_prob_entropy",
    "sampling_visited_fraction", "sampling_return_mean", "sampling_return_min", "sampling_return_max",
    "sampling_eligible_bin_fraction", "sampling_remaining_steps_mean", "sampling_short_tail_prob",
)
