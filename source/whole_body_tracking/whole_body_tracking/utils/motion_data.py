"""Validate motion arrays and map named NPZ axes to simulation axes."""
import numpy as np


def load_motion_arrays(data, body_indexes, joint_names=None, body_names=None):
    keys = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
    arrays = {key: np.asarray(data[key], dtype=np.float32) for key in keys}
    q = arrays["joint_pos"]
    if q.ndim != 2 or not len(q):
        raise ValueError("joint_pos must be a nonempty (frames, joints) array")
    b = arrays["body_pos_w"]
    if b.ndim != 3 or b.shape[-1] != 3:
        raise ValueError("body_pos_w must have shape (frames, bodies, 3)")
    for key, array in arrays.items():
        expected = q.shape if key.startswith("joint_") else (len(q), b.shape[1], 4 if key == "body_quat_w" else 3)
        if array.shape != expected or not np.isfinite(array).all():
            raise ValueError(f"Invalid {key}: expected finite array {expected}, got {array.shape}")
    def indices(field, targets, size, fallback):
        if field not in data:
            return fallback
        names = np.asarray(data[field])
        if names.ndim != 1 or len(names) != size or len(set(names.tolist())) != size:
            raise ValueError(f"Invalid or duplicate {field}")
        if targets is None:
            return fallback
        lookup = {str(name): i for i, name in enumerate(names)}
        missing = set(targets) - lookup.keys()
        if missing:
            raise ValueError(f"Missing {field}: {sorted(missing)}")
        return [lookup[name] for name in targets]
    ji = indices("joint_names", joint_names, q.shape[1], slice(None))
    bi = indices("body_names", body_names, b.shape[1], body_indexes)
    if joint_names is not None and "joint_names" not in data and q.shape[1] != len(joint_names):
        raise ValueError("Unnamed motion joint count differs from robot")
    for key in keys:
        arrays[key] = arrays[key][:, ji if key.startswith("joint_") else bi]
    orders = [str(np.asarray(data[k]).item()).lower() for k in ("quat_order", "quaternion_order") if k in data]
    if any(o not in {"xyzw", "wxyz"} for o in orders) or len(set(orders)) > 1:
        raise ValueError(f"Invalid or conflicting quaternion order: {orders}")
    return arrays, orders[0] if orders else None
