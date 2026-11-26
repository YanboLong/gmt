"""Validate motion arrays and map named NPZ axes to simulation axes."""
import numpy as np
from pathlib import Path


def resolve_motion_source(source, *, repository_root=None):
    """Resolve an NPZ/NPY, motion directory, or YAML dataset configuration."""
    path = Path(source)
    config = path / "config.yaml" if path.is_dir() else path
    if config.is_file() and config.suffix.lower() in {".yaml", ".yml"}:
        infos = load_motion_dataset_config(config, repository_root=repository_root)
        return [file for _, _, files in infos for file in files], infos
    if path.is_dir():
        return [str(file) for file in sorted(path.rglob("*"))
                if file.is_file() and file.suffix.lower() in {".npz", ".npy"}], None
    if path.is_file():
        if path.suffix.lower() in {".npz", ".npy"}:
            return [str(path)], None
        raise ValueError(f"Unsupported motion source: {path}; expected directory, .npz/.npy or .yaml/.yml")
    raise FileNotFoundError(f"motion_file not found: {source}")


def load_motion_dataset_config(config_path, *, repository_root=None):
    """Return (dataset name, optional sampling weight, files) in YAML order.

    New root/datasets paths are repository-relative; legacy subfolders paths
    remain config-directory-relative. No weights means global frame weighting.
    """
    import yaml

    config_path = Path(config_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a mapping in {config_path}")
    if "index" in cfg or "data" in cfg:
        from .motion_catalog import load_catalogue, pool_sources

        catalogue = load_catalogue(config_path)
        _, infos = pool_sources(catalogue, range(len(catalogue["motions"])))
        return infos
    modern = "datasets" in cfg
    if modern:
        if set(cfg) - {"root", "datasets"}:
            raise ValueError("datasets config only accepts root and datasets")
        repository_root = Path(repository_root) if repository_root is not None else Path(__file__).resolve().parents[4]
        root = cfg.get("root", "data")
        if not isinstance(root, str) or not root:
            raise ValueError("root must be a nonempty path")
        base = repository_root / root
        datasets = cfg["datasets"]
        if not isinstance(datasets, list) or not datasets:
            raise ValueError("datasets must be a nonempty list of {path, optional weight}")
        entries = []
        for item in datasets:
            if not isinstance(item, dict) or set(item) - {"path", "weight"}:
                raise ValueError("Each dataset accepts path and optional weight only")
            path = item.get("path")
            if not isinstance(path, str) or not path:
                raise ValueError("Each dataset needs a nonempty path")
            weight = item.get("weight")
            if "weight" in item and (isinstance(weight, bool) or not isinstance(weight, (int, float))
                                     or not np.isfinite(weight) or weight <= 0):
                raise ValueError("Dataset weight must be a finite positive number; omit a dataset to exclude it")
            entries.append((path, None if weight is None else float(weight)))
        if any(weight is None for _, weight in entries) and any(weight is not None for _, weight in entries):
            raise ValueError("Specify weight for every dataset, or omit weight for all datasets")
    else:
        if "subfolders" not in cfg:
            raise ValueError("Motion config needs datasets (or legacy subfolders)")
        base = config_path.parent
        subfolders = cfg["subfolders"]
        if isinstance(subfolders, list):
            entries = [(e["path"], float(e.get("weight", 1.0))) for e in subfolders]
        else:
            entries = [(k, float(v) if isinstance(v, (int, float)) else 1.0) for k, v in subfolders.items()]

    infos, seen = [], set()
    for name, weight in entries:
        directory = (base / name).resolve()
        if not directory.is_dir():
            if modern:
                raise FileNotFoundError(f"Dataset directory not found: {directory}")
            print(f"[MotionCommand] WARNING: subfolder not found: {directory}")
            continue
        files = sorted(f for f in directory.rglob("*") if f.is_file() and f.suffix.lower() in {".npz", ".npy"})
        if not files:
            if modern:
                raise ValueError(f"Dataset contains no motion files: {directory}")
            print(f"[MotionCommand] WARNING: no motion files in {directory}")
            continue
        resolved = {file.resolve() for file in files}
        if modern and (resolved & seen or len(resolved) != len(files)):
            raise ValueError(f"Overlapping or duplicate motion files in dataset: {name}")
        seen.update(resolved)
        infos.append((name, weight, [str(file) for file in files]))
    return infos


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
