#!/usr/bin/env python3
"""Offline, lossless migration of complete GMT sampling checkpoints.

CPU/PyTorch only; importing this script does not initialize Isaac Lab or CUDA.
Default is inventory only. Conversion requires --apply --training-stopped;
--delete-originals removes verified old files after directory publication.
One worker owns one complete checkpoint, so --workers scales across iterations.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import fcntl
import importlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import types

REPO = Path(__file__).resolve().parents[1]
MODEL_RE = re.compile(r"model_(\d+)\.pt")
OLD_FORMAT = "gmt-checkpoint-v1"
NEW_FORMAT = "gmt-checkpoint-v2"


def modules():
    # Load the same production modules under a lightweight package. The normal
    # package initializer registers simulation environments and requires Isaac.
    name = "_gmt_checkpoint_tools"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(REPO / "source/whole_body_tracking/whole_body_tracking/utils")]
        sys.modules[name] = package
    return (importlib.import_module(name + ".compact_sampling"),
            importlib.import_module(name + ".checkpoint_transaction"))


def init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def signature(path):
    st = path.stat()
    return (st.st_size, st.st_mtime_ns, st.st_ino)


def regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular, non-symlink file: {path}")


@contextlib.contextmanager
def checkpoint_lock(model):
    # Keep the empty lock inode: unlinking a lock can allow concurrent owners.
    _, transaction = modules()
    root = model.parent.parent if transaction.is_bundle(model) else model.parent
    lock_root = root / 'checkpoint-conversion-locks'
    lock_root.mkdir(exist_ok=True)
    lock = lock_root / (model.name + '.lock')
    with lock.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def paths_for(model):
    _, transaction = modules()
    if transaction.is_bundle(model):
        return model.parent, model.parent / 'complete.json'
    side = model.parent / "motion_pool_state" / model.name
    if side.is_symlink() or side.parent.is_symlink():
        raise ValueError(f"Sampling directory must not be a symlink: {side}")
    return side, model.with_name("." + model.name + ".complete.json")


def inspect_checkpoint(model):
    model = Path(model)
    regular(model)
    side, marker = paths_for(model)
    manifest = None
    if marker.exists():
        regular(marker)
        manifest = json.loads(marker.read_text())
    old = sorted(side.glob("rank_*.pt"))
    return {"model": str(model), "format": manifest.get("format") if manifest else "legacy",
            "model_bytes": model.stat().st_size, "old_rank_files": len(old),
            "old_sampling_bytes": sum(p.stat().st_size for p in old),
            "new_sampling_bytes": sum(p.stat().st_size for p in side.glob("*.pt.gz"))}


def load_source(path):
    """Hash and deserialize exactly the same source bytes; reject concurrent writes."""
    import hashlib
    import torch
    regular(path)
    before = signature(path)
    data = path.read_bytes()
    if signature(path) != before:
        raise RuntimeError(f"Source changed while reading: {path}")
    info = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return state, info, before


def check_unchanged(path, info, sig=None):
    _, transaction = modules()
    regular(path)
    if (sig is not None and signature(path) != sig) or transaction.fingerprint(path) != info:
        raise RuntimeError(f"Source changed since validation: {path}")


def verify_new(model):
    """Independent readback, including all rank fields recorded before migration."""
    codec, transaction = modules()
    manifest = transaction.validate_complete(model)
    if manifest.get("format") != NEW_FORMAT:
        raise ValueError(f"Not a converted checkpoint: {model}")
    conversion = manifest.get("conversion")
    if not conversion or conversion.get("format") != "gmt-offline-conversion-v1":
        raise ValueError(f"Missing offline verification receipt: {model}")
    if conversion.get("model_unchanged") != manifest["files"][model.name]:
        raise ValueError(f"Root model differs from the conversion source receipt: {model}")
    world = manifest["world_size"]
    expected = {str(rank) for rank in range(world)}
    if set(conversion["verified_state_digests"]) != expected:
        raise ValueError(f"Incomplete rank verification receipt: {model}")
    base = (codec.read_native_base(model.parent / manifest["native_base"])
            if manifest["native_base"] is not None else None)
    side, _ = paths_for(model)
    for rank in range(world):
        state = codec.read_rank_state(side / codec.rank_filename(rank), base)
        if state["rank"] != rank or codec.state_digest(state) != conversion["verified_state_digests"][str(rank)]:
            raise ValueError(f"Decoded rank state differs from original: {model}, rank {rank}")
    return manifest


def cleanup_originals(model, manifest):
    """Never delete a source not explicitly recorded in the published receipt."""
    _, transaction = modules()
    side, _ = paths_for(model)
    receipt = manifest["conversion"]
    expected = {str(Path("motion_pool_state") / model.name / f"rank_{r:05d}.pt")
                for r in range(manifest["world_size"])}
    if set(receipt["source_files"]) != expected:
        raise ValueError("Unexpected source file set; refusing cleanup")
    # Validate all surviving originals before deleting any. A crash during the
    # delete loop is recoverable using the already committed new checkpoint.
    existing = []
    for relative, info in receipt["source_files"].items():
        path = model.parent / relative
        if path.exists() or path.is_symlink():
            check_unchanged(path, info)
            existing.append((path, info["size"]))
    deleted = 0
    for path, size in existing:
        path.unlink()
        deleted += size
    sync_dir(side)
    return deleted


def _convert_flat_checkpoint(model, *, delete_originals=False, verify_only=False):
    import torch
    codec, transaction = modules()
    model = Path(model)
    started = time.monotonic()
    regular(model)
    side, marker = paths_for(model)
    with checkpoint_lock(model):
        old_manifest = json.loads(marker.read_text()) if marker.exists() else None
        if old_manifest and old_manifest.get("format") == NEW_FORMAT:
            manifest = verify_new(model)
            deleted = cleanup_originals(model, manifest) if delete_originals and not verify_only else 0
            return result_row(model, manifest, "verified" if verify_only else "already_converted", deleted, started)
        if verify_only:
            raise ValueError(f"Checkpoint has not been converted: {model}")
        if old_manifest and old_manifest.get("format") != OLD_FORMAT:
            raise ValueError(f"Unknown source checkpoint format: {model}")
        marker_sig = signature(marker) if marker.exists() else None
        model_state, model_info, model_sig = load_source(model)
        required = {"model_state_dict", "iter", "motion_pool"}
        if not required.issubset(model_state):
            raise ValueError(f"Not a pooled training checkpoint: {model}")
        if not ({"actor_optimizer_state_dict", "critic_optimizer_state_dict"}.issubset(model_state)
                or "optimizer_state_dict" in model_state):
            raise ValueError(f"Missing optimizer state: {model}")
        contract = model_state["motion_pool"]
        world = int(contract["world_size"])
        next_iteration = int(model_state["iter"])
        del model_state
        if world <= 0 or next_iteration < 1:
            raise ValueError("Invalid source world size or next iteration")
        expected_sources = {f"rank_{rank:05d}.pt" for rank in range(world)}
        if {p.name for p in side.glob("rank_*.pt")} != expected_sources:
            raise ValueError(f"Missing/extra old rank files: {side}")
        source_paths = {str(Path("motion_pool_state") / model.name / name) for name in expected_sources}
        if old_manifest:
            if (old_manifest.get("model") != model.name or old_manifest.get("world_size") != world
                    or not old_manifest.get("sampling")
                    or set(old_manifest["files"]) != source_paths | {model.name}
                    or old_manifest["files"][model.name] != model_info
                    or old_manifest["next_iteration"] != next_iteration):
                raise ValueError(f"Old manifest/model mismatch: {model}")
        if shutil.disk_usage(model.parent).free < 2 * 1024**3:
            raise OSError("Less than 2 GiB free; conversion staging refused")
        source_files, source_sigs, digests = {}, {}, {}
        files = {model.name: model_info}
        base = None
        native_relative = None
        stage = Path(tempfile.mkdtemp(prefix=".convert-" + model.name + "-", dir=model.parent))
        published = []
        committed = False
        manifest = None
        try:
            for rank in range(world):
                source = side / f"rank_{rank:05d}.pt"
                state, info, sig = load_source(source)
                if state.get("rank") != rank:
                    raise ValueError(f"Wrong rank identity: {source}")
                codec.assert_state_equal(state.get("contract"), contract)
                if state.get("format") not in ("ragged-v1", "native-ragged-v1"):
                    raise ValueError(f"Unsupported source sampling schema: {source}")
                relative = str(source.relative_to(model.parent))
                if old_manifest and old_manifest["files"][relative] != info:
                    raise ValueError(f"Old rank checksum mismatch: {source}")
                source_files[relative], source_sigs[relative] = info, sig
                if rank == 0:
                    base = codec.make_native_base(state)
                    if base is not None:
                        codec.write_native_base(base, stage / codec.BASE_FILENAME)
                        base = codec.read_native_base(stage / codec.BASE_FILENAME)
                        native_relative = str(Path("motion_pool_state") / model.name / codec.BASE_FILENAME)
                        files[native_relative] = transaction.fingerprint(stage / codec.BASE_FILENAME)
                name = codec.rank_filename(rank)
                codec.write_rank_state(state, stage / name, base)
                restored = codec.read_rank_state(stage / name, base)
                codec.assert_state_equal(state, restored)
                digest = codec.state_digest(state)
                if codec.state_digest(restored) != digest:
                    raise ValueError(f"Readback digest mismatch: {source}")
                digests[str(rank)] = digest
                files[str(Path("motion_pool_state") / model.name / name)] = transaction.fingerprint(stage / name)
                del state, restored
            # Protect against a source run still writing while workers convert.
            check_unchanged(model, model_info, model_sig)
            for relative, sig in source_sigs.items():
                if signature(model.parent / relative) != sig:
                    raise RuntimeError(f"Source changed during conversion: {relative}")
            if (marker_sig is None and marker.exists()) or (marker_sig is not None and signature(marker) != marker_sig):
                raise RuntimeError(f"Source manifest changed during conversion: {marker}")
            manifest = transaction.checkpoint_manifest(
                model.name, next_iteration - 1, world, files, True,
                native_base=native_relative, next_iteration=next_iteration)
            manifest["conversion"] = {
                "format": "gmt-offline-conversion-v1", "source_format": OLD_FORMAT if old_manifest else "legacy",
                "source_files": source_files, "verified_state_digests": digests,
                "model_unchanged": model_info, "source_manifest": old_manifest,
                "verification": "all fields bitwise equal after production decoder readback",
            }
            transaction.write_json(stage / "complete.json", manifest)
            sync_dir(stage)
            for relative in files:
                if relative == model.name:
                    continue
                target = model.parent / relative
                # Only .pt.gz files owned by this format can be replaced on a
                # retry. Original rank_*.pt files are untouched until commit.
                if target.is_symlink():
                    raise ValueError(f"Refusing symlink destination: {target}")
                os.replace(stage / target.name, target)
                published.append(target)
            sync_dir(side)
            os.replace(stage / "complete.json", marker)
            committed = True
            sync_dir(model.parent)
            # Verify again from final paths before removing any old state.
            manifest = verify_new(model)
            deleted = cleanup_originals(model, manifest) if delete_originals else 0
            return result_row(model, manifest, "converted", deleted, started)
        finally:
            # A signal (or an I/O wrapper) can raise after rename succeeded but
            # before the Python assignment to committed. The commit record is
            # authoritative; never remove files already referenced by it.
            if not committed and manifest is not None:
                try:
                    committed = json.loads(marker.read_text()) == manifest
                except (OSError, ValueError):
                    # If the marker changed but cannot be read, retain new
                    # files conservatively. The next invocation can audit it.
                    committed = marker.exists() and (marker_sig is None or signature(marker) != marker_sig)
            if not committed:
                for path in published:
                    path.unlink(missing_ok=True)
            shutil.rmtree(stage, ignore_errors=True)


def result_row(model, manifest, status, deleted, started):
    source = manifest["conversion"]["source_files"]
    return {"model": str(model), "status": status, "ranks": manifest["world_size"],
            "old_sampling_bytes": sum(i["size"] for i in source.values()),
            "new_sampling_bytes": sum(i["size"] for name, i in manifest["files"].items() if name != model.name),
            "model_bytes": manifest["files"][model.name]["size"], "deleted_old_bytes": deleted,
            "verified_all_fields": True, "seconds": round(time.monotonic() - started, 3)}


def _cleanup_flat_layout(model, manifest):
    """Delete only previously verified flat members, after verifying the bundle."""
    _, transaction = modules()
    root = model.parent.parent
    sources = manifest.get('layout_migration', {}).get('sources', {})
    allowed = {model.name, f'.{model.name}.complete.json'}
    prefix = Path('motion_pool_state') / model.name
    allowed.update(str(prefix / Path(name).name) for name in manifest['files'] if name != model.name)
    if not set(sources) <= allowed:
        raise ValueError('Unexpected layout migration source paths')
    remaining = []
    for name, info in sources.items():
        path = root / name
        if path.exists():
            check_unchanged(path, info)
            remaining.append(path)
    deleted = 0
    for path in remaining:
        deleted += path.stat().st_size
        path.unlink()
    side = root / prefix
    # Uncompressed originals, if retained earlier, still have their own receipt.
    if manifest.get('conversion') and side.exists():
        deleted += cleanup_originals(root / model.name, manifest)
    for directory in (side, side.parent):
        if directory.exists() and not any(directory.iterdir()):
            directory.rmdir()
    sync_dir(root)
    return deleted


def _audit_directory_or_flat(model):
    """Check both migrated snapshots and snapshots written directly by training."""
    _, transaction = modules()
    manifest = transaction.validate_complete(model)
    if manifest.get('conversion'):
        return verify_new(model)
    for rank in range(manifest['world_size'] if manifest['sampling'] else 0):
        transaction.read_sampling_checkpoint(model, rank, manifest)
    return manifest


def _directory_result(model, manifest, status, deleted, started):
    sampling_bytes = sum(info['size'] for name, info in manifest['files'].items() if name != model.name)
    originals = manifest.get('conversion', {}).get('source_files', {})
    return {'model': str(model), 'status': status, 'ranks': manifest['world_size'],
            'model_bytes': manifest['files'][model.name]['size'],
            'old_sampling_bytes': sum(info['size'] for info in originals.values()) if originals else sampling_bytes,
            'new_sampling_bytes': sampling_bytes, 'deleted_old_bytes': deleted,
            'verified_all_fields': True, 'seconds': round(time.monotonic() - started, 3)}


def convert_checkpoint(model, *, delete_originals=False, verify_only=False):
    """Convert old sampling codecs as needed, then publish one visible directory."""
    _, transaction = modules()
    started = time.monotonic()
    model = transaction.model_path(model)
    destination = model.parent if transaction.is_bundle(model) else model.parent / model.stem
    bundled = destination / model.name
    if (destination / 'complete.json').is_file():
        with checkpoint_lock(bundled):
            manifest = _audit_directory_or_flat(bundled)
            deleted = _cleanup_flat_layout(bundled, manifest) if delete_originals and not verify_only else 0
        return _directory_result(bundled, manifest, 'verified' if verify_only else 'already_bundled', deleted, started)
    if verify_only:
        with checkpoint_lock(model):
            manifest = _audit_directory_or_flat(model)
        return _directory_result(model, manifest, 'verified', 0, started)
    _, source_marker = paths_for(model)
    already_v2 = source_marker.is_file() and json.loads(source_marker.read_text()).get('format') == NEW_FORMAT
    if already_v2:
        row = {'deleted_old_bytes': 0}
    else:
        row = _convert_flat_checkpoint(model, delete_originals=delete_originals)
    with checkpoint_lock(model):
        source = _audit_directory_or_flat(model)
        _, marker = paths_for(model)
        sources = dict(source['files'])
        sources[marker.name] = transaction.fingerprint(marker)
        manifest = dict(source, layout='directory',
                        files={Path(name).name: info for name, info in source['files'].items()},
                        native_base=Path(source['native_base']).name if source.get('native_base') else None,
                        layout_migration={'sources': sources})
        stage = Path(tempfile.mkdtemp(prefix='pending-bundle-', dir=model.parent))
        try:
            for name in source['files']:
                # Same filesystem: hard links avoid duplicating large sampling files.
                # Other filesystems may reject links; copying remains safe before commit.
                try:
                    os.link(model.parent / name, stage / Path(name).name)
                except OSError as exc:
                    import errno
                    if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
                        raise
                    shutil.copyfile(model.parent / name, stage / Path(name).name)
                    with (stage / Path(name).name).open('rb') as stream:
                        os.fsync(stream.fileno())
            for name, info in sources.items():
                check_unchanged(model.parent / name, info)
            transaction.write_json(stage / 'complete.json', manifest)
            sync_dir(stage)
            if destination.exists():
                raise FileExistsError(f'Checkpoint directory already exists: {destination}')
            os.replace(stage, destination)
            sync_dir(model.parent)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        _audit_directory_or_flat(bundled)
        deleted = _cleanup_flat_layout(bundled, manifest) if delete_originals else 0
    return _directory_result(bundled, manifest, 'bundled', row['deleted_old_bytes'] + deleted, started)


def discover(inputs):
    result = set()
    for raw in inputs:
        path = Path(raw).absolute()
        if path.is_dir():
            _, transaction = modules()
            if (path / 'complete.json').is_file():
                result.add(transaction.model_path(path))
            else:
                result.update(p for p in transaction.checkpoint_candidates(path) if MODEL_RE.fullmatch(p.name))
        elif MODEL_RE.fullmatch(path.name) and path.is_file():
            result.add(path)
        else:
            raise ValueError(f"Expected a run directory or model_N.pt: {path}")
    if not result:
        raise ValueError("No checkpoints found")
    return sorted(result, key=lambda p: (str(p.parent), int(MODEL_RE.fullmatch(p.name)[1])))


def _job(args):
    model, delete, verify = args
    try:
        return convert_checkpoint(model, delete_originals=delete, verify_only=verify)
    except Exception as exc:
        return {"model": str(model), "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Run directories, model_N directories or model_N.pt files")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1), help="Parallel checkpoint processes")
    parser.add_argument("--apply", action="store_true", help="Convert; default is read-only inventory")
    parser.add_argument("--training-stopped", action="store_true", help="Confirm these source runs are no longer writing")
    parser.add_argument("--delete-originals", action="store_true", help="Remove verified old flat model, marker and sampling files after commit")
    parser.add_argument("--verify-only", action="store_true", help="Audit every decoded rank against conversion receipts")
    parser.add_argument("--report", type=Path, help="Write per-checkpoint results as JSONL, followed by summary")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.apply and not args.training_stopped:
        parser.error("--apply requires --training-stopped")
    if args.delete_originals and not args.apply:
        parser.error("--delete-originals requires --apply")
    if args.verify_only and args.apply:
        parser.error("--verify-only and --apply are mutually exclusive")
    models = discover(args.paths)
    report = args.report.open("a", buffering=1) if args.report else None
    def emit(row):
        line = json.dumps(row, ensure_ascii=False, sort_keys=True)
        print(line, flush=True)
        if report:
            report.write(line + "\n")
    try:
        if not args.apply and not args.verify_only:
            for model in models:
                emit(inspect_checkpoint(model))
            return 0
        context = multiprocessing.get_context("spawn")
        rows = []
        started = time.monotonic()
        with ProcessPoolExecutor(max_workers=min(args.workers, len(models)), mp_context=context,
                                 initializer=init_worker) as pool:
            pending = [pool.submit(_job, (p, args.delete_originals, args.verify_only)) for p in models]
            for future in as_completed(pending):
                row = future.result()
                rows.append(row)
                emit(row)
        errors = sum(r["status"] == "error" for r in rows)
        emit({"summary": True, "checkpoints": len(rows), "errors": errors,
              "old_sampling_bytes": sum(r.get("old_sampling_bytes", 0) for r in rows),
              "new_sampling_bytes": sum(r.get("new_sampling_bytes", 0) for r in rows),
              "deleted_old_bytes": sum(r.get("deleted_old_bytes", 0) for r in rows),
              "seconds": round(time.monotonic() - started, 3)})
        return 1 if errors else 0
    finally:
        if report:
            report.flush()
            os.fsync(report.fileno())
            report.close()


if __name__ == "__main__":
    raise SystemExit(main())
