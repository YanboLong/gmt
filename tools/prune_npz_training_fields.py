#!/usr/bin/env python3
"""Keep GMT + SuperMimic training NPZ fields and update GMT index sizes.

Indexed mode uses the standard library. --local-s0 additionally needs NumPy for QC flags.
Both modes default to dry-run unless --apply --training-stopped.
See docs/npz_field_pruning.md. Retained ZIP members are copied without recompression.
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import tempfile
import time
import zipfile

# GMT MotionLoader/load_motion_arrays consume the core arrays and name/order
# metadata. SuperMimic subclasses that loader and additionally resolves link vs
# COM velocities in supermimic/mdp/reference.py::motion_velocity_modes. Preserve
# its explicit mode AND both legacy fallback fields; dropping them changes data
# interpretation even though the numeric arrays themselves remain identical.
CORE_FIELDS = frozenset(('fps', 'joint_pos', 'joint_vel', 'body_pos_w',
                        'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w'))
KEEP_FIELDS = CORE_FIELDS | frozenset((
    'joint_names', 'body_names', 'quat_order', 'quaternion_order',
    'body_velocity_reference', 'retarget_version', 'target_robot',
))
KEEP_MEMBERS = {name + '.npy' for name in KEEP_FIELDS}
REQUIRED = {name + '.npy' for name in CORE_FIELDS}
POLICY = 'gmt-supermimic-keep-v1'
VERSIONS = ('v1-1105', 'v2-1105', 'v3-1724', 'v4-1117')
DEFAULT_INDICES = ('a3u_all_v1v4_equal.json', 'a3u_all.json')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def signature(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns, s.st_ino


def atomic_write(path, write):
    """A failed staging write leaves the existing metadata file untouched."""
    name = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name + '.prune-', delete=False) as f:
            name = Path(f.name)
            write(f)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            st = path.stat()
            os.chmod(name, st.st_mode & 0o7777)
            if (name.stat().st_uid, name.stat().st_gid) != (st.st_uid, st.st_gid):
                os.chown(name, st.st_uid, st.st_gid)
        os.replace(name, path)
        sync_dir(path.parent)
    finally:
        if name is not None:
            name.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda f: json.dump(value, f, ensure_ascii=False, separators=(',', ':')))


def members(path):
    """Return raw central records and local-record spans, preserving ZIP bytes.

    Numpy's force_zip64 local headers are supported. Multi-disk archives, ZIP64
    central directories, prefixed archives and >4 GiB containers are refused.
    Those cases do not occur in the audited training set; fail before mutation.
    """
    if path.is_symlink():
        raise ValueError(f'Refusing to replace a symlink file: {path}')
    with zipfile.ZipFile(path) as z, path.open('rb') as f:
        infos = z.infolist()
        if path.stat().st_size >= 0xffffffff or len(infos) >= 65535:
            raise ValueError(f'Unsupported ZIP64 container: {path}')
        names = [i.filename for i in infos]
        if len(names) != len(set(names)) or not REQUIRED.issubset(names):
            raise ValueError(f'Duplicate members or missing training fields: {path}')
        ordered = sorted(infos, key=lambda i: i.header_offset)
        if not ordered or ordered[0].header_offset != 0:
            raise ValueError(f'Unsupported ZIP prefix: {path}')
        spans = {i.filename: (i.header_offset,
                 (ordered[n+1].header_offset if n+1<len(ordered) else z.start_dir) - i.header_offset)
                 for n,i in enumerate(ordered)}
        records = []
        f.seek(z.start_dir)
        for i in infos:
            header = f.read(46)
            if len(header) != 46 or header[:4] != b'PK\x01\x02':
                raise ValueError(f'Invalid central directory: {path}')
            nl, el, cl, disk = struct.unpack_from('<4H', header, 28)
            if disk or struct.unpack_from('<L', header, 42)[0] != i.header_offset:
                raise ValueError(f'Unsupported ZIP64/multi-disk offsets: {path}')
            rest = f.read(nl+el+cl)
            if len(rest) != nl+el+cl:
                raise ValueError(f'Truncated central directory: {path}')
            records.append((i, header+rest))
        predicted = sum(spans[i.filename][1]+len(r) for i,r in records if i.filename in KEEP_MEMBERS)
        predicted += 22 + len(z.comment)
        return records, spans, z.comment, predicted


def rewrite(path, records, spans, comment, reserve_bytes, prepared, *, expected=None):
    """Validate the new NPZ, journal its checksum, then replace the original."""
    before = signature(path)
    if expected is not None and before != expected:
        raise ValueError(f'Source changed since quality inspection: {path}')
    required_space = sum(spans[i.filename][1]+len(r) for i,r in records if i.filename in KEEP_MEMBERS)+65536
    if shutil.disk_usage(path.parent).free < required_space + reserve_bytes:
        raise OSError(28, f'Insufficient space for temporary NPZ plus reserve: {path}')
    temp = None
    try:
        with tempfile.NamedTemporaryFile('wb', dir=path.parent, prefix='.'+path.name+'.prune-', delete=False) as out:
            temp = Path(out.name)
            offsets = {}
            with path.open('rb') as src:
                for info,_ in sorted(records, key=lambda r:r[0].header_offset):
                    if info.filename not in KEEP_MEMBERS:
                        continue
                    offsets[info.filename] = out.tell()
                    start, remaining = spans[info.filename]
                    src.seek(start)
                    while remaining:
                        block = src.read(min(remaining, 1024*1024))
                        if not block:
                            raise ValueError(f'Truncated source: {path}')
                        out.write(block)
                        remaining -= len(block)
            central_start = out.tell()
            for info,raw in records:
                if info.filename not in KEEP_MEMBERS:
                    continue
                raw = bytearray(raw)
                struct.pack_into('<L', raw, 42, offsets[info.filename])
                out.write(raw)
            central_size = out.tell()-central_start
            count = len(offsets)
            out.write(struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, count, count,
                                  central_size, central_start, len(comment)))
            out.write(comment)
            out.flush()
            os.fsync(out.fileno())
        with zipfile.ZipFile(temp) as result:
            expected = [(i.filename,i.CRC,i.file_size,i.compress_size) for i,_ in records if i.filename in KEEP_MEMBERS]
            actual = [(i.filename,i.CRC,i.file_size,i.compress_size) for i in result.infolist()]
            if actual != expected or result.testzip() is not None:
                raise ValueError(f'Kept-member validation failed: {path}')
        if signature(path) != before:
            raise ValueError(f'Source changed during conversion: {path}')
        st = path.stat()
        os.chmod(temp, st.st_mode & 0o7777)
        if (temp.stat().st_uid,temp.stat().st_gid) != (st.st_uid,st.st_gid):
            os.chown(temp, st.st_uid, st.st_gid)
        # Persist the intent BEFORE rename: a crash immediately after rename is recoverable.
        if prepared is not None:
            prepared(temp.stat().st_size, sha(temp))
        os.replace(temp, path)
        sync_dir(path.parent)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def normalized_index(d):
    value = copy.deepcopy(d)
    value.pop('training_identity', None)
    for m in value['motions']:
        m.pop('size_bytes', None)
    return value


def load_indices(root, paths):
    indices, motions = {}, {}
    for p in paths:
        d = json.loads(p.read_text())
        if d.get('schema') != 'gmt-motion-index-v1' or not d.get('motions'):
            raise ValueError(f'Not a GMT motion catalogue: {p}')
        if (p.parent / d['root']).resolve() != root:
            raise ValueError(f'Index root differs from --data-root: {p}')
        seen = set()
        for m in d['motions']:
            name = m['path'];rel = Path(name)
            if rel.is_absolute() or '..' in rel.parts or rel.parts[0] not in VERSIONS or rel.suffix.lower()!='.npz':
                raise ValueError(f'Unexpected indexed path: {name}')
            if name in seen or not 0 <= m['dataset'] < len(d['datasets']):
                raise ValueError(f'Duplicate path or invalid dataset: {name}')
            seen.add(name)
            if name in motions and (motions[name]['frames'],motions[name]['fps']) != (m['frames'],m['fps']):
                raise ValueError(f'Indices disagree on motion identity: {name}')
            motions[name] = m
        indices[p] = d
    actual = {str((Path(base)/n).relative_to(root)) for v in VERSIONS
              for base,_,files in os.walk(root/v,followlinks=False) for n in files if n.lower().endswith('.npz')}
    if actual != set(motions):
        raise ValueError(f'Inventory differs from indices: unindexed={len(actual-set(motions))}, '
                         f'missing={len(set(motions)-actual)}; fix the index first')
    return indices, motions


def size_summary(motions, before, after):
    """Aggregate the same byte counts emitted in the per-file report."""
    groups = {'all': list(motions)}
    groups.update({v: [name for name in motions if Path(name).parts[0] == v] for v in VERSIONS})
    result = {}
    for label, names in groups.items():
        count = len(names)
        old = sum(before[name] for name in names)
        new = sum(after[name] for name in names)
        result[label] = dict(files=count, before_bytes=old, after_bytes=new,
                             saved_bytes=old-new, saved_percent=(100*(old-new)/old if old else 0),
                             mean_before_bytes=(old/count if count else 0),
                             mean_after_bytes=(new/count if count else 0))
    return result


def write_size_report(path, motions, before, after, mode):
    """Atomic CSV; preview reports use exact ZIP layout estimates, not conversion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    def write(stream):
        writer = csv.writer(stream)
        writer.writerow(('path', 'version', 'frames', 'fps', 'before_bytes', 'after_bytes',
                         'saved_bytes', 'saved_percent', 'mode'))
        for name, motion in sorted(motions.items()):
            old, new = before[name], after[name]
            writer.writerow((name, Path(name).parts[0], motion['frames'], motion['fps'],
                             old, new, old-new, f'{100*(old-new)/old:.6f}', mode))
    atomic_write(path, write)



LOCAL_DATASETS = ('Chingmu', 'Chingmu_mirror', 'AMASS')
LOCAL_KEPT = KEEP_MEMBERS - {'quat_order.npy'}
LOCAL_EXCLUDED = {'abnormal', 'need_review', 'after_review_fail', 'fail'}


def local_candidates(dataset):
    """Only enter published G1 action folders or the normal AMASS bucket."""
    if dataset.name == 'AMASS':
        folders = [dataset/'normal'/'a3']
    else:
        folders = [category/'g1' for category in sorted(dataset.iterdir())
                   if category.name not in LOCAL_EXCLUDED and not category.name.startswith(('.', '_'))]
    for folder in folders:
        if folder.parent.is_symlink() or folder.is_symlink() or not folder.is_dir():
            continue
        for path in sorted(folder.glob('*.npz')):
            if path.name.startswith('.') or path.name.endswith('.tmp.npz') or '.pending-' in path.name:
                continue
            if path.is_file() and not path.is_symlink():
                yield path


def local_quality_lists(dataset):
    reports = dataset/'_conversion_reports'
    if dataset.name == 'Chingmu_mirror' and not reports.exists():
        return None, set()
    approved = set((reports/'approved_npz.txt').read_text().splitlines())
    blocked = set()
    # A failed/reviewed attempt can be recorded under fail/ or need_review/
    # while an older full NPZ with the same clip name still sits in normal/.
    for name in ('review_files.csv', 'failed_files.csv'):
        with (reports/name).open(newline='', encoding='utf-8') as stream:
            rows = csv.DictReader(stream)
            if 'source' not in (rows.fieldnames or ()):
                raise ValueError(f'Missing source column in {reports/name}')
            blocked.update(Path(row['source']).stem for row in rows)
    return approved, blocked


def prune_local_file(path, apply, reserve):
    import numpy as np

    before = signature(path)
    records, spans, comment, after = members(path)
    names = {info.filename for info, _ in records}
    if names == LOCAL_KEPT:
        return 'already_slim', 0
    if names & KEEP_MEMBERS != LOCAL_KEPT:
        return 'skipped_schema', 0
    with np.load(path, allow_pickle=False) as z:
        if ('review_required' not in z.files or 'quality_status' not in z.files
                or z['review_required'].item() is not False
                or z['quality_status'].item() != 'passed_kinematic_checks'):
            return 'skipped_quality', 0
    if apply:
        rewrite(path, records, spans, comment, reserve, prepared=None, expected=before)
    return 'eligible', before[0] - after


def run_local_s0(args, root):
    if args.index or args.report_csv or args.state_dir:
        raise ValueError('Index, state-dir and report-csv options are for indexed GMT data only')
    source_root = Path(args.s0_source_root).resolve() if args.s0_source_root else None
    datasets = [root/name for name in LOCAL_DATASETS]
    summaries = {}
    processed = 0
    reserve = int(args.min_free_gib*2**30)
    # A directory lock excludes concurrent local apply runs without writing a lock file.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if args.apply:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selections = {}
        for dataset in datasets:
            if dataset.is_symlink() or not dataset.is_dir():
                raise ValueError(f'Missing or symlinked dataset: {dataset}')
            selections[dataset] = local_quality_lists(dataset)
        source_files = {}
        if source_root:
            for dataset in datasets:
                source = source_root/('AMASS/all/g1' if dataset.name == 'AMASS' else 'Chingmu')
                note = dataset/'SOURCE_ROOT.txt'
                if not source.is_dir() or note.is_symlink():
                    raise ValueError(f'Invalid source or source-root file: {source}, {note}')
                if note.exists() and note.read_text().strip() != str(source):
                    raise ValueError(f'Existing source-root file disagrees: {note}')
                if not note.exists():
                    source_files[note] = source
            if args.apply:
                for note, source in source_files.items():
                    atomic_write(note, lambda f: f.write(str(source)+'\n'))
        for dataset, (approved, blocked) in selections.items():
            counts = dict(eligible=0, already_slim=0, skipped_report=0, skipped_schema=0,
                          skipped_quality=0, saved_bytes=0)
            for path in local_candidates(dataset):
                if path.stem in blocked or (approved is not None and str(path) not in approved):
                    counts['skipped_report'] += 1
                else:
                    try:
                        status, saved = prune_local_file(path, args.apply, reserve)
                    except Exception as error:
                        raise RuntimeError(f'{path}: {error}') from error
                    counts[status] += 1
                    counts['saved_bytes'] += saved
                processed += 1
                if processed % args.progress_every == 0:
                    print(json.dumps(dict(scanned=processed, dataset=dataset.name, **counts)), flush=True)
            summaries[dataset.name] = counts
            print(json.dumps(dict(dataset=dataset.name, **counts)), flush=True)
    finally:
        os.close(fd)
    result = dict(mode='apply' if args.apply else 'dry-run', datasets=summaries,
                  files_to_convert=sum(c['eligible'] for c in summaries.values()),
                  saving_bytes=sum(c['saved_bytes'] for c in summaries.values()))
    print(json.dumps(result), flush=True)
    return result


def run(args):
    root = Path(args.data_root).resolve()
    if args.apply and not args.training_stopped:
        raise ValueError('--apply requires --training-stopped; stop ALL jobs reading this data first')
    if args.local_s0:
        return run_local_s0(args, root)
    if args.s0_source_root:
        raise ValueError('--s0-source-root requires --local-s0')
    indices = [Path(p).resolve() for p in args.index] if args.index else [root/n for n in DEFAULT_INDICES if (root/n).is_file()]
    if not indices or len(indices) != len(set(indices)):
        raise ValueError('Supply unique --index paths, or create the default four-version index')
    state = Path(args.state_dir).resolve() if args.state_dir else root/'.prune-training-fields'
    if args.report_csv and Path(args.report_csv).suffix.lower() != '.csv':
        raise ValueError('--report-csv must end in .csv (never overwrite an NPZ or index)')
    # Do not bypass an unfinished run of the old seven-field converter.
    legacy = root/'.prune-seven-fields'
    if legacy.exists():
        status = legacy/'status.json'
        if not status.exists() or json.loads(status.read_text()).get('state') != 'complete':
            raise ValueError('An unfinished seven-field conversion exists; finish it with the old script first')
    # Dry-run creates no files unless --report-csv is explicitly supplied.
    if not args.apply:
        return process(args,root,indices,state,None)
    state.mkdir(parents=True,exist_ok=True)
    # Keep the old lock name so an older script cannot run concurrently.
    with (root/'.prune-seven-fields.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        connection = sqlite3.connect(state/'progress.sqlite')
        try:
            connection.execute('PRAGMA synchronous=FULL')
            connection.execute('CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, old_size INTEGER, new_size INTEGER, checksum TEXT, done INTEGER, mtime INTEGER)')
            write_json(state/'status.json', {'state':'incomplete','updated_at':time.time(), 'note':'Do not train until this command succeeds'})
            return process(args,root,indices,state,connection)
        finally:
            connection.close()


def process(args,root,index_paths,state,db):
    indices,motions = load_indices(root,index_paths)
    manifest_path = state/'manifest.json'
    settings = {'root':str(root),'indices':[str(p) for p in index_paths],
                'policy':POLICY,'keep_fields':sorted(KEEP_FIELDS)}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if any(manifest.get(k)!=v for k,v in settings.items()):
            raise ValueError('Progress belongs to a different root/index/field set; use its original arguments')
        for p in indices:
            backup = state/manifest['backups'][str(p)]
            if normalized_index(json.loads(backup.read_text())) != normalized_index(indices[p]):
                raise ValueError(f'Index content other than size changed since conversion started: {p}')
    else:
        manifest = {**settings,'backups':{str(p):f'index-{n}.original.json' for n,p in enumerate(indices)}}
    progress = {}
    reader = db
    if reader is None and (state/'progress.sqlite').exists():
        reader = sqlite3.connect(f'file:{state / "progress.sqlite"}?mode=ro',uri=True)
    if reader is not None:
        progress = {row[0]:row[1:] for row in reader.execute('SELECT path,old_size,new_size,checksum,done,mtime FROM files')}
        if reader is not db:
            reader.close()
    plan=[]; sizes={}; before_sizes={}; projected_sizes={}; saving=0
    for number,(name,m) in enumerate(sorted(motions.items()),1):
        path=root/name
        if path.is_symlink():
            raise ValueError(f'Refusing a symlink file: {path}')
        current=signature(path)
        row=progress.get(name)
        before_sizes[name] = row[0] if row else current[0]
        if row and current[0]==row[1]:
            # Completed rows use stat fast path. Prepared/externally touched files get a full hash check.
            if not row[3] or current[1]!=row[4]:
                if sha(path)!=row[2]:raise ValueError(f'Converted file differs from journal: {path}')
            sizes[name]=current[0]
            projected_sizes[name]=current[0]
            continue
        if row and current[0]!=row[0]:
            raise ValueError(f'File matches neither pre- nor post-conversion size: {path}')
        records,spans,comment,new_size=members(path)
        removed={i.filename for i,_ in records}-KEEP_MEMBERS
        sizes[name]=current[0]
        projected_sizes[name]=new_size if removed else current[0]
        if removed:
            saving+=current[0]-new_size;plan.append((name,current))
        if number%args.progress_every==0:
            print(json.dumps({'phase':'preflight','files':number,'total':len(motions)}),flush=True)
    for p,d in indices.items():
        for m in d['motions']:
            allowed={sizes[m['path']]}
            if m['path'] in progress:allowed.update(progress[m['path']][:2])
            if m['size_bytes'] not in allowed:
                raise ValueError(f'Unexplained size mismatch: {p}: {m["path"]}')
    result={'files':len(motions),'files_to_convert':len(plan),'estimated_saving_bytes':saving,
            'indices':[str(p) for p in indices], 'mode':'apply' if args.apply else 'dry-run',
            'policy':POLICY, 'keep_fields':sorted(KEEP_FIELDS),
            'size_summary':size_summary(motions,before_sizes,projected_sizes)}
    report = Path(args.report_csv).resolve() if args.report_csv else (state/'file_sizes.csv' if args.apply else None)
    if report:
        result['report_csv'] = str(report)
    print(json.dumps(result),flush=True)
    if not args.apply:
        if report:
            write_size_report(report,motions,before_sizes,projected_sizes,'estimated')
        return result
    if not manifest_path.exists():
        for p,d in indices.items():
            write_json(state/manifest['backups'][str(p)],d)
        write_json(manifest_path,manifest)
    write_json(state/'status.json',{'state':'incomplete','note':'Do not train until this command succeeds'})
    for number,(name,before) in enumerate(plan,1):
        path=root/name
        if signature(path)!=before:
            raise ValueError(f'File changed after preflight: {path}')
        records,spans,comment,_=members(path)
        def prepare(size,digest):
            db.execute('INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?)',
                       (name,before[0],size,digest,0,0))
            db.commit()
        rewrite(path,records,spans,comment,int(args.min_free_gib*2**30),prepare)
        sizes[name]=path.stat().st_size
        db.execute('UPDATE files SET done=1,mtime=? WHERE path=?',(path.stat().st_mtime_ns,name));db.commit()
        if number%args.progress_every==0:
            print(json.dumps({'phase':'convert','completed':number,'total':len(plan)}),flush=True)
    for p,d in indices.items():
        updated=copy.deepcopy(d)
        for m in updated['motions']:
            m['size_bytes']=sizes[m['path']]
        # Retained ZIP payloads were verified byte-for-byte above. Keep sampler
        # identity while publishing accurate physical sizes for all consumers.
        spec=importlib.util.spec_from_file_location('gmt_catalogue_identity',
            Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/utils/motion_catalog_identity.py')
        identity=importlib.util.module_from_spec(spec);spec.loader.exec_module(identity)
        identity.preserve_training_identity(json.loads((state/manifest['backups'][str(p)]).read_text()),updated)
        if updated!=d:
            write_json(p,updated)
        if json.loads(p.read_text())!=updated:
            raise ValueError(f'Index verification failed: {p}')
    result.update(state='complete',updated_at=time.time(),converted_now=len(plan),total_npz_bytes=sum(sizes.values()))
    result['size_summary'] = size_summary(motions,before_sizes,sizes)
    write_size_report(report,motions,before_sizes,sizes,'verified')
    write_json(state/'status.json',result)
    print(json.dumps(result),flush=True)
    return result


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',default='/mnt/workspace/yanbo/src/gmt/data',help='GMT index root or, with --local-s0, the v50908_npz directory')
    p.add_argument('--local-s0', action='store_true',
                   help='Prune only passed Chingmu, Chingmu_mirror and AMASS/normal files to 13 fields')
    p.add_argument('--s0-source-root', help='With --local-s0, record a SOURCE_ROOT.txt in each dataset on apply')
    p.add_argument('--index',action='append',help='Catalogue to update; repeat for all consumers. Default: both a3u_all_v1v4_equal.json and a3u_all.json when present')
    p.add_argument('--state-dir',help='Durable journal and original index backups; default DATA_ROOT/.prune-training-fields; reuse on restart')
    p.add_argument('--report-csv',help='Per-file before/after byte counts; opt-in for preview, defaults to STATE_DIR/file_sizes.csv on apply')
    p.add_argument('--apply',action='store_true',help='Perform replacements; otherwise read-only preview')
    p.add_argument('--training-stopped',action='store_true',help='Confirm all tasks reading these datasets have stopped')
    p.add_argument('--min-free-gib',type=float,default=1.,help='Free-space reserve in addition to one staged NPZ (default 1 GiB)')
    p.add_argument('--progress-every',type=int,default=1000,help='Print progress every N files')
    return p


def main(argv=None):
    p=parser();args=p.parse_args(argv)
    if not math.isfinite(args.min_free_gib) or args.min_free_gib<0 or args.progress_every<1:
        p.error('min-free-gib must be nonnegative; progress-every must be positive')
    try:
        return run(args)
    except Exception as error:
        p.exit(1,f'ERROR: {error}\nNo success marker published. Keep training stopped and rerun the same command after fixing the error.\n')


if __name__=='__main__':
    main()
