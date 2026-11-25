r"""用途：验证全量非训练字段精简、GMT/SuperMimic 字段兼容、大小报告和中断恢复。

使用方式（仓库根目录，Python >= 3.10，安装 pytest 和 numpy）：
    python -m pytest -q tests/test_npz_field_pruning.py

参数说明：
    -q：精简输出；-s：显示转换进度；-k 表达式：筛选用例。
    tmp_path：pytest 提供的隔离临时数据目录；monkeypatch：临时故障注入。
    compressed：分别覆盖压缩和不压缩的 NPZ。所有数据均由测试生成，
    metadata/expected：覆盖 SuperMimic 显式 link/com 和旧格式的自动识别分支。
    不连接 580、不修改正式数据，不需要 GPU、Isaac Lab 或训练环境。
"""
import ast
import csv
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

SPEC=importlib.util.spec_from_file_location('prune',Path(__file__).resolve().parents[1]/'tools/prune_npz_training_fields.py')
prune=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(prune)


UNUSED_FIELDS = {'calibrated_target_body_quat_w', 'applied_target_body_quat_w',
                 'calibrated_target_body_pos_w', 'source_joint_pos', 'ik_position_error',
                 'ik_applied_orientation_error', 'ik_orientation_error', 'root_pos',
                 'root_rot', 'source_foot_pos_w', 'conversion_contract_json'}


def dataset(root,compressed=True,metadata=None):
    folder=root/'v1-1105';folder.mkdir(parents=True)
    arrays={'fps':np.array(50.),'joint_pos':np.arange(12,dtype=np.float32).reshape(4,3),
            'joint_vel':np.ones((4,3),dtype=np.float32),'body_pos_w':np.zeros((4,2,3)),
            'body_quat_w':np.ones((4,2,4)),'body_lin_vel_w':np.zeros((4,2,3)),
            'body_ang_vel_w':np.zeros((4,2,3)),'joint_names':np.array(['a','b','c']),
            'body_names':np.array(['root','torso']),'quaternion_order':np.array('wxyz'),
            'quat_order':np.array('wxyz'),'unknown_unused':np.arange(17,dtype=np.int16)}
    if metadata is None:
        metadata = {'target_robot':'a3_ultra','retarget_version':2,'body_velocity_reference':'link'}
    arrays.update({k:np.array(v) for k,v in metadata.items()})
    arrays.update({k:np.arange(300,dtype=np.float32) for k in UNUSED_FIELDS})
    f=folder/'a.npz';(np.savez_compressed if compressed else np.savez)(f,**arrays)
    with zipfile.ZipFile(f,'a') as z:z.comment=b'archive comment';z.writestr('unrelated.txt','preserve this too')
    d={'schema':'gmt-motion-index-v1','root':'.','datasets':[{'name':'v1-1105','weight':1}],
       'motions':[{'path':'v1-1105/a.npz','dataset':0,'frames':4,'fps':50.,'size_bytes':f.stat().st_size}]}
    for n in prune.DEFAULT_INDICES:(root/n).write_text(json.dumps(d))
    return f,d


def args(root,*extra):
    return prune.parser().parse_args(['--data-root',str(root),'--min-free-gib','0',*extra])


def apply(root):return prune.run(args(root,'--apply','--training-stopped'))


def local_records(path):
    with zipfile.ZipFile(path) as z,path.open('rb') as f:
        a=sorted(z.infolist(),key=lambda x:x.header_offset);out={}
        for i,x in enumerate(a):
            end=a[i+1].header_offset if i+1<len(a) else z.start_dir
            f.seek(x.header_offset);out[x.filename]=f.read(end-x.header_offset)
        return out


@pytest.mark.parametrize('compressed',[True,False])
def test_all_unused_fields_removed_training_bytes_preserved_and_both_indices_updated(tmp_path,compressed):
    f,old=dataset(tmp_path,compressed);original=local_records(f);before=f.read_bytes()
    preview=prune.run(args(tmp_path))
    assert f.read_bytes()==before and not (tmp_path/'.prune-training-fields').exists()
    result=apply(tmp_path)
    assert result['converted_now']==1
    assert len(before)-f.stat().st_size==preview['estimated_saving_bytes']
    assert local_records(f)=={n:b for n,b in original.items() if n in prune.KEEP_MEMBERS}
    with zipfile.ZipFile(f) as z:assert z.comment==b'archive comment' and z.testzip() is None
    with np.load(f) as z:
        assert set(z.files)==prune.KEEP_FIELDS
        np.testing.assert_array_equal(z['joint_pos'],np.arange(12).reshape(4,3))
    for i,n in enumerate(prune.DEFAULT_INDICES):
        d=json.loads((tmp_path/n).read_text());assert d['motions'][0]['size_bytes']==f.stat().st_size
        assert prune.normalized_index(d)==prune.normalized_index(old)
        assert json.loads((tmp_path/'.prune-training-fields'/f'index-{i}.original.json').read_text())==old
    same=f.read_bytes();assert apply(tmp_path)['converted_now']==0;assert f.read_bytes()==same
    with (tmp_path/'.prune-training-fields/file_sizes.csv').open() as stream:
        row = list(csv.DictReader(stream))[0]
    assert int(row['before_bytes']) == len(before) and int(row['after_bytes']) == len(same)
    assert int(row['saved_bytes']) == len(before)-len(same) and row['mode'] == 'verified'


def test_explicit_stop_ack_and_inventory_mismatch_never_modify_npz(tmp_path):
    f,_=dataset(tmp_path);before=f.read_bytes()
    with pytest.raises(ValueError,match='training-stopped'):prune.run(args(tmp_path,'--apply'))
    shutil.copyfile(f,f.with_name('unindexed.npz'))
    with pytest.raises(ValueError,match='Inventory'):apply(tmp_path)
    assert f.read_bytes()==before


def test_disk_full_or_write_failure_preserves_original_and_can_retry(tmp_path,monkeypatch):
    f,_=dataset(tmp_path);before=f.read_bytes()
    original=prune.shutil.disk_usage
    monkeypatch.setattr(prune.shutil,'disk_usage',lambda _:SimpleNamespace(free=0))
    with pytest.raises(OSError):apply(tmp_path)
    assert f.read_bytes()==before and not list(f.parent.glob('.*.prune-*'))
    monkeypatch.setattr(prune.shutil,'disk_usage',original)
    assert apply(tmp_path)['converted_now']==1


def test_crash_after_replace_before_journal_completion_and_index_publish_recovers(tmp_path,monkeypatch):
    f,old=dataset(tmp_path);original=prune.rewrite
    def crash(*a,**kw):original(*a,**kw);raise RuntimeError('crash after replace')
    monkeypatch.setattr(prune,'rewrite',crash)
    with pytest.raises(RuntimeError):apply(tmp_path)
    assert f.stat().st_size<old['motions'][0]['size_bytes']
    assert json.loads((tmp_path/prune.DEFAULT_INDICES[0]).read_text())==old
    monkeypatch.setattr(prune,'rewrite',original)
    assert apply(tmp_path)['converted_now']==0
    assert json.loads((tmp_path/prune.DEFAULT_INDICES[0]).read_text())['motions'][0]['size_bytes']==f.stat().st_size
    status = json.loads((tmp_path/'.prune-training-fields/status.json').read_text())
    assert status['state']=='complete'
    assert status['size_summary']['all']['before_bytes'] == old['motions'][0]['size_bytes']


def test_partial_index_publication_and_changed_weights_detection(tmp_path,monkeypatch):
    f,old=dataset(tmp_path);original=prune.write_json
    def fail_second(path,value):
        if path==tmp_path/prune.DEFAULT_INDICES[1]:raise OSError(28,'injected full')
        original(path,value)
    monkeypatch.setattr(prune,'write_json',fail_second)
    with pytest.raises(OSError):apply(tmp_path)
    assert json.loads((tmp_path/prune.DEFAULT_INDICES[0]).read_text())!=old
    assert json.loads((tmp_path/prune.DEFAULT_INDICES[1]).read_text())==old
    monkeypatch.setattr(prune,'write_json',original)
    assert apply(tmp_path)['converted_now']==0
    p=tmp_path/prune.DEFAULT_INDICES[0];d=json.loads(p.read_text());d['datasets'][0]['weight']=2;p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='other than size'):apply(tmp_path)


def test_corrupt_kept_member_is_detected_before_replace(tmp_path):
    f,_=dataset(tmp_path,False)
    records,spans,comment,_=prune.members(f)
    start,length=spans['joint_pos.npy']
    with f.open('r+b') as stream:
        stream.seek(start+length-1);b=stream.read(1);stream.seek(-1,1);stream.write(bytes([b[0]^1]))
    before=f.read_bytes()
    with pytest.raises((ValueError,zipfile.BadZipFile)):apply(tmp_path)
    assert f.read_bytes()==before


def test_unexplained_size_change_is_not_silently_written_into_index(tmp_path):
    f,_=dataset(tmp_path)
    with zipfile.ZipFile(f,'a') as z:z.writestr('unexpected.npy',b'invalid')
    before=f.read_bytes()
    with pytest.raises(ValueError,match='Unexplained'):apply(tmp_path)
    assert f.read_bytes()==before


def test_intent_journal_failure_keeps_original_and_removes_staging(tmp_path):
    f,_=dataset(tmp_path);before=f.read_bytes()
    records,spans,comment,_=prune.members(f)
    def fail(*a):raise OSError(28,'journal full')
    with pytest.raises(OSError):prune.rewrite(f,records,spans,comment,0,fail)
    assert f.read_bytes()==before and not list(f.parent.glob('.*.prune-*'))


def test_changed_converted_file_is_not_accepted_as_completed(tmp_path):
    f,_=dataset(tmp_path);apply(tmp_path)
    with zipfile.ZipFile(f,'a') as z:z.comment=b'bad new comment'
    with pytest.raises(ValueError,match='neither|differs from journal'):apply(tmp_path)


def test_preview_size_report_is_opt_in_exact_and_does_not_modify_data(tmp_path):
    f,_=dataset(tmp_path);before=f.read_bytes()
    report=tmp_path/'report/preview.csv'
    result=prune.run(args(tmp_path,'--report-csv',str(report)))
    assert not (tmp_path/'.prune-training-fields').exists() and f.read_bytes()==before
    with report.open() as stream: row=list(csv.DictReader(stream))[0]
    assert row['path']=='v1-1105/a.npz' and row['mode']=='estimated'
    actual=apply(tmp_path)
    assert int(row['after_bytes'])==f.stat().st_size
    assert result['size_summary']==actual['size_summary']
    assert actual['size_summary']['v1-1105']['mean_after_bytes']==f.stat().st_size
    with pytest.raises(ValueError,match='end in .csv'):
        prune.run(args(tmp_path,'--report-csv',str(f)))


@pytest.mark.parametrize('metadata,expected',[
    ({'body_velocity_reference':'link','retarget_version':1,'target_robot':'other'},'link'),
    ({'body_velocity_reference':'com','retarget_version':2,'target_robot':'a3_ultra'},'com'),
    ({'retarget_version':2,'target_robot':'a3_ultra_29dof'},'link'),
    ({'retarget_version':2,'target_robot':'other'},'com'),
    ({},'com'),
])
def test_actual_gmt_arrays_and_supermimic_velocity_modes_unchanged(tmp_path,metadata,expected):
    """Exercise production readers; isolate only the function to avoid simulator imports."""
    package=Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking'
    spec=importlib.util.spec_from_file_location('motion_arrays',package/'utils/motion_data.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    source=package/'supermimic/mdp/reference.py'
    node=next(n for n in ast.parse(source.read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name=='motion_velocity_modes')
    namespace={'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
    mode=namespace['motion_velocity_modes']
    f,_=dataset(tmp_path,metadata=metadata)
    with np.load(f) as z:
        # Nontrivial name reordering proves axis and quaternion metadata survive.
        before,order=reader.load_motion_arrays(z,[1,0],['c','a','b'],['torso','root'])
    assert mode([f])==[expected]
    apply(tmp_path)
    with np.load(f) as z:
        after,new_order=reader.load_motion_arrays(z,[1,0],['c','a','b'],['torso','root'])
        assert set(metadata).issubset(z.files)
    assert mode([f])==[expected] and order==new_order=='wxyz'
    for key in before: np.testing.assert_array_equal(before[key],after[key])


def test_unfinished_legacy_conversion_is_not_bypassed(tmp_path):
    f,_=dataset(tmp_path);before=f.read_bytes()
    state=tmp_path/'.prune-seven-fields';state.mkdir()
    (state/'status.json').write_text(json.dumps({'state':'incomplete'}))
    with pytest.raises(ValueError,match='unfinished seven-field'):apply(tmp_path)
    assert f.read_bytes()==before
    (state/'status.json').write_text(json.dumps({'state':'complete'}))
    assert apply(tmp_path)['converted_now']==1


def test_local_s0_only_prunes_published_passes(tmp_path):
    root = tmp_path/'v50908_npz'
    source = tmp_path/'v50908'
    (source/'Chingmu').mkdir(parents=True)
    (source/'AMASS/all/g1').mkdir(parents=True)
    fields = {k: np.arange(3) for k in prune.KEEP_FIELDS - {'quat_order'}}
    fields.update(quality_status=np.array('passed_kinematic_checks'), review_required=np.array(False),
                  diagnostic=np.arange(30))
    cases = {
        'Chingmu/walk/g1/ok.npz': {},
        'Chingmu/walk/g1/pending.npz': {'review_required': np.array(True)},
        'Chingmu/walk/g1/unknown.npz': {'quality_status': np.array('unknown')},
        'Chingmu/walk/g1/failed.npz': {},
        'Chingmu/walk/g1/reported-review.npz': {},
        'Chingmu/walk/g1/extra-order.npz': {'quat_order': np.array('wxyz')},
        'Chingmu/walk/g1/never-listed.npz': {},
        'Chingmu/need_review/walk/g1/hold.npz': {},
        'Chingmu/fail/walk/g1/hold.npz': {},
        'Chingmu_mirror/walk/g1/mirror.npz': {},
        'Chingmu_mirror/walk/g1/no-flag.npz': {},
        'AMASS/normal/a3/ok.npz': {},
        'AMASS/normal/a3/need_review/hold.npz': {},
        'AMASS/abnormal/a3/ok.npz': {},
        'AMASS/a3/hold.npz': {},
        'PNS/other/g1/ok.npz': {},
    }
    original = {}
    for rel, updates in cases.items():
        p = root/rel
        p.parent.mkdir(parents=True, exist_ok=True)
        values = dict(fields, **updates)
        if p.name == 'no-flag.npz':
            values.pop('review_required')
        np.savez_compressed(p, **values)
        original[rel] = p.read_bytes()
    for ds in ('Chingmu', 'AMASS'):
        reports = root/ds/'_conversion_reports'
        reports.mkdir()
        approved = [str(root/p) for p in cases if p.startswith(ds+'/') and 'never-listed' not in p]
        (reports/'approved_npz.txt').write_text('\n'.join(approved)+'\n')
        (reports/'failed_files.csv').write_text('source,output,error\n/raw/failed.pkl,fail/failed.error.json,IK\n')
        (reports/'review_files.csv').write_text('source,output,review_reasons\n/raw/reported-review.pkl,need_review/reported-review.npz,IK\n')
    options = ('--local-s0','--s0-source-root',str(source))
    preview = prune.run(args(root,*options))
    assert preview['files_to_convert'] == 3
    assert not list(root.rglob('SOURCE_ROOT.txt'))
    with pytest.raises(ValueError, match='training-stopped'):
        prune.run(args(root,*options,'--apply'))
    actual = prune.run(args(root,*options,'--apply','--training-stopped'))
    assert actual['saving_bytes'] == preview['saving_bytes']
    selected = {'Chingmu/walk/g1/ok.npz', 'Chingmu_mirror/walk/g1/mirror.npz', 'AMASS/normal/a3/ok.npz'}
    for rel in cases:
        p = root/rel
        if rel in selected:
            with np.load(p) as slim:
                assert set(slim.files) == prune.KEEP_FIELDS - {'quat_order'}
                for name in slim.files:
                    np.testing.assert_array_equal(slim[name], fields[name])
        else:
            assert p.read_bytes() == original[rel]
    for ds, dest in [('AMASS','AMASS/all/g1'), ('Chingmu','Chingmu'), ('Chingmu_mirror','Chingmu')]:
        assert (root/ds/'SOURCE_ROOT.txt').read_text().strip() == str(source/dest)
    assert prune.run(args(root,*options,'--apply','--training-stopped'))['files_to_convert'] == 0
