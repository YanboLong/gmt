"""用途：验证删除非训练 NPZ 字段后，索引仍能匹配旧 checkpoint 的采样历史。

使用：PYTHONPATH=source/whole_body_tracking python -m pytest -q tests/test_motion_catalog_identity.py
参数：-q 精简输出；-k 按名称筛选；field 由 pytest 枚举动作身份/长度/帧率等变更。
不访问远端或真实数据，只使用内存中的索引。
"""
from copy import deepcopy
import pytest
from whole_body_tracking.utils.motion_catalog_identity import catalogue_digest, raw_digest, preserve_training_identity


def catalogue():
    return {'schema': 'gmt-motion-index-v1', 'root': '/data', 'datasets': [{'name':'v1','weight':1}],
            'motions':[{'path':'v1/a.npz','dataset':0,'frames':100,'fps':50.,'size_bytes':1000},
                       {'path':'v1/b.npz','dataset':0,'frames':200,'fps':50.,'size_bytes':2000}]}


def test_storage_rewrite_preserves_old_hash_and_actual_sizes():
    before=catalogue();after=deepcopy(before)
    after['motions'][0]['size_bytes']=500;after['root']='/new_mount'
    preserve_training_identity(before,after)
    assert catalogue_digest(after)==catalogue_digest(before)
    assert after['motions'][0]['size_bytes']==500
    assert raw_digest(after)!=raw_digest(before)
    again=deepcopy(after);again['motions'][0]['size_bytes']=250
    preserve_training_identity(after,again)
    assert catalogue_digest(again)==catalogue_digest(before)


@pytest.mark.parametrize('field,value',[('path','v1/c.npz'),('frames',101),('fps',60.),('dataset',1)])
def test_training_metadata_change_cannot_reuse_identity(field,value):
    before=catalogue();after=deepcopy(before);preserve_training_identity(before,after)
    after['motions'][0][field]=value
    with pytest.raises(ValueError):preserve_training_identity(before,after)
    with pytest.raises(ValueError):catalogue_digest(after)


def test_reordering_and_reweighting_are_not_storage_changes():
    for change in ('order','weights'):
        before=catalogue();after=deepcopy(before)
        if change=='order':after['motions'].reverse()
        else:after['datasets'][0]['weight']=2
        with pytest.raises(ValueError):preserve_training_identity(before,after)


def test_yaml_selection_keeps_identity_only_for_same_training_distribution():
    from whole_body_tracking.utils.motion_config import select_catalogue
    before=catalogue();current=deepcopy(before);current['motions'][0]['size_bytes']=500
    preserve_training_identity(before,current)
    same=select_catalogue(current,{'datasets':[{'path':'v1','weight':1}]})
    assert catalogue_digest(same)==catalogue_digest(before)
    changed=select_catalogue(current,{'datasets':[{'path':'v1','weight':2}]})
    assert 'training_identity' not in changed
    assert catalogue_digest(changed)!=catalogue_digest(before)


def test_native_sampler_restores_counters_and_next_draw_after_npz_pruning():
    from whole_body_tracking.utils.native_motion_sampler import NativeMotionSampler
    from whole_body_tracking.utils.compact_sampling import assert_state_equal
    before=catalogue();after=deepcopy(before)
    after['motions'][0]['size_bytes']=500
    preserve_training_identity(before,after)
    original=NativeMotionSampler(before,rank=1,seed=42,max_motions=1)
    original.update([0,1],[10,70],[True,False])
    restored=NativeMotionSampler(after,rank=1,seed=42,max_motions=1)
    restored.load_state_dict(original.state_dict())
    assert_state_equal(original.state_dict(),restored.state_dict())
    assert original.draw(original.motion_scores(),epoch=3)==restored.draw(restored.motion_scores(),epoch=3)


def test_pruned_public_index_and_yaml_preserve_legacy_equal_sampler(tmp_path):
    import json
    import torch
    import yaml
    from whole_body_tracking.utils.motion_config import register_selection_identity
    from whole_body_tracking.utils.motion_catalog import load_catalogue
    from whole_body_tracking.utils.motion_sampling_weights import SamplingWeights
    from whole_body_tracking.utils.native_motion_sampler import NativeMotionSampler
    from whole_body_tracking.utils.compact_sampling import assert_state_equal

    original = catalogue()
    original['datasets'] = [{'name': f'v{i}', 'weight': None} for i in range(1, 5)]
    original['motions'] = [dict(original['motions'][0], path=f'v{i}/a.npz', dataset=i-1) for i in range(1, 5)]
    historical = deepcopy(original)
    for group in historical['datasets']:group['weight'] = 1.0
    public, legacy = deepcopy(original), deepcopy(historical)
    for value in (public, legacy):
        for row in value['motions']:row['size_bytes'] //= 2
    preserve_training_identity(original, public)
    preserve_training_identity(historical, legacy)
    cfg = {'index': 'a3u_all.json', 'datasets': [{'path': f'v{i}', 'weight': 1.0} for i in range(1, 5)]}
    register_selection_identity(public, cfg, legacy)
    # Only the public JSON and YAML exist on disk. No legacy weighted JSON is read.
    (tmp_path/'a3u_all.json').write_text(json.dumps(public))
    source = tmp_path/'data.yaml';source.write_text(yaml.safe_dump(cfg))
    selected = load_catalogue(source)
    assert catalogue_digest(selected) == catalogue_digest(historical)
    weights = SamplingWeights(selected, source)
    assert weights.config_digest == SamplingWeights(legacy).config_digest
    torch.testing.assert_close(weights.source_weights, torch.full((4,), .25, dtype=torch.float64))
    before = NativeMotionSampler(historical, rank=1, seed=42, max_motions=2)
    before.update([0, 2], [10, 70], [True, False])
    after = NativeMotionSampler(selected, rank=1, seed=42, max_motions=2)
    after.load_state_dict(before.state_dict())
    assert_state_equal(before.state_dict(), after.state_dict())
    assert before.draw(weights.apply(before.motion_scores()), epoch=3) == after.draw(weights.apply(after.motion_scores()), epoch=3)
    # A second storage-only rewrite keeps the verified selection alias.
    smaller = deepcopy(public);smaller['motions'][0]['size_bytes'] //= 2
    preserve_training_identity(public, smaller)
    (tmp_path/'a3u_all.json').write_text(json.dumps(smaller))
    assert catalogue_digest(load_catalogue(source)) == catalogue_digest(historical)
    cfg['datasets'][0]['weight'] = 3.
    source.write_text(yaml.safe_dump(cfg))
    changed = load_catalogue(source)
    assert 'training_identity' not in changed
    assert catalogue_digest(changed) != catalogue_digest(historical)
    assert SamplingWeights(changed, source).config_digest != weights.config_digest


@pytest.mark.parametrize('change', ['order', 'size', 'weight', 'frames'])
def test_selection_identity_registration_rejects_nonidentical_indexes(change):
    from whole_body_tracking.utils.motion_config import register_selection_identity
    public = catalogue();public['datasets'][0]['weight'] = None
    previous = deepcopy(public);previous['datasets'][0]['weight'] = 1.0
    cfg = {'datasets': [{'path': 'v1', 'weight': 1.0}]}
    if change == 'order':previous['motions'].reverse()
    if change == 'size':previous['motions'][0]['size_bytes'] += 1
    if change == 'frames':previous['motions'][0]['frames'] += 1
    if change == 'weight':previous['datasets'][0]['weight'] = 2.
    with pytest.raises(ValueError, match='differ'):
        register_selection_identity(public, cfg, previous)
    assert 'training_identity' not in public


def test_stale_parent_identity_cannot_reuse_verified_selection():
    from whole_body_tracking.utils.motion_config import register_selection_identity, select_catalogue
    public = catalogue();public['datasets'][0]['weight'] = None
    previous = deepcopy(public);previous['datasets'][0]['weight'] = 1.0
    cfg = {'datasets': [{'path': 'v1', 'weight': 1.0}]}
    register_selection_identity(public, cfg, previous)
    public['motions'][0]['frames'] += 1
    with pytest.raises(ValueError, match='no longer matches'):
        select_catalogue(public, cfg)
