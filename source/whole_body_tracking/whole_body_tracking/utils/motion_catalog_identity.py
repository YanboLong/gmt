"""Preserve a catalogue's training identity across verified storage-only rewrites."""
import hashlib
import json


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def raw_digest(catalogue, *, storage_independent=False):
    motions = catalogue['motions']
    if storage_independent:
        motions = [{k: v for k, v in motion.items() if k != 'size_bytes'} for motion in motions]
    payload = {key: catalogue[key] for key in ('schema', 'datasets')}
    payload['motions'] = motions
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def catalogue_digest(catalogue):
    identity = catalogue.get('training_identity')
    if identity is None:
        return raw_digest(catalogue)
    if (identity.get('schema') != 'gmt-storage-only-identity-v1'
            or identity.get('content_digest') != raw_digest(catalogue, storage_independent=True)
            or not _is_digest(identity.get('original_digest'))):
        raise ValueError('Catalogue training identity no longer matches its contents; rebuild the index')
    selections = identity.get('selections', {})
    if not isinstance(selections, dict) or any(not _is_digest(k) or not _is_digest(v) for k, v in selections.items()):
        raise ValueError('Invalid verified selection identities in motion index')
    return identity['original_digest']


def preserve_training_identity(before, after):
    """Call only after verifying retained NPZ training fields were not modified.

    Every indexed field except physical file size, and every motion's order,
    must match. The existing legacy hash remains usable without editing models.
    """
    content = raw_digest(before, storage_independent=True)
    if content != raw_digest(after, storage_independent=True):
        raise ValueError('Cannot preserve training identity: motion metadata/order or dataset weights changed')
    selections = before.get('training_identity', {}).get('selections')
    after['training_identity'] = {'schema': 'gmt-storage-only-identity-v1',
                                 'original_digest': catalogue_digest(before), 'content_digest': content}
    if selections:
        after['training_identity']['selections'] = dict(selections)
