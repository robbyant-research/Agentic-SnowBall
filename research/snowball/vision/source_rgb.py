"""Read immutable RGB sources from the current episode's public observations."""

from hashlib import sha256
from pathlib import Path


def observation_rgb(session, identifier, camera):
    """Return the RGB reference registered for this episode's observation."""
    row = session.store.db.execute(
        'SELECT kind,run FROM evidence WHERE id=?', (identifier,),
    ).fetchone()
    if row is None or row['kind'] != 'observation' or row['run'] != session.episode:
        raise ValueError('RGB reads require an exact actual observation from this episode')
    source = session.store.evidence_payload(identifier).get('images', {}).get(camera)
    if source is None:
        raise ValueError('Unknown camera in this source observation')
    return source


def verified_rgb_bytes(source):
    """Read the registered original bytes and check the source digest."""
    try:
        raw = Path(source['path']).read_bytes()
        expected = source['sha256']
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise RuntimeError('Source RGB unavailable or undecodable') from error
    if sha256(raw).hexdigest() != expected:
        raise RuntimeError('Source RGB archive changed')
    return raw
