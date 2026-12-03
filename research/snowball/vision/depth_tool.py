"""Expose an observed RGB frame's estimated depth ordering as a read-only tool."""

from io import BytesIO
import json

from .source_rgb import observation_rgb, verified_rgb_bytes


NAME = 'compare_relative_depth'


def tool():
    from ..knowledge import function

    return function(
        NAME,
        'Estimate the near-to-far ordering of two to sixteen selected pixels in one current full RGB '
        'image. Rank 1 is nearest. Ranks are fallible and apply only within this frame. Metric distance, '
        'approach termination, contact and motion are unavailable from this estimate.',
        {
            'observation_id': {'type': 'string'},
            'camera': {'type': 'string'},
            'pixels': {'type': 'array', 'minItems': 2, 'maxItems': 16,
                       'items': {'type': 'array', 'minItems': 2, 'maxItems': 2, 'items': {'type': 'integer'}}},
        },
        ['observation_id', 'camera', 'pixels'],
    )


def inspect(session, arguments):
    if not session.perception.relative_depth_order:
        raise ValueError('Relative-depth comparison is unavailable under this perception profile')
    if not isinstance(arguments, dict) or set(arguments) != {'observation_id', 'camera', 'pixels'}:
        raise ValueError('Supply an observation, camera and full-image pixel coordinates')
    current = session.current_observation
    identifier, camera = arguments['observation_id'], arguments['camera']
    if current is None or identifier != current['id'] or not isinstance(camera, str):
        raise ValueError('Choose a camera in the exact current observation')
    from PIL import Image

    source = observation_rgb(session, identifier, camera)
    raw = verified_rgb_bytes(source)
    try:
        with Image.open(BytesIO(raw)) as image:
            size = image.size
            image.load()
    except (OSError, ValueError) as error:
        raise RuntimeError('Source RGB unavailable or undecodable') from error
    estimator = session.relative_depth_estimator
    order = estimator.order_pixels(raw, arguments['pixels'])
    identity = session.perception.relative_depth_identity()
    if (order.image_sha256 != source['sha256'] or order.size_wh != size
            or (order.checkpoint, order.revision) != (identity['checkpoint'], identity['revision'])):
        raise RuntimeError('Relative-depth output differs from its source or pinned model')
    result = {**order.public_record(), 'observation_id': identifier, 'camera': camera, 'executed_actions': 0}
    ref = session.evidence('relative_depth_order', result)
    return json.dumps({**result, 'evidence_id': ref['id']}, allow_nan=False)
