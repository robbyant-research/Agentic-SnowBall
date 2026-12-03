"""Rank selected pixels within one RGB image without inferring metric geometry."""
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
from math import isfinite
from pathlib import Path


DEFAULT_CHECKPOINT = 'depth-anything/Depth-Anything-V2-Small-hf'
DEFAULT_REVISION = '5426e4f0f36572d16453bbda7a8389317b1bef99'
_EPISODE_FILES = {
    'config.json': 'c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75',
    'model.safetensors': '3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70',
    'preprocessor_config.json': 'd41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84',
}


def estimator_type(backend):
    """Select a supported RGB depth estimator without importing optional runtimes."""
    if backend == 'v2_small':
        return RelativeDepthEstimator
    if backend == 'da3_mono_large':
        from .da3_depth import MonocularDepthEstimator

        return MonocularDepthEstimator
    raise ValueError(f'Unsupported relative-depth backend: {backend}')


def episode_model_identity(backend='v2_small'):
    """Immutable model assets for the chosen RGB-only episode profile."""
    return estimator_type(backend).model_identity()


def pinned_snapshot(identity, *, local_files_only):
    from huggingface_hub import snapshot_download

    files = identity['files_sha256']
    snapshot = Path(snapshot_download(identity['checkpoint'], revision=identity['revision'], token=False,
                                      local_files_only=local_files_only, allow_patterns=list(files)))
    for filename, digest in files.items():
        with (snapshot / filename).open('rb') as source:
            if file_digest(source, 'sha256').hexdigest() != digest:
                raise ValueError(f'Relative-depth asset differs from the pinned snapshot: {filename}')
    return snapshot


@dataclass(frozen=True)
class DepthOrder:
    """An ordinal estimate tied to one image, checkpoint and selection."""

    image_sha256: str
    size_wh: tuple[int, int]
    checkpoint: str
    revision: str
    pixels: tuple[tuple[int, int], ...]
    near_to_far_rank: tuple[int, ...]

    def public_record(self):
        return {
            'kind': 'estimated_relative_depth_order',
            'image_sha256': self.image_sha256,
            'size_wh': list(self.size_wh),
            'checkpoint': self.checkpoint,
            'revision': self.revision,
            'samples': [{'pixel_uv': list(pixel), 'near_to_far_rank': rank}
                        for pixel, rank in zip(self.pixels, self.near_to_far_rank, strict=True)],
            'valid_scope': 'relative ordering in the source frame',
            'metric_geometry': 'unavailable',
            'approach_termination': 'unavailable',
        }


def _coordinates(pixels, size):
    if not isinstance(pixels, (tuple, list)) or not 2 <= len(pixels) <= 16:
        raise ValueError('Select two to sixteen pixels in the source image')
    width, height = size
    checked = []
    for pixel in pixels:
        if (not isinstance(pixel, (tuple, list)) or len(pixel) != 2
                or any(type(coord) is not int for coord in pixel)
                or not 0 <= pixel[0] < width or not 0 <= pixel[1] < height):
            raise ValueError('Pixel is outside the source image')
        checked.append(tuple(pixel))
    if len(set(checked)) != len(checked):
        raise ValueError('Select distinct pixels')
    return tuple(checked)


def _near_to_far(values):
    if not all(isfinite(value) for value in values):
        raise ValueError('Relative depth estimate contains a nonfinite sample')
    # The checkpoint estimates inverse relative depth. Equal values tie.
    return tuple(1 + sum(other > value for other in values) for value in values)


class RelativeDepthEstimator:
    """Load the optional Depth Anything V2 backend with a pinned revision."""

    @staticmethod
    def model_identity():
        return {'checkpoint': DEFAULT_CHECKPOINT, 'revision': DEFAULT_REVISION, 'files_sha256': dict(_EPISODE_FILES)}

    def __init__(self, *, checkpoint=DEFAULT_CHECKPOINT, revision=DEFAULT_REVISION,
                 device='cpu', local_files_only=False):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.checkpoint, self.revision, self.device = checkpoint, revision, device
        options = {'revision': revision, 'local_files_only': local_files_only,
                   'trust_remote_code': False, 'token': False}
        source = checkpoint
        if (checkpoint, revision) == (DEFAULT_CHECKPOINT, DEFAULT_REVISION):
            source = pinned_snapshot(self.model_identity(), local_files_only=local_files_only)
            options['local_files_only'] = True
        self.processor = AutoImageProcessor.from_pretrained(source, use_fast=False, **options)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            source, use_safetensors=True, **options,
        ).to(device).eval()
        if (self.model.config.model_type != 'depth_anything'
                or self.model.config.depth_estimation_type != 'relative'):
            raise ValueError('The relative-depth adapter requires a relative Depth Anything checkpoint')

    def order_pixels(self, image_bytes, pixels) -> DepthOrder:
        """Interpret ranks only, with rank 1 as the estimated nearest sample."""
        from PIL import Image
        import torch

        with Image.open(BytesIO(image_bytes)) as decoded:
            points = _coordinates(pixels, decoded.size)
            rgb = decoded.convert('RGB')
        processed = self.processor(images=rgb, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            output = self.model(**processed)
        resized = self.processor.post_process_depth_estimation(
            output, target_sizes=[(rgb.height, rgb.width)]
        )[0]['predicted_depth'].cpu()
        ranks = _near_to_far([float(resized[v, u]) for u, v in points])
        return DepthOrder(sha256(image_bytes).hexdigest(), rgb.size,
                          self.checkpoint, self.revision, points, ranks)
