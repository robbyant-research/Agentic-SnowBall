"""Single-frame ordinal depth through the optional Depth Anything 3 API."""

from hashlib import sha256
from io import BytesIO
from math import isfinite

from .relative_depth import DepthOrder, _coordinates, _near_to_far, pinned_snapshot


CHECKPOINT = 'depth-anything/DA3MONO-LARGE'
REVISION = 'f465978e618db8cc79c83b8bbf24964857db1875'
_FILES = {
    'config.json': '649809acdfe99631293430bfb8bcd85620a1bba47bb4e27689bd204c645a4204',
    'model.safetensors': '7a799a7f95eb8d4c404c2ca8be3dc3276b350a417ddc4420db72ba850cc0e960',
}


class MonocularDepthEstimator:
    """Return ranks from the pinned DA3 Mono Large checkpoint."""

    @staticmethod
    def model_identity():
        return {'checkpoint': CHECKPOINT, 'revision': REVISION, 'files_sha256': dict(_FILES)}

    def __init__(self, *, device='cpu', local_files_only=False):
        from depth_anything_3.api import DepthAnything3

        snapshot = pinned_snapshot(self.model_identity(), local_files_only=local_files_only)
        self.model = DepthAnything3.from_pretrained(str(snapshot), local_files_only=True).to(device).eval()

    def order_pixels(self, image_bytes, pixels) -> DepthOrder:
        import cv2
        from PIL import Image

        with Image.open(BytesIO(image_bytes)) as decoded:
            points = _coordinates(pixels, decoded.size)
            rgb = decoded.convert('RGB')
        predicted = self.model.inference(
            [rgb], process_res=504, process_res_method='upper_bound_resize', export_dir=None,
        )
        resized = cv2.resize(predicted.depth[0], rgb.size, interpolation=cv2.INTER_LINEAR)
        values = tuple(float(resized[v, u]) for u, v in points)
        if not all(isfinite(value) and value > 0 for value in values):
            raise ValueError('Relative depth estimate contains an invalid sample')
        ranks = _near_to_far(tuple(-value for value in values))
        return DepthOrder(sha256(image_bytes).hexdigest(), rgb.size, CHECKPOINT, REVISION, points, ranks)
