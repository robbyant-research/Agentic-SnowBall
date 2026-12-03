"""The observation boundary is selected once, before collecting any evidence."""
from __future__ import annotations
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Perception:
    name: str
    depth: bool
    calibrated_camera: bool
    relative_depth_order: bool = False
    relative_depth_backend: str = 'v2_small'

    @property
    def forbidden_tools(self):
        return frozenset() if self.depth else frozenset(('inspect_surface', 'read_body'))

    def relative_depth_identity(self):
        from .vision.relative_depth import episode_model_identity

        return episode_model_identity(self.relative_depth_backend)

    def check_memory(self, store):
        if self.depth:
            return
        # Fail before any inference. An empty new chain or this exact profile's
        # previous episodes are allowed; hiding privileged tools is insufficient.
        configured = set()
        for row in store.db.execute("SELECT run,payload FROM evidence WHERE kind='known_config'"):
            data = json.loads(row['payload']); configured.add(row['run'])
            if data.get('perception_profile') != self.name:
                raise ValueError('RGB-only requires an independent, matching-profile memory chain')
            if self.relative_depth_order:
                if data.get('relative_depth_model') != self.relative_depth_identity():
                    raise ValueError('Historical relative-depth evidence requires the same model revision and files')
        observed = {r['run'] for r in store.db.execute("SELECT DISTINCT run FROM evidence WHERE kind='observation'")}
        if observed - configured:
            raise ValueError('RGB-only historical observations require a matching source configuration')
        # SQL selects suspect payloads without decoding the entire growing raw
        # trajectory archive into Python. Apply the same guard as new writes.
        for row in store.db.execute("""SELECT kind,payload FROM evidence WHERE kind IN ('known_config','surface_inspection','grasp_offset_measurement','relative_depth_order')
            OR json_type(payload,'$.depth_snapshots') IS NOT NULL
            OR json_type(payload,'$.body_visual_reference') IS NOT NULL
            OR json_type(payload,'$.actual_RGBD_camera_config') IS NOT NULL
            OR json_type(payload,'$.RGB_camera_identity') IS NOT NULL
            OR json_type(payload,'$.depth_protocol') IS NOT NULL"""):
            self.check_payload(row['kind'], json.loads(row['payload']))

    def check_payload(self, kind, data):
        if self.depth:
            return
        if any(data.get(k) for k in ('depth_snapshots', 'body_visual_reference',
            'actual_RGBD_camera_config', 'RGB_camera_identity', 'depth_protocol')):
            raise ValueError('Privileged camera/depth data violates the RGB-only observation contract')
        if kind == 'surface_inspection':
            raise ValueError('Depth-derived evidence is unavailable in RGB-only mode')
        if kind == 'relative_depth_order' and not self.relative_depth_order:
            raise ValueError('Relative-depth estimates require the matching RGB profile')
        if kind == 'grasp_offset_measurement':
            status = data.get('status')
            if status not in ('unobservable', 'pixel_offset_only', 'pixel_aligned',
                              'local_image_translation_estimate') or any(key in data for key in (
                                  'source_depth_sha256', 'optical_z_m', 'target_optical_xyz_m',
                                  'target_world_xyz_m', 'grasp_world_xyz_m', 'ray_direction_world',
                                  'ray_origin_world_m', 'ray_direction_optical_ros',
                                  'perpendicular_grasp_to_ray_world_m')):
                raise ValueError('Calibrated grasp-offset evidence is unavailable in RGB-only mode')
            if 'delta_world_m' in data:
                sources = data.get('probe_sources')
                if (status != 'local_image_translation_estimate' or not isinstance(sources, list)
                        or not 7 <= len(sources) <= 9):
                    raise ValueError('RGB-only translation requires an observed local probe history')


RGBD_CALIBRATED = Perception('rgbd_calibrated', True, True)
RGB_ONLY = Perception('rgb_only', False, False)
RGB_RELATIVE_DEPTH = Perception('rgb_relative_depth', False, False, relative_depth_order=True)
RGB_DA3_RELATIVE_DEPTH = Perception(
    'rgb_relative_depth_da3', False, False, relative_depth_order=True, relative_depth_backend='da3_mono_large',
)
PROFILES = {p.name: p for p in (RGBD_CALIBRATED, RGB_ONLY, RGB_RELATIVE_DEPTH, RGB_DA3_RELATIVE_DEPTH)}


def select(name):
    if name not in PROFILES:
        raise ValueError(f'Choose one explicit perception_profile from {", ".join(PROFILES)}')
    return PROFILES[name]


def validate_screen_direction_camera(perception, camera):
    if camera is not None and (perception.calibrated_camera or not isinstance(camera, str)
                               or not 1 <= len(camera) <= 80 or camera != camera.strip()):
        raise ValueError('screen_direction_camera requires a fixed camera name and an RGB-only profile')
    return camera
