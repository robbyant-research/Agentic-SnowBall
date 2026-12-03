"""Host paths for the RoboDojo integration."""

import os
from pathlib import Path


def _configured_path(variable, default):
    path = Path(os.environ.get(variable) or default)
    if not path.is_absolute():
        raise ValueError(f'{variable} must be an absolute path')
    return path


DEPLOYMENT_ROOT = _configured_path('SNOWBALL_DEPLOYMENT_ROOT', '/srv/snowball/robotics')
DATA_ROOT = _configured_path('SNOWBALL_DATA_ROOT', '/var/lib/snowball')
CUDA_ROOT = _configured_path('SNOWBALL_CUDA_HOME', '/usr/local/cuda-12.8')
GPU_LEASE_ROOT = _configured_path(
    'SNOWBALL_GPU_LEASE_ROOT', '/var/lib/snowball/runtime/gpu_episode_leases'
)


def source_archive_path(source, workspace):
    """Keep the deployed archive layout and support a separately cloned checkout."""
    if source.is_relative_to(DEPLOYMENT_ROOT):
        return source.relative_to(DEPLOYMENT_ROOT)
    return Path('snowball') / source.relative_to(workspace)
