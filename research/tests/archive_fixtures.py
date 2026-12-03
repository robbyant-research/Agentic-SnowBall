"""Fixtures supplied separately by the reference RoboDojo deployment."""

from importlib.util import find_spec
from pathlib import Path
from unittest import SkipTest

from snowball.deployment import DEPLOYMENT_ROOT


ARCHIVED_WORKSPACES = DEPLOYMENT_ROOT / 'workspaces'


def require_robodojo(module: str = 'XPolicyLab') -> None:
    """Allow integration tests to run when the adapter is installed."""
    if find_spec(module) is None:
        raise SkipTest(f'RoboDojo adapter is unavailable: {module}')


def staged_fixture(path: Path) -> Path:
    """Skip a replay whose entry point was not supplied with the test data."""
    if not path.exists() and not path.is_symlink():
        raise SkipTest(f'Historical fixture is unavailable: {path}')
    return path


def archived_source(research_root: Path, filename: str) -> Path:
    matches = list(staged_fixture(research_root).glob(f'*/{filename}'))
    if not matches:
        raise FileNotFoundError(f'Archived {filename} is unavailable under {research_root}')
    if len(matches) != 1:
        raise ValueError(f'Archived {filename} is ambiguous under {research_root}')
    return matches[0]
