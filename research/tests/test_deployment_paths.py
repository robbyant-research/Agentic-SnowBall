"""Exercise the real launcher with standalone paths and stubbed roles."""

import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from snowball import deployment


WORKSPACE = Path(__file__).resolve().parents[2]

POLICY = """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys
import time

record = Path(os.environ['SNOWBALL_DATA_ROOT']) / 'policy-start.json'
if sys.argv[1] == '-c':
    record.write_text(json.dumps({
        'config': sys.argv[4],
        'robodojo': os.environ['ROBODOJO_ROOT'],
        'credential_visible': 'OPENAI_API_KEY' in os.environ,
    }))
    time.sleep(20)
elif len(sys.argv) == 4:
    for _ in range(100):
        if record.is_file() and record.stat().st_size:
            break
        time.sleep(0.02)
    else:
        raise SystemExit('The policy stub did not start')
else:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
"""

EPISODE = """#!/usr/bin/env python3
import json
import os
from pathlib import Path

run = Path(os.environ['SNOWBALL_DATA_ROOT']) / 'runs' / os.environ['SNOWBALL_RUN_ID']
run.mkdir(parents=True)
(run / 'report.json').write_text(json.dumps({
    'status': 'PASS',
    'sources_unchanged': True,
    'cuda_home': os.environ['CUDA_HOME'],
}))
"""


class DeploymentPaths(unittest.TestCase):
    def test_archive_names_inside_and_outside_the_deployment(self):
        installation = Path('/robot-host')
        checkout = Path('/checkout')
        relative = Path('research/snowball/trace.py')
        with patch.object(deployment, 'DEPLOYMENT_ROOT', installation):
            archive = deployment.source_archive_path
            self.assertEqual(archive(installation / 'RoboDojo/source.py', checkout),
                             Path('RoboDojo/source.py'))
            self.assertEqual(archive(installation / 'workspaces/snowball' / relative,
                                     installation / 'workspaces/snowball'),
                             Path('workspaces/snowball') / relative)
            self.assertEqual(archive(checkout / relative, checkout), Path('snowball') / relative)

    def test_launch_and_read_report_under_relocated_paths(self):
        with TemporaryDirectory(prefix='snowball checkout ') as temporary:
            root = Path(temporary)
            installation = root / 'robotics installation'
            data = root / 'runtime data'
            cuda = root / 'cuda toolkit'
            experiment = root / 'experiment'
            (installation / 'RoboDojo').mkdir(parents=True)
            experiment.mkdir()
            with socket.socket() as stream:
                stream.bind(('127.0.0.1', 0))
                port = stream.getsockname()[1]
            (experiment / 'PROTOCOL.json').write_text(json.dumps({
                'runtime': {'root': str(root / 'kit'), 'server_port': port, 'gpu': 0},
                'model_transport': 'openai_responses',
                'primary': {},
                'manager': {},
            }))
            for directory, program in [('policy_venv', POLICY), ('venv', EPISODE)]:
                launcher = data / directory / 'bin/python'
                launcher.parent.mkdir(parents=True)
                launcher.write_text(program)
                launcher.chmod(0o755)
            result = subprocess.run(
                ['bash', str(WORKSPACE / 'run_research.sh'), '--experiment-dir', str(experiment)],
                cwd=root, text=True, capture_output=True, timeout=10,
                env={**os.environ, 'SNOWBALL_DEPLOYMENT_ROOT': str(installation),
                     'SNOWBALL_DATA_ROOT': str(data), 'SNOWBALL_CUDA_HOME': str(cuda),
                     'SNOWBALL_RUN_ID': 'path-fixture', 'OPENAI_API_KEY': 'path fixture'},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = data / 'runs/path-fixture/report.json'
            self.assertIn(str(report), result.stdout)
            self.assertEqual(json.loads(report.read_text())['cuda_home'], str(cuda))
            self.assertEqual(json.loads((data / 'policy-start.json').read_text()), {
                'config': str(installation / 'demo_server.yml'),
                'robodojo': str(installation / 'RoboDojo'),
                'credential_visible': False,
            })
