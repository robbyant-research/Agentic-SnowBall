"""Offline entry points for getting started with SnowBall."""

import argparse
import json
from pathlib import Path
import sqlite3

from .transport.providers import BACKENDS


def main(argv=None):
    parser = argparse.ArgumentParser(prog='snowball', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('demo', help='Verify an offline handoff of synthetic action evidence')
    configure = commands.add_parser('configure', help='Write model and decision learning settings for a new protocol')
    configure.add_argument('source', type=Path, help='Draft experiment protocol')
    configure.add_argument('destination', type=Path, help='New protocol file')
    configure.add_argument('--transport', choices=BACKENDS,
                           help='Default transport for an unconfigured draft')
    audit = commands.add_parser('audit-manager-request',
                                help='Verify archived native manager turns and public tool results')
    audit.add_argument('run', type=Path, help='Run directory with the public trace and management archive')
    audit.add_argument('request', help='Exact public management_request event ID')
    audit.add_argument('--management-dir', type=Path, help='Separately archived native management folder')
    audit.add_argument('--pending-attempt', help='Completed native attempt with no public tool result')
    actor = commands.add_parser('recover-actor-observations',
                                 help='Recover original observations from closed episodes into a new snapshot')
    motion = commands.add_parser('recover-screen-motion',
                                  help='Derive fixed-camera motion from public receipts and RGB in closed episodes')
    for recovery in (actor, motion):
        recovery.add_argument('input', type=Path, help='Complete sealed memory snapshot')
        recovery.add_argument('output', type=Path, help='New memory snapshot')
        recovery.add_argument('--runs-dir', type=Path, required=True, help='Directory containing original runs')
        recovery.add_argument('--run', action='append', required=True, help='Original run name. Repeat for more runs.')
    actor.add_argument('--include-assessments', action='store_true',
                       help='Also recover each eligible actor completion statement from its public stop')
    motion.add_argument('--camera', required=True, help='Name of the original fixed RGB camera')
    args = parser.parse_args(argv)

    if args.command == 'demo':
        from .experience.demo import snapshot_handoff

        print(json.dumps(snapshot_handoff()))
        return
    if args.command == 'audit-manager-request':
        from .management.archived_request import audit_request

        try:
            report = audit_request(args.run, args.request, management_dir=args.management_dir,
                                   pending_attempt=args.pending_attempt)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
            audit.error(str(error))
        print(json.dumps(report))
        return
    if args.command in ('recover-actor-observations', 'recover-screen-motion'):
        settings = {'runs_dir': args.runs_dir, 'source_runs': args.run}
        try:
            if args.command == 'recover-screen-motion':
                from .vision.screen_motion_recovery import recover_snapshot
                settings['camera'] = args.camera
            else:
                from .experience.observation_recovery import recover_snapshot
                settings['include_assessments'] = args.include_assessments
            result = recover_snapshot(args.input, args.output, **settings)
        except ImportError:
            if args.command != 'recover-screen-motion':
                raise
            motion.error("Install the 'vision' extra to recover RGB motion")
        except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as error:
            (motion if args.command == 'recover-screen-motion' else actor).error(str(error))
        print(json.dumps(result))
        return

    from .trace import write_once
    from .transport.configure import configure_models

    try:
        draft = json.loads(args.source.read_text(encoding='utf-8'))
        if not isinstance(draft, dict):
            raise ValueError('The draft protocol must be a JSON object')
        transport = args.transport or draft.get('model_transport', 'openai_responses')
        if 'model_transport' in draft and draft['model_transport'] != transport:
            raise ValueError('Choose the transport declared by the draft or start with an unconfigured draft')
        decision_learning = draft.setdefault('decision_learning', True)
        if type(decision_learning) is not bool:
            raise ValueError('decision_learning must be a boolean')
        protocol = configure_models(draft, transport)
        write_once(args.destination, protocol)
    except (OSError, TypeError, ValueError) as error:
        configure.error(str(error))
    print(args.destination)
