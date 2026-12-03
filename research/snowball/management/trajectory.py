"""Read interval catalogs and trajectories under the manager's evidence frontier."""

import json
from pathlib import Path

from .. import episode_index
from .receipt_requests import cached_plan_requests


def interval_bounds(manager, run, after, through):
    if run not in manager.frontier or type(after) is not int or after < 0:
        raise ValueError('Available run and nonnegative cursor required')
    if through is not None and (
        type(through) is not int or through < after or through > manager.frontier[run]
    ):
        raise ValueError('Trajectory upper bound must lie between after and the request frontier')
    if manager.purpose == 'prepare' and run == manager.session.episode:
        raise ValueError('Preparation reads historical episodes only')
    return manager.frontier[run] if through is None else through


def interval_record(manager, run, row, end):
    data = json.loads(row['payload'])
    post = manager.session.store.db.execute(
        "SELECT id,sequence FROM evidence WHERE run=? AND kind='observation' AND json_extract(payload,'$.after_receipt')=? ORDER BY sequence LIMIT 1",
        (run, row['id']),
    ).fetchone()
    if not post or post['sequence'] > end or not manager._available(post['id']):
        return None
    decision = manager.session.store.db.execute(
        "SELECT id,payload FROM evidence WHERE run=? AND kind='policy_decision' AND json_extract(payload,'$.observation_id')=? AND sequence<? ORDER BY sequence DESC LIMIT 1",
        (run, data['before_observation'], row['sequence']),
    ).fetchone()
    intent = (
        json.loads(decision['payload']).get('arguments', {}).get('note', '') if decision else ''
    )
    measurements = manager.session.store.db.execute(
        "SELECT id,kind FROM evidence WHERE run=? "
        "AND ((kind='surface_inspection' AND json_extract(payload,'$.before_observation_id')=?) "
        "OR (kind='grasp_offset_measurement' AND json_extract(payload,'$.observation_id')=?)) "
        "AND sequence>(SELECT sequence FROM evidence WHERE id=?) AND sequence<? AND sequence<=? ORDER BY sequence",
        (
            run,
            data['before_observation'],
            data['before_observation'],
            data['before_observation'],
            row['sequence'],
            manager.frontier[run],
        ),
    ).fetchall()
    return {
        'before': data['before_observation'],
        'receipt': row['id'],
        'post': post['id'],
        'sequence': row['sequence'],
        'execution': data.get('execution'),
        'executed_actions': data.get('executed_actions'),
        'measurement_refs': [
            {'id': m['id'], 'kind': m['kind'], 'observation_id': data['before_observation']}
            for m in measurements
        ],
        'intent': intent
        if len(intent) <= 220
        else {'ref': decision['id'], 'omitted_long_intention': True},
    }


def read_intervals(manager, run, after=0, *, limit=6, recent=False, unprocessed=True, through=None):
    end = manager._interval_bounds(run, after, through)
    sql = "SELECT e.* FROM evidence e LEFT JOIN processed_intervals p ON p.receipt_id=e.id WHERE e.run=? AND e.kind='receipt' AND e.sequence>? AND e.sequence<=?"
    if unprocessed:
        sql += ' AND p.receipt_id IS NULL'
    sql += ' ORDER BY e.sequence ' + ('DESC' if recent else 'ASC') + ' LIMIT ?'
    rows = manager.session.store.db.execute(sql, (run, after, end, limit + 1)).fetchall()
    records = []
    for row in rows[:limit]:
        record = manager._interval_record(run, row, end)
        if record is not None:
            data = json.loads(row['payload'])
            if (data.get('plan') or {}).get('stage_plan'):
                _, proposal, note = cached_plan_requests(manager.session.store.db, row, data)
                if proposal is not None and note:
                    record['intent'] = note if len(note) <= 220 else {
                        'ref': proposal['id'], 'omitted_long_intention': True}
            records.append(record)
    return {
        'run': run,
        'through': end,
        'include_processed': not unprocessed,
        'intervals': records,
        'next_after': rows[limit - 1]['sequence'] if len(rows) > limit else None,
        'qualification': 'Index only; not read sources, certified object outcomes or processed coverage.',
    }


def read_catalog(manager, run, after=0, *, through=None, unprocessed=True):
    from ..interval_catalog import BUDGET_BYTES, FORMAT, COLUMNS, ROW_RULES, encode, size

    end = manager._interval_bounds(run, after, through)
    if after > end:
        raise ValueError('Catalog cursor must lie within the request frontier')
    sql = "SELECT e.*, p.receipt_id IS NOT NULL AS already_processed FROM evidence e LEFT JOIN processed_intervals p ON p.receipt_id=e.id WHERE e.run=? AND e.kind='receipt' AND e.sequence>? AND e.sequence<=?"
    if unprocessed:
        sql += ' AND p.receipt_id IS NULL'
    rows = manager.session.store.db.execute(
        sql + ' ORDER BY e.sequence', (run, after, end)
    ).fetchall()
    prefix = run + ':'
    page = {
        'run': run,
        'through': end,
        'include_processed': not unprocessed,
        'format': FORMAT,
        'after': after,
        'id_prefix': prefix,
        'columns': COLUMNS,
        'row_rules': ROW_RULES,
        'intervals': [],
        'processed': [],
        'next_after': None,
        'qualification': 'Public navigation only; no raw/RGB read, holding/contact/outcome, or write permission. '
        'Intent is actor interpretation. Pass full expanded ids to read_evidence.',
    }
    if size({**page, 'next_after': end}) > BUDGET_BYTES:
        return None
    last = after
    for row in rows:
        record = manager._interval_record(run, row, end)
        if record is not None:
            candidate = {
                **page,
                'intervals': [*page['intervals'], encode(record, prefix)],
                'processed': page['processed']
                + ([row['sequence']] if row['already_processed'] else []),
            }
            if size({**candidate, 'next_after': end}) > BUDGET_BYTES:
                if not page['intervals']:
                    return None
                page['next_after'] = last
                break
            page = candidate
        last = row['sequence']
    return page


def read_segments(manager, args):
    if (
        set(args) - {'question', 'max_receipts', 'run'}
        or not isinstance(args.get('question'), str)
        or not 0 < len(args['question']) <= 1200
    ):
        raise ValueError('One bounded segment question required')
    if 'run' in args and (not isinstance(args['run'], str) or args['run'] not in manager.frontier):
        raise ValueError('Requested segment run must lie within this request frontier')
    if manager.purpose == 'prepare' and args.get('run') == manager.session.episode:
        raise ValueError('Preparation reads historical episodes only')
    result = manager.session.store.read_segments(
        args['question'],
        context=manager.session.context,
        dependencies=manager.request_dependencies,
        current_observation=(manager.session.current_observation or {}).get('data', {})
        if manager.purpose != 'prepare'
        else {},
        episode=manager.session.episode,
        evidence_cutoff=manager.frontier,
        current_history_before=(manager.session.current_observation or {}).get('sequence')
        if manager.purpose != 'prepare'
        else None,
        at_revision=manager.revision,
        max_receipts=args.get('max_receipts', 1),
        run=args.get('run'),
    )
    windows = []
    for segment in result['episodic_segments']:
        summary = segment['summary']
        windows.append(
            {
                'id': segment['id'],
                'selection': segment['selection'],
                'entry_joint_distance_rad_l2': segment['entry_joint_distance_rad_l2'],
                'before': summary['before_observation_id'],
                'post': summary['post_observation_id'],
                'receipts': summary['whole_window_receipt_ids'],
                'actual_native_decision_cost': summary['actual_native_decision_cost'],
                'read_evidence': segment['whole_window_intervals'],
            }
        )
    return {
        'motion_windows': windows,
        'retrieval_mode': result['retrieval_mode'],
        'qualification': 'Navigation only; no source read, image-view or interval-processing permission granted. '
        'Lexical/joint proximity does not establish applicability. Read exact evidence with body=ee as needed.',
    }


def read_episode_index(manager):
    source = manager.session.store.db.execute(
        "SELECT path FROM evidence WHERE run=? AND kind='observation' ORDER BY sequence DESC LIMIT 1",
        (manager.session.episode,),
    ).fetchone()
    if source is None:
        return None
    return episode_index.readout(
        episode_index.build(
            Path(source['path']).parent.parent,
            through_sequence=manager.frontier[manager.session.episode],
        ),
        completed=manager.session.episode_ended,
    )


def read_process_timeline(manager, run, after, through):
    source = manager.session.store.db.execute(
        "SELECT path FROM evidence WHERE run=? AND kind='observation' "
        "AND sequence<=? ORDER BY sequence DESC LIMIT 1",
        (run, through),
    ).fetchone()
    if source is None:
        raise ValueError('No registered observation for process navigation')
    index = episode_index.build(Path(source['path']).parent.parent, through_sequence=through)
    return episode_index.process_directory(index, after)
