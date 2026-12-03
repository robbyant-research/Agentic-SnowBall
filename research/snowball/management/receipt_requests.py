"""Resolve cached-plan authorship using the handle and original observations."""

import json


def _unique(rows):
    match = rows.fetchmany(2)
    return match[0] if len(match) == 1 else None


def cached_plan_requests(db, row, receipt):
    """Return the original approval, proposal and stage expectation when linked."""
    plan = receipt.get('plan') or {}
    attempt = receipt.get('call_id')
    observation = plan.get('approval_source_observation_id')
    handle = plan.get('execution_handle')
    delivery = plan.get('approval_delivery') or {}
    if (not all(isinstance(item, str) and item for item in (attempt, observation, handle))
            or delivery.get('approval_native_attempt_id') != attempt
            or delivery.get('observation_id') != observation):
        return None, None, ''

    approval = _unique(db.execute(
        """SELECT id,payload,sequence FROM evidence
           WHERE run=? AND kind='policy_decision' AND sequence<?
             AND json_extract(payload,'$.tool')='execute_plan'
             AND json_extract(payload,'$.observation_id')=?
             AND json_extract(payload,'$.arguments.plan_id')=?
             AND (json_extract(payload,'$.call_id') IS NULL OR json_extract(payload,'$.call_id')=?)
           LIMIT 2""",
        (row['run'], row['sequence'], observation, handle, attempt),
    ))
    if approval is None:
        return None, None, ''

    preview = _unique(db.execute(
        """SELECT sequence FROM evidence
           WHERE run=? AND kind='compiled_plan_preview' AND sequence<?
             AND json_extract(payload,'$.owner_run')=run AND json_extract(payload,'$.plan_id')=?
           LIMIT 2""", (row['run'], approval['sequence'], plan.get('stage_plan')),
    ))
    if preview is None:
        return approval, None, ''

    proposal = db.execute(
        """SELECT id,payload FROM evidence WHERE run=? AND kind='policy_decision'
           AND sequence<? ORDER BY sequence DESC LIMIT 1""", (row['run'], preview['sequence']),
    ).fetchone()
    if proposal is None:
        return approval, None, ''
    original = json.loads(proposal['payload'])
    stages = original.get('arguments', {}).get('stages')
    index = plan.get('stage_index')
    if (original.get('tool') != 'plan_motion'
            or original.get('observation_id') != plan.get('proposal_source_observation_id')
            or not isinstance(stages, list) or type(index) is not int
            or not 0 <= index < len(stages) or not isinstance(stages[index], dict)
            or stages[index] != plan.get('stage_arguments')):
        return approval, None, ''
    note = stages[index].get('expect_note')
    return approval, proposal, note if isinstance(note, str) else ''
