"""Bounded public receipts after an archived actor observation."""

from bisect import bisect_right
from collections import defaultdict


COLUMNS = ('receipt_or_rejections', 'controls', 'after_view', 'author_attempt', 'words')
MAX_FOLLOWING_TURNS = 12
MAX_EXECUTED_RECEIPTS = 2


def verified_motion(sources, effect, action):
    """Return the two recorded start observations for a known executed interval."""
    receipt = effect['payload']
    before = sources.get(receipt.get('before_observation'))
    observation = sources.get(action['observation'])
    count = receipt.get('executed_actions')
    start, end = receipt.get('env_start'), receipt.get('env_end')
    if (before is None or before['kind'] != 'observation'
            or observation is None or observation['kind'] != 'observation'
            or not before['sequence'] < effect['sequence']
            or not observation['sequence'] < effect['sequence']
            or not observation['wall_time'] <= action['time'] <= effect['wall_time']
            or receipt.get('unknown_command') is not None or receipt.get('policy_stop')
            or receipt.get('execution') not in ('complete', 'partial')
            or type(count) is not int or count <= 0
            or type(start) is not int or type(end) is not int or end - start != count):
        return None
    return before, observation


def _receipt_events(sources, turns):
    """Find receipts in their original native turn, including unresolved effects."""
    times = [turn['time'] for turn in turns]
    positions = {turn['attempt']: index for index, turn in enumerate(turns)}
    receipts, posts = defaultdict(list), {}
    for source in sources.values():
        payload = source['payload']
        if source['kind'] == 'observation' and payload.get('after_receipt'):
            posts.setdefault(payload['after_receipt'], source)
        if source['kind'] != 'receipt':
            continue
        index = bisect_right(times, source['wall_time']) - 1
        if index >= 0:
            bound = positions.get(payload.get('call_id')) == index
            receipts[index].append((source, bound))
    return receipts, posts


def _short(identifier):
    return identifier.rsplit(':', 1)[-1]


def _motion_row(effect, posts, records):
    receipt = effect['id']
    row = [_short(receipt), effect['payload']['executed_actions']]
    post = posts.get(receipt)
    if post is None or post['sequence'] <= effect['sequence']:
        return row
    first = next((note for note in records.get(receipt, {}).get('actor_words', ())
                  if note['observation'] == post['id']), None)
    if first is not None:
        row.extend((_short(post['id']), first['native_attempt'], first['words']))
    else:
        row.append(_short(post['id']))
    return row


def _window(start, turns, receipts, posts, records, refusals, sources):
    original = turns[start]
    base = original['position']
    rows, actions = [], 0
    for index in range(start, min(start + MAX_FOLLOWING_TURNS + 1, len(turns))):
        turn = turns[index]
        if (turn['session'] != original['session'] or turn['position'] != base + (index - start)
                or turn['tool'] in ('finish_task', 'stop_task', 'give_up')):
            break
        rejected = refusals.get(turn['attempt'])
        if rejected:
            rows.append([[_short(event) for event in rejected], 0])
        for effect, bound in receipts.get(index, ()):
            payload = effect['payload']
            if payload.get('unknown_command') is not None or payload.get('execution') == 'outcome_unknown':
                return rows
            count = payload.get('executed_actions')
            if type(count) is int and count == 0:
                continue
            if not bound or verified_motion(sources, effect, turn) is None:
                return rows
            rows.append(_motion_row(effect, posts, records))
            actions += 1
            if actions == MAX_EXECUTED_RECEIPTS:
                return rows
    return rows


def attach_continuations(sources, turns, records, delivered_feedback):
    """Store ordered witness rows for each exact authored native attempt."""
    times = [turn['time'] for turn in turns]
    if times != sorted(set(times)):
        return
    receipts, posts = _receipt_events(sources, turns)
    start = {turn['attempt']: index for index, turn in enumerate(turns)}
    refusals = defaultdict(list)
    for events in delivered_feedback.values():
        for _, _, row in events:
            refusals[row['planning_attempt']].append(row['event'])
    for record in records.values():
        continuations = {}
        for note in record['actor_words']:
            attempt = note['native_attempt']
            rows = _window(start[attempt], turns, receipts, posts, records, refusals, sources)
            if rows:
                continuations[attempt] = {'columns': list(COLUMNS), 'motions': rows, 'later': 'unshown'}
        if continuations:
            record['continuations'] = continuations
