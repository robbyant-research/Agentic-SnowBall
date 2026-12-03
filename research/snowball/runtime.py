"""Explicit experiment resources and exact task/layout selection."""
from pathlib import Path
import hashlib
import json


def configuration(protocol):
    runtime=protocol['runtime']
    if set(runtime)!={'root','server_port','gpu'}:raise ValueError('runtime requires root, server_port and gpu')
    root=Path(runtime['root'])
    if not root.is_absolute():raise ValueError('Runtime root must be absolute')
    port,gpu=runtime['server_port'],runtime['gpu']
    if type(port) is not int or not 1024<=port<=65535:raise ValueError('Explicit unprivileged server port required')
    if type(gpu) is not int or gpu<0:raise ValueError('Explicit nonnegative GPU ordinal required')
    return root,port,gpu


def model_options(protocol):
    """Resolve the memory flag and role-specific requested tiers before episode work."""
    from .transport.providers import model_settings

    learning = protocol.get('decision_learning', False)
    if type(learning) is not bool:
        raise ValueError('decision_learning must be a boolean')
    if protocol.get('screen_direction_camera') is not None:
        from .perception import select, validate_screen_direction_camera

        validate_screen_direction_camera(select(protocol['perception_profile']), protocol['screen_direction_camera'])
    settings = model_settings(protocol)
    return learning, {role: value.tier for role, value in settings.items()}


def select(layouts,task,layout):
    matches=[row for row in layouts['tasks'] if (row['task'],row['layout'])==(task,layout)]
    if len(matches)!=1:raise ValueError('Task/layout must identify one frozen experiment entry')
    return matches[0]


def resolved_episode_contract(protocol, entry):
    """Carry an already approved public clarification into this exact entry."""
    row=protocol.get('episode_contract_clarifications',{}).get(str(entry['order']))
    if row is None:return None
    if (row['task'],row['layout'])!=(entry['task'],entry['layout']):
        raise ValueError('Approved clarification does not match this frozen task/layout')
    path=Path(row['path']);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['sha256']:
        raise ValueError('Approved clarification source changed')
    payload=json.loads(raw)
    if not isinstance(payload['answer'],str) or not payload['answer'].strip():
        raise ValueError('Approved public clarification answer is required')
    return {'path':str(path),'sha256':row['sha256'],'data':payload}


def retain_call_accounting(protocol, entry, destination, budgets):
    """Archive prior calls after an authorized protocol restart, never their SID.

    Only metering files are copied. Codex clients still start with no session or
    messages. Original attempt UUIDs and cumulative budgets must agree exactly.
    """
    row=protocol.get('episode_accounting_history',{}).get(str(entry['order']))
    if row is None:return None
    path=Path(row['path']);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['sha256']:
        raise ValueError('Prior accounting manifest changed')
    history=json.loads(raw)
    if (history['task'],history['layout'])!=(entry['task'],entry['layout']):
        raise ValueError('Prior accounting belongs to another task/layout')
    source=Path(history['source_run']);destination=Path(destination)
    allowed_names={'invocation.json','events.jsonl','native_rollout.jsonl'}
    for name,digest in history['files'].items():
        relative=Path(name)
        parts=relative.parts
        role_parts=parts[1:] if parts and parts[0]=='management' else parts
        if ('..' in parts or relative.is_absolute() or not (
                role_parts==('cli_calls.jsonl',) or role_parts==('model_switches.jsonl',) or
                len(role_parts)==3 and role_parts[0]=='cli' and role_parts[2] in allowed_names)):
            raise ValueError('Not a permitted accounting artifact')
        data=(source/relative).read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Prior call artifact changed')
        target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as out:out.write(data)
    from .native_usage import summarize_role
    from .budget import CallBudget
    for role,subdir,budget in (('primary','',budgets['primary']),('manager','management',budgets['manager'])):
        meter=summarize_role(destination/subdir)
        if meter!=history['meters'][role] or meter['outcome_unknown']:
            raise ValueError('Prior metering does not match its sealed history')
        if budget.view()['used']!=meter['cli_invocations']:
            raise ValueError('Cumulative allowance differs from prior call history')
        attempts={json.loads(line)['attempt_id'] for line in (destination/subdir/'cli_calls.jsonl').read_text().splitlines()}
        reserved={json.loads(line)['attempt'] for line in budget.path.read_text().splitlines()}
        if attempts!=reserved:raise ValueError('Prior attempt identities differ from durable allowance')
    return {'path':str(path),'sha256':row['sha256'],'source_run':str(source),
            'mode':'accounting_only_new_native_sessions_no_messages_resumed'}


def episode_memory_input(protocol, entry, predecessor):
    """An explicit authorized interruption checkpoint, bound to its predecessor."""
    row=protocol.get('episode_input_checkpoints',{}).get(str(entry['order']))
    if row is None:return Path(predecessor)
    from .snapshots import sha256_file
    if ((row['task'],row['layout'])!=(entry['task'],entry['layout']) or
            row['predecessor_sha256']!=sha256_file(predecessor)):
        raise ValueError('Interruption checkpoint does not belong to this entry/predecessor')
    snapshot=Path(row['path'])
    manifest=json.loads(snapshot.with_suffix('.manifest.json').read_text())
    if not snapshot.is_absolute() or sha256_file(snapshot)!=row['sha256'] or manifest['sha256']!=row['sha256']:
        raise ValueError('Interruption checkpoint changed')
    return snapshot


def call_limits(protocol, entry=None):
    limits={role:protocol[role]['calls_per_episode'] for role in ('primary','manager')}
    if any(type(value) is not int or value<1 for value in limits.values()):
        raise ValueError('Explicit positive integer limits for both model roles required')
    if entry is None:
        return limits
    restart = protocol.get('episode_restarts', {}).get(str(entry['order']), {})
    debit = restart.get('prior_budget_debit')
    if debit is None:
        return limits
    if (restart.get('previous_global_episode') != protocol.get('prior_episodes', 0) + entry['order']
            or restart.get('layout') != entry['layout'] or set(debit) != set(limits)
            or any(type(n) is not int or not 0 <= n < limits[role] for role, n in debit.items())):
        raise ValueError('Recovery budget debit does not match the frozen episode allowance')
    return {role: limit - debit[role] for role, limit in limits.items()}


def validate_history_lineage(store, protocol):
    """Keep explicitly guided development history outside free-choice branches."""
    guided = protocol.get('human_action_guidance') is True
    directive = protocol.get('development', {}).get('actor_directive')
    if directive and (protocol.get('validation_kind') != 'development_deployment' or not guided):
        raise ValueError('An operator action directive requires a guided development protocol')
    if not guided and store.db.execute(
            "SELECT 1 FROM evidence WHERE kind='development_operator_instruction' LIMIT 1").fetchone():
        raise ValueError('Guided development history cannot seed a free-choice branch')
