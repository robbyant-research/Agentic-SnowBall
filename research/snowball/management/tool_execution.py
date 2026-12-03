"""Execute manager tool requests against their established read frontier."""

from .. import episode_index


def read_trajectory(manager, arguments):
    if (
        set(arguments) - {'run', 'after', 'through', 'include_processed', 'lead', 'directory'}
        or type(arguments.get('include_processed', False)) is not bool
    ):
        raise ValueError(
            'Use run, after, optional through, lead/directory and boolean include_processed'
        )
    if 'directory' in arguments:
        # Native tool calls can fill unused optional fields with their empty defaults.
        if arguments.get('lead', '') != '' or arguments.get('include_processed', False):
            raise ValueError('Directory and interaction/lead reads are separate')
        run = arguments['run']
        end = arguments.get('through', manager.frontier.get(run, -1))
        if (
            run not in manager.frontier
            or type(arguments['after']) is not int
            or type(end) is not int
            or not 0 <= arguments['after'] <= end <= manager.frontier[run]
        ):
            raise ValueError('Directory bounds must lie within the request frontier')
        if manager.purpose == 'prepare' and run == manager.session.episode:
            raise ValueError('Preparation reads historical episodes only')
        if arguments['directory'] == 'process':
            return manager._process_timeline(run, arguments['after'], end)
        return episode_index.directory(
            manager.session.store,
            run,
            arguments['after'],
            end,
            arguments['directory'],
            perception=manager.session.perception,
        )

    result = None
    if manager.ended_learn and 'lead' not in arguments:
        result = manager._catalog(
            arguments['run'],
            arguments['after'],
            through=arguments.get('through'),
            unprocessed=not arguments.get('include_processed', False),
        )
    if result is None:
        result = manager._intervals(
            arguments['run'],
            arguments['after'],
            through=arguments.get('through'),
            unprocessed=not arguments.get('include_processed', False),
        )
    if 'lead' in arguments:
        from ..leads import read

        result['learning_lead'] = read(
            manager.session.store, arguments['run'], arguments['lead'], manager.frontier
        )
    return result


def execute(manager, name, arguments, *, actor_observations):
    """Return the tool result, any attached media, and completion state."""
    if name == 'query_body_history':
        from ..body_index import query

        session = manager.session
        result = query(
            session.store,
            config=session.body_prior['data'] if session.body_prior else {},
            run=session.episode,
            frontier=manager.frontier,
            **arguments,
        )
    elif name == 'search_experience':
        result = manager._search(arguments)
    elif name == 'read_trajectory':
        result = read_trajectory(manager, arguments)
    elif name == 'read_segments':
        result = manager._segments(arguments)
    elif name == 'read_evidence':
        result, media = manager._evidence(arguments)
        return result, media, False
    elif name == 'read_actor_observations' and actor_observations:
        from ..experience.actor_observations import read_archived

        if set(arguments) - {'receipt', 'native_attempt'}:
            raise ValueError('Read one exact receipt and optional original attempt')
        result = read_archived(
            manager.session.store,
            manager.frontier,
            include_continuation=getattr(manager.session, 'actor_continuations', False),
            **arguments,
        )
    elif name == 'publish_materials':
        result, done = manager._publish_groups(arguments)
        return result, [], done
    else:
        raise ValueError('Unknown management tool')
    return result, [], False
