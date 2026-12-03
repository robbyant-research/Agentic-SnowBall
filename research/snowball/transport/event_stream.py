"""Iterate over Server-Sent Events without retaining the response body."""


def event_frames(lines):
    event, data = None, []
    for line in lines:
        if not line:
            if data:
                yield event, '\n'.join(data)
            event, data = None, []
        elif line.startswith('event:'):
            event = line.removeprefix('event:').removeprefix(' ')
        elif line.startswith('data:'):
            data.append(line.removeprefix('data:').removeprefix(' '))
    if data:
        yield event, '\n'.join(data)
