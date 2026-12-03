"""Lossless public navigation, with no raw/RGB or write permission."""
from __future__ import annotations

import copy
import json

BUDGET_BYTES = 12288
FORMAT = 'interval_catalog/1'
COLUMNS = ['sequence','before','receipt','post','execution','executed_actions','intent']
ROW_RULES = ('Array rows follow columns: id fields are suffixes after id_prefix and measurement_refs is []. '
    'Intent {ref:s} points to the omitted long intent at id_prefix+s. '
    'Object rows are unchanged full-id navigation intervals. Neither format grants evidence permission.')


def size(value):
    return len(json.dumps(value,ensure_ascii=False).encode())


def fit_initial_page(page, packet, *, limit_bytes):
    """Fit a prefix of an existing navigation page without advancing past unread rows."""
    if page is None or page['after'] != 0 or page['next_after'] is None:
        return None
    intervals = page['intervals']
    for count in range(len(intervals), 0, -1):
        if count == len(intervals):
            candidate = page
        else:
            visible = intervals[:count]
            cursor = expand(visible[-1], page['id_prefix'])['sequence']
            candidate = {
                **page, 'intervals': visible, 'next_after': cursor,
                'processed': [sequence for sequence in page['processed'] if sequence <= cursor],
            }
        if size({**packet, 'interval_catalog_page': candidate}) <= limit_bytes:
            return candidate
    return None


def expand(row, prefix):
    if isinstance(row,dict):return copy.deepcopy(row)
    sequence,before,receipt,post,execution,actions,intent=row
    return {'sequence':sequence,'before':prefix+before,'receipt':prefix+receipt,'post':prefix+post,
        'execution':execution,'executed_actions':actions,'measurement_refs':[],
        'intent':{'ref':prefix+intent['ref'],'omitted_long_intention':True}
            if isinstance(intent,dict) else intent}


def encode(record, prefix):
    def cut(value):
        return value[len(prefix):] if isinstance(value,str) and value.startswith(prefix) else None
    intent=copy.deepcopy(record.get('intent',''))
    if isinstance(intent,dict):intent={'ref':cut(intent.get('ref'))}
    row=[record.get('sequence'),cut(record.get('before')),cut(record.get('receipt')),
        cut(record.get('post')),record.get('execution'),record.get('executed_actions'),intent]
    try:lossless=not record.get('measurement_refs') and expand(row,prefix)==record
    except (KeyError,TypeError,ValueError):lossless=False
    return row if lossless else copy.deepcopy(record)
