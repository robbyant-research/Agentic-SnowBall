"""Terminal-only prompts refined through Astra/Claude and source validation."""
TERMINAL_QUESTION = "Consolidate this ended episode from registered public evidence before private evaluation. A completion claim or resource boundary says why execution stopped; neither certifies success. Record reusable process experience about how grasp regions and tool-relative geometry enabled or limited transport, contact interaction, release or recovery. Include observed capabilities, counterexamples and their conditions. Keep unread gaps and unknowns explicit. Do not infer evaluation outcomes, untried preferences or future EEF targets. There is no case or K quota."

_TERMINAL_SCOPE = (
    'Ended-episode consolidation. When interval_catalog is in this request it lists every receipt interval of '
    'this episode; '
)

_COMPLETE_CATALOG = (
    'otherwise use read_trajectory without directory, run=this episode, after=0 and include_processed=true, '
    'following next_after until null. '
)

_PAGED_CATALOG = (
    'interval_catalog_page contains the first page. Use read_trajectory without directory for the remaining rows,'
    ' with the page run, through and include_processed, and after set to next_after. Continue until next_after is'
    ' null. When neither catalog is present, start at after=0 with include_processed=true. '
)

_TERMINAL_EVIDENCE = (
    'Lead requests and oversized rows retain legacy full-id interval pages. Array rows abbreviate ids: pass '
    'id_prefix + suffix to read_evidence. Intents and execution fields are actor/controller navigation, not '
    'evidence; process windows are mechanical groupings, not task stages. Scan the whole sequence first, then '
    'choose the relations that would change a later decision, for example how the grasp region and tool-relative '
    'geometry enabled or limited later transport, interaction or release. Do not open a topic for each interval '
    'or retry. For each relation you write, read the witnesses that test it. Read a retry, abort, regrasp or '
    'failed interval only when it could materially qualify that relation; if none exists, do not invent one. '
    'Publishing one group does not settle a relation while available unread evidence could still qualify it. '
    'Quantities no registered channel records, such as contact force or sound, are unknowns, not reasons for more'
    ' reads. Apparent contact, gaps, relative pose and tool offsets are not in that class: when one bears on a '
    'written claim, read the available view that could decide it or give a bounded or relative estimate from read'
    ' RGB and public robot geometry; any part left unresolved is an unread gap or a stated estimate limit, not '
    'unobservable. Reuse complete records already supplied while their exact qualifications remain available; '
    'reread the requested view if those qualifications are no longer available after compaction; search knowledge'
    ' or cases only for a specific comparison that could change whether you append, revise or add, and treat a '
    'retrieval as a candidate, not proof of relevance. complete=false commits validated independent groups and '
    'continues this request with unchanged permissions and allowance; unpublished material is lost when the '
    'request ends. Publish complete=true, with empty groups if nothing remains, once each chosen relation is '
    'supported or written with its unresolved boundary. The allowance is a ceiling, not a target; the last call '
    'must be complete=true.'
)

TERMINAL_LEARN_INSTRUCTIONS = _TERMINAL_SCOPE + _COMPLETE_CATALOG + _TERMINAL_EVIDENCE
TERMINAL_PAGED_LEARN_INSTRUCTIONS = _TERMINAL_SCOPE + _PAGED_CATALOG + _TERMINAL_EVIDENCE

TERMINAL_CONTINUATION_INSTRUCTIONS = 'Committed groups are stored; do not resend them. Repair any rejected group first at the returned version. If later evidence qualifies or contradicts a committed record, revise it or append refs at the returned version under the same permissions, keeping the counterexample. Read further only for a chosen relation that is still unsupported or that an unread interval or view could materially change. Otherwise publish complete=true, with empty groups if nothing remains. The last call must be complete=true.'

