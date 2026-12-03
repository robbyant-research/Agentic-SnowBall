"""Read handles identify one public receipt when their identity is established."""

import unittest

from snowball.experience.witness_access import _grants_receipt, _resolve_receipt, _source_page_receipts


class PublicWitnessReceiptsTest(unittest.TestCase):
    def setUp(self):
        self.receipt = 'source_a:e000003'
        self.second = 'source_a:e000007'
        self.index = {
            'members': {self.receipt: {}, self.second: {}},
            'stages': {
                'sole': {'source': 'source_a', 'first_receipt': self.receipt, 'members': [self.receipt]},
                'group': {'source': 'source_a', 'first_receipt': self.receipt,
                          'members': [self.receipt, self.second]},
            },
        }
        self.page = {'source': 'source_a', 'mode': 'directory',
                     'entries': [{'stage': 'sole', 'receipt': 'e000003'}]}

    def test_full_page_and_directory_bind_only_the_named_receipt(self):
        for mode in ('directory', 'chronological'):
            with self.subTest(mode=mode):
                page = {**self.page, 'mode': mode}
                offer = {'stage_ids': ['sole'], 'mode': mode,
                         'named_receipts': _source_page_receipts(self.index, page)}
                offers = [('actor_source_view_offer', None, offer)]
                self.assertEqual(_resolve_receipt(self.index, 'sole', offers), self.receipt)
                self.assertEqual(_resolve_receipt(self.index, self.receipt, offers), self.receipt)
                self.assertTrue(_grants_receipt(self.index, self.receipt, 'actor_source_view_offer', offer))
                self.assertFalse(_grants_receipt(self.index, self.second, 'actor_source_view_offer', offer))

    def test_unoffered_and_ambiguous_stage_handles_are_rejected(self):
        with self.assertRaises(ValueError):
            _resolve_receipt(self.index, 'sole', [])
        offers = [('actor_archive_stage_offer', None, {'stage_id': 'group'})]
        with self.assertRaises(ValueError):
            _resolve_receipt(self.index, 'group', offers)

    def test_page_must_name_its_exact_registered_public_receipt(self):
        changed = {**self.page, 'entries': [{'stage': 'sole', 'receipt': 'e000007'}]}
        with self.assertRaises(ValueError):
            _source_page_receipts(self.index, changed)
        with self.assertRaises(ValueError):
            _source_page_receipts(self.index, {**self.page, 'source': 'source_b'})
