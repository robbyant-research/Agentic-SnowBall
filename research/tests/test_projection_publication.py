"""Storage admission validates exact projections without poisoning rolled-back versions."""
from pathlib import Path
import json
import unittest

import test_promotion as p
from test_vector_index import Encoder
from snowball import hybrid,library
from snowball.embeddings import EmbeddingError,ProjectionInfrastructureError,VectorIndex


class PublicationProjection(unittest.TestCase):
    setUp=p.PromotionTests.setUp
    tearDown=p.PromotionTests.tearDown
    observation=p.PromotionTests.observation
    add_body_case=p.PromotionTests.add_body_case
    op=p.PromotionTests.op
    canonical_ref=p.PromotionTests.canonical_ref

    def index(self,encoder=None):
        index=VectorIndex(Path(self.temp.name)/'derived.sqlite',line_id='projection-test',
            profile='rgb_only',encoder=encoder or Encoder())
        self.addCleanup(index.close);return index
    def publish(self,op,cases,index=None,known=None):
        return library.publish_knowledge(self.store,op,allowed=set(),
            visible_cases={c['claim_id']:c['revision'] for c in cases},visible_knowledge=known or {},
            dependencies=self.deps,frontier=self.session.source_frontier(),
            projection_validator=(lambda text:index.prewarm_projection(text,schema=hybrid.SCHEMA)) if index else None)
    def text(self,result):
        return hybrid.index_text(self.store.db.execute('SELECT * FROM reusable_knowledge WHERE revision=?',
            (result['revision'],)).fetchone())

    def test_exact_limit_rejection_rolls_back_storage_and_version_binding(self):
        class TooLong(Encoder):
            def encode(self,items):raise EmbeddingError('Text exceeds encoder token limit: '+items[0]['key'],worker_error='ValueError')
        case=self.add_body_case();idx=self.index(TooLong())
        with self.assertRaisesRegex(ValueError,'field_bytes=.*preserving material conditions'):
            self.publish(self.op([self.canonical_ref(case)],unknowns=['边界'*1000]),[case],idx)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM reusable_knowledge').fetchone()[0],0)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM knowledge_contract_basis').fetchone()[0],0)
        self.assertEqual(idx.db.execute('SELECT COUNT(*) FROM document_versions').fetchone()[0],0)

    def test_long_encodable_content_is_accepted_and_startup_reuses_the_content_cache(self):
        case=self.add_body_case();idx=self.index();unknown=['边界'*1000]
        k=self.publish(self.op([self.canonical_ref(case)],unknowns=unknown),[case],idx)
        self.assertEqual(json.loads(self.store.db.execute('SELECT unknowns FROM reusable_knowledge').fetchone()[0]),unknown)
        self.assertEqual(idx.db.execute('SELECT COUNT(*) FROM document_versions').fetchone()[0],0)
        _,_,stats=idx.prepare({(k['id'],k['revision']):self.text(k)},schema=hybrid.SCHEMA)
        self.assertEqual(stats['encoded_texts'],0)

    def test_infrastructure_failure_is_not_a_rewrite_request(self):
        class Broken(Encoder):
            def encode(self,items):raise EmbeddingError('Local embedding worker unavailable')
        case=self.add_body_case();idx=self.index(Broken())
        with self.assertRaisesRegex(ProjectionInfrastructureError,'do not shorten or rewrite'):
            self.publish(self.op([self.canonical_ref(case)]),[case],idx)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM reusable_knowledge').fetchone()[0],0)

    def test_rollback_leaves_no_document_version_and_unchanged_append_needs_no_encoding(self):
        first=self.add_body_case();second=self.add_body_case(text='Another scoped source.')
        idx=self.index();ref=self.canonical_ref(first);op=self.op([ref])
        a=self.publish(op,[first],idx);self.store.db.rollback()
        b=self.publish({**op,'text':'A different narrow candidate after rollback.'},[first],idx)
        self.assertEqual(a['revision'],b['revision'])
        self.assertEqual(idx.db.execute('SELECT COUNT(*) FROM document_versions').fetchone()[0],0)
        _,_,stats=idx.prepare({(b['id'],b['revision']):self.text(b)},schema=hybrid.SCHEMA)
        self.assertEqual(stats['encoded_texts'],0)
        calls=len(idx.encoder.calls)
        self.publish({'op':'append_refs','id':b['id'],'refs':[self.canonical_ref(second,'related')]},
            [first,second],idx,known={b['id']:b['revision']})
        self.assertEqual(len(idx.encoder.calls),calls)

    def test_direct_large_write_requires_exact_validation_and_is_atomic(self):
        case=self.add_body_case()
        with self.assertRaisesRegex(ValueError,'requires_exact_validator'):
            self.publish(self.op([self.canonical_ref(case)],unknowns=['未确定'*4000]),[case])
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM reusable_knowledge').fetchone()[0],0)

    def test_authority_content_identity_disambiguates_forks_but_still_guards_projection_drift(self):
        idx=self.index();key=('existing',2)
        first={key:'a'*64};second={key:'b'*64}
        idx.rank('rotate',{key:'rotate'},schema='fixed',identities=first)
        idx.rank('rotate',{key:'release'},schema='fixed',identities=second)
        with self.assertRaisesRegex(EmbeddingError,'Immutable document'):
            idx.rank('rotate',{key:'release'},schema='fixed',identities=first)
        _,stats=idx.rank('rotate',{key:'release'},schema='fixed',identities=second)
        self.assertEqual(stats['encoded_texts'],0)
        with self.assertRaisesRegex(EmbeddingError,'authority row identity'):
            idx.rank('rotate',{key:'release'},schema='fixed',identities={})

    def test_prewarmed_content_is_still_checked_for_corruption(self):
        idx=self.index();idx.prewarm_projection('rotate',schema='fixed')
        with idx.db:idx.db.execute('UPDATE retrieval_vectors SET vector=?',(bytes(8),))
        with self.assertRaisesRegex(ProjectionInfrastructureError,'Corrupt derived vector'):
            idx.prewarm_projection('rotate',schema='fixed')


if __name__=='__main__':unittest.main()
