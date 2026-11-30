"""Synthetic receipts only. Never use these fixtures as training data."""
import hashlib
import json
import multiprocessing
import struct
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import orjson
import zstandard
import speed_profile_receive as receiver
from scripts.rnad import shared_league_contract as contract
from test.rnad_shared_league_contract_test import event, manifest, payload


def produce(mutation=None):
    man = manifest()
    records = payload(man, 0)['matches'][:8]
    plan = dict(runId='synthetic', runAttempt='1', manifestSHA=contract.canonical_hash(man))
    packet = dict(actor=0, rows=[])
    bodies, fields = [], []
    for i, record in enumerate(records):
        record.update(rounds=4, action_counts=[4, 0], score=[4, 0])
        record['events'] = []
        audit_rows = []

        def add(**row):
            audit_rows.append(dict(sequence=len(audit_rows)+1, **row))

        for rnd in range(1, 5):
            add(kind='round-start', round=rnd, score=[rnd-1, 0])
            add(kind='battle-start', round=rnd)
            for seat, phase in [(0, 'draft'), (1, 'draft'), (0, 'selection'), (1, 'selection'), (0, 'battle')]:
                ordinal = len(record['events'])
                accepted = event(seat, phase, terminal=rnd==4 and phase=='battle')
                record['events'].append(accepted)
                details = dict(candidateCount=1, draftTopCandidates=[dict(index=0, action='synthetic', probability=1.0)]) if phase=='draft' else {}
                add(kind='accepted', actionOrdinal=ordinal, seat=seat, stage=phase, action='synthetic', **details)
            add(kind='round-end', round=rnd, winner=0, score=[rnd, 0])
        audit = dict(schema='rnad-league-game-audit-v2', auditSha=man['source_sha'], generation=1,
                     actorId=0, role='self', runId='synthetic', runAttempt=1, rows=audit_rows)
        for left, right in [('matchId','match_id'), ('sourceSha','source_sha'), ('engineSha','engine_sha'),
                            ('modelSha','main_sha256'), ('magnetSha','magnet_sha256'), ('opponentSha','opponent_sha256'),
                            ('learnerSeat','learner_seat'), ('seed','seed'), ('winner','winner'), ('score','score'), ('rounds','rounds')]:
            audit[left] = record[right]
        audit['coverage'] = dict(seen=len(audit_rows), recorded=len(audit_rows), dropped=0,
                                 accepted=len(record['events']), omittedDraftCandidates=0)
        if i==0 and mutation:
            if mutation=='actor-value': record['events'][0]['predicted_value']=2
            if mutation=='actor-policy-support': record['events'][4]['policy_pi']=[1.0,0.0]
            if mutation=='actor-magnet-support': record['events'][4]['magnet_pi']=[1.0,0.0]
            if mutation=='actor-behavior-mixture': record['events'][4]['behavior_prob']=0.7
            if mutation=='actor-magnet-log': record['events'][4]['magnet_log_prob']=0.0
            if mutation=='audit-sequence': audit_rows[1]['sequence']=1
            if mutation=='audit-provenance': audit['matchId']='PRIVATE_MARKER'
        name=record['match_id']+'.json.gz'
        packet['rows'].append(dict(name=name))
        for typ,data in [('accepted',record),('audit',audit)]:
            b=orjson.dumps(data)
            bodies.append(b)
            fields.append([name,typ,len(b),hashlib.sha256(b).hexdigest()])
    header=orjson.dumps(dict(task='opaque-task',fields=fields))
    raw=b'GLR1'+struct.pack('>I',len(header))+header+b''.join(bodies)
    packed=zstandard.ZstdCompressor().compress(raw)
    receipt=orjson.dumps(dict(schema='g423-portable-receipt-v1',task='opaque-task',
                              rawBytes=len(raw),rawSHA=receiver.digest(raw),
                              encodedBytes=len(packed),encodedSHA=receiver.digest(packed)))
    return 'opaque-task', packet, man, plan, receipt, packed


def spawned_result(folder):
    logged = StringIO()
    with redirect_stdout(logged):
        try:
            receiver.verify_packet(*produce('audit-provenance'), Path(folder))
        except ValueError:
            return logged.getvalue()
    raise AssertionError('Expected pinned audit verification to reject')


class ReceiptDiagnostic(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder=Path(folder.name)
        (self.folder/'matches').mkdir()

    def test_success_preserves_exact_output_and_no_diagnostic(self):
        log=StringIO()
        other=self.folder/'original'
        (other/'matches').mkdir(parents=True)
        args=produce()
        expected=receiver._verify_packet(*args,other)
        with redirect_stdout(log):
            observed=receiver.verify_packet(*args,self.folder)
        self.assertEqual(expected,observed)
        self.assertEqual(len(observed),8)
        self.assertEqual(log.getvalue(),'')
        for x in (self.folder/'matches').iterdir():
            self.assertEqual(x.read_bytes(), (other/'matches'/x.name).read_bytes())

    def _rejects(self, mutation, label, frame):
        log=StringIO()
        with redirect_stdout(log), self.assertRaises(ValueError):
            receiver.verify_packet(*produce(mutation), self.folder)
        out=log.getvalue()
        self.assertIn(f'Packet verifier diagnostic: {label}.', out)
        self.assertRegex(out,frame+r':\d+')
        self.assertNotIn('opaque-task',out)
        self.assertNotIn('PRIVATE_MARKER',out)
        self.assertEqual(list((self.folder/'matches').iterdir()),[])

    def test_real_actor_value_guard(self): self._rejects('actor-value','actor-value','speed_profile_receive.py')
    def test_actor_policy_support(self): self._rejects('actor-policy-support','actor-policy-support','speed_profile_receive.py')
    def test_actor_magnet_support(self): self._rejects('actor-magnet-support','actor-magnet-support','speed_profile_receive.py')
    def test_actor_behavior_mixture(self): self._rejects('actor-behavior-mixture','actor-behavior-mixture','speed_profile_receive.py')
    def test_actor_magnet_log(self): self._rejects('actor-magnet-log','actor-magnet-log','speed_profile_receive.py')
    def test_real_audit_sequence_guard(self): self._rejects('audit-sequence','audit-sequence','pack_league_battle_audit.py')
    def test_real_audit_provenance_guard(self): self._rejects('audit-provenance','audit-provenance','pack_league_battle_audit.py')

    def test_unknown_value_error_never_logs_the_raw_message(self):
        log=StringIO()
        with patch.object(receiver,'_verify_packet',side_effect=ValueError('PRIVATE_MARKER')):
            with redirect_stdout(log), self.assertRaises(ValueError):
                receiver.verify_packet(*produce(), self.folder)
        self.assertIn('unclassified-value',log.getvalue())
        self.assertNotIn('PRIVATE_MARKER',log.getvalue())

    def test_spawned_worker_locally_retains_sanitized_diagnostic(self):
        with ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn')) as pool:
            out=pool.submit(spawned_result,str(self.folder)).result(timeout=30)
        self.assertIn('audit-provenance',out)
        self.assertNotIn('PRIVATE_MARKER',out)


if __name__=='__main__':
    unittest.main()
