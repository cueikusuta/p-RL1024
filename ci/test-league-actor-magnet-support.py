"""Exercise binary64 reference support against the pinned actor/verifier/target."""
import json
import math
from pathlib import Path
import subprocess
import unittest
import orjson
import torch

import league_probability_precision as precision
from scripts.rnad.two_player import rnad_targets
from scripts.rnad.shared_league_contract import _verify_events
from test.rnad_shared_league_contract_test import event


class MagnetSupport(unittest.TestCase):
    def test_actor_serialized_reference_passes_unmodified_frozen_verifier(self):
        module=Path(__file__).with_name('league-actor-magnet.mjs').resolve().as_uri()
        script = """
import assert from 'node:assert/strict';
import {softmaxRnad} from './scripts/rnad/infer.mjs';
import {preserveLegalSupport} from %s;
const ordinary=softmaxRnad([0,-1,-74]);
assert.equal(ordinary,preserveLegalSupport(ordinary));
const raw=softmaxRnad([0,-1000]), mp=preserveLegalSupport(raw);
assert.deepEqual(raw,[1,0]); assert.deepEqual(mp,[1,Number.MIN_VALUE]);
const invalid=[NaN,0]; assert.equal(invalid,preserveLegalSupport(invalid));
const negative=[1,-1,0]; assert.equal(negative,preserveLegalSupport(negative));
console.log(JSON.stringify({raw,mp,taken:Math.log(mp[0])}));
""" % json.dumps(module)
        out=orjson.loads(subprocess.check_output(['node','--input-type=module','-e',script]))
        accepted=event(0,'battle',terminal=True)
        history=[event(0,'draft'),event(1,'draft'),event(0,'selection'),event(1,'selection'),accepted]
        row=dict(events=history,rounds=1,winner=0,action_counts=[1,0])
        accepted.update(magnet_pi=out['raw'],magnet_log_prob=out['taken'])
        with self.assertRaisesRegex(ValueError,'Illegal Actor behavior'):
            _verify_events(row)
        accepted.update(magnet_pi=out['mp'])
        _verify_events(row)
        self.assertEqual(out['mp'],precision.replay_policy(torch.tensor([0.,-1000.])).tolist())

    def test_representation_at_limit_without_weakening_positive_guard(self):
        a=torch.tensor([0.,-1000.])
        self.assertEqual(torch.softmax(a,-1,dtype=torch.float64).tolist(),[1.,0.])
        adjusted=precision.replay_policy(a)
        self.assertTrue(torch.all(adjusted>0))
        self.assertEqual(float(adjusted.sum()),1.)
        invalid=precision.replay_policy(torch.tensor([float('nan'),0.]))
        self.assertTrue(torch.isnan(invalid).any())
        moderate=torch.tensor([0.,-150.])
        self.assertTrue(torch.equal(precision.replay_policy(moderate),torch.softmax(moderate,-1,dtype=torch.float64)))

    def test_actor_sampling_mixture_unchanged_when_policy_support_is_preserved(self):
        module=Path(__file__).with_name('league-actor-magnet.mjs').resolve().as_uri()
        script = """
import assert from 'node:assert/strict';
import {softmaxRnad} from './scripts/rnad/infer.mjs';
import {preserveLegalSupport} from %s;
for (let n=2;n<=100;n++) {
  const logits=Array.from({length:n}, (_,i)=>i%%3===0 ? -1000-i : -i/10);
  const raw=softmaxRnad(logits), fixed=preserveLegalSupport(raw);
  const explore=p=>p.map(x=>(1-.02)*x+.02/n);
  assert.deepEqual(explore(raw),explore(fixed));
  assert.ok(fixed.every(p=>p>0));
}
const raw=softmaxRnad([0,-1000]), fixed=preserveLegalSupport(raw);
console.log(JSON.stringify({raw,fixed,behavior:(1-.02)*fixed[0]+.02/2}));
""" % json.dumps(module)
        out=orjson.loads(subprocess.check_output(['node','--input-type=module','-e',script]))
        accepted=event(0,'battle',terminal=True)
        history=[event(0,'draft'),event(1,'draft'),event(0,'selection'),event(1,'selection'),accepted]
        row=dict(events=history,rounds=1,winner=0,action_counts=[1,0])
        accepted.update(policy_pi=out['raw'],behavior_prob=out['behavior'])
        with self.assertRaisesRegex(ValueError,'Illegal Actor behavior'):
            _verify_events(row)
        accepted.update(policy_pi=out['fixed'])
        _verify_events(row)
        self.assertEqual(out['fixed'],precision.replay_policy(torch.tensor([0.,-1000.])).tolist())

    def test_rnad_overflows_division_only_in_extreme_case(self):
        smallest=float.fromhex('0x0.0000000000001p-1022')
        ordinary=torch.tensor([0.5,0.5],dtype=torch.float64)
        magnet=torch.tensor([1.,smallest],dtype=torch.float64)
        row=dict(actor=0,pi=ordinary,magnet=magnet,action_index=0,
                 reward=[1,-1],behavior_prob=.5,value=0.)
        with self.assertRaisesRegex(ValueError,'Nonfinite two-player R-NaD target'):
            rnad_targets([row])
        actual=precision._targets_with_stable_logratio(rnad_targets)([row])
        self.assertTrue(torch.isfinite(actual[0]['q_targets']).all())
        self.assertAlmostEqual(float(actual[0]['q_targets'][1]),-0.2*(math.log(.5)-math.log(smallest)),places=4)
        row['magnet']=torch.tensor([.6,.4],dtype=torch.float64)
        new=precision._targets_with_stable_logratio(rnad_targets)([row])[0]
        old=rnad_targets([row])[0]
        self.assertTrue(torch.equal(new.pop('q_targets'),old.pop('q_targets')))
        self.assertEqual(new,old)


if __name__=='__main__':
    unittest.main()
