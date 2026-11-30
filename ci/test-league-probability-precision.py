"""Synthetic regression; no model training, checkpoints, data, or network."""
import math
import types
import unittest

import torch

from league_probability_precision import (install, logged_policy, replay_policy,
    _targets_with_diagnostics)
from scripts.rnad import shared_league_learner as learner
from scripts.rnad.two_player import rnad_targets


def case(pi, magnet):
    return {'actor': 0, 'phase': 'battle', 'pi': pi, 'magnet': magnet,
            'action_index': 0, 'behavior_prob': .99, 'reward': (1, -1), 'value': .4}


class ProbabilityPrecisionTests(unittest.TestCase):
    def test_positive_receipt_lost_in_single_precision(self):
        logged = [1.0, math.exp(-120)]
        old = torch.tensor(logged, dtype=torch.float32)
        self.assertEqual(old[1], 0)
        with self.assertRaisesRegex(ValueError, 'Illegal/missing'):
            rnad_targets([case(old, old)])
        kept = logged_policy(logged)
        self.assertEqual(kept.dtype, torch.float64)
        self.assertGreater(kept[1], 0)
        self.assertTrue(torch.isfinite(rnad_targets([case(kept, kept)])[0]['q_targets']).all())

    def test_positive_learner_softmax_recovers(self):
        logits = torch.tensor([0., -120.], dtype=torch.float32)
        old = torch.softmax(logits, -1)
        self.assertEqual(old[1], 0)
        with self.assertRaisesRegex(ValueError, 'Illegal/missing'):
            rnad_targets([case(old, old)])
        kept = replay_policy(logits)
        self.assertEqual(kept.dtype, torch.float64)
        self.assertGreater(kept[1], 0)
        self.assertTrue(torch.isfinite(rnad_targets([case(kept, kept)])[0]['q_targets']).all())

    def test_ordinary_path_remains_bit_identical_and_float32(self):
        logits = torch.tensor([0., -.3, -3.])
        pi = torch.softmax(logits, -1)
        self.assertEqual(replay_policy(logits).dtype, pi.dtype)
        torch.testing.assert_close(replay_policy(logits), pi, rtol=0, atol=0)
        torch.testing.assert_close(logged_policy(pi.tolist()), pi, rtol=0, atol=0)

    def test_truly_invalid_probability_still_fails(self):
        for bad in (logged_policy([1., 0.]), logged_policy([1.1, -.1]),
                    replay_policy(torch.tensor([0., float('-inf')]))):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, 'Illegal/missing'):
                    rnad_targets([case(bad, bad)])

    def test_exact_pinned_boundary_install_and_fail_closed_on_drift(self):
        module = types.SimpleNamespace(**vars(learner))
        original = module._match_loss
        install(module)
        self.assertIsNot(module._match_loss, original)
        self.assertIs(learner._match_loss, original)
        self.assertIs(module._match_loss.__globals__['league_replay_policy'], replay_policy)
        self.assertSetEqual(set(module._match_loss.__code__.co_varnames), set(original.__code__.co_varnames))
        with self.assertRaisesRegex(RuntimeError, 'Pinned learner probability expressions changed'):
            install(types.SimpleNamespace(_match_loss=self.test_exact_pinned_boundary_install_and_fail_closed_on_drift))


    def test_policy_guard_exposes_only_which_boundary_rejected(self):
        wrapped = _targets_with_diagnostics
        good = torch.tensor([.6,.4], dtype=torch.float64)
        variants = (
            ('replay:shape', case(good, good[:1]), (0,)),
            ('receipt:behavior', {**case(good, good), 'behavior_prob': 2.}, (1,)),
            ('replay:index', {**case(good, good), 'action_index': 9}, (0,)),
            ('replay:policy-support', case(torch.tensor([1.,0.], dtype=torch.float64), good), (0,)),
            ('receipt:magnet-nonfinite', case(good, torch.tensor([float('nan'),.4])), (1,)),
            ('replay:policy-mass', case(torch.tensor([.3,.1]), good), (0,)),
        )
        for category, row, seats in variants:
            with self.subTest(category=category):
                with self.assertRaisesRegex(ValueError, '^policy-boundary:' + category + '$'):
                    wrapped(rnad_targets, [row], seats)

    def test_policy_diagnostic_is_not_applied_to_valid_or_unrelated_results(self):
        pi = torch.tensor([.6,.4], dtype=torch.float64)
        row = case(pi, pi)
        ordinary = rnad_targets([row])
        exact = _targets_with_diagnostics(rnad_targets, [row], (0,))
        torch.testing.assert_close(ordinary[0]['q_targets'], exact[0]['q_targets'], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, '^Empty complete Match trajectory$'):
            _targets_with_diagnostics(rnad_targets, [], (0,))

    def test_worker_does_not_forward_arbitrary_values(self):
        from speed_warm_learner import _safe_rejection, gradient, GradientRejected
        from unittest.mock import patch
        import pickle
        allowed = 'policy-boundary:replay:policy-support'
        for message, expected in [(allowed, allowed),
                                  ('policy-boundary:replay:excess:private', 'unclassified-value')]:
            self.assertEqual(_safe_rejection(message), expected)
            with patch('speed_warm_learner._gradient', side_effect=ValueError(message)):
                with self.assertRaises(GradientRejected) as error:
                    gradient(None)
                self.assertEqual(pickle.loads(pickle.dumps(error.exception)).args[0], expected)


if __name__ == '__main__':
    unittest.main()
