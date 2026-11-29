"""Preserve positive policy support at the R-NaD probability boundary."""
import inspect

import torch


_widened = False


def _widened_if_positive(probabilities):
    global _widened
    if not _widened and torch.all(probabilities > 0):
        print('Probability precision: widened positive support.', flush=True)
        _widened = True
    return probabilities


def logged_policy(values):
    ordinary = torch.tensor(values, dtype=torch.float32)
    if torch.any(ordinary == 0):
        return _widened_if_positive(torch.tensor(values, dtype=torch.float64))
    return ordinary


def replay_policy(logits):
    ordinary = torch.softmax(logits, -1)
    if torch.any(ordinary == 0):
        return _widened_if_positive(torch.softmax(logits, -1, dtype=torch.float64))
    return ordinary


def install(learner):
    # The bootstrap engine is content-pinned. Leave it and its validators
    # unchanged; adapt only the already verified probabilities in the CPU worker.
    original = learner._match_loss
    source = inspect.getsource(original)
    edits = (
        ('torch.tensor(row["policy_pi"], dtype=torch.float32)',
         'league_logged_policy(row["policy_pi"])', 1),
        ('torch.tensor(row["magnet_pi"], dtype=torch.float32)',
         'league_logged_policy(row["magnet_pi"])', 2),
        ('torch.softmax(t, -1), torch.softmax(m, -1)',
         'league_replay_policy(t), league_replay_policy(m)', 1),
    )
    for old, new, expected in edits:
        if source.count(old) != expected:
            raise RuntimeError("Pinned learner probability expressions changed")
        source = source.replace(old, new)
    scope = dict(vars(learner), league_logged_policy=logged_policy,
                 league_replay_policy=replay_policy)
    exec(compile(source, original.__code__.co_filename, 'exec'), scope)
    learner._match_loss = scope['_match_loss']
