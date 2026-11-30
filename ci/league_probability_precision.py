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


def replay_magnet(logits):
    probabilities = replay_policy(logits)
    if probabilities.dtype == torch.float64 and torch.any(probabilities == 0):
        # Binary64's least positive number; match the Actor roundtrip.
        probabilities = probabilities.masked_fill(probabilities == 0, float.fromhex('0x0.0000000000001p-1022'))
    return probabilities


def stable_logratio(pi, magnet):
    ordinary = torch.log(pi / magnet)
    if torch.isfinite(ordinary).all():
        return ordinary
    # Dividing by a positive subnormal may overflow before the logarithm.
    # Preserve all ordinary entries bit-for-bit; no division on the fallback.
    return torch.where(torch.isfinite(ordinary), ordinary,
                       torch.log(pi) - torch.log(magnet))


def _targets_with_stable_logratio(original):
    src = inspect.getsource(original)
    old = 'logratio = torch.log(pi/magnet)'
    if src.count(old) != 1:
        raise RuntimeError("Pinned R-NaD ratio expression changed")
    scope = dict(original.__globals__, league_stable_logratio=stable_logratio)
    exec(compile(src.replace(old, 'logratio = league_stable_logratio(pi, magnet)'),
                 original.__code__.co_filename, 'exec'), scope)
    return scope[original.__name__]


def _rejection_field(row):
    pi = row["pi"].detach().flatten().to(dtype=torch.float64)
    magnet = row["magnet"].detach().flatten().to(dtype=torch.float64)
    action = row["action_index"]
    mu = float(row["behavior_prob"])
    if pi.numel() < 1 or magnet.shape != pi.shape:
        return 'shape'
    if not 0 <= action < pi.numel():
        return 'index'
    if mu <= 0 or mu > 1:
        return 'behavior'
    for name, values in (('policy', pi), ('magnet', magnet)):
        if not torch.isfinite(values).all():
            return name + '-nonfinite'
        if torch.any(values <= 0):
            return name + '-support'
        if abs(float(values.sum()) - 1) > 1e-5:
            return name + '-mass'
    return None


DIAGNOSTIC_FIELDS = frozenset({
    'shape', 'index', 'behavior', 'policy-nonfinite', 'magnet-nonfinite',
    'policy-support', 'magnet-support', 'policy-mass', 'magnet-mass',
})


def _targets_with_diagnostics(original, terms, train_seats, **kwargs):
    try:
        return original(terms, **kwargs)
    except ValueError as exc:
        if str(exc) != 'Illegal/missing policy or behavior probabilities':
            raise
        for row in reversed(terms):
            field = _rejection_field(row)
            if field:
                origin = 'replay' if row['actor'] in train_seats else 'receipt'
                raise ValueError('policy-boundary:%s:%s' % (origin, field)) from None
        raise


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
         'league_replay_policy(t), league_replay_magnet(m)', 1),
        ('rnad_targets(terms, eta=ETA, rho_bar=1.0, c_bar=1.0)',
         'league_checked_targets(terms, train_seats, eta=ETA, rho_bar=1.0, c_bar=1.0)', 1),
    )
    for old, new, expected in edits:
        if source.count(old) != expected:
            raise RuntimeError("Pinned learner probability expressions changed")
        source = source.replace(old, new)
    original_targets = _targets_with_stable_logratio(learner.rnad_targets)

    def checked_targets(terms, train_seats, **kwargs):
        return _targets_with_diagnostics(original_targets, terms, train_seats, **kwargs)

    scope = dict(vars(learner), league_logged_policy=logged_policy,
                 league_replay_policy=replay_policy, league_replay_magnet=replay_magnet,
                 league_checked_targets=checked_targets)
    exec(compile(source, original.__code__.co_filename, 'exec'), scope)
    learner._match_loss = scope['_match_loss']
