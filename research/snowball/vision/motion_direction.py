"""Estimate screen motion from recorded translations and pixel displacements."""

from collections import Counter

import numpy as np


def _fit_projection(translations, shifts, episodes):
    counts = Counter(episodes)
    if len(counts) < 2:
        return None

    # Repeated actions from a single episode share that episode's weight.
    weights = np.asarray([1.0 / np.sqrt(counts[episode]) for episode in episodes])[:, None]
    _, singular, axes = np.linalg.svd(translations * weights, full_matrices=False)
    rank = int(np.count_nonzero(singular > max(0.002, 0.12 * singular[0])))
    if rank < 2:
        return None

    basis = axes[:rank].T
    mapping = np.linalg.lstsq((translations @ basis) * weights, shifts * weights, rcond=None)[0]
    return basis, mapping


def _project_direction(fit, direction):
    basis, mapping = fit
    coordinates = direction @ basis
    if np.linalg.norm(direction - basis @ coordinates) > 0.05:
        return None

    predicted = coordinates @ mapping
    strength = float(np.linalg.norm(predicted))
    if strength < 60.0:
        return None
    return predicted / strength


def _motion_data(translations_m, pixel_displacements, source_episodes):
    episodes = tuple(source_episodes)
    count = len(episodes)
    translations = np.asarray(translations_m, dtype=float)
    shifts = np.asarray(pixel_displacements, dtype=float)
    if count == 0 and translations.shape == shifts.shape == (0,):
        translations = translations.reshape(0, 3)
        shifts = shifts.reshape(0, 2)
    if (translations.shape != (count, 3) or shifts.shape != (count, 2)
            or not all(np.isfinite(array).all() for array in (translations, shifts))
            or any(not isinstance(episode, str) or not episode for episode in episodes)):
        raise ValueError('Expected aligned finite translations, pixel displacements and episode identifiers')
    return translations, shifts, episodes


def _unit(vector, dimension):
    proposed = np.asarray(vector, dtype=float)
    if proposed.shape != (dimension,) or not np.isfinite(proposed).all():
        raise ValueError('Expected a finite direction of the correct dimension')
    magnitude = float(np.linalg.norm(proposed))
    return proposed / magnitude if 0 < magnitude < float('inf') else None


def _angular_difference(left, right):
    return float(np.degrees(np.arccos(np.clip(float(left @ right), -1., 1.))))


def _omitted_projections(translations, shifts, episodes):
    for omitted in sorted(set(episodes)):
        retained = [episode != omitted for episode in episodes]
        other_episodes = [episode for episode in episodes if episode != omitted]
        yield _fit_projection(translations[retained], shifts[retained], other_episodes)


def estimate_screen_direction(translations_m, pixel_displacements, source_episodes, proposed_translation_m):
    """Return a signed screen direction supported by recorded public motions.

    Each measured translation in metres has a matching two-dimensional RGB
    displacement. The caller selects sources with matching body and fixed
    camera identities from the nearby workspace. Source episode identifiers
    group correlated observations for the disagreement check.
    """
    translations, shifts, episodes = _motion_data(translations_m, pixel_displacements, source_episodes)
    direction = _unit(proposed_translation_m, 3)
    if len(set(episodes)) < 3 or direction is None:
        return None
    mapping = _fit_projection(translations, shifts, episodes)
    full = _project_direction(mapping, direction) if mapping is not None else None
    if full is None:
        return None

    disagreements = []
    for other in _omitted_projections(translations, shifts, episodes):
        reduced = _project_direction(other, direction) if other is not None else None
        if reduced is None:
            return None
        disagreements.append(_angular_difference(full, reduced))

    worst_disagreement = max(disagreements)
    if worst_disagreement > 25.0:
        return None
    return {'direction_uv': full.tolist(), 'leave_one_run_out_max_angle_deg': worst_disagreement}


def _invert_direction(fit, screen_direction):
    basis, mapping = fit
    strengths = np.linalg.svd(mapping, compute_uv=False)
    if strengths[-1] < max(60., .12 * strengths[0]):
        return None
    # The orthonormal basis makes this the shortest translation for a given
    # observed pixel displacement. Only its direction is returned.
    coordinates = np.linalg.lstsq(mapping.T, screen_direction, rcond=None)[0]
    return _unit(basis @ coordinates, 3)


def _checked_inverse(fit, alternatives, direction):
    action = _invert_direction(fit, direction) if fit is not None else None
    if action is None:
        return None
    action_errors, screen_errors = [], []
    for other in alternatives:
        if other is None:
            return None
        alternative = _invert_direction(other, direction)
        screen = _project_direction(other, action)
        if alternative is None or screen is None:
            return None
        action_errors.append(_angular_difference(alternative, action))
        screen_errors.append(_angular_difference(screen, direction))
    if max(action_errors + screen_errors) > 25.:
        return None
    return action.tolist(), max(action_errors), max(screen_errors)


def estimate_action_direction(translations_m, pixel_displacements, source_episodes, desired_direction_uv):
    """Return a local unit translation direction for a desired image displacement.

    The proposed image direction uses rightward u and downward v. The result
    uses the action frame of the recorded translations. The two leave-one-run
    checks test the inferred action and its predicted screen displacement.
    """
    translations, shifts, episodes = _motion_data(translations_m, pixel_displacements, source_episodes)
    direction = _unit(desired_direction_uv, 2)
    if len(set(episodes)) < 3 or direction is None:
        return None
    fit = _fit_projection(translations, shifts, episodes)
    result = _checked_inverse(fit, _omitted_projections(translations, shifts, episodes), direction)
    if result is None:
        return None
    action, action_error, screen_error = result
    return {'direction_xyz': action, 'leave_one_run_out_max_action_angle_deg': action_error,
            'leave_one_run_out_max_screen_error_deg': screen_error}


def estimate_current_action_direction(translations_m, pixel_displacements, receipt_ids, desired_direction_uv):
    """Check that the current episode's distinct receipts predict one another."""
    translations, shifts, receipts = _motion_data(translations_m, pixel_displacements, receipt_ids)
    direction = _unit(desired_direction_uv, 2)
    if len(receipts) < 4 or len(set(receipts)) != len(receipts) or direction is None:
        return None
    lookup = {receipt: index for index, receipt in enumerate(receipts)}
    alternatives = list(_omitted_projections(translations, shifts, receipts))
    measured_errors = []
    for receipt, other in zip(sorted(receipts), alternatives, strict=True):
        if other is None:
            return None
        index = lookup[receipt]
        basis, mapping = other
        predicted = translations[index] @ basis @ mapping
        shift = _unit(shifts[index], 2)
        expected = _unit(predicted, 2)
        if shift is None or expected is None:
            return None
        ratio = np.linalg.norm(predicted) / np.linalg.norm(shifts[index])
        distance = _angular_difference(shift, expected)
        if not .5 <= ratio <= 2. or distance > 25.:
            return None
        measured_errors.append(distance)
    result = _checked_inverse(_fit_projection(translations, shifts, receipts), alternatives, direction)
    if result is None:
        return None
    action, action_error, screen_error = result
    return {'direction_xyz': action, 'leave_one_receipt_out_max_action_angle_deg': action_error,
            'leave_one_receipt_out_max_screen_error_deg': screen_error,
            'held_out_receipts_max_observed_shift_error_deg': max(measured_errors)}
