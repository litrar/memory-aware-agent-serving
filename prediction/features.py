"""Recover original input categories from workload metadata, never history length."""


def context_class_from_task(task):
    context = task.get('context_class', 'unknown')
    if context not in ('short', 'long', 'unknown'):
        raise ValueError('context_class must be short, long or unknown')
    candidates = []
    if context != 'unknown':
        candidates.append(context)
    tier = task.get('input_tier')
    if tier in ('short', 'near', 'overload'):
        candidates.append('short' if tier == 'short' else 'long')
    profile = task.get('profile')
    if profile in ('SS', 'SL', 'LS', 'LL'):
        candidates.append('short' if profile[0] == 'S' else 'long')
        response = task.get('response_class', 'unknown')
        if response in ('short', 'long') and ('S' if response == 'short' else 'L') != profile[1]:
            raise ValueError('profile contradicts response_class')
    if len(set(candidates)) > 1:
        raise ValueError('conflicting original context metadata')
    return candidates[0] if candidates else 'unknown'
