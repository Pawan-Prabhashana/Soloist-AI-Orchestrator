"""Rules for when more attempts stop being worth their tokens."""

from __future__ import annotations

from collections.abc import Callable

StopRule = Callable[[int, int, int, int], bool]


def never_stop(votes: int, runner_up: int, taken: int, limit: int) -> bool:
    return False


def decided(votes: int, runner_up: int, taken: int, limit: int) -> bool:
    """The remaining attempts could not change the winner, so they are pure waste.

    A tie would not change it either: ties go to the answer that appeared first, but only the
    leader is known here, so a possible tie keeps sampling.
    """
    return votes - runner_up > limit - taken


def lead_of(lead: int) -> StopRule:
    """Stop when the leading answer is `lead` votes ahead, or when the vote is decided."""

    def rule(votes: int, runner_up: int, taken: int, limit: int) -> bool:
        return votes - runner_up >= lead or decided(votes, runner_up, taken, limit)

    return rule
