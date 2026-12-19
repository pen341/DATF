"""Strategies for the repeated War or Peace game.

Each strategy receives the player's own action history and the opponent's
action history. It returns the action to take in the next round.
"""

from collections.abc import Callable
from typing import Literal, TypeAlias

Action: TypeAlias = Literal["peace", "war"]
History: TypeAlias = list[Action]
Strategy: TypeAlias = Callable[[History, History], Action]

# Payoff earned by the player whose action is listed first.
PAYOFFS: dict[tuple[Action, Action], int] = {
    ("peace", "peace"): 3,
    ("peace", "war"): 0,
    ("war", "peace"): 5,
    ("war", "war"): 1,
}


def pacifist(my_history: History, opponent_history: History) -> Action:
    """Always choose peace.

    Args:
        my_history: The player's actions in all previous rounds.
        opponent_history: The opponent's actions in all previous rounds.

    Returns:
        The action ``"peace"`` in every round.

    Example:
        >>> pacifist([], [])
        'peace'
        >>> pacifist(["war"], ["war"])
        'peace'
    """
    return "peace"


def warmonger(my_history: History, opponent_history: History) -> Action:
    """Always choose war.

    Args:
        my_history: The player's actions in all previous rounds.
        opponent_history: The opponent's actions in all previous rounds.

    Returns:
        The action ``"war"`` in every round.

    Example:
        >>> warmonger([], [])
        'war'
    """
    return "war"


def copycat(my_history: History, opponent_history: History) -> Action:
    """Start with peace and then copy the opponent's previous action.

    Args:
        my_history: The player's actions in all previous rounds. This
            strategy does not need to inspect this history.
        opponent_history: The opponent's actions in all previous rounds.

    Returns:
        ``"peace"`` in the first round, otherwise the opponent's most
        recent action.

    Example:
        >>> copycat([], [])
        'peace'
        >>> copycat(["peace"], ["war"])
        'war'
    """
    if not opponent_history:
        return "peace"
    return opponent_history[-1]


def two_strikes(my_history: History, opponent_history: History) -> Action:
    """Choose peace until the opponent has attacked twice, then always attack.

    The two attacks may occur in any rounds; they do not have to be
    consecutive.

    Args:
        my_history: The player's actions in all previous rounds. This
            strategy does not need to inspect this history.
        opponent_history: The opponent's actions in all previous rounds.

    Returns:
        ``"peace"`` while fewer than two opponent attacks have occurred;
        otherwise returns ``"war"``.

    Example:
        >>> two_strikes([], ["war", "peace"])
        'peace'
        >>> two_strikes([], ["war", "peace", "war"])
        'war'
    """
    if opponent_history.count("war") >= 2:
        return "war"
    return "peace"


def forgiver(my_history: History, opponent_history: History) -> Action:
    """Attack only when the opponent attacked in both previous rounds.

    Args:
        my_history: The player's actions in all previous rounds. This
            strategy does not need to inspect this history.
        opponent_history: The opponent's actions in all previous rounds.

    Returns:
        ``"war"`` if the two most recent opponent actions were both
        ``"war"``; otherwise returns ``"peace"``.

    Example:
        >>> forgiver([], ["war"])
        'peace'
        >>> forgiver([], ["war", "war"])
        'war'
    """
    if len(opponent_history) >= 2 and opponent_history[-2:] == ["war", "war"]:
        return "war"
    return "peace"


def raidor(my_history: History, opponent_history: History) -> Action:
    """Choose war every fifth round and peace in all other rounds.

    Args:
        my_history: The player's actions in all previous rounds. Its length
            determines the current round.
        opponent_history: The opponent's actions in all previous rounds.
            This strategy does not need to inspect this history.

    Returns:
        ``"war"`` in rounds 5, 10, 15, and so on; otherwise ``"peace"``.

    Example:
        >>> [raidor(["peace"] * i, []) for i in range(5)]
        ['peace', 'peace', 'peace', 'peace', 'war']
    """
    round_number = len(my_history) + 1
    if round_number % 5 == 0:
        return "war"
    return "peace"


def optimizer(my_history: History, opponent_history: History) -> Action:
    """Repeat the last action after a payoff above 1; otherwise switch action.

    The first action is peace, as specified in the course announcement.

    Args:
        my_history: The player's actions in all previous rounds.
        opponent_history: The opponent's actions in all previous rounds.
            The histories must have equal lengths.

    Returns:
        The action to use in the next round. It is ``"peace"`` in the
        first round. Later, it repeats the previous action if that action
        earned more than 1; otherwise it switches between peace and war.

    Example:
        >>> optimizer([], [])
        'peace'
        >>> optimizer(["war"], ["peace"])
        'war'
        >>> optimizer(["peace"], ["war"])
        'war'
    """
    if not my_history:
        return "peace"

    last_payoff = PAYOFFS[(my_history[-1], opponent_history[-1])]
    if last_payoff > 1:
        return my_history[-1]
    if my_history[-1] == "peace":
        return "war"
    return "peace"


def endgamer(my_history: History, opponent_history: History) -> Action:
    """Copy the opponent for 95 rounds, then choose war for the final rounds.

    Args:
        my_history: The player's actions in all previous rounds. Its length
            determines the current round.
        opponent_history: The opponent's actions in all previous rounds,
            used by the CopyCat rule during the first 95 rounds.

    Returns:
        The CopyCat action through round 95, then ``"war"`` from round 96.

    Example:
        >>> endgamer([], [])
        'peace'
        >>> endgamer(["peace"] * 95, ["peace"] * 95)
        'war'
    """
    round_number = len(my_history) + 1
    if round_number <= 95:
        return copycat(my_history, opponent_history)
    return "war"


def adaptor(my_history: History, opponent_history: History) -> Action:
    """Recognize selected opponent patterns and exploit their predictable play.

    The strategy responds with war after identifying Warmonger (war in the
    first round), Raidor (peace for four rounds followed by war), or Endgamer
    (95 peaceful rounds followed by war). If none of these patterns is
    detected, it chooses peace until its own final round, when it chooses war.

    Args:
        my_history: The player's actions in all previous rounds. Its length
            determines the current round.
        opponent_history: The opponent's actions in all previous rounds,
            used to identify the listed patterns.

    Returns:
        Either ``"peace"`` or ``"war"`` according to the rules above.

    Example:
        >>> adaptor([], [])
        'peace'
        >>> adaptor(["peace"], ["war"])
        'war'
    """
    current_round = len(my_history) + 1

    # Identify Warmonger from its first action.
    if opponent_history and opponent_history[0] == "war":
        return "war"

    # Identify Raidor from its first five actions.
    if (
        len(opponent_history) >= 5
        and opponent_history[:4] == ["peace"] * 4
        and opponent_history[4] == "war"
    ):
        return "war"

    # Identify Endgamer when it attacks in round 96 after 95 peaceful rounds.
    if (
        len(opponent_history) >= 96
        and opponent_history[:95] == ["peace"] * 95
        and opponent_history[95] == "war"
    ):
        return "war"

    # Take advantage of the final round if no earlier pattern was identified.
    if current_round == 100:
        return "war"

    return "peace"


__all__ = [
    "Action",
    "History",
    "Strategy",
    "PAYOFFS",
    "pacifist",
    "warmonger",
    "copycat",
    "two_strikes",
    "forgiver",
    "raidor",
    "optimizer",
    "endgamer",
    "adaptor",
]