"""
StudyPilot AI - Calibrated Psychometric Learner Models
Implements:
1. Bayesian Knowledge Tracing (BKT) with Guess, Slip, and Learning Transition
2. 2-Parameter Logistic (2PL) Item Response Theory (IRT) Ability & Item Selection
3. Prerequisite Prioritization & Spaced Repetition Scheduler
"""

from __future__ import annotations
import math
from datetime import datetime, timedelta


DEFAULT_BKT_PARAMS = {
    "p_init": 0.25,     # P(L0): Prior probability learner knows concept
    "p_transit": 0.20,  # P(T): Probability of learning after an opportunity
    "p_guess": 0.25,    # P(G): Probability of guessing correctly (1/4 for MCQ)
    "p_slip": 0.10,     # P(S): Probability of making a careless slip
}


def bkt_step(
    p_known: float,
    correct: bool,
    difficulty: str = "Medium",
    params: dict | None = None,
) -> float:
    """Perform one exact Bayesian Knowledge Tracing posterior + transition update."""
    cfg = dict(DEFAULT_BKT_PARAMS)
    if params:
        cfg.update(params)

    p_g = cfg["p_guess"]
    p_s = cfg["p_slip"]
    p_t = cfg["p_transit"]

    if difficulty == "Easy":
        p_g = min(0.35, p_g + 0.05)
        p_s = max(0.05, p_s - 0.03)
    elif difficulty == "Hard":
        p_g = max(0.10, p_g - 0.10)
        p_s = min(0.20, p_s + 0.05)

    p_l = max(0.001, min(0.999, float(p_known)))

    if correct:
        num = p_l * (1.0 - p_s)
        den = num + (1.0 - p_l) * p_g
    else:
        num = p_l * p_s
        den = num + (1.0 - p_l) * (1.0 - p_g)

    p_posterior = num / max(den, 1e-9)
    p_next = p_posterior + (1.0 - p_posterior) * p_t
    return max(0.0, min(1.0, p_next))


def estimate_mastery_from_history(history, params: dict | None = None) -> float:
    """Compute BKT mastery percentage from observed attempt history."""
    history = list(history or [])
    if not history:
        return 0.0

    cfg = dict(DEFAULT_BKT_PARAMS)
    if params:
        cfg.update(params)

    p_known = cfg["p_init"]
    for item in history:
        p_known = bkt_step(
            p_known=p_known,
            correct=bool(item.get("correct")),
            difficulty=item.get("difficulty", "Medium"),
            params=cfg,
        )

    return round(p_known * 100.0, 1)


def update_mastery(history, correct, difficulty="Medium") -> float:
    """Append an observation and return updated BKT mastery percentage."""
    updated_history = list(history or [])
    updated_history.append({
        "correct": bool(correct),
        "difficulty": difficulty,
    })
    return estimate_mastery_from_history(updated_history)


DIFFICULTY_B_MAP = {
    "Easy": -1.2,
    "Medium": 0.0,
    "Hard": 1.2,
}


def irt_probability(theta: float, b: float, a: float = 1.25) -> float:
    """2PL IRT probability of correct response P(X=1 | theta, a, b)."""
    exponent = max(-20.0, min(20.0, a * (theta - b)))
    return 1.0 / (1.0 + math.exp(-exponent))


def irt_fisher_information(theta: float, b: float, a: float = 1.25) -> float:
    """Fisher information I(theta) maximized when item difficulty b matches ability theta."""
    p = irt_probability(theta, b, a)
    return (a ** 2) * p * (1.0 - p)


def estimate_irt_ability(history) -> float:
    """Estimate latent student ability theta in [-3.0, +3.0] via Newton-Raphson MLE."""
    history = list(history or [])
    if not history:
        return 0.0

    theta = 0.0
    a = 1.25
    prior_sigma2 = 1.5

    for _ in range(15):
        grad = -theta / prior_sigma2
        hess = -1.0 / prior_sigma2

        for item in history:
            b = DIFFICULTY_B_MAP.get(item.get("difficulty", "Medium"), 0.0)
            u = 1.0 if item.get("correct") else 0.0
            p = irt_probability(theta, b, a)
            grad += a * (u - p)
            hess -= (a ** 2) * p * (1.0 - p)

        step = grad / min(hess, -1e-6)
        theta = max(-3.0, min(3.0, theta - step))
        if abs(step) < 1e-4:
            break

    return round(theta, 2)


def choose_difficulty(mastery, recent_correct=None, history=None) -> str:
    """Select optimal next item difficulty using IRT Fisher Information + BKT state."""
    if recent_correct is False:
        return "Easy"

    if history:
        theta = estimate_irt_ability(history)
        best_diff = max(
            DIFFICULTY_B_MAP.keys(),
            key=lambda d: irt_fisher_information(theta, DIFFICULTY_B_MAP[d]),
        )
        return best_diff

    if mastery < 45:
        return "Easy"
    if mastery < 78:
        return "Medium"
    return "Hard"


def prerequisite_priority(prerequisites, mastery_map):
    """Rank prerequisites from weakest to strongest BKT mastery."""
    scored = [(concept, mastery_map.get(concept, 0.0)) for concept in prerequisites]
    return sorted(scored, key=lambda item: item)


def next_learning_action(mastery, unresolved_gaps=0, due_reviews=0):
    """Recommend next pedagogical intervention based on BKT & Graph state."""
    if unresolved_gaps:
        return (
            "Targeted remediation",
            "Repair the weakest prerequisite concept first before advancing difficulty.",
        )
    if due_reviews:
        return (
            "Spaced review",
            "Complete due spaced-repetition reviews to prevent memory decay.",
        )
    if mastery < 50:
        return (
            "Build foundation",
            "Practice foundational Easy items and review core definitions.",
        )
    if mastery < 80:
        return (
            "Guided practice",
            "Attempt Medium application items calibrated to your IRT ability.",
        )
    return (
        "Mastery challenge",
        "Advance to Hard transfer and synthesis questions.",
    )


def review_due(last_review_iso, interval_days=2):
    """Spaced repetition check."""
    if not last_review_iso:
        return True
    try:
        last = datetime.fromisoformat(last_review_iso)
    except (TypeError, ValueError):
        return True
    return datetime.now() >= last + timedelta(days=interval_days)
