"""
StudyPilot AI - Deterministic Symbolic Math Verifier (SymPy)
"""

from __future__ import annotations
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _normalize_math_str(expr_str: str) -> str:
    text = (expr_str or "").strip()
    if "=" in text:
        text = text.split("=")[-1].strip()
    return text


def verify_math_answer(student_answer: str, expected_answer: str) -> dict:
    """Symbolically verify whether student_answer is mathematically equivalent to expected_answer."""
    s_raw = _normalize_math_str(student_answer)
    e_raw = _normalize_math_str(expected_answer)

    if not s_raw or not e_raw:
        return {"supported": False, "is_correct": False, "details": "Empty expression"}

    try:
        s_expr = parse_expr(s_raw, transformations=TRANSFORMATIONS)
        e_expr = parse_expr(e_raw, transformations=TRANSFORMATIONS)

        diff = sp.simplify(s_expr - e_expr)
        is_eq = diff == 0

        return {
            "supported": True,
            "is_correct": bool(is_eq),
            "parsed_student": str(s_expr),
            "parsed_expected": str(e_expr),
            "details": "Mathematically equivalent" if is_eq else f"Simplified difference: {diff}",
        }
    except Exception as exc:
        return {
            "supported": False,
            "is_correct": s_raw.lower() == e_raw.lower(),
            "details": f"Non-symbolic text comparison ({exc})",
        }
