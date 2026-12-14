"""Check arithmetic annotations before removing them from the training target."""

import ast
import hashlib
import re
import unicodedata
from decimal import Decimal
from fractions import Fraction

ANNOTATION = re.compile(r"<<([^<>\n]+)>>")
EXPRESSION = re.compile(r"[0-9.+*/() \-]{1,80}")


def normal(question):
    return " ".join(
        unicodedata.normalize("NFKC", question.split("<|eot_id|>", 1)[0]).casefold().split()
    )


def parse_expression(text):
    text = text.replace(",", "").strip()
    if not EXPRESSION.fullmatch(text):
        raise ValueError("Unsupported calculator expression")

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(Decimal(ast.get_source_segment(text, node)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            result = walk(node.operand)
            return result if isinstance(node.op, ast.UAdd) else -result
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            return a / b
        raise ValueError("Unsupported calculator operator")

    return walk(ast.parse(text, mode="eval").body)


def inspect(row, index, tok):
    question, reference, answer = (row[k].strip() for k in ("question", "cot", "answer"))
    gold = parse_expression(answer)
    annotations = list(ANNOTATION.finditer(reference))
    if not annotations:
        raise ValueError("no_calculator_annotation")
    equations = []
    for match in annotations:
        if match[1].count("=") != 1:
            raise ValueError("unsupported_expression")
        lhs, rhs = map(str.strip, match[1].split("=", 1))
        result = parse_expression(rhs)
        if parse_expression(lhs) != result:
            raise ValueError("calculator_equality_mismatch")
        is_operation = bool(re.search(r"[+*/-]", lhs.lstrip("+-")))
        equations.append(
            {
                "lhs": lhs,
                "rhs": rhs,
                "numerator": result.numerator,
                "denominator": result.denominator,
                "operation": is_operation,
            }
        )
    if Fraction(equations[-1]["numerator"], equations[-1]["denominator"]) != gold:
        raise ValueError("last_calculator_result_differs_from_gold")
    reasoning = ANNOTATION.sub("", reference).strip()
    compact = reasoning + "\n\nThe final answer is: $\\boxed{" + answer.replace(",", "") + "}$"
    compact_tokens = len(tok.encode(compact, add_special_tokens=False).ids)
    if compact_tokens > 512 or r"\boxed" in reasoning or "<<" in reasoning or ">>" in reasoning:
        raise ValueError("format_or_length")
    return {
        "id": hashlib.sha256(normal(question).encode()).hexdigest(),
        "source_line": index,
        "question": question,
        "gold": answer,
        "reference_reasoning": reference,
        "compact_reference": compact,
        "compact_reference_tokens": compact_tokens,
        "reference_tokens": len(tok.encode(reference, add_special_tokens=False).ids),
        "calculator_steps": len(equations),
        "operation_steps": sum(e["operation"] for e in equations),
        "equations": equations,
    }
