from src.outbound_adapters.models.huggingface_causal_lm_base import (
    HuggingFaceCausalLMBase,
)


_MATH_SYMBOLS = [
    "+", "-", "*", "/", "^", "=", "<", ">", "\\leq", "\\geq", "\\neq",
    "\\approx", "\\sim", "\\equiv", "\\to", "\\implies", "\\iff",
    "(", ")", "[", "]", "{", "}", "\\left(", "\\right)", "\\left[",
    "\\right]", "\\left\\{", "\\right\\}", "\\begin{pmatrix}",
    "\\end{pmatrix}", "\\frac", "\\dfrac", "\\sqrt", "\\sqrt[]",
    "\\in", "\\notin", "\\subset", "\\supset", "\\subseteq", "\\supseteq",
    "\\cup", "\\cap", "\\emptyset", "\\varnothing", "\\pi", "\\theta",
    "\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\zeta",
    "\\lambda", "\\mu", "\\nu", "\\sin", "\\cos", "\\tan", "\\arcsin",
    "\\arccos", "\\arctan", "\\log", "\\ln", "\\exp", "_", "\\binom",
    "\\choose", "\\cdot", "\\dots", "\\ldots", "\\cdots", "\\vdots",
    "\\ddots", "\\mathbb", "\\mathbf", "\\mathrm", "\\text", "\\mbox",
    "\\infty", "\\circ", "\\prime", "\\ast", "\\star", "\\triangle",
    "\\triangleleft", "\\triangleright", "\\perp", "\\parallel", "\\angle",
    "\\boxed", "\\overline", "\\underline", "\\lceil", "\\rceil", "\\lfloor",
    "\\rfloor", "\\left", "\\right", "\\mid", "|", "\\vert", "\\Vert",
    "\\because", "\\therefore", "\\forall", "\\exists", "\\wedge", "\\vee",
    "\\neg", "\\sum", "\\prod", "\\int", "\\lim", "\\min", "\\max",
    "\\arg", "\\deg", "\\gcd", "\\operatorname", "\\cot", "\\cotg",
    "\\sec", "\\csc",
]
_MATH_SYMBOLS += [chr(code) for code in range(ord("0"), ord("9") + 1)]
_MATH_SYMBOLS += [chr(code) for code in range(ord("a"), ord("z") + 1)]
_MATH_SYMBOLS += [chr(code) for code in range(ord("A"), ord("Z") + 1)]


def resolve_math_symbol_token_ids(model: HuggingFaceCausalLMBase) -> frozenset[int]:
    """Match the official SwiR/SeLaR math-token heuristic."""
    token_ids: set[int] = set()
    for symbol in _MATH_SYMBOLS:
        token_ids.update(model.encode_plain_tokens(symbol))
    return frozenset(token_ids)
