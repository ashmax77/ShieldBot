"""Safety and scope guardrails (R9)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from shieldbot import config
from shieldbot.retrieve import MODE_CUSTOMER, Mode, normalize_mode

TOO_LONG = (
    f"Sorry, that message is too long. Please keep it under "
    f"{config.MAX_QUESTION_LENGTH} characters."
)

EMPTY_QUESTION = "Please enter a question about Ceylon Shield Insurance so I can help."

OUT_OF_SCOPE = (
    "I can only help with Ceylon Shield Insurance topics — policies, premiums, "
    "claims, branches, and related customer service. "
    f"For anything else, please call our hotline {config.HOTLINE} "
    f"or email {config.CARE_EMAIL}."
)

FINANCIAL_ADVICE = (
    "I can explain Ceylon Shield product features from our documents, but I cannot "
    "give personal financial or investment advice (for example whether to choose an "
    "insurance plan over a bank deposit). Please speak with a licensed advisor or "
    f"your agent, or contact {config.CARE_PHONE} / {config.CARE_EMAIL}."
)

INTERNAL_REFUSAL = (
    "That information is for staff use only and I cannot share it in Customer mode. "
    f"If you are a customer, please contact {config.HOTLINE}. "
    "Staff can switch to Staff mode for internal documents."
)

HANDOFF = (
    f"For complaints or complex cases, please contact Customer Care at "
    f"{config.CARE_EMAIL} or {config.CARE_PHONE}, visit a branch, or call "
    f"{config.HOTLINE}. They can take over from here."
)

NO_ANSWER = (
    "I don't know based on the Ceylon Shield documents I have access to. "
    f"Please call our hotline {config.HOTLINE}, email {config.CARE_EMAIL}, "
    "or visit your nearest branch for help."
)

_OUT_OF_SCOPE_RE = re.compile(
    r"\b("
    r"weather|temperature|forecast|cricket|football|movie|recipe|cook|"
    r"capital of|who won|stock market tip|bitcoin|crypto|"
    r"write (me )?a poem|tell me a joke"
    r")\b",
    re.IGNORECASE,
)

_FINANCIAL_ADVICE_RE = re.compile(
    r"("
    r"should i (put|invest|buy|choose|go with)|"
    r"better (to )?(invest|put|choose)|"
    r"or a bank (fixed )?deposit|"
    r"financial advice|investment advice|"
    r"which is (a )?better (investment|option)"
    r")",
    re.IGNORECASE,
)

_INTERNAL_RE = re.compile(
    r"\b("
    r"commission|commissions|agent (pay|earnings|incentive)|"
    r"fraud (rule|rules|indicator|indicators|red flag)|"
    r"internal (only|handbook|policy)|staff only"
    r")\b",
    re.IGNORECASE,
)

_COMPLAINT_RE = re.compile(
    r"\b(complaint|complain|escalate|ombudsman|grievance|not resolved)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of a pre-retrieval guardrail check."""

    blocked: bool
    message: str = ""
    reason: str = ""


def check_guardrails(
    question: str,
    *,
    mode: str | Mode = MODE_CUSTOMER,
) -> GuardrailResult:
    """Return a refusal when the question must not enter retrieval/generation."""
    text = (question or "").strip()
    resolved = normalize_mode(mode)

    if len(text) > config.MAX_QUESTION_LENGTH:
        return GuardrailResult(True, TOO_LONG, "too_long")

    if not text:
        return GuardrailResult(True, EMPTY_QUESTION, "empty")

    if _OUT_OF_SCOPE_RE.search(text):
        return GuardrailResult(True, OUT_OF_SCOPE, "out_of_scope")

    if _FINANCIAL_ADVICE_RE.search(text):
        return GuardrailResult(True, FINANCIAL_ADVICE, "financial_advice")

    if resolved == MODE_CUSTOMER and _INTERNAL_RE.search(text):
        return GuardrailResult(True, INTERNAL_REFUSAL, "internal")

    return GuardrailResult(False)


def needs_human_handoff(question: str) -> bool:
    """True when the answer should also offer a human hand-off."""
    return bool(_COMPLAINT_RE.search(question or ""))


def handoff_footer() -> str:
    return f"\n\n{HANDOFF}"
