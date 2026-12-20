import re
from collections.abc import Callable, Iterable

from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.latent_stepper import LatentStepperOutboundPort
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


def _normalize_token_text(token_text: str) -> str:
    text = (
        token_text.replace("Ġ", " ")
        .replace("▁", " ")
        .strip()
    )
    while text.startswith("##"):
        text = text[2:]
    text = re.sub(r"^[^\w]+|[^\w]+$", "", text, flags=re.UNICODE)
    return text.casefold()


def resolve_cross_trigger_token_ids(
    model: object,
    trigger_keywords: Iterable[str],
) -> frozenset[int]:
    """Resolve connector words to tokenizer token IDs.

    Tokenizers encode a word differently at sentence start and after a space
    (e.g. ``wait`` and ``Ġwait``).  The vocabulary scan therefore matches the
    normalized token surface form instead of encoding only one variant.
    """
    keywords = {keyword.strip().casefold() for keyword in trigger_keywords if keyword.strip()}
    if not keywords:
        return frozenset()
    token_ids: set[int] = set()
    tokenizer = getattr(model, "tokenizer", None)
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        for token_text, token_id in get_vocab().items():
            if _normalize_token_text(str(token_text)) in keywords:
                token_ids.add(int(token_id))

    encode_plain_tokens = getattr(model, "encode_plain_tokens", None)
    decode = getattr(model, "decode", None)
    if callable(encode_plain_tokens) and callable(decode):
        for keyword in keywords:
            variants = {
                keyword,
                keyword.capitalize(),
                keyword.upper(),
                f" {keyword}",
                f" {keyword.capitalize()}",
            }
            for variant in variants:
                ids = list(encode_plain_tokens(variant))
                if len(ids) != 1:
                    continue
                if _normalize_token_text(str(decode(ids))) == keyword:
                    token_ids.add(int(ids[0]))
    return frozenset(token_ids)


class CrossThinkingPolicy(SwitchingPolicyOutboundPort):
    """Explicit <-> latent switching with lexical forks and KL convergence."""

    def __init__(
        self,
        *,
        data_ops: DataOpsOutboundPort,
        preview_stepper: LatentStepperOutboundPort,
        vocab_projector: Callable[[DataPayload], DataPayload],
        trigger_token_ids: Iterable[int],
        think_end_token_id: int | None,
        forced_answer_inject_token_ids: list[int],
        forced_answer_token_limit: int,
        embedding_kl_threshold: float,
        embedding_kl_temperature: float,
        min_latent_steps: int = 1,
        max_latent_steps: int | None = None,
    ) -> None:
        if forced_answer_token_limit < 1:
            raise ValueError("forced_answer_token_limit must be at least 1.")
        if embedding_kl_threshold < 0.0:
            raise ValueError("embedding_kl_threshold must be non-negative.")
        if embedding_kl_temperature <= 0.0:
            raise ValueError("embedding_kl_temperature must be positive.")
        if min_latent_steps < 1:
            raise ValueError("min_latent_steps must be at least 1.")
        if max_latent_steps is not None and max_latent_steps < 1:
            raise ValueError("max_latent_steps must be None or at least 1.")

        self.data_ops = data_ops
        self.preview_stepper = preview_stepper
        self.vocab_projector = vocab_projector
        self.trigger_token_ids = frozenset(int(token_id) for token_id in trigger_token_ids)
        self.think_end_token_id = think_end_token_id
        self.forced_answer_inject_token_ids = list(forced_answer_inject_token_ids)
        self.forced_answer_token_limit = forced_answer_token_limit
        self.reserved_steps = (
            len(self.forced_answer_inject_token_ids) + forced_answer_token_limit
            if self.forced_answer_inject_token_ids
            else 0
        )
        self.embedding_kl_threshold = embedding_kl_threshold
        self.embedding_kl_temperature = embedding_kl_temperature
        self.min_latent_steps = min_latent_steps
        self.max_latent_steps = max_latent_steps

        self.last_input_embedding: DataPayload | None = None
        self.latent_block_steps = 0
        self.last_kl_divergence: float | None = None
        self.has_exited_thinking = False
        self.has_forced_budget_exit = False

    def reset(self) -> None:
        self.preview_stepper.reset()
        self.last_input_embedding = None
        self.latent_block_steps = 0
        self.last_kl_divergence = None
        self.has_exited_thinking = False
        self.has_forced_budget_exit = False

    def observe_latent_embedding(self, embedding: DataPayload) -> None:
        """Engine hook: record the actual soft embedding fed at this latent step."""
        self.last_input_embedding = embedding
        self.latent_block_steps += 1

    def decide(self, state: StepState) -> PolicyDecision:
        if self.reserved_steps >= state.max_steps:
            raise ValueError("Forced-answer budget must be smaller than max_steps.")

        if (
            self.think_end_token_id is not None
            and state.current_mode == ThinkingMode.EXPLICIT
            and state.last_token_id == self.think_end_token_id
        ):
            self.has_exited_thinking = True

        if self.has_exited_thinking or self.has_forced_budget_exit:
            return self._explicit_sample()

        if (
            self.forced_answer_inject_token_ids
            and state.step > state.max_steps - self.reserved_steps
        ):
            self.has_forced_budget_exit = True
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.INJECT_TOKENS,
                inject_token_ids=list(self.forced_answer_inject_token_ids),
                metadata={
                    "transition_reason": "BUDGET_FORCED_ANSWER",
                    "answer_token_limit": self.forced_answer_token_limit,
                },
            )

        if state.current_mode is None or state.current_mode == ThinkingMode.EXPLICIT:
            if (
                state.current_mode == ThinkingMode.EXPLICIT
                and state.last_token_id in self.trigger_token_ids
            ):
                self.last_input_embedding = None
                self.latent_block_steps = 0
                self.last_kl_divergence = None
                return PolicyDecision(
                    mode=ThinkingMode.LATENT,
                    action=StepAction.RUN_LATENT_STEPPER,
                    inject_token_ids=[],
                    metadata={"transition_reason": "CROSS_TRIGGER_TOKEN"},
                )
            return self._explicit_sample()

        return self._decide_latent(state)

    def _decide_latent(self, state: StepState) -> PolicyDecision:
        if self.last_input_embedding is None:
            # First latent step is already being entered by a trigger decision.
            return PolicyDecision(
                mode=ThinkingMode.LATENT,
                action=StepAction.RUN_LATENT_STEPPER,
                inject_token_ids=[],
            )

        output_embedding = self.preview_stepper.compute_next_embed(state)
        input_vocab_logits = self.vocab_projector(self.last_input_embedding)
        output_vocab_logits = self.vocab_projector(output_embedding)
        kl_divergence = self.data_ops.compute_categorical_kl(
            input_logits=input_vocab_logits,
            output_logits=output_vocab_logits,
            temperature=self.embedding_kl_temperature,
        )
        self.last_kl_divergence = kl_divergence

        kl_exit = (
            self.latent_block_steps >= self.min_latent_steps
            and kl_divergence < self.embedding_kl_threshold
        )
        max_steps_exit = (
            self.max_latent_steps is not None
            and self.latent_block_steps >= self.max_latent_steps
        )
        if kl_exit or max_steps_exit:
            self.last_input_embedding = None
            reason = (
                "CROSS_EMBEDDING_KL_BELOW_THRESHOLD"
                if kl_exit
                else "CROSS_MAX_LATENT_STEPS"
            )
            return PolicyDecision(
                mode=ThinkingMode.EXPLICIT,
                action=StepAction.SAMPLE_TOKEN,
                inject_token_ids=[],
                metadata={"transition_reason": reason},
            )
        return PolicyDecision(
            mode=ThinkingMode.LATENT,
            action=StepAction.RUN_LATENT_STEPPER,
            inject_token_ids=[],
        )

    @staticmethod
    def _explicit_sample() -> PolicyDecision:
        return PolicyDecision(
            mode=ThinkingMode.EXPLICIT,
            action=StepAction.SAMPLE_TOKEN,
            inject_token_ids=[],
        )
