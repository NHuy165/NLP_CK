import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence

from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.latent_stepper import LatentStepperOutboundPort
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


def _normalize_surface_text(token_text: str) -> str:
    text = unicodedata.normalize(
        "NFC",
        token_text.replace("Ġ", " ").replace("▁", " "),
    ).strip()
    while text.startswith("##"):
        text = text[2:]
    text = re.sub(r"^[^\w]+|[^\w]+$", "", text, flags=re.UNICODE)
    return " ".join(text.casefold().split())


def _normalize_keyword(keyword: str) -> str:
    return " ".join(
        unicodedata.normalize("NFC", keyword).strip().casefold().split()
    )


def resolve_cross_trigger_token_sequences(
    model: object,
    trigger_keywords: Iterable[str],
) -> tuple[tuple[int, ...], ...]:
    """Resolve English/Vietnamese words and phrases into tokenizer sequences.

    Single words are also searched against the tokenizer vocabulary to catch
    casing and leading-space surface variants (``wait``, ``ĠWait``, ``▁wait``).
    Multi-token phrases such as ``tuy nhiên`` are encoded in several casing and
    spacing variants and verified by decoding back to the normalized phrase.
    """
    keywords = {
        normalized
        for keyword in trigger_keywords
        if (normalized := _normalize_keyword(keyword))
    }
    if not keywords:
        return ()
    sequences: set[tuple[int, ...]] = set()
    single_word_keywords = {keyword for keyword in keywords if " " not in keyword}

    tokenizer = getattr(model, "tokenizer", None)
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab) and single_word_keywords:
        for token_text, token_id in get_vocab().items():
            if _normalize_surface_text(str(token_text)) in single_word_keywords:
                sequences.add((int(token_id),))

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
                token_ids = tuple(int(token_id) for token_id in encode_plain_tokens(variant))
                if not token_ids:
                    continue
                decoded = _normalize_surface_text(str(decode(list(token_ids))))
                if decoded == keyword:
                    sequences.add(token_ids)

    return tuple(
        sorted(
            sequences,
            key=lambda sequence: (-len(sequence), sequence),
        )
    )


def resolve_cross_trigger_token_ids(
    model: object,
    trigger_keywords: Iterable[str],
) -> frozenset[int]:
    """Backward-compatible single-token resolver.

    Multi-token phrases are ignored by this legacy API; use
    :func:`resolve_cross_trigger_token_sequences` for full phrase support.
    """
    return frozenset(
        sequence[0]
        for sequence in resolve_cross_trigger_token_sequences(model, trigger_keywords)
        if len(sequence) == 1
    )


class CrossThinkingPolicy(SwitchingPolicyOutboundPort):
    """Explicit <-> latent switching with lexical forks and KL convergence."""

    def __init__(
        self,
        *,
        data_ops: DataOpsOutboundPort,
        preview_stepper: LatentStepperOutboundPort,
        vocab_projector: Callable[[DataPayload], DataPayload],
        trigger_token_sequences: Iterable[Sequence[int]] = (),
        trigger_token_ids: Iterable[int] = (),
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
        normalized_sequences: set[tuple[int, ...]] = set()
        for sequence in trigger_token_sequences:
            token_sequence = tuple(int(token_id) for token_id in sequence)
            if not token_sequence:
                raise ValueError("Trigger token sequences must not be empty.")
            normalized_sequences.add(token_sequence)
        for token_id in trigger_token_ids:
            normalized_sequences.add((int(token_id),))
        self.trigger_token_sequences = tuple(
            sorted(normalized_sequences, key=lambda sequence: (-len(sequence), sequence))
        )
        self.trigger_token_ids = frozenset(
            sequence[0]
            for sequence in self.trigger_token_sequences
            if len(sequence) == 1
        )
        self.max_trigger_sequence_length = max(
            (len(sequence) for sequence in self.trigger_token_sequences),
            default=0,
        )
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
        self.trigger_hit_count = 0
        self.has_exited_thinking = False
        self.has_forced_budget_exit = False

    def reset(self) -> None:
        self.preview_stepper.reset()
        self.last_input_embedding = None
        self.latent_block_steps = 0
        self.last_kl_divergence = None
        self.trigger_hit_count = 0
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
                and self._matches_trigger(state)
            ):
                self.last_input_embedding = None
                self.latent_block_steps = 0
                self.last_kl_divergence = None
                self.trigger_hit_count += 1
                return PolicyDecision(
                    mode=ThinkingMode.LATENT,
                    action=StepAction.RUN_LATENT_STEPPER,
                    inject_token_ids=[],
                    metadata={"transition_reason": "CROSS_TRIGGER_TOKEN"},
                )
            return self._explicit_sample()

        return self._decide_latent(state)

    def _matches_trigger(self, state: StepState) -> bool:
        if not self.trigger_token_sequences:
            return False
        history = tuple(state.recent_explicit_token_ids)
        if not history and state.last_token_id is not None:
            # Keep manually constructed StepStates and single-token callers
            # backward-compatible when the engine history field is absent.
            history = (state.last_token_id,)
        for sequence in self.trigger_token_sequences:
            sequence_length = len(sequence)
            if (
                sequence_length <= len(history)
                and history[-sequence_length:] == sequence
            ):
                return True
        return False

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
