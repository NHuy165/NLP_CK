from dataclasses import dataclass, field

from src.domain.data_structures.generation_input import GenerationInput
from src.domain.data_structures.generation_output import GenerationOutput
from src.domain.data_structures.policy_decision import PolicyDecision
from src.domain.data_structures.step_action import StepAction
from src.domain.data_structures.step_state import StepState
from src.domain.data_structures.thinking_mode import ThinkingMode
from src.domain.interfaces.data_payload import DataPayload
from src.domain.ports.inbound.inference_engine import InferenceEngineInboundPort
from src.domain.ports.outbound.data_ops import DataOpsOutboundPort
from src.domain.ports.outbound.latent_stepper import LatentStepperOutboundPort
from src.domain.ports.outbound.model import ModelOutboundPort
from src.domain.ports.outbound.switching_policy import SwitchingPolicyOutboundPort


class InferenceEngine(InferenceEngineInboundPort):
    _MAX_RECENT_EXPLICIT_TOKENS = 32

    @dataclass
    class _GenerationSession:
        logits: DataPayload
        past_context: DataPayload
        max_steps: int
        temperature: float
        max_candidate_tokens: int
        cumulative_prob_threshold: float
        min_p: float = 0.0
        generated_ids: list[int] = field(default_factory=list)
        recent_explicit_token_ids: list[int] = field(default_factory=list)
        latent_token_ids: list[int] = field(default_factory=list)
        injection_queue: list[int] = field(default_factory=list)
        current_mode: ThinkingMode | None = None
        dwell_steps: int = 0
        explicit_steps: int = 0
        latent_steps: int = 0
        latent_to_explicit_switches: int = 0
        explicit_to_latent_switches: int = 0
        latent_entropy_sum: float = 0.0
        latent_decision_steps: int = 0
        explicit_entropy_sum: float = 0.0
        explicit_decision_steps: int = 0
        answer_start_idx: int | None = None
        answer_generation_start_idx: int | None = None
        answer_token_limit: int | None = None
        last_latent_representative_token_id: int | None = None
        stop_reason: str = "UNKNOWN"
        exit_reason: str | None = None

    def __init__(
        self,
        model: ModelOutboundPort,
        data_ops: DataOpsOutboundPort,
        policy: SwitchingPolicyOutboundPort,
        latent_stepper: LatentStepperOutboundPort | None,
        think_end_text: str,
    ) -> None:
        self.model = model
        self.data_ops = data_ops
        self.policy = policy
        self.latent_stepper = latent_stepper
        self.think_end_text = think_end_text

    def generate(self, generation_input: GenerationInput) -> GenerationOutput:
        session = self._prefill(generation_input)

        for step in range(1, generation_input.max_steps + 1):
            if self._step_once(step, session):
                break

        if session.stop_reason == "UNKNOWN":
            session.stop_reason = "MAX_STEPS"
        return self._build_output(session)

    def _prefill(self, input_data: GenerationInput) -> _GenerationSession:
        self.policy.reset()
        if self.latent_stepper is not None:
            self.latent_stepper.reset()

        prompt_ids = self.model.encode(input_data.prompt)
        logits, past_context = self.model.forward_tokens(prompt_ids, past_context=None)
        return self._GenerationSession(
            logits=logits,
            past_context=past_context,
            max_steps=input_data.max_steps,
            temperature=input_data.temperature,
            max_candidate_tokens=input_data.max_candidate_tokens,
            cumulative_prob_threshold=input_data.cumulative_prob_threshold,
            min_p=getattr(input_data, "min_p", 0.0),
        )

    def _step_once(self, step: int, session: _GenerationSession) -> bool:
        if session.injection_queue:
            session.dwell_steps += 1
            return self._advance_with_token(
                token_id=session.injection_queue.pop(0),
                session=session,
            )

        state = self._build_step_state(step, session)
        decision = self.policy.decide(state)

        if decision.action == StepAction.STOP:
            session.stop_reason = decision.stop_reason or "UNKNOWN"
            return True

        self._record_decision_metadata(decision, session)
        self._apply_mode_transition(decision.mode, state, session)
        self._record_step_entropy(decision.mode, state.entropy, session)

        if decision.action == StepAction.INJECT_TOKENS:
            if session.answer_start_idx is None:
                session.answer_start_idx = len(session.generated_ids)
            answer_token_limit = decision.metadata.get("answer_token_limit")
            if answer_token_limit is not None:
                session.answer_generation_start_idx = (
                    len(session.generated_ids) + len(decision.inject_token_ids)
                )
                session.answer_token_limit = int(answer_token_limit)
            session.injection_queue.extend(decision.inject_token_ids)
            return self._advance_with_token(session.injection_queue.pop(0), session)

        # Swi queues fire only after the trigger step, so the trigger itself can
        # still run the stepper and apply thinking-signal mixing.
        session.injection_queue.extend(decision.queue_token_ids)
        finished = self._execute_action(decision.action, state, session)
        stop_after_action = decision.metadata.get("stop_after_action")
        if stop_after_action is not None:
            session.stop_reason = str(stop_after_action)
            return True
        return finished

    def _build_step_state(self, step: int, session: _GenerationSession) -> StepState:
        most_probable_token_id = self.data_ops.sample_token(
            logits=session.logits,
            temperature=0.0,
            max_candidate_tokens=1,
            cumulative_prob_threshold=1.0,
        )
        return StepState(
            step=step,
            max_steps=session.max_steps,
            logits=session.logits,
            entropy=self.data_ops.compute_entropy(
                logits=session.logits,
                temperature=1.0,
            ),
            most_probable_token_id=most_probable_token_id,
            current_mode=session.current_mode,
            is_mode_switched=False,
            dwell_steps=session.dwell_steps,
            last_token_id=session.generated_ids[-1] if session.generated_ids else None,
            latent_representative_token_id=(
                session.last_latent_representative_token_id
            ),
            recent_explicit_token_ids=tuple(session.recent_explicit_token_ids),
        )

    def _record_decision_metadata(
        self,
        decision: PolicyDecision,
        session: _GenerationSession,
    ) -> None:
        transition_reason = decision.metadata.get("transition_reason")
        if transition_reason is not None:
            session.exit_reason = str(transition_reason)

    def _apply_mode_transition(
        self, next_mode: ThinkingMode, state: StepState, session: _GenerationSession
    ) -> None:
        is_switched = (
            session.current_mode is not None and next_mode != session.current_mode
        )
        if is_switched:
            if next_mode == ThinkingMode.EXPLICIT:
                session.latent_to_explicit_switches += 1
            else:
                session.explicit_to_latent_switches += 1

        session.dwell_steps = 0 if is_switched else session.dwell_steps + 1
        session.current_mode = next_mode
        state.current_mode = next_mode
        state.is_mode_switched = is_switched
        state.dwell_steps = session.dwell_steps
        if next_mode == ThinkingMode.LATENT:
            # Phrase matching must never combine explicit tokens across a
            # latent block or an injected thinking boundary.
            session.recent_explicit_token_ids.clear()

    def _record_step_entropy(
        self, mode: ThinkingMode, entropy: float, session: _GenerationSession
    ) -> None:
        if mode == ThinkingMode.LATENT:
            session.latent_entropy_sum += entropy
            session.latent_decision_steps += 1
        else:
            session.explicit_entropy_sum += entropy
            session.explicit_decision_steps += 1

    def _execute_action(
        self, action: StepAction, state: StepState, session: _GenerationSession
    ) -> bool:
        if action == StepAction.SAMPLE_TOKEN:
            next_token_id = self.data_ops.sample_token(
                logits=session.logits,
                temperature=session.temperature,
                max_candidate_tokens=session.max_candidate_tokens,
                cumulative_prob_threshold=session.cumulative_prob_threshold,
                min_p=session.min_p,
            )
            return self._advance_with_token(next_token_id, session)

        if action == StepAction.SAMPLE_AND_RUN_LATENT:
            next_token_id = self.data_ops.sample_token(
                logits=session.logits,
                temperature=session.temperature,
                max_candidate_tokens=session.max_candidate_tokens,
                cumulative_prob_threshold=session.cumulative_prob_threshold,
                min_p=session.min_p,
            )
            force_discrete = getattr(self.policy, "should_force_discrete", None)
            if force_discrete is not None and force_discrete(next_token_id, state):
                return self._advance_with_token(next_token_id, session)

            session.generated_ids.append(next_token_id)
            if self.model.is_stop_token(next_token_id):
                session.explicit_steps += 1
                session.stop_reason = "EOS"
                return True
            return self._run_latent_stepper(state, session)

        if action == StepAction.RUN_LATENT_STEPPER:
            return self._run_latent_stepper(state, session)

        raise ValueError(f"Unsupported generation action: {action}")

    def _run_latent_stepper(
        self,
        state: StepState,
        session: _GenerationSession,
    ) -> bool:
        if self.latent_stepper is None:
            raise ValueError("The selected action requires a latent stepper.")

        # Clear the previous step's value so a custom stepper cannot
        # accidentally terminate on a stale representative token.
        state.latent_representative_token_id = None
        next_embed = self.latent_stepper.compute_next_embed(state)
        representative_token_id = getattr(
            self.latent_stepper,
            "last_representative_token_id",
            None,
        )
        if representative_token_id is None:
            representative_token_id = state.latent_representative_token_id
        if representative_token_id is not None:
            representative_token_id = int(representative_token_id)
            session.last_latent_representative_token_id = representative_token_id
            session.latent_token_ids.append(representative_token_id)

        session.latent_steps += 1
        if (
            representative_token_id is not None
            and self.model.is_stop_token(representative_token_id)
        ):
            session.stop_reason = "EOS"
            return True

        should_defer_for_think_end = getattr(
            self.policy,
            "should_defer_latent_forward_for_think_end",
            None,
        )
        if (
            representative_token_id is not None
            and callable(should_defer_for_think_end)
            and should_defer_for_think_end(representative_token_id)
        ):
            # The representative token is EOT/</think>, not a soft continuation.
            # Leave logits untouched so the policy can inject the discrete EOT
            # token on the next step, matching the source sampler's top-1 check.
            return False

        observer = getattr(self.policy, "observe_latent_embedding", None)
        if callable(observer):
            observer(next_embed)
        session.logits, session.past_context = self.model.forward_embeds(
            next_embed, session.past_context
        )
        return False

    def _advance_with_token(self, token_id: int, session: _GenerationSession) -> bool:
        session.generated_ids.append(token_id)
        session.recent_explicit_token_ids.append(token_id)
        if len(session.recent_explicit_token_ids) > self._MAX_RECENT_EXPLICIT_TOKENS:
            del session.recent_explicit_token_ids[: -self._MAX_RECENT_EXPLICIT_TOKENS]
        session.explicit_steps += 1
        if self.model.is_stop_token(token_id):
            session.stop_reason = "EOS"
            return True

        if (
            session.answer_generation_start_idx is not None
            and session.answer_token_limit is not None
            and len(session.generated_ids)
            >= session.answer_generation_start_idx + session.answer_token_limit
        ):
            session.stop_reason = "ANSWER_TOKEN_LIMIT"
            return True

        token_payload = self.data_ops.tokens_to_payload([token_id])
        session.logits, session.past_context = self.model.forward_tokens(
            token_payload, session.past_context
        )
        return False

    def _build_output(self, session: _GenerationSession) -> GenerationOutput:
        full_text = self.model.decode(session.generated_ids)
        answer_segment = self._extract_answer_segment(full_text, session)
        avg_latent_entropy = (
            session.latent_entropy_sum / session.latent_decision_steps
            if session.latent_decision_steps > 0
            else 0.0
        )
        avg_explicit_entropy = (
            session.explicit_entropy_sum / session.explicit_decision_steps
            if session.explicit_decision_steps > 0
            else 0.0
        )
        return GenerationOutput(
            text=full_text,
            answer_segment=answer_segment,
            explicit_tokens=len(session.generated_ids),
            explicit_steps=session.explicit_steps,
            latent_steps=session.latent_steps,
            latent_to_explicit_switches=session.latent_to_explicit_switches,
            explicit_to_latent_switches=session.explicit_to_latent_switches,
            avg_latent_entropy=avg_latent_entropy,
            avg_explicit_entropy=avg_explicit_entropy,
            stop_reason=session.stop_reason,
            latent_token_ids=list(session.latent_token_ids),
        )

    def _extract_answer_segment(
        self, full_text: str, session: _GenerationSession
    ) -> str:
        if self.think_end_text and self.think_end_text in full_text:
            return full_text.split(self.think_end_text, maxsplit=1)[-1]
        if session.answer_start_idx is not None:
            return self.model.decode(session.generated_ids[session.answer_start_idx :])
        return full_text
