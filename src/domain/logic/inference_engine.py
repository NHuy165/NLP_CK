from dataclasses import dataclass, field

from src.domain.data_structures.generation_input import GenerationInput
from src.domain.data_structures.generation_output import GenerationOutput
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
    @dataclass
    class _GenerationSession:
        logits: DataPayload
        past_context: DataPayload
        max_steps: int
        temperature: float
        max_candidate_tokens: int
        cumulative_prob_threshold: float
        generated_ids: list[int] = field(default_factory=list)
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

        return self._build_output(session)

    def _prefill(self, input_data: GenerationInput) -> _GenerationSession:
        """
                Chuẩn bị cho câu hỏi mới:
        - Reset các states.
        - Mã hóa prompt thành tensor ID.
        - Đẩy ID qua model nhận logits và past_context.
        - Gói tất cả vào _GenerationSession.
        """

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
        )

    def _step_once(self, step: int, session: _GenerationSession) -> bool:
        """
        Thực thi 1 bước tiến trình của mô hình. Trả về True nếu cần dừng vòng lặp:
            - Ưu tiên 1: Lấy token trong injection_queue nạp vào model.
            - Ưu tiên 2: Đóng gói trạng thái và hỏi policy, nếu action là STOP thì trả về True.
            - Ưu tiên 3: Cập nhật chuyển đổi mode theo decision.mode, sau đó thực thi action (INJECT_TOKENS, SAMPLE_TOKEN, hoặc RUN_STEPPER).
        """

        if session.injection_queue:
            session.dwell_steps += 1
            return self._advance_with_token(
                token_id=session.injection_queue.pop(0),
                session=session,
            )

        state = self._build_step_state(step, session)
        decision = self.policy.decide(state)

        if decision.action == StepAction.STOP:
            return True

        self._apply_mode_transition(decision.mode, state, session)
        self._record_step_entropy(decision.mode, state.entropy, session)

        if decision.action == StepAction.INJECT_TOKENS:
            if session.answer_start_idx is None:
                session.answer_start_idx = len(session.generated_ids)
            session.injection_queue.extend(decision.inject_token_ids)
            return self._advance_with_token(session.injection_queue.pop(0), session)

        return self._execute_action(decision.action, state, session)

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
        )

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
            )
            return self._advance_with_token(next_token_id, session)

        if action == StepAction.SAMPLE_AND_RUN_LATENT:
            assert self.latent_stepper is not None
            next_token_id = self.data_ops.sample_token(
                logits=session.logits,
                temperature=session.temperature,
                max_candidate_tokens=session.max_candidate_tokens,
                cumulative_prob_threshold=session.cumulative_prob_threshold,
            )
            session.generated_ids.append(next_token_id)
            if self.model.is_stop_token(next_token_id):
                session.explicit_steps += 1
                return True

            next_embed = self.latent_stepper.compute_next_embed(state)
            session.logits, session.past_context = self.model.forward_embeds(
                next_embed, session.past_context
            )
            session.latent_steps += 1
            return False

        assert action == StepAction.RUN_LATENT_STEPPER
        assert self.latent_stepper is not None

        next_embed = self.latent_stepper.compute_next_embed(state)
        session.logits, session.past_context = self.model.forward_embeds(
            next_embed, session.past_context
        )
        session.latent_steps += 1
        return False

    def _advance_with_token(self, token_id: int, session: _GenerationSession) -> bool:
        """
        Thực hiện việc sinh token trong mode Explicit Thinking hoặc xử lí token trong injection_queue:
            - Lưu token vào danh sách kết quả.
            - Kiểm tra stop token, nếu không thì tạo payload và đẩy qua model.
        """

        session.generated_ids.append(token_id)
        session.explicit_steps += 1
        if self.model.is_stop_token(token_id):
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
        )

    def _extract_answer_segment(
        self, full_text: str, session: _GenerationSession
    ) -> str:
        if self.think_end_text and self.think_end_text in full_text:
            return full_text.split(self.think_end_text, maxsplit=1)[-1]
        if session.answer_start_idx is not None:
            return self.model.decode(session.generated_ids[session.answer_start_idx :])
        return full_text
