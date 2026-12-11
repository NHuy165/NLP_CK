from enum import Enum


class StepAction(str, Enum):
    SAMPLE_TOKEN = "SAMPLE_TOKEN"
    RUN_LATENT_STEPPER = "RUN_LATENT_STEPPER"
    INJECT_TOKENS = "INJECT_TOKENS"
    STOP = "STOP"
