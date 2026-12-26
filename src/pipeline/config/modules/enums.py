from enum import Enum


class ImplementationProfile(str, Enum):
    PAPER = "PAPER"
    OFFICIAL_SOURCE = "OFFICIAL_SOURCE"


class PromptMode(str, Enum):
    AUTO = "AUTO"
    DIRECT = "DIRECT"
    COT = "COT"


class CrossTriggerPreset(str, Enum):
    BILINGUAL = "BILINGUAL"
    VI = "VI"
    EN = "EN"
    NONE = "NONE"


class ModelName(str, Enum):
    DEEPSEEK_R1_DISTILL_QWEN_1_5B = "DEEPSEEK_R1_DISTILL_QWEN_1_5B"
    DEEPSEEK_R1_DISTILL_QWEN_7B = "DEEPSEEK_R1_DISTILL_QWEN_7B"


class QuantizationMode(str, Enum):
    NONE = "NONE"
    INT8 = "INT8"
    INT4 = "INT4"


class PolicyName(str, Enum):
    ZERO_SHOT = "ZERO_SHOT"
    PURE_EXPLICIT = "PURE_EXPLICIT"
    PURE_LATENT = "PURE_LATENT"
    SOFT_THINKING = "SOFT_THINKING"
    SWI_REASONING = "SWI_REASONING"
    SELAR = "SELAR"
    CROSS_THINKING = "CROSS_THINKING"


class LatentStepperName(str, Enum):
    NONE = "NONE"
    SOFT_THINKING = "SOFT_THINKING"
    GUMBEL_SOFT_THINKING = "GUMBEL_SOFT_THINKING"
    DIRICHLET_SOFT_THINKING = "DIRICHLET_SOFT_THINKING"


class StepperWrapperName(str, Enum):
    NONE = "NONE"
    SIGNAL_MIXING = "SIGNAL_MIXING"
    CONTRASTIVE_REGULARIZATION = "CONTRASTIVE_REGULARIZATION"


class BenchmarkName(str, Enum):
    MED_QA = "MED_QA"
    VBENCH = "VBENCH"
    VMLU = "VMLU"
    SEA_HELM = "SEA_HELM"
    VI_GSM8K = "VI_GSM8K"
    VIMQA = "VIMQA"
    VI_HERMES = "VI_HERMES"
