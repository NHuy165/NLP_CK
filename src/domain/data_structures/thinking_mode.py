from enum import Enum


class ThinkingMode(str, Enum):
    EXPLICIT = "EXPLICIT"
    LATENT = "LATENT"
    INJECT = "INJECT"  # Ép chèn token
    STOP = "STOP"
