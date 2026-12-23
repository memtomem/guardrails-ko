from .base import Detector
from .injection import PromptInjection
from .pii import PII
from .profanity import Profanity
from .secrets import Secrets
from .style import Language, Length, Tone

#: Names accepted by configuration files and the server.
REGISTRY: dict[str, type[Detector]] = {
    cls.name: cls for cls in (PromptInjection, PII, Secrets, Profanity, Tone, Language, Length)
}

__all__ = ["PII", "REGISTRY", "Detector", "Language", "Length", "Profanity", "PromptInjection", "Secrets", "Tone"]
