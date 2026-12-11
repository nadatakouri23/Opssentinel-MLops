"""Le prompt vit dans un fichier versionné (src/agent/prompts/diagnostic_<version>.md), jamais en dur dans le code."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_VERSION = "v1"


@dataclass(frozen=True)
class Prompt:
    version: str
    text: str
    sha256: str          # empreinte du texte : deux traces avec la même empreinte ont reçu exactement le même prompt


def load_prompt(version: str = DEFAULT_VERSION) -> Prompt:
    path = PROMPTS_DIR / f"diagnostic_{version}.md"
    raw = path.read_text(encoding="utf-8")
    head, sep, body = raw.partition("\n---\n")
    if not sep or not head.startswith("version:"):
        raise ValueError(f"{path.name} : l'en-tête 'version: ...' puis une ligne '---' est obligatoire")
    declared = head.split(":", 1)[1].strip()
    if declared != version:
        raise ValueError(f"{path.name} déclare la version {declared!r}, attendue {version!r}")
    text = body.strip()
    return Prompt(version=version, text=text, sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])
