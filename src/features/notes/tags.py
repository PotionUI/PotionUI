from typing import Dict, List

SCOPE_ALL = "all"
SCOPE_VIDEO = "video"

DEFAULT_TAGS: List[Dict[str, str]] = [
    {"key": "faces", "label": "Faces", "scope": SCOPE_ALL},
    {"key": "hands", "label": "Hands", "scope": SCOPE_ALL},
    {"key": "artifacts", "label": "Artifacts", "scope": SCOPE_ALL},
    {"key": "prompt_ignored", "label": "Prompt ignored", "scope": SCOPE_ALL},
    {"key": "composition", "label": "Composition", "scope": SCOPE_ALL},
    {"key": "colour", "label": "Colour", "scope": SCOPE_ALL},
    {"key": "motion", "label": "Motion / temporal", "scope": SCOPE_VIDEO},
]
