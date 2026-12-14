from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.features.generation.exceptions import BackendPinError

PIN_USERS_SETTING = "generation.backend_pin_users"
PIN_ALLOWED_IDS_SETTING = "generation.backend_pin_allowed_ids"


@dataclass
class PinChoices:
    allowed: bool
    backends: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"allowed": self.allowed, "backends": [dict(b) for b in self.backends]}


def _summary(config: Any) -> Dict[str, str]:
    return {"id": config.id, "name": config.name, "engine": config.engine}


class BackendPinPolicy:
    def __init__(self, settings: Any, backend_registry: Any):
        self._settings = settings
        self._backend_registry = backend_registry

    def _configs(self) -> List[Any]:
        return list(self._backend_registry.backend_config_store.get_backends())

    def _users_may_pin(self) -> bool:
        return bool(self._settings.get_setting(PIN_USERS_SETTING, False))

    def _allowed_ids(self) -> List[str]:
        raw = self._settings.get_setting(PIN_ALLOWED_IDS_SETTING, [])
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, str) and item]

    def _visible(self, acts_as_admin: bool) -> List[Any]:
        configs = self._configs()
        if acts_as_admin:
            return configs
        allowed = self._allowed_ids()
        enabled = [c for c in configs if c.enabled]
        return [c for c in enabled if c.id in allowed] if allowed else enabled

    def pickable(self, acts_as_admin: bool) -> PinChoices:
        if acts_as_admin:
            return PinChoices(True, [_summary(c) for c in self._configs() if c.enabled])
        if not self._users_may_pin():
            return PinChoices(False, [])
        return PinChoices(True, [_summary(c) for c in self._visible(False)])

    def resolve(
        self,
        ref: Optional[str],
        engine: str,
        preset_id: Optional[str],
        acts_as_admin: bool,
    ) -> Optional[str]:
        if not isinstance(ref, str) or not ref.strip():
            return None
        ref = ref.strip()
        if not acts_as_admin and not self._users_may_pin():
            raise BackendPinError.forbidden()

        visible = self._visible(acts_as_admin)
        matches = [c for c in visible if c.id == ref]
        if not matches:
            folded = ref.casefold()
            matches = [c for c in visible if isinstance(c.name, str) and c.name.casefold() == folded]
        if not matches:
            names = None if acts_as_admin else [c.name for c in visible]
            raise BackendPinError.not_found(names)
        if len(matches) > 1:
            raise BackendPinError.ambiguous(ref)

        config = matches[0]
        if not config.enabled:
            raise BackendPinError.unusable(f"Backend '{config.name}' is disabled.")
        if config.engine != engine:
            raise BackendPinError.unusable(
                f"Backend '{config.name}' runs engine '{config.engine}' but preset '{preset_id}' needs '{engine}'."
            )
        return config.id
