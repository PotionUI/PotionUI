from src.platform.settings.settings import Settings

ALLOWED_KEY = "mcp.push_allowed"
ENABLED_KEY = "mcp.push_enabled"


class McpPushSwitch:
    def __init__(self, settings: Settings):
        self._settings = settings

    def allowed(self) -> bool:
        return bool(self._settings.get_setting(ALLOWED_KEY, True))

    def enabled(self, user_id: str) -> bool:
        return bool(self._settings.get_setting(ENABLED_KEY, False, user_id))

    def effective(self, user_id: str) -> bool:
        return self.allowed() and self.enabled(user_id)

    def state(self, user_id: str) -> dict:
        return {"enabled": self.enabled(user_id), "allowed": self.allowed()}

    def set_enabled(self, user_id: str, enabled: bool) -> bool:
        return self._settings.set_setting(ENABLED_KEY, enabled, user_id)

    def set_allowed(self, allowed: bool) -> bool:
        return self._settings.set_setting(ALLOWED_KEY, allowed)
