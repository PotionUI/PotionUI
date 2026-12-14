from datetime import datetime

from src.platform.database.database import db
from src.platform.util.ids import generate_ulid

_NAME = "117_mcp_push_settings"

_SETTINGS = (
    ("mcp.push_allowed", "true", "SYSTEM", "Users may push finished generations to their AI agent sessions."),
    ("mcp.push_enabled", "false", "USER", "Push finished generations to this user's AI agent sessions."),
)


def up():
    seeded = []
    with db.get_cursor() as cursor:
        for key, value, kind, description in _SETTINGS:
            cursor.execute("SELECT 1 FROM settings WHERE key = ?", (key,))
            if cursor.fetchone() is not None:
                continue
            now = datetime.now().isoformat()
            cursor.execute(
                "INSERT INTO settings (id, key, value, value_type, description, type, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (generate_ulid(), key, value, "boolean", description, kind, now, now),
            )
            seeded.append(key)

    print(f"Migration {_NAME}: seeded {seeded or 'nothing'}")
