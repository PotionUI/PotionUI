from datetime import datetime

from src.platform.database.database import db
from src.platform.util.ids import generate_ulid

_NAME = "112_remote_auto_fetch_models_setting"
_SETTING_KEY = "remote.auto_fetch_models"
_DESCRIPTION = "Remote GPUs download the models a generation needs on their own."


def up():
    with db.get_cursor() as cursor:
        cursor.execute("SELECT 1 FROM settings WHERE key = ?", (_SETTING_KEY,))
        seeded = cursor.fetchone() is None
        if seeded:
            now = datetime.now().isoformat()
            cursor.execute(
                "INSERT INTO settings (id, key, value, value_type, description, type, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (generate_ulid(), _SETTING_KEY, "true", "boolean", _DESCRIPTION, "SYSTEM", now, now),
            )

    print(f"Migration {_NAME}: setting {'seeded' if seeded else 'already present'}")
