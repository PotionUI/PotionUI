from datetime import datetime

from src.platform.database.database import db
from src.platform.util.ids import generate_ulid

_NAME = "110_provisioning_idle_stop_setting"
_SETTING_KEY = "provisioning.idle_stop_minutes"
_DESCRIPTION = "Stop rented compute after this many minutes without work. 0 keeps it running."


def up():
    with db.get_cursor() as cursor:
        cursor.execute("SELECT 1 FROM settings WHERE key = ?", (_SETTING_KEY,))
        seeded = cursor.fetchone() is None
        if seeded:
            now = datetime.now().isoformat()
            cursor.execute(
                "INSERT INTO settings (id, key, value, value_type, description, type, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (generate_ulid(), _SETTING_KEY, "0", "integer", _DESCRIPTION, "SYSTEM", now, now),
            )

    print(f"Migration {_NAME}: setting {'seeded' if seeded else 'already present'}")
