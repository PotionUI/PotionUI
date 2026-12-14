from src.platform.database.database import db
from src.platform.database.rows import now_iso
from src.platform.util.ids import generate_ulid

_NAME = "113_generation_pinned_backend"
_SETTINGS = (
    (
        "generation.backend_pin_users",
        "false",
        "boolean",
        "Let non-admin users choose which backend runs a generation.",
    ),
    (
        "generation.backend_pin_allowed_ids",
        "[]",
        "json",
        "Backend ids non-admin users may choose; empty means every enabled backend.",
    ),
)


def up():
    with db.get_cursor() as cursor:
        cursor.execute("PRAGMA table_info(generations)")
        existing = {row[1] for row in cursor.fetchall()}
        added = "pinned_backend_id" not in existing
        if added:
            cursor.execute("ALTER TABLE generations ADD COLUMN pinned_backend_id TEXT")

        seeded = 0
        now = now_iso()
        for key, value, value_type, description in _SETTINGS:
            cursor.execute("SELECT 1 FROM settings WHERE key = ?", (key,))
            if cursor.fetchone() is not None:
                continue
            cursor.execute(
                "INSERT INTO settings (id, key, value, value_type, description, type, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (generate_ulid(), key, value, value_type, description, "SYSTEM", now, now),
            )
            seeded += 1

    print(f"Migration {_NAME}: column {'added' if added else 'already present'}, {seeded} setting(s) seeded")
