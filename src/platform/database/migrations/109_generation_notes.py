from src.platform.database.database import db

_NAME = "109_generation_notes"

_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS generation_notes ("
    "id TEXT PRIMARY KEY, "
    "owner_user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, "
    "output_id TEXT REFERENCES files(id) ON DELETE CASCADE, "
    "generation_id TEXT REFERENCES generations(id) ON DELETE CASCADE, "
    "library_item_id TEXT REFERENCES uploads(id) ON DELETE CASCADE, "
    "status TEXT NOT NULL DEFAULT 'open', "
    "resolved_by TEXT, resolved_by_label TEXT, resolved_at TEXT, "
    "text TEXT NOT NULL, "
    "tags TEXT NOT NULL DEFAULT '[]', "
    "pin TEXT, "
    "time_start_ms INTEGER, time_end_ms INTEGER, "
    "origin TEXT NOT NULL DEFAULT 'ui', "
    "origin_label TEXT, origin_key_id TEXT, "
    "seen_at TEXT, "
    "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_activity_at TEXT NOT NULL, "
    "CHECK ((output_id IS NOT NULL AND generation_id IS NOT NULL AND library_item_id IS NULL) "
    "OR (output_id IS NULL AND generation_id IS NULL AND library_item_id IS NOT NULL)))",
    "CREATE TABLE IF NOT EXISTS generation_note_messages ("
    "id TEXT PRIMARY KEY, "
    "note_id TEXT NOT NULL REFERENCES generation_notes(id) ON DELETE CASCADE, "
    "author TEXT NOT NULL, "
    "kind TEXT NOT NULL DEFAULT 'message', "
    "text TEXT NOT NULL DEFAULT '', "
    "origin_label TEXT, origin_key_id TEXT, "
    "follow_up_generation_id TEXT, "
    "created_at TEXT NOT NULL, read_at TEXT)",
    "CREATE TABLE IF NOT EXISTS note_tags ("
    "user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, "
    "key TEXT NOT NULL, "
    "label TEXT NOT NULL, "
    "scope TEXT NOT NULL DEFAULT 'all', "
    "position INTEGER NOT NULL, "
    "PRIMARY KEY (user_id, key))",
    "CREATE INDEX IF NOT EXISTS idx_notes_owner_output ON generation_notes (owner_user_id, output_id)",
    "CREATE INDEX IF NOT EXISTS idx_notes_owner_generation ON generation_notes (owner_user_id, generation_id, status)",
    "CREATE INDEX IF NOT EXISTS idx_notes_owner_library ON generation_notes (owner_user_id, library_item_id)",
    "CREATE INDEX IF NOT EXISTS idx_notes_owner_activity ON generation_notes (owner_user_id, status, last_activity_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_note_messages_note ON generation_note_messages (note_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_note_messages_unread ON generation_note_messages (read_at) WHERE author = 'mcp'",
)


def up():
    with db.get_cursor() as cursor:
        for statement in _STATEMENTS:
            cursor.execute(statement)

    print(f"Migration {_NAME}: applied")
