from src.platform.database.database import db

_NAME = "108_uploads_source_output_id"


def _basename(path):
    return (path or "").replace("\\", "/").rsplit("/", 1)[-1]


def _add_column(cursor):
    cursor.execute("PRAGMA table_info(uploads)")
    existing = {row[1] for row in cursor.fetchall()}
    if "source_output_id" not in existing:
        cursor.execute("ALTER TABLE uploads ADD COLUMN source_output_id TEXT")
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_uploads_source_output ON uploads (source_output_id)"
    )


def _resolve(cursor, generation_id, original_filename):
    cursor.execute(
        "SELECT f.id, f.file_path, f.is_final FROM files f "
        "JOIN generation_files gf ON gf.file_id = f.id "
        "WHERE gf.generation_id = ? ORDER BY f.created_at ASC, f.id ASC",
        (generation_id,),
    )
    files = cursor.fetchall()
    if original_filename:
        named = [row for row in files if _basename(row[1]) == original_filename]
        if len(named) == 1:
            return named[0][0]
    finals = [row for row in files if row[2]]
    if len(finals) == 1:
        return finals[0][0]
    return None


def _backfill(cursor):
    cursor.execute(
        "SELECT id, source_generation_id, original_filename FROM uploads "
        "WHERE source_generation_id IS NOT NULL AND source_output_id IS NULL"
    )
    for upload_id, generation_id, original_filename in cursor.fetchall():
        output_id = _resolve(cursor, generation_id, original_filename)
        if output_id:
            cursor.execute(
                "UPDATE uploads SET source_output_id = ? WHERE id = ?",
                (output_id, upload_id),
            )


def up():
    with db.get_cursor() as cursor:
        _add_column(cursor)
        _backfill(cursor)

    print(f"Migration {_NAME}: applied")
