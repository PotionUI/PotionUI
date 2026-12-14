from src.platform.database.database import db

_NAME = "111_provisioned_compute_submitted_values"


def up():
    with db.get_cursor() as cursor:
        cursor.execute("PRAGMA table_info(provisioned_compute)")
        added = "submitted_values" not in {row[1] for row in cursor.fetchall()}
        if added:
            cursor.execute("ALTER TABLE provisioned_compute ADD COLUMN submitted_values TEXT")

    print(f"Migration {_NAME}: column {'added' if added else 'already present'}")
