from src.platform.database.database import db

_NAME = "114_model_packages"

_CREATE_PACKAGES = (
    "CREATE TABLE IF NOT EXISTS model_packages ("
    "id TEXT PRIMARY KEY, "
    "name TEXT NOT NULL, "
    "description TEXT NOT NULL DEFAULT '', "
    "items TEXT NOT NULL DEFAULT '[]', "
    "created_at TEXT NOT NULL, "
    "updated_at TEXT NOT NULL)"
)


def up():
    with db.get_cursor() as cursor:
        cursor.execute(_CREATE_PACKAGES)
        cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_model_packages_name ON model_packages (name COLLATE NOCASE)")
        cursor.execute("PRAGMA table_info(provisioned_compute)")
        added = "package_ids" not in {row[1] for row in cursor.fetchall()}
        if added:
            cursor.execute("ALTER TABLE provisioned_compute ADD COLUMN package_ids TEXT NOT NULL DEFAULT '[]'")

    print(f"Migration {_NAME}: table ready, package_ids column {'added' if added else 'already present'}")
