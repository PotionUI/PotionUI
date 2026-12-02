from src.platform.database.database import db

_NAME = "115_compute_cost_and_idle_override"

_COLUMNS = (
    ("price_per_hour", "REAL"),
    ("stopped_price_per_hour", "REAL"),
    ("started_at", "TEXT"),
    ("billed_since", "TEXT"),
    ("accrued_cost", "REAL NOT NULL DEFAULT 0"),
    ("idle_stop_minutes", "INTEGER"),
    ("idle_since", "TEXT"),
    ("idle_stop_at", "TEXT"),
    ("package_progress", "TEXT"),
)

_CREATE_LEDGER = (
    "CREATE TABLE IF NOT EXISTS compute_spend_ledger ("
    "day TEXT NOT NULL, "
    "provider_id TEXT NOT NULL, "
    "amount REAL NOT NULL DEFAULT 0, "
    "PRIMARY KEY (day, provider_id))"
)


def up():
    with db.get_cursor() as cursor:
        cursor.execute("PRAGMA table_info(provisioned_compute)")
        present = {row[1] for row in cursor.fetchall()}
        added = []
        for name, ddl in _COLUMNS:
            if name not in present:
                cursor.execute(f"ALTER TABLE provisioned_compute ADD COLUMN {name} {ddl}")
                added.append(name)
        cursor.execute(_CREATE_LEDGER)

    print(f"Migration {_NAME}: added {added or 'no'} column(s), spend ledger ready")
