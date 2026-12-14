from src.platform.database.database import db

_NAME = "116_generations_finished_feed_index"
_INDEX = "idx_generations_user_completed"


def up():
    with db.get_cursor() as cursor:
        cursor.execute(
            f"CREATE INDEX IF NOT EXISTS {_INDEX} ON generations (user_id, completed_at, id)"
        )

    print(f"Migration {_NAME}: index {_INDEX} ready")
